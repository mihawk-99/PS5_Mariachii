// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_hle.h"
#include "kernel/cpu_trace.h"
#include "kernel/deadline_sched.h"
#include "kernel/sync_trace.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/file_status.h"
#include "platform/ps5/pad_state.h"
#include "cpu/cpu_state.h"
#include "cpu/a64_jit.h"
#include "gpu/mframe.h"
#include "gpu/tegra_regs.h"
#include "gpu/tegra_swizzle.h"
#include "kernel/frame_timeline.h"
#include "platform/ps5/flip_observer.h"
#include "platform/ps5/log.h"
#include "loader/nup_archive.h"
#include "loader/system_archive.h"
#include "loader/title_language.h"
#include "shader/lichii_sass_bridge.h"
#include "ui/assets.h"
#include "ui/config.h"
#include <zstd.h>
#ifndef MARIACHII_HOST_BUILD
#include "ui/perf_overlay.h"
#endif

#include <ps5platform/memory.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <immintrin.h>
#include <map>
#include <string>
#ifdef MARIACHII_HOST_BUILD
#include <sys/random.h>
#endif
#include <sys/stat.h>
#include <unistd.h>

extern "C" {
int sceKernelUsleep(uint32_t microseconds);
int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
int scePthreadSetprio(pthread_t thread, int prio);
}

namespace mariachii::kernel {

std::atomic<uint32_t> g_ipc_session_gen{0};

namespace {

void FillRandomBytes(uint8_t* dst, size_t len) {
    if (dst == nullptr || len == 0u) return;
#ifndef MARIACHII_HOST_BUILD
    arc4random_buf(dst, len);
#else
    size_t off = 0u;
    while (off < len) {
        const ssize_t n = ::getrandom(dst + off, len - off, 0);
        if (n > 0) {
            off += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    if (off < len) {
        const int fd = ::open("/dev/urandom", O_RDONLY);
        if (fd >= 0) {
            while (off < len) {
                const ssize_t n = ::read(fd, dst + off, len - off);
                if (n > 0) {
                    off += static_cast<size_t>(n);
                    continue;
                }
                if (n < 0 && errno == EINTR) continue;
                break;
            }
            ::close(fd);
        }
    }
    if (off < len) {
        uint64_t s = platform::NowNs() ^ reinterpret_cast<uintptr_t>(dst) ^ 0x9E3779B97F4A7C15ull;
        while (off < len) {
            s += 0x9E3779B97F4A7C15ull;
            uint64_t z = s;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            z = z ^ (z >> 31);
            const size_t take = std::min<size_t>(sizeof(z), len - off);
            std::memcpy(dst + off, &z, take);
            off += take;
        }
    }
#endif
}

// VSync schedules the host flip one tick after the guest. A zero target removes
// this extra wait, without changing guest swap intervals, fences or vblank events.
constexpr uint64_t PresentationTick(bool enabled, uint64_t guest, uint64_t previous, uint32_t interval) {
    if (!enabled) return 0;
    const uint64_t earliest = guest + 1;
    const uint64_t next = previous ? previous + interval : earliest;
    return next < earliest || next > earliest + interval ? earliest : next;
}
static_assert(PresentationTick(true, 10, 0, 1) == 11);
static_assert(PresentationTick(true, 10, 10, 2) == 12);
static_assert(PresentationTick(true, 15, 10, 2) == 16);
static_assert(PresentationTick(true, 10, 20, 1) == 11);
static_assert(PresentationTick(false, 10, 11, 1) == 0);

// Advances the guest-pacing VSync anchor without double-jumping across a vblank edge
// when vsync_ticks_ ticks once during the present snapshot wait (which would cause
// the following frame's target_vt and pres_vt to skip a display refresh).
constexpr uint64_t NextPaceVsyncTick(uint64_t target_vt, uint64_t cur_vt, uint32_t swap_interval) {
    const uint64_t sw = swap_interval > 0u ? static_cast<uint64_t>(swap_interval) : 1ull;
    return (cur_vt > target_vt + sw) ? (cur_vt - sw) : target_vt;
}
static_assert(NextPaceVsyncTick(10, 10, 1) == 10);
static_assert(NextPaceVsyncTick(10, 11, 1) == 10);
static_assert(NextPaceVsyncTick(10, 15, 1) == 14);
static_assert(NextPaceVsyncTick(10, 11, 2) == 10);
static_assert(NextPaceVsyncTick(10, 12, 2) == 10);
static_assert(NextPaceVsyncTick(10, 16, 2) == 14);

// Normalises a guest save path and joins it onto `root`. Drops repeated '/' and '.' components,
// and refuses '..' or '\\' so no guest path can escape the save root.
bool JoinSavePath(const char* root, const char* guest, char* out, size_t out_cap) {
    if (!root || !guest || !out || out_cap == 0) return false;
    std::string rel;
    const char* p = guest;
    while (*p) {
        while (*p == '/') ++p;
        const char* start = p;
        while (*p && *p != '/') {
            if (*p == '\\') return false;
            ++p;
        }
        const size_t len = static_cast<size_t>(p - start);
        if (len == 0 || (len == 1 && start[0] == '.')) continue;
        if (len == 2 && start[0] == '.' && start[1] == '.') return false;
        rel.push_back('/');
        rel.append(start, len);
    }
    const int n = std::snprintf(out, out_cap, "%s%s", root, rel.c_str());
    return n > 0 && static_cast<size_t>(n) < out_cap;
}

bool RemoveSaveTree(const char* dir, bool keep_self, int depth = 0) {
    if (depth > 64) return false;
    DIR* d = opendir(dir);
    if (!d) return false;
    bool ok = true;
    while (struct dirent* ent = readdir(d)) {
        if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) continue;
        std::string child = std::string(dir) + "/" + ent->d_name;
        struct stat st {};
        if (platform::StatNoFollow(child.c_str(), &st) != 0) { ok = false; continue; }
        if (S_ISDIR(st.st_mode)) ok = RemoveSaveTree(child.c_str(), false, depth + 1) && ok;
        else if (unlink(child.c_str()) != 0) ok = false;
    }
    closedir(d);
    if (!keep_self && rmdir(dir) != 0) ok = false;
    return ok;
}

constexpr uint64_t kResultSuccess = 0;
constexpr uint64_t kResultInvalidHandle = 0xE401;
constexpr uint64_t kResultNotFound = 0xE801;
constexpr uint64_t kResultSessionClosed = 0xF601;
constexpr uint32_t kResultHipcNotSupported = (1u << 9) | 11u;

constexpr uint32_t kSfciMagic = 0x49434653u; // "SFCI"
constexpr uint32_t kSfcoMagic = 0x4F434653u; // "SFCO"

using platform::PadSample;

static constexpr uint32_t PlayerLedPatternForNpadId(uint32_t nid) {
    switch (nid) {
        case 0u: return 0x1u; // {1,0,0,0}
        case 1u: return 0x3u; // {1,1,0,0}
        case 2u: return 0x7u; // {1,1,1,0}
        case 3u: return 0xFu; // {1,1,1,1}
        case 4u: return 0x9u; // {1,0,0,1}
        case 5u: return 0x5u; // {1,0,1,0}
        case 6u: return 0xDu; // {1,0,1,1}
        case 7u: return 0x6u; // {0,1,1,0}
        default: return 0x0u;
    }
}

void WriteCmifResponse(uint32_t* tls, uint64_t result, uint32_t move_handle,
                       const uint32_t* extra_words, uint32_t extra_count,
                       bool is_domain = false, uint32_t domain_obj_id = 0,
                       uint32_t copy_handle = 0, uint32_t copy_handle2 = 0) {
    std::memset(tls, 0, 192);
    const uint32_t has_move = (move_handle != 0) ? 1u : 0u;
    const uint32_t num_copy = (copy_handle != 0 ? 1u : 0u) + (copy_handle2 != 0 ? 1u : 0u);
    const uint32_t has_special = (has_move || num_copy != 0u) ? 1u : 0u;
    const uint32_t num_domain_objs = (is_domain && domain_obj_id != 0) ? 1u : 0u;
    uint32_t w = 2;
    if (has_special) {
        tls[w++] = (num_copy << 1) | (has_move << 5);
        if (copy_handle != 0) tls[w++] = copy_handle;
        if (copy_handle2 != 0) tls[w++] = copy_handle2;
        if (has_move) tls[w++] = move_handle;
    }
    const uint32_t raw_start = w;
    while ((w & 3u) != 0) ++w;
    if (is_domain) {
        tls[w++] = num_domain_objs; // CmifDomainOutHeader: num_out_objects
        tls[w++] = 0;
        tls[w++] = 0;
        tls[w++] = 0;
    }
    tls[w++] = kSfcoMagic;
    tls[w++] = 0;
    tls[w++] = static_cast<uint32_t>(result & 0xFFFFFFFFu);
    tls[w++] = static_cast<uint32_t>(result >> 32);
    for (uint32_t i = 0; i < extra_count; ++i) {
        tls[w++] = extra_words[i];
    }
    if (num_domain_objs != 0) {
        tls[w++] = domain_obj_id;
    }
    const uint32_t raw_words = (w - raw_start) + 4u;
    tls[0] = 0u;
    tls[1] = (raw_words & 0x3FFu) | (has_special ? (1u << 31) : 0u);
}

std::atomic<bool> g_ounce_tipc_move_handles{false};

void WriteTipcResponse(uint32_t* tls, uint32_t msg_type, uint32_t result32, uint32_t move_handle,
                       const uint32_t* extra_words, uint32_t extra_count,
                       uint32_t copy_handle = 0, uint32_t copy_handle2 = 0) {
    if (g_ounce_tipc_move_handles.load(std::memory_order_relaxed) &&
        move_handle == 0u && copy_handle != 0u && copy_handle2 == 0u) {
        move_handle = copy_handle;
        copy_handle = 0u;
    }
    uint32_t saved[48]{};
    const uint32_t n = extra_count < 48 ? extra_count : 48;
    if (extra_words != nullptr && n > 0) {
        std::memcpy(saved, extra_words, n * sizeof(uint32_t));
    }
    std::memset(tls, 0, 256);
    const uint32_t has_move = move_handle != 0 ? 1u : 0u;
    const uint32_t num_copy = (copy_handle != 0 ? 1u : 0u) + (copy_handle2 != 0 ? 1u : 0u);
    const uint32_t has_handle = (has_move || num_copy) ? 1u : 0u;
    const uint32_t raw_words = 1u + n;
    tls[0] = msg_type & 0xFFFFu;
    tls[1] = (raw_words & 0x3FFu) | (has_handle ? (1u << 31) : 0u);
    uint32_t w = 2;
    if (has_handle) {
        tls[w++] = (num_copy << 1) | (has_move << 5);
        if (copy_handle != 0) tls[w++] = copy_handle;
        if (copy_handle2 != 0) tls[w++] = copy_handle2;
        if (has_move) tls[w++] = move_handle;
    }
    tls[w++] = result32;
    for (uint32_t i = 0; i < n; ++i) {
        tls[w++] = saved[i];
    }
}

struct DecoderImageLayout {
    uint32_t code = 0;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    bool is_nv12 = true;
    bool is_bgra = false;
    uint64_t pitch = 0;
    uint64_t chroma_offset = 0;
    uint64_t size = 0;
};

DecoderImageLayout CalcDecoderImageLayout(const uint32_t* pref) {
    auto align_up = [](uint64_t v, uint64_t a) -> uint64_t { return (v + a - 1ull) & ~(a - 1ull); };
    DecoderImageLayout l{};
    l.code = pref[1];
    l.width = (pref[2] & 0xFFFFu) + 1u;
    l.height = (pref[2] >> 16) + 1u;
    l.is_nv12 = (l.code == 1u || l.code == 4u);
    l.is_bgra = (l.code == 2u || l.code == 5u);
    l.pitch = align_up(static_cast<uint64_t>(l.width) * (l.is_nv12 ? 1ull : 4ull), 64ull);
    l.chroma_offset = l.pitch * align_up(static_cast<uint64_t>(l.height), 128ull);
    l.size = l.chroma_offset + (l.is_nv12 ? l.pitch * align_up((static_cast<uint64_t>(l.height) + 1ull) / 2ull, 128ull) : 0ull);
    return l;
}

bool GetCmifSendBuffer(const uint32_t* tls, uint32_t idx, uint64_t* out_addr, uint64_t* out_size) {
    *out_addr = 0;
    *out_size = 0;
    const uint32_t num_x = (tls[0] >> 16) & 0xFu;
    const uint32_t num_a = (tls[0] >> 20) & 0xFu;
    uint32_t dw = 2;
    if ((tls[1] >> 31) & 1u) {
        const uint32_t sh = tls[dw++];
        if (sh & 1u) dw += 2;
        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
    }
    const uint32_t a_start = dw + num_x * 2u;
    if (idx < num_a) {
        const uint32_t w0 = tls[a_start + idx * 3u];
        const uint32_t w1 = tls[a_start + idx * 3u + 1u];
        const uint32_t w2 = tls[a_start + idx * 3u + 2u];
        const uint64_t sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
        const uint64_t addr = static_cast<uint64_t>(w1) |
                              (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                              (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
        if (addr != 0 && sz != 0) {
            *out_addr = addr;
            *out_size = sz;
            return true;
        }
    }
    if (idx < num_x) {
        const uint32_t w0 = tls[dw + idx * 2u];
        const uint32_t w1 = tls[dw + idx * 2u + 1u];
        const uint64_t sz = (w0 >> 16) & 0xFFFFu;
        const uint64_t addr = static_cast<uint64_t>(w1) |
                              (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                              (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
        if (addr != 0 && sz != 0) {
            *out_addr = addr;
            *out_size = sz;
            return true;
        }
    }
    return false;
}

bool GetCmifRecvBuffer(const uint32_t* tls, uint32_t idx, uint64_t* out_addr, uint64_t* out_size) {
    *out_addr = 0;
    *out_size = 0;
    const uint32_t num_x = (tls[0] >> 16) & 0xFu;
    const uint32_t num_a = (tls[0] >> 20) & 0xFu;
    const uint32_t num_b = (tls[0] >> 24) & 0xFu;
    const uint32_t num_w = (tls[0] >> 28) & 0xFu;
    const uint32_t raw_words = tls[1] & 0x3FFu;
    const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
    const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
    uint32_t dw = 2;
    if ((tls[1] >> 31) & 1u) {
        const uint32_t sh = tls[dw++];
        if (sh & 1u) dw += 2;
        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
    }
    const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
    if (idx < num_b) {
        const uint32_t w0 = tls[b_start + idx * 3u];
        const uint32_t w1 = tls[b_start + idx * 3u + 1u];
        const uint32_t w2 = tls[b_start + idx * 3u + 2u];
        const uint64_t sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
        const uint64_t addr = static_cast<uint64_t>(w1) |
                              (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                              (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
        if (addr != 0 && sz != 0) {
            *out_addr = addr;
            *out_size = sz;
            return true;
        }
    }
    const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
    if (idx < num_c) {
        const uint32_t w0 = tls[c_start + idx * 2u];
        const uint32_t w1 = tls[c_start + idx * 2u + 1u];
        const uint64_t addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
        const uint64_t sz = (w1 >> 16) & 0xFFFFu;
        if (addr != 0 && sz != 0) {
            *out_addr = addr;
            *out_size = sz;
            return true;
        }
    }
    return false;
}

uint32_t GetCmifCopyHandle(const uint32_t* tls, uint32_t idx) {
    if (((tls[1] >> 31) & 1u) == 0u) return 0u;
    const uint32_t sh = tls[2];
    const uint32_t num_copy = (sh >> 1) & 0xFu;
    if (idx >= num_copy) return 0u;
    const uint32_t off = 3u + ((sh & 1u) ? 2u : 0u);
    return tls[off + idx];
}

struct ScopedLock {
    pthread_mutex_t& m;
    explicit ScopedLock(pthread_mutex_t& mtx) : m(mtx) { pthread_mutex_lock(&m); }
    ~ScopedLock() { pthread_mutex_unlock(&m); }
};

} // namespace

namespace {
void EnsureDirHierarchy(const char* path) {
    if (path == nullptr || path[0] == '\0') return;
    char tmp[256]{};
    std::snprintf(tmp, sizeof(tmp), "%s", path);
    for (char* p = tmp + 1; *p != '\0'; ++p) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, 0777);
            *p = '/';
        }
    }
    (void)mkdir(tmp, 0777);
    (void)chmod(tmp, 0777);
}
} // namespace

void IpcHle::SetProgramId(uint64_t program_id) {
    program_id_ = program_id;
    std::snprintf(save_dir_, sizeof(save_dir_), "/data/mariachii/save/%016llX",
                  static_cast<unsigned long long>(program_id));
}

bool IpcHle::SetSaveDirectory(const char* directory) {
    if (!directory || !*directory || std::strlen(directory) >= sizeof(save_dir_)) return false;
    std::snprintf(save_dir_, sizeof(save_dir_), "%s", directory);
    return true;
}

void IpcHle::SetSdmcDir(const char* path) {
    if (path == nullptr || path[0] == '\0') return;
    std::snprintf(sdmc_dir_, sizeof(sdmc_dir_), "%s", path);
    size_t len = std::strlen(sdmc_dir_);
    while (len > 1 && sdmc_dir_[len - 1] == '/') {
        sdmc_dir_[--len] = '\0';
    }
}

void IpcHle::SetOunceHomebrewMode(bool enabled) {
    g_ounce_tipc_move_handles.store(enabled, std::memory_order_relaxed);
}

void IpcHle::Init(uint8_t* fastmem_base, platform::VideoOut* video_out,
                  gpu::Stage1FrontEnd* stage1, gpu::ParallelRecorder* recorder,
                  memory::GuestMemory* guest_mem) {
    read_stages_.reset(new (std::nothrow) ReadStage[4]);
    overwritten_units_ = 0;
    g_ounce_tipc_move_handles.store(false, std::memory_order_relaxed);
    g_ipc_session_gen.fetch_add(1u, std::memory_order_acq_rel);
    auto init_pi = [](pthread_mutex_t* mtx) {
        pthread_mutexattr_t attr;
        pthread_mutexattr_init(&attr);
        pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
        if (pthread_mutex_init(mtx, &attr) != 0) {
            pthread_mutex_init(mtx, nullptr);
        }
        pthread_mutexattr_destroy(&attr);
    };
    init_pi(&ipc_mtx_);
    init_pi(&gpfifo_submit_mtx_);
    init_pi(&save_fs_mtx_);
    init_pi(&audren_mtx_);
    init_pi(&audout_mtx_);
    init_pi(&audsmx_mtx_);
    init_pi(&hwopus_mtx_);
    init_pi(&hid_mtx_);
    init_pi(&gpu_mtx_);
    init_pi(&syncpt_mirror_mtx_);
    init_pi(&bsd_mtx_);
    init_pi(&vsync_mtx_);
    init_pi(&vi2_pace_mtx_);
    init_pi(&vdec_sessions_mtx_);
    init_pi(&vdec_wait_mtx_);
    init_pi(&vdec_img_mtx_);
    init_pi(&host1x_sp_mtx_);
    init_pi(&pres_stat_mtx_);
    init_pi(&remap_inval_mtx_);
    init_pi(&fence_watch_mtx_);
    fence_watch_stop_ = false;
    fence_watch_gen_[0] = fence_watch_gen_[1] = 0ull;
    fence_watch_armed_[0] = fence_watch_armed_[1] = false;
    quit_requested_ns_ = 0ull;
    quit_resignaled_ = false;
    bsd_write_epoch_ = 0;
    bsd_close_epoch_ = 0;
    bsd_next_fd_ = 1;
    bsd_shutdown_ = false;
    gpu_stop_ = false;
    gpu_busy_ = false;
    parse_busy_ = false;
    frame_phase_ = FramePhase::Idle;
    pending_prefix_ = {};
    preparing_prefix_ = false;
    preflight_.reset();
    overlap_ns_ = overlap_frames_ = overlap_windows_ = 0;
    gpu_queue_.clear();
    gpu_present_submitted_ = 0;
    gpu_present_snapped_ = 0;
    gpu_present_done_ = 0;
    timeline::Reset();
    parse_timing_ = {};
    previous_faults_ = guest_mem ? guest_mem->GetFaultStats() : memory::FaultStats{};
    previous_jit_ns_ = previous_wait_ns_ = 0;
    std::fill_n(previous_core_jit_, 6, 0);
    std::fill_n(previous_core_wait_, 6, 0);
    renderer_mask_ = 0;
    for (auto& core : guest_timing_) {
        core.jit_ns.store(0, std::memory_order_relaxed);
        core.peak_run.store(0, std::memory_order_relaxed);
        core.peak_wait_ns.store(0, std::memory_order_relaxed);
        core.wait_ns.store(0, std::memory_order_relaxed);
    }
    vsync_stop_.store(false, std::memory_order_release);
    scene_transitions_detected_.store(0u, std::memory_order_relaxed);
    exit_to_menu_requested_.store(false, std::memory_order_release);
    quit_hotkey_armed_ = false;
    fastmem_base_ = fastmem_base;
    video_out_ = video_out;
    stage1_ = stage1;
    recorder_ = recorder;
    guest_mem_ = guest_mem;
    if (recorder_ != nullptr) {
        recorder_->SetQueryMapMetaCallback(
            [](uint64_t gpu_va, gpu::GpuMapMeta* out_meta, void* user) -> bool {
                return static_cast<const IpcHle*>(user)->QueryGpuVaMapMeta(gpu_va, out_meta);
            },
            this);
    }
    if (stage1_ != nullptr) {
        stage1_->SetGpuTlbEpochPtr(&gpu_tlb_epoch_);
        stage1_->SetSemaphoreCallback(
            [](uint64_t gpu_va, uint32_t payload, bool long_rep, gpu::ReleasePoint point, void* user) {
                static_cast<IpcHle*>(user)->WriteGpuSemaphore(gpu_va, payload, long_rep, point);
            },
            this);
        stage1_->SetSemaphoreExCallback(
            [](uint64_t gpu_va, uint32_t payload, bool long_rep, gpu::ReleasePoint point,
               uint8_t producer_mask, int32_t channel_id, void* user) {
                static_cast<IpcHle*>(user)->WriteGpuSemaphore(gpu_va, payload, long_rep, point,
                                                              producer_mask, channel_id);
            },
            this);
        stage1_->SetSemFirstPageCallback(
            [](uint64_t gpu_va, void* user) -> bool {
                const auto* self = static_cast<const IpcHle*>(user);
                const uint64_t mapped = self->TranslateGpuVaLockFree(gpu_va);
                return self->IsSemRegionFirstPage(mapped != 0ull ? mapped : gpu_va);
            },
            this);
        stage1_->SetGpuVaMapper(
            [](uint64_t gpu_va, void* user) -> uint8_t* {
                auto* self = static_cast<IpcHle*>(user);
                const uint64_t cpu_va = self->TranslateGpuVaMapped(gpu_va);
                if (cpu_va < 0x100000ull || cpu_va >= 0x4000000000ull) return nullptr;
                return self->fastmem_base_ + cpu_va;
            },
            this);
        stage1_->SetGpuVaSpanMapper(
            [](uint64_t gpu_va, uint64_t* out_contig, void* user) -> uint8_t* {
                auto* self = static_cast<IpcHle*>(user);
                uint64_t contig = 0;
                const uint64_t cpu_va = self->TranslateGpuVaSpan(gpu_va, &contig);
                if (cpu_va < 0x100000ull || cpu_va >= 0x4000000000ull) {
                    if (out_contig) *out_contig = 0;
                    return nullptr;
                }
                if (out_contig) *out_contig = contig;
                return self->fastmem_base_ + cpu_va;
            },
            this);
        if (recorder_ != nullptr) {
            stage1_->SetTryParallelFor(
                [](uint32_t count, uint32_t max_workers,
                   void (*body)(uint32_t, uint32_t, uint32_t, void*), void* body_user, void* pctx) -> bool {
                    return static_cast<gpu::ParallelRecorder*>(pctx)->TryRunParallelForExact(
                        count, max_workers, body, body_user);
                },
                recorder_);
        }
    }
    std::memset(handles_, 0, sizeof(handles_));
    std::memset(handle_is_domain_, 0, sizeof(handle_is_domain_));
    std::memset(handle_name_, 0, sizeof(handle_name_));
    std::memset(domain_objs_, 0, sizeof(domain_objs_));
    next_domain_obj_id_ = 2;
    next_event_handle_ = 0x50001u;
    free_event_handles_.clear();
    am_focus_msg_sent_ = false;
    std::fill(std::begin(nvmaps_), std::end(nvmaps_), NvMapEntry{});
    std::memset(syncpoints_, 0, sizeof(syncpoints_));
    std::memset(syncpt_mirrored_vals_, 0, sizeof(syncpt_mirrored_vals_));
    syncpt_rw_va_.store(0, std::memory_order_relaxed);
    syncpt_ro_va_.store(0, std::memory_order_relaxed);
    syncpt_count_.store(0, std::memory_order_relaxed);
    syncpt_req_ev_.store(0, std::memory_order_relaxed);
    syncpt_notify_ev_.store(0, std::memory_order_relaxed);
    nv_ch_syncpt_.clear();
    nv_query_events_.clear();
    nv_ch_syncpt_rr_ = 0;
    std::memset(submitted_gpu_syncpt_, 0, sizeof(submitted_gpu_syncpt_));
    std::memset(frame_max_gpu_syncpt_, 0, sizeof(frame_max_gpu_syncpt_));
    std::memset(slot_gpu_syncpt_, 0, sizeof(slot_gpu_syncpt_));
    std::memset(parked_min_gpu_syncpt_, 0, sizeof(parked_min_gpu_syncpt_));
    pending_sems_.clear();
    recording_frame_.sems.clear();
    flushed_work_ = {};
    slot_pending_sems_[0].clear();
    slot_pending_sems_[1].clear();
    slot_ts_start_ns_[0] = slot_ts_start_ns_[1] = 0ull;
    slot_ts_end_ns_[0] = slot_ts_end_ns_[1] = 0ull;
    slot_ts_total_work_[0] = slot_ts_total_work_[1] = 0u;
    slot_total_passes_[0] = slot_total_passes_[1] = 0u;
    slot_total_computes_[0] = slot_total_computes_[1] = 0u;
    last_gpu_ts_end_ns_ = 0ull;
    slot_timing_seq_[0] = slot_timing_seq_[1] = 0;
    gpu_wait_armed_ns_.store(0, std::memory_order_relaxed);
    gpu_wait_mask_.store(0, std::memory_order_relaxed);
    slot_has_dma_rb_[0] = false;
    slot_has_dma_rb_[1] = false;
    slot_cpu_rb_woken_[0].store(false, std::memory_order_relaxed);
    slot_cpu_rb_woken_[1].store(false, std::memory_order_relaxed);
    slot_rb_sp_mask_[0] = 0u;
    slot_rb_sp_mask_[1] = 0u;
    std::memset(frame_sp_prod_mask_, 0, sizeof(frame_sp_prod_mask_));
    cur_parse_syncpt_id_ = 1u;
    cur_parse_pre_syncpt_ = 0u;
    cur_parse_post_syncpt_ = 0u;
    submit_seq_counter_ = 0u;
    sync_wake_pending_.store(false, std::memory_order_relaxed);
    for (auto& e : sem_region_table_) e.store(0ull, std::memory_order_relaxed);
    for (auto& e : sem_direct_words_) e.store(0ull, std::memory_order_relaxed);
    sem_region_count_ = 0;
    std::fill(std::begin(syncpt1_waiters_), std::end(syncpt1_waiters_), Syncpt1Waiter{});
    active_syncpt1_waiters_ = 0;
    syncpt_mem_armed_mask_.store(0u, std::memory_order_relaxed);
    syncpt1_poll_req_.store(false, std::memory_order_relaxed);
    native_mems_.clear();
    native_imgs_.clear();
    decoder_imgs_.clear();
    next_decoder_alias_va_ = 0xB000000000ull;
    active_decoder_aliases_ = 0;
    audren_mixer_.Reset();
    hwopus_pool_.Shutdown();
    hwacod_managers_.clear();
    hwacod_next_tag_ = 1u;
    pthread_mutex_lock(&audout_mtx_);
    audout_appended_.clear();
    audout_registered_.clear();
    audout_released_.clear();
    audout_played_samples_ = 0;
    audout_state_ = 1;
    pthread_mutex_unlock(&audout_mtx_);
    nv_as_state_.clear();
    am_launchable_ev_ = 0;
    am_disp_res_change_ev_ = 0;
    am_sleep_lock_ev_ = 0;
    am_susp_tick_ev_ = 0;
    am_gpu_err_ev_ = 0;
    am_friend_invite_ev_ = 0;
    am_notif_channel_ev_ = 0;
    am_health_warning_ev_ = 0;
    am_op_mode_refresh_ev_ = 0;
    am_license_upgrade_ev_ = 0;
    am_preselected_user_popped_ = false;
    auddev_event_handle_ = 0;
    auddev_notif_event_handle_ = 0;
    auddmg_state_ev_ = 0;
    bt_ble_event_ = 0;
    btm_ble_event_ = 0;
    audsmx_streams_.clear();
    audsmx_dom_to_id_.clear();
    audsmx_handle_to_id_.clear();
    audsmx_next_id_ = 1;
    audsmx_mix_r_ = audsmx_mix_w_ = audsmx_mix_cnt_ = 0;
    audren_event_handle_.store(0, std::memory_order_relaxed);
    audout_event_handle_.store(0, std::memory_order_relaxed);
    audren_tick_acc_.store(0, std::memory_order_relaxed);
    audren_started_ = false;
    for (auto& latch : remote_pad_latches_) latch = {};
    pthread_mutex_lock(&vdec_sessions_mtx_);
    vdec_sessions_.clear();
    vdec_next_syncpt_rr_ = 0;
    pthread_mutex_unlock(&vdec_sessions_mtx_);
    vdec_total_completed_.store(0, std::memory_order_relaxed);
    next_nvmap_handle_ = 1;
    next_gpu_iova_ = 0x100000000ull;
    romfs_ = nullptr;
    hid_shmem_va_.store(0, std::memory_order_relaxed);
    hid_supported_styles_ = 0x1Fu;
    hid_supported_npad_ids_ = 0x3FFu;
    hid_joy_hold_type_ = 1;
    hid_handheld_mode_ = 0;
    hid_mouse_active_ = false;
    hid_keyboard_active_ = false;
    for (int64_t& sn : hid_slot_sample_num_) sn = 1;
    std::memset(hid_slot_active_style_, 0, sizeof(hid_slot_active_style_));
    hid_connected_player_mask_ = 0x1u;
    std::memset(hid_style_update_ev_, 0, sizeof(hid_style_update_ev_));
    nx2_vi2_vsync_mask_.store(0, std::memory_order_relaxed);
    for (uint32_t i = 0; i < 16u; ++i) nx2_vi2_events_[i].store(0, std::memory_order_relaxed);
    nx2_vi2_notif_ev_.store(0, std::memory_order_relaxed);
    pthread_mutex_lock(&vi2_pace_mtx_);
    std::memset(vi2_notif_bits_, 0, sizeof(vi2_notif_bits_));
    vi2_displays_.clear();
    vi2_layers_.clear();
    vi2_pending_flips_.clear();
    vi2_rel_seq_ = 0;
    vi2_rel_overflow_count_ = 0;
    vi2_rel_issued_.store(0, std::memory_order_relaxed);
    vi2_rel_wait_seen_.store(false, std::memory_order_relaxed);
    std::fill(std::begin(vi2_rel_waiters_), std::end(vi2_rel_waiters_), Vi2RelWaiter{});
    active_vi2_rel_waiters_ = 0;
    pthread_mutex_unlock(&vi2_pace_mtx_);
    std::memset(vi2_recorded_ticks_, 0, sizeof(vi2_recorded_ticks_));
    std::memset(vi2_recorded_valid_, 0, sizeof(vi2_recorded_valid_));
    nv_ch_user_data_.clear();
    aoc_changed_ev_ = 0;
    aoc_purchased_ev_ = 0;
    nv_fd_host1x_ch_.clear();
    nv_fd_host1x_sp_.clear();
    host1x_next_sp_ = 30u;
    std::memset(host1x_submitted_syncpt_, 0, sizeof(host1x_submitted_syncpt_));
    pending_host1x_cpu_invals_.clear();
    {
        video::Host1xCallbacks h1x_cbs{};
        h1x_cbs.on_inc_syncpt = [](uint32_t sp_id, uint32_t delta, void* user) {
            auto* self = static_cast<IpcHle*>(user);
            if (!self || delta == 0u) return;
            const uint32_t slot = sp_id % kMaxSyncpoints;
            const uint32_t new_val = __atomic_add_fetch(&self->syncpoints_[slot], delta, __ATOMIC_RELEASE);
            self->MirrorSyncptValue(slot, new_val);
            pthread_mutex_lock(&self->host1x_sp_mtx_);
            pthread_cond_broadcast(&self->host1x_sp_cv_);
            pthread_mutex_unlock(&self->host1x_sp_mtx_);
        };
        h1x_cbs.on_guest_write = [](uint64_t dst_cpu_va, size_t bytes_written, void* user) {
            auto* self = static_cast<IpcHle*>(user);
            if (!self || bytes_written == 0u) return;
            cpu::MarkGuestDirtyPages(self->ActiveDirtyPages(), dst_cpu_va, bytes_written);
            pthread_mutex_lock(&self->remap_inval_mtx_);
            if (self->pending_host1x_cpu_invals_.size() < 1024u) {
                self->pending_host1x_cpu_invals_.push_back({dst_cpu_va, static_cast<uint64_t>(bytes_written)});
            }
            pthread_mutex_unlock(&self->remap_inval_mtx_);
        };
        h1x_cbs.user = this;
        host1x_video_.Init(fastmem_base_, h1x_cbs);
    }
    mm_sessions_.clear();
    mm_next_request_id_ = 1u;
    handle_high_water_warned_ = false;
    ipc_calls_ = 0;
    gpfifo_submits_ = 0;
    last_gpu_rec_ms_ = 0.0;
    last_gpu_busy_ms_ = 0.0;
    for (size_t i = 0; i < kGpuRegHashSize; ++i) gpu_reg_hash_[i] = -1;
    for (size_t i = 0; i < kGpuMapBuckets; ++i) gpu_map_buckets_[i].store(-1, std::memory_order_relaxed);
    gpu_map_nodes_.resize(kMaxGpuMapNodes);
    gpu_map_node_used_ = 0;
    gpu_big_map_count_.store(0, std::memory_order_relaxed);
    gpu_map_index_overflow_.store(false, std::memory_order_relaxed);
    gpu_map_next_compact_ = kMaxGpuMaps - 64u;
    std::fill_n(generic_stub_stats_, std::size(generic_stub_stats_), GenericStubStat{});
    for (size_t i = 0; i < kVi2CmdStatsCap; ++i) vi2_cmd_counts_[i].store(0u, std::memory_order_relaxed);
    vi2_cmd_other_count_.store(0u, std::memory_order_relaxed);
    vi2_log_107_ = 0;
    vi2_log_301_ = 0;
    vi2_log_354_ = 0;
    gpu_reg_count_ = 0;
    gpu_map_count_.store(0, std::memory_order_relaxed);
    gpu_only_region_count_.store(0, std::memory_order_relaxed);
    indexed_map_count_.store(0, std::memory_order_relaxed);
    for (size_t i = 0; i < kMaxDomainObjs; ++i) {
        domain_objs_[i] = DomainObjKind::Root;
        domain_obj_used_[i] = (i < 2u);
        save_fds_[i] = -1;
    }
    save_dirs_.clear();
    domain_save_roots_.clear();
    frame_open_ = false;
    InitDualSense();
    audio_out_.Init(
        [](uint32_t stereo_frames, void* u) {
            auto* self = static_cast<IpcHle*>(u);
            if (!self->signal_event_fn_) return;
            // Maintain a 15-25 ms (720-1200 frame) ring cushion on audren's dedicated channel so
            // 240-frame audren ticks cleanly feed 256-frame PS5 sceAudioOutOutput grains
            // independently of any concurrent audout:u stream.
            if (self->audio_out_.AuxBufferedFrames() < 1200u) {
                const uint32_t aev = self->audren_event_handle_.load(std::memory_order_acquire);
                if (aev != 0u) self->signal_event_fn_(self->signal_event_ctx_, aev);
            }
            self->PumpAudOut(stereo_frames);
            self->PumpAudSmxStreams(stereo_frames);
        },
        this);
}

void IpcHle::InitVdecEngine(VdecSession* sess) {
    if (!sess) return;
    sess->engine.Init(
        [](uint32_t img_id, video::VdecImageTarget* out, void* u) -> bool {
            const auto* s = static_cast<const VdecSession*>(u);
            const auto* self = s->owner;
            if (!out) return false;
            pthread_mutex_lock(&self->vdec_img_mtx_);
            uint32_t mem_id = 0;
            uint64_t offset = 0;
            uint32_t pref[16]{};
            bool gpu_read = false;
            bool found = false;
            for (size_t i = self->decoder_imgs_.size(); i > 0; --i) {
                if (self->decoder_imgs_[i - 1u].id == img_id) {
                    const auto& img = self->decoder_imgs_[i - 1u];
                    mem_id = img.mem_id;
                    offset = img.offset;
                    std::memcpy(pref, img.pref, sizeof(pref));
                    gpu_read = img.gpu_read;
                    found = true;
                    break;
                }
            }
            uint64_t mem_addr = 0;
            bool is_gpu_va = false;
            if (found) {
                for (size_t i = self->native_mems_.size(); i > 0; --i) {
                    if (self->native_mems_[i - 1u].id == mem_id) {
                        mem_addr = self->native_mems_[i - 1u].addr;
                        is_gpu_va = self->native_mems_[i - 1u].is_gpu_va;
                        break;
                    }
                }
            }
            pthread_mutex_unlock(&self->vdec_img_mtx_);
            if (!found || mem_addr == 0) return false;
            const auto l = CalcDecoderImageLayout(pref);
            out->image_id = img_id;
            out->addr = mem_addr + offset;
            out->gpu_inval_va = out->addr;
            out->width = l.width;
            out->height = l.height;
            out->pitch = l.pitch;
            out->chroma_offset = l.chroma_offset;
            out->size = l.size;
            out->is_nv12 = l.is_nv12;
            out->is_bgra = l.is_bgra;
            out->gpu_read = gpu_read;
            out->is_gpu_va = is_gpu_va;
            return true;
        },
        [](uint64_t guest_addr, bool is_gpu_va, const uint8_t* src, size_t len, void* u) {
            const auto* s = static_cast<const VdecSession*>(u);
            const auto* self = s->owner;
            if (!self->fastmem_base_ || !src || len == 0 || guest_addr == 0) return;
            // Both nx2:gsv 114 (BindNativeMemory) and 423 (BindNativeGpuMemory) pass a guest process
            // CPU address; write directly to fastmem unless the address lies above fastmem (GPU-only).
            if ((!is_gpu_va || guest_addr < memory::kFastmemSize) &&
                guest_addr >= 0x100000ull && guest_addr + len < memory::kFastmemSize) {
                std::memcpy(self->fastmem_base_ + guest_addr, src, len);
                cpu::MarkGuestDirtyPages(self->ActiveDirtyPages(), guest_addr, len);
                return;
            }
            const uint64_t mapped0 = self->TranslateGpuVaLockFree(guest_addr);
            if (mapped0 >= 0x100000ull && mapped0 < 0x3F80000000ull) {
                size_t done = 0;
                while (done < len) {
                    const uint64_t gva = guest_addr + done;
                    const uint64_t cva = self->TranslateGpuVaLockFree(gva);
                    if (cva < 0x100000ull || cva >= 0x3F80000000ull) break;
                    const size_t page_rem = 0x10000u - static_cast<size_t>(gva & 0xFFFFu);
                    const size_t chunk = (len - done < page_rem) ? (len - done) : page_rem;
                    std::memcpy(self->fastmem_base_ + cva, src + done, chunk);
                    cpu::MarkGuestDirtyPages(self->ActiveDirtyPages(), cva, chunk);
                    done += chunk;
                }
            }
        },
        [](uint32_t completed_sp, bool signal_input_ready, void* u) {
            auto* s = static_cast<VdecSession*>(u);
            auto* self = s->owner;
            const uint32_t sp = s->syncpt;
            __atomic_store_n(&self->syncpoints_[sp], completed_sp, __ATOMIC_RELEASE);
            self->MirrorSyncptValue(sp, completed_sp);
            self->vdec_total_completed_.fetch_add(1u, std::memory_order_relaxed);
            uint32_t wake_evs[32]{};
            uint32_t wake_cnt = 0u;
            pthread_mutex_lock(&self->vdec_wait_mtx_);
            for (uint32_t wi = 0u; wi < 32u; ++wi) {
                if (s->waiters[wi].active && completed_sp >= s->waiters[wi].val) {
                    const uint32_t wev = s->waiters[wi].ev
                                             ? s->waiters[wi].ev
                                             : self->nx2_syncpt_events_[wi];
                    s->waiters[wi].active = false;
                    s->waiters[wi].val = 0u;
                    s->waiters[wi].ev = 0u;
                    if (wev != 0u) wake_evs[wake_cnt++] = wev;
                }
            }
            pthread_mutex_unlock(&self->vdec_wait_mtx_);
            if (self->signal_event_fn_) {
                for (uint32_t wi = 0u; wi < wake_cnt; ++wi) {
                    self->signal_event_fn_(self->signal_event_ctx_, wake_evs[wi]);
                }
                if (signal_input_ready) {
                    pthread_mutex_lock(&s->ready_mtx);
                    const uint32_t vev = s->event_handle.load(std::memory_order_acquire);
                    if (s->ready_running && vev != 0u) {
                        self->signal_event_fn_(self->signal_event_ctx_, vev);
                    }
                    pthread_mutex_unlock(&s->ready_mtx);
                }
            }
        },
        sess);
    sess->engine.SetWaitFenceFn([](uint32_t sp, uint32_t val, void* u) {
        const auto* s = static_cast<const VdecSession*>(u);
        const auto* self = s->owner;
        if (!self || sp >= kMaxSyncpoints) return;
        const uint64_t deadline = platform::NowNs() + 100'000'000ull;
        while (!self->gpu_stop_) {
            const uint32_t cur = __atomic_load_n(&self->syncpoints_[sp], __ATOMIC_ACQUIRE);
            if (static_cast<int32_t>(cur - val) >= 0) break;
            if (platform::NowNs() >= deadline) break;
            usleep(1000);
        }
    });
    sess->engine.SetPitchFrameFn([](uint32_t img_id, bool wrote_pitch, void* u) {
        const auto* s = static_cast<const VdecSession*>(u);
        auto* self = s->owner;
        if (!self) return;
        bool need_relayout = false;
        uint64_t rel_addr = 0;
        bool rel_is_gpu = false;
        uint32_t pref[16]{};
        pthread_mutex_lock(&self->vdec_img_mtx_);
        for (size_t i = self->decoder_imgs_.size(); i > 0; --i) {
            auto& img = self->decoder_imgs_[i - 1u];
            if (img.id == img_id) {
                if (wrote_pitch && img.gpu_read) {
                    need_relayout = true;
                    img.pitch_frame = false;
                    std::memcpy(pref, img.pref, sizeof(pref));
                    for (size_t m = self->native_mems_.size(); m > 0; --m) {
                        if (self->native_mems_[m - 1u].id == img.mem_id) {
                            rel_addr = self->native_mems_[m - 1u].addr + img.offset;
                            rel_is_gpu = self->native_mems_[m - 1u].is_gpu_va;
                            break;
                        }
                    }
                } else {
                    img.pitch_frame = wrote_pitch;
                }
                break;
            }
        }
        pthread_mutex_unlock(&self->vdec_img_mtx_);
        if (need_relayout && rel_addr != 0 && self->fastmem_base_ != nullptr) {
            const auto l = CalcDecoderImageLayout(pref);
            const uint64_t cpu_va = (!rel_is_gpu || rel_addr < memory::kFastmemSize)
                                        ? rel_addr
                                        : self->TranslateGpuVaLockFree(rel_addr);
            if (!l.is_nv12 && l.size > 0 && l.size <= 32ull * 1024 * 1024 && l.pitch >= 4 &&
                cpu_va >= 0x100000ull && cpu_va + l.size < memory::kFastmemSize) {
                std::vector<uint8_t> lin(static_cast<size_t>(l.size));
                std::memcpy(lin.data(), self->fastmem_base_ + cpu_va, lin.size());
                if (l.is_bgra) {
                    for (size_t k = 0; k + 3 < lin.size(); k += 4) std::swap(lin[k], lin[k + 2]);
                }
                std::vector<uint8_t> tiled(lin.size(), 0);
                gpu::SwizzleBlockLinear(tiled.data(), lin.data(),
                                        static_cast<uint32_t>(l.pitch / 4u), l.height, 4u, 16u);
                std::memcpy(self->fastmem_base_ + cpu_va, tiled.data(), tiled.size());
                cpu::MarkGuestDirtyPages(self->ActiveDirtyPages(), cpu_va, tiled.size());
            }
        }
    });
}

std::shared_ptr<IpcHle::VdecSession> IpcHle::GetOrCreateVdecSession(uint32_t session_handle) {
    pthread_mutex_lock(&vdec_sessions_mtx_);
    auto it = vdec_sessions_.find(session_handle);
    if (it != vdec_sessions_.end()) {
        auto s = it->second;
        pthread_mutex_unlock(&vdec_sessions_mtx_);
        return s;
    }
    uint32_t used_mask = 0u;
    for (const auto& kv : vdec_sessions_) {
        if (kv.second && kv.second->syncpt >= kVdecSyncptBase &&
            kv.second->syncpt < kVdecSyncptBase + kVdecSyncptCount) {
            used_mask |= (1u << (kv.second->syncpt - kVdecSyncptBase));
        }
    }
    uint32_t chosen = kVdecSyncptBase + (vdec_next_syncpt_rr_++ % kVdecSyncptCount);
    for (uint32_t i = 0; i < kVdecSyncptCount; ++i) {
        if ((used_mask & (1u << i)) == 0u) {
            chosen = kVdecSyncptBase + i;
            break;
        }
    }
    auto s = std::make_shared<VdecSession>();
    s->owner = this;
    s->syncpt = chosen;
    InitVdecEngine(s.get());
    vdec_sessions_[session_handle] = s;
    pthread_mutex_unlock(&vdec_sessions_mtx_);
    return s;
}

void IpcHle::SignalStop() {
    pthread_mutex_lock(&vsync_mtx_);
    vsync_stop_.store(true, std::memory_order_release);
    pthread_cond_broadcast(&vsync_cv_);
    pthread_mutex_unlock(&vsync_mtx_);
    {
        bool wake_vi2 = false;
        uint32_t stop_rel = 0;
        pthread_mutex_lock(&vi2_pace_mtx_);
        vi2_pending_flips_.clear();
        stop_rel = vi2_rel_seq_;
        for (auto& l : vi2_layers_) {
            l.held_slots = 0ull;
            if (l.avail_notif < 1024u) {
                vi2_notif_bits_[l.avail_notif >> 5] |= (1u << (l.avail_notif & 31u));
                wake_vi2 = true;
            }
        }
        pthread_mutex_unlock(&vi2_pace_mtx_);
        if (stop_rel != 0u) AdvanceVi2ReleaseSyncpt(stop_rel);
        const uint32_t nev = nx2_vi2_notif_ev_.load(std::memory_order_acquire);
        if (wake_vi2 && nev != 0u && signal_event_fn_) {
            signal_event_fn_(signal_event_ctx_, nev);
        }
    }
    pthread_mutex_lock(&bsd_mtx_);
    bsd_shutdown_ = true;
    pthread_cond_broadcast(&bsd_cv_);
    pthread_mutex_unlock(&bsd_mtx_);
    pthread_mutex_lock(&gpu_mtx_);
    gpu_stop_ = true;
    pthread_cond_broadcast(&render_cv_);
    pthread_cond_broadcast(&gpu_cv_);
    pthread_cond_broadcast(&gpu_done_cv_);
    pthread_mutex_unlock(&gpu_mtx_);
    pthread_mutex_lock(&fence_watch_mtx_);
    fence_watch_stop_ = true;
    pthread_cond_broadcast(&fence_watch_cv_);
    pthread_mutex_unlock(&fence_watch_mtx_);
    pthread_mutex_lock(&host1x_sp_mtx_);
    pthread_cond_broadcast(&host1x_sp_cv_);
    pthread_mutex_unlock(&host1x_sp_mtx_);
}

void IpcHle::Shutdown() {
    SignalStop();
    keyboard_.Reset();
    if (gpu_thread_started_) {
        pthread_join(gpu_thread_, nullptr);
        gpu_thread_started_ = false;
    }
    if (render_started_) {
        pthread_join(render_thread_, nullptr);
        render_started_ = false;
        stage1_->SetDrawPrefixCallback(nullptr, nullptr);
    }
    if (fence_watch_started_) {
        pthread_join(fence_watch_thread_, nullptr);
        fence_watch_started_ = false;
    }
    platform::StopFlipObserver();
    if (guest_mem_ != nullptr) {
        guest_mem_->EndSceneTransitionReclaim();
    }
    if (recorder_ != nullptr) {
        recorder_->SetPresentPaceHook(nullptr, nullptr);
        recorder_->SetPresentDoneHook(nullptr, nullptr);
    }
    {
        std::unordered_map<uint32_t, std::shared_ptr<VdecSession>> sessions;
        pthread_mutex_lock(&vdec_sessions_mtx_);
        sessions.swap(vdec_sessions_);
        pthread_mutex_unlock(&vdec_sessions_mtx_);
        for (auto& kv : sessions) {
            if (kv.second) kv.second->engine.Shutdown();
        }
    }
    host1x_video_.Shutdown();
    nv_fd_host1x_ch_.clear();
    nv_fd_host1x_sp_.clear();
    audio_out_.Shutdown();
    pthread_mutex_lock(&audsmx_mtx_);
    audsmx_streams_.clear();
    audsmx_dom_to_id_.clear();
    audsmx_handle_to_id_.clear();
    audsmx_mix_r_ = audsmx_mix_w_ = audsmx_mix_cnt_ = 0;
    pthread_mutex_unlock(&audsmx_mtx_);
    hwopus_pool_.Shutdown();
    hwacod_managers_.clear();
    pthread_mutex_lock(&audout_mtx_);
    audout_appended_.clear();
    audout_registered_.clear();
    audout_released_.clear();
    pthread_mutex_unlock(&audout_mtx_);
    pthread_mutex_lock(&hid_mtx_);
    pads_.Shutdown();
    pthread_mutex_unlock(&hid_mtx_);
    mounted_data_romfs_.clear();
    std::memset(domain_romfs_, 0, sizeof(domain_romfs_));
    nup_ = nullptr;
    display_version_ = "1.0.0";
    system_language_ = 0;
    supported_languages_ = 0;
    nv_fd_kind_.clear();
    nv_as_state_.clear();
    nv_nvmap_handles_.clear();
    nv_as_mappings_.clear();
    bt_ble_event_ = 0;
    btm_ble_event_ = 0;
    vi_vsync_ev_.store(0u, std::memory_order_release);
}

void IpcHle::PumpAudOut(uint32_t stereo_frames) {
    if (stereo_frames == 0u) return;
    bool released_any = false;
    pthread_mutex_lock(&audout_mtx_);
    if (audout_state_ == 0u) {
        auto promote = [&]() {
            while (audout_registered_.size() < 4u && !audout_appended_.empty()) {
                AudOutBuf b = audout_appended_.front();
                audout_appended_.pop_front();
                if (fastmem_base_ != nullptr && b.samples_va >= 0x100000ull &&
                    b.data_sz >= 4u && b.data_sz <= 0x1000000ull &&
                    b.samples_va + b.data_sz <= 0x3F80000000ull && b.frames_total > 0u) {
                    audio_out_.PushStereoS16(
                        reinterpret_cast<const int16_t*>(fastmem_base_ + b.samples_va), b.frames_total);
                }
                audout_registered_.push_back(b);
            }
        };
        promote();
        size_t rem = stereo_frames;
        while (rem > 0u && !audout_registered_.empty()) {
            auto& cur = audout_registered_.front();
            if (cur.frames_total <= cur.frames_consumed) {
                audout_released_.push_back(cur.client_ptr);
                audout_registered_.pop_front();
                released_any = true;
                promote();
                continue;
            }
            const size_t left = cur.frames_total - cur.frames_consumed;
            const size_t take = (rem < left) ? rem : left;
            cur.frames_consumed += take;
            audout_played_samples_ += take;
            rem -= take;
            if (cur.frames_consumed >= cur.frames_total) {
                audout_released_.push_back(cur.client_ptr);
                audout_registered_.pop_front();
                released_any = true;
                promote();
            }
        }
    }
    const bool has_rel = !audout_released_.empty();
    pthread_mutex_unlock(&audout_mtx_);
    if (released_any || has_rel) {
        const uint32_t oev = audout_event_handle_.load(std::memory_order_acquire);
        if (oev != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, oev);
    }
}

void IpcHle::InitDualSense() {
    pthread_mutex_lock(&hid_mtx_);
    pads_.Init();
    PadSample samples[platform::kMaxControllers];
    bool conn[platform::kMaxControllers];
    const uint32_t conn_mask = pads_.ReadAll(samples, conn);
    uint32_t open_cnt = 0u;
    for (uint32_t i = 0u; i < platform::kMaxControllers; ++i) {
        const auto& sl = pads_.Slot(i);
        if (sl.handle >= 0) {
            ++open_cnt;
            platform::Log("hid: DualSense P%u opened (user=%d port=%d handle=%d connected=%u)",
                          i + 1u, sl.user_id, sl.port_type, sl.handle, conn[i] ? 1u : 0u);
        }
    }
    if (open_cnt > 0u) {
        platform::Log("hid: multi-controller ready (open=%u connected_mask=0x%x max=%u)",
                      open_cnt, conn_mask, platform::kMaxControllers);
    }
    pthread_mutex_unlock(&hid_mtx_);
}

bool IpcHle::CaptureKeyboardInput(const PadSample& sample, uint32_t player, uint64_t now) {
    if (!keyboard_.HasFocus()) return false;
    auto input = sample;
#ifndef MARIACHII_PUBLIC_BUILD
    // Remote pads send guest bits. Recover the same physical input the
    // active profile would use before applying the keyboard shortcuts.
    if (dbg_state_) {
        const auto& remote = dbg_state_->remote_pads[player];
        if (now < remote.until_ns.load(std::memory_order_acquire)) {
            const auto buttons = remote.btns.load(std::memory_order_relaxed);
            for (unsigned i = 0; i < button_map_.target.size(); ++i)
                if (buttons & (1ull << ui::PadMap::guest_bits[button_map_.target[i]]))
                    input.buttons |= ui::PadMap::masks[i];
            const int32_t rx = remote.rx.load(std::memory_order_relaxed);
            if (rx) input.right_x = rx < 0 ? 0 : 255;
        }
    }
#else
    (void)player;
#endif
    return keyboard_.Capture(input, now);
}

uint32_t IpcHle::PollDualSenseButtons() {
    pthread_mutex_lock(&hid_mtx_);
    pads_.Refresh(platform::NowNs());
    PadSample samples[platform::kMaxControllers];
    bool conn[platform::kMaxControllers];
    pads_.ReadAll(samples, conn);
    unsigned player = 0;
    while (player + 1 < platform::kMaxControllers && !conn[player]) ++player;
    if (!conn[player]) player = 0;
    const bool typing = keyboard_.HasFocus() &&
                        CaptureKeyboardInput(samples[player], player, platform::NowNs());
    const uint32_t btns = typing ? 0 : samples[player].buttons;
    pthread_mutex_unlock(&hid_mtx_);
    return btns;
}

bool IpcHle::CheckQuitHotkey(uint32_t buttons) {
    const uint32_t mask = ui::MariachiiConfig::QuitHotkeyButtonMask(quit_hotkey_);
    if (mask == 0u) return false;
    const bool down = ((buttons & mask) == mask);
    if (!down) {
        quit_hotkey_armed_ = true;
        return false;
    }
    if (!quit_hotkey_armed_) {
        return true; // Wait for release if already held at game launch
    }
    if (!exit_to_menu_requested_.exchange(true, std::memory_order_acq_rel)) {
        platform::Log("hid: quit-to-menu shortcut triggered (%s, buttons=0x%08x)",
                      ui::MariachiiConfig::QuitHotkeyName(quit_hotkey_), buttons);
        if (on_exit_requested_) {
            on_exit_requested_(on_exit_ctx_);
        }
    }
    return true;
}

void IpcHle::UpdateHidSharedMemory(uint64_t guest_va) {
    if (!fastmem_base_ || guest_va == 0) return;
    pthread_mutex_lock(&hid_mtx_);

    const uint64_t monotonic_now_ns = platform::NowNs();
    const bool handles_changed = pads_.Refresh(monotonic_now_ns);
    PadSample pad_samples[platform::kMaxControllers];
    bool pad_connected[platform::kMaxControllers];
    uint32_t pad_conn_changed = 0u;
    const uint32_t pad_conn_mask = pads_.ReadAll(pad_samples, pad_connected, &pad_conn_changed);
    if (handles_changed || pad_conn_changed != 0u) {
        for (uint32_t i = 0u; i < platform::kMaxControllers; ++i) {
            if ((pad_conn_changed & (1u << i)) != 0u) {
                const auto& sl = pads_.Slot(i);
                platform::Log("hid: DualSense P%u %s (user=%d port=%d handle=%d conn_mask=0x%x)",
                              i + 1u, pad_connected[i] ? "connected" : "disconnected",
                              sl.user_id, sl.port_type, sl.handle, pad_conn_mask);
            }
        }
    }

    // Check configurable Quit-to-Main-Menu shortcut first (default: Touchpad + L1)
    if (CheckQuitHotkey(pad_samples[0].buttons)) {
        pthread_mutex_unlock(&hid_mtx_);
        return;
    }
    const unsigned keyboard_player = pad_conn_mask ? static_cast<unsigned>(__builtin_ctz(pad_conn_mask)) : 0;
    const bool typing = keyboard_.HasFocus() &&
                        CaptureKeyboardInput(pad_samples[keyboard_player], keyboard_player, monotonic_now_ns);
    if (typing) pad_samples[keyboard_player] = platform::NeutralPadSample();
    const PadSample& pad = pad_samples[0];
    const uint32_t b = pad.buttons;

#ifndef MARIACHII_HOST_BUILD
    // Live in-game Performance Overlay mode cycle hotkey (debounced rising edge)
    if (perf_overlay_ != nullptr && overlay_hotkey_ < 2u) {
        const bool hk_down = (overlay_hotkey_ == 0u)
                                 ? ((b & 0x0002u) != 0u && (b & 0x0004u) != 0u) // L3 + R3
                                 : ((b & 0x100000u) != 0u);                     // Touchpad Click
        if (hk_down && !overlay_hotkey_held_) {
            perf_overlay_->CycleMode();
            platform::Log("ui_ov: cycled performance overlay -> mode=%u",
                          static_cast<unsigned>(perf_overlay_->Mode()));
        }
        overlay_hotkey_held_ = hk_down;
    }
#endif

    uint64_t nx_btn = button_map_.GuestButtons(b, pad.l2, pad.r2);

    const int32_t dz_thresh = static_cast<int32_t>((stick_deadzone_pct_ * 32767u) / 100u);
    auto map_axis = [dz_thresh](uint8_t raw, bool invert) -> int32_t {
        int32_t v = invert ? (127 - static_cast<int32_t>(raw)) : (static_cast<int32_t>(raw) - 128);
        v *= 256;
        if (v > -dz_thresh && v < dz_thresh) v = 0;
        if (v > 32767) v = 32767;
        if (v < -32767) v = -32767;
        return v;
    };
    int32_t lx = map_axis(pad.left_x, false);
    int32_t ly = map_axis(pad.left_y, true);
    int32_t rx = map_axis(pad.right_x, false);
    int32_t ry = map_axis(pad.right_y, true);

    // Optional scripted input playback (/data/mariachii/script.txt):
    // Supports two formats (can coexist; live DualSense works untouched when absent):
    //   1. Present-indexed: <start_present> <end_present> <btn_hex> <lx> <ly> [rx] [ry]
    //   2. Time-indexed Lichii key sequence: KEYS <token>...
    //      Tokens: W:<ms>, <BTN>[+<BTN2>]:<ms>, LS:<fx>,<fy>:<ms>, RS:<fx>,<fy>:<ms>,
    //              STICK:<lx>,<ly>,<rx>,<ry>:<ms>
    struct ScriptCmd {
        uint64_t f_start;
        uint64_t f_end;
        uint64_t btn;
        int32_t lx;
        int32_t ly;
        int32_t rx;
        int32_t ry;
    };
    struct KeyStep {
        uint64_t end_ms;
        uint64_t btn;
        int32_t lx;
        int32_t ly;
        int32_t rx;
        int32_t ry;
    };
    static uint32_t s_hid_session_gen = 0;
    static bool s_script_loaded = false;
    static std::vector<ScriptCmd> s_script;
    static std::vector<KeyStep> s_key_steps;
    static uint64_t s_key_t0_ns = 0;
    static size_t s_last_key_step = SIZE_MAX;
    const uint32_t cur_hid_gen = g_ipc_session_gen.load(std::memory_order_acquire);
    const bool new_hid_session = (s_hid_session_gen != cur_hid_gen);
    if (new_hid_session) {
        s_hid_session_gen = cur_hid_gen;
        s_script_loaded = false;
        s_script.clear();
        s_key_steps.clear();
        s_key_t0_ns = 0;
        s_last_key_step = SIZE_MAX;
    }
    if (!s_script_loaded) {
        s_script_loaded = true;
        if (FILE* sf = std::fopen("/data/mariachii/script.txt", "r")) {
            auto parse_btn_name = [](const std::string& nm) -> uint64_t {
                if (nm == "A") return 1ull << 0;
                if (nm == "B") return 1ull << 1;
                if (nm == "X") return 1ull << 2;
                if (nm == "Y") return 1ull << 3;
                if (nm == "L3" || nm == "SL") return 1ull << 4;
                if (nm == "R3" || nm == "SR") return 1ull << 5;
                if (nm == "L") return 1ull << 6;
                if (nm == "R") return 1ull << 7;
                if (nm == "ZL") return 1ull << 8;
                if (nm == "ZR") return 1ull << 9;
                if (nm == "PLUS") return 1ull << 10;
                if (nm == "MINUS") return 1ull << 11;
                if (nm == "LEFT") return 1ull << 12;
                if (nm == "UP") return 1ull << 13;
                if (nm == "RIGHT") return 1ull << 14;
                if (nm == "DOWN") return 1ull << 15;
                return 0ull;
            };
            auto clamp_stick = [](float f) -> int32_t {
                int32_t v = static_cast<int32_t>(f * 32767.0f);
                if (v > 32767) v = 32767;
                if (v < -32767) v = -32767;
                return v;
            };
            uint64_t accum_ms = 0;
            char line[8192];
            while (std::fgets(line, sizeof(line), sf)) {
                if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
                if (std::strncmp(line, "KEYS ", 5) == 0 || std::strncmp(line, "KEYS\t", 5) == 0) {
                    const char* p = line + 5;
                    while (*p) {
                        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
                        if (!*p) break;
                        const char* s = p;
                        while (*p && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') ++p;
                        std::string tok(s, static_cast<size_t>(p - s));
                        const size_t colon = tok.rfind(':');
                        if (colon == std::string::npos) continue;
                        const long dur = std::strtol(tok.c_str() + colon + 1, nullptr, 10);
                        if (dur <= 0) continue;
                        const std::string name = tok.substr(0, colon);
                        KeyStep ks{};
                        accum_ms += static_cast<uint64_t>(dur);
                        ks.end_ms = accum_ms;
                        if (name == "W") {
                            // pure wait
                        } else if (name.rfind("LS:", 0) == 0) {
                            float fx = 0.0f, fy = 0.0f;
                            std::sscanf(name.c_str() + 3, "%f,%f", &fx, &fy);
                            ks.lx = clamp_stick(fx);
                            ks.ly = clamp_stick(fy);
                        } else if (name.rfind("RS:", 0) == 0) {
                            float fx = 0.0f, fy = 0.0f;
                            std::sscanf(name.c_str() + 3, "%f,%f", &fx, &fy);
                            ks.rx = clamp_stick(fx);
                            ks.ry = clamp_stick(fy);
                        } else if (name.rfind("STICK:", 0) == 0) {
                            float flx = 0.0f, fly = 0.0f, frx = 0.0f, fry = 0.0f;
                            std::sscanf(name.c_str() + 6, "%f,%f,%f,%f", &flx, &fly, &frx, &fry);
                            ks.lx = clamp_stick(flx);
                            ks.ly = clamp_stick(fly);
                            ks.rx = clamp_stick(frx);
                            ks.ry = clamp_stick(fry);
                        } else {
                            size_t start = 0;
                            while (start < name.size()) {
                                const size_t plus = name.find('+', start);
                                const std::string part = (plus == std::string::npos)
                                                             ? name.substr(start)
                                                             : name.substr(start, plus - start);
                                ks.btn |= parse_btn_name(part);
                                if (plus == std::string::npos) break;
                                start = plus + 1;
                            }
                        }
                        s_key_steps.push_back(ks);
                    }
                    continue;
                }
                unsigned long long a = 0, b_end = 0, bm = 0;
                int slx = 0, sly = 0, srx = 0, sry = 0;
                if (std::sscanf(line, "%llu %llu %llx %d %d %d %d",
                                &a, &b_end, &bm, &slx, &sly, &srx, &sry) >= 3) {
                    s_script.push_back({a, b_end, bm, slx, sly, srx, sry});
                }
            }
            std::fclose(sf);
            platform::Log("hid: loaded %zu present-script cmds + %zu timed KEYS steps (total %.1f s) from /data/mariachii/script.txt",
                          s_script.size(), s_key_steps.size(), static_cast<double>(accum_ms) / 1000.0);
        }
    }
    static uint64_t s_last_logged_btn = 0;
    for (const auto& sc : s_script) {
        if (present_count_ >= sc.f_start && present_count_ <= sc.f_end) {
            nx_btn |= sc.btn;
            if (sc.lx != 0) lx = sc.lx;
            if (sc.ly != 0) ly = sc.ly;
            if (sc.rx != 0) rx = sc.rx;
            if (sc.ry != 0) ry = sc.ry;
        }
    }
    if (!s_key_steps.empty()) {
        const uint64_t now_k = platform::NowNs();
        if (s_key_t0_ns == 0) s_key_t0_ns = now_k;
        const uint64_t elapsed_ms = (now_k - s_key_t0_ns) / 1'000'000ull;
        size_t active_idx = SIZE_MAX;
        for (size_t i = 0; i < s_key_steps.size(); ++i) {
            if (elapsed_ms < s_key_steps[i].end_ms) {
                active_idx = i;
                break;
            }
        }
        if (active_idx != SIZE_MAX) {
            const auto& ks = s_key_steps[active_idx];
            nx_btn |= ks.btn;
            if (ks.lx != 0) lx = ks.lx;
            if (ks.ly != 0) ly = ks.ly;
            if (ks.rx != 0) rx = ks.rx;
            if (ks.ry != 0) ry = ks.ry;
            if (active_idx != s_last_key_step) {
                s_last_key_step = active_idx;
                if (ks.btn != 0 || ks.lx != 0 || ks.ly != 0 || ks.rx != 0 || ks.ry != 0) {
                    platform::Log("hid: KEYS[%zu] t=%.1fs present=%llu btn=0x%llx ls=(%d,%d) rs=(%d,%d)",
                                  active_idx, static_cast<double>(elapsed_ms) / 1000.0,
                                  static_cast<unsigned long long>(present_count_),
                                  static_cast<unsigned long long>(ks.btn), ks.lx, ks.ly, ks.rx, ks.ry);
                }
            }
        }
    }
    uint64_t p_nx_btn[platform::kMaxControllers]{};
    int32_t p_lx[platform::kMaxControllers]{};
    int32_t p_ly[platform::kMaxControllers]{};
    int32_t p_rx[platform::kMaxControllers]{};
    int32_t p_ry[platform::kMaxControllers]{};
    bool p_remote_active[platform::kMaxControllers]{};

    p_nx_btn[0] = nx_btn;
    p_lx[0] = lx;
    p_ly[0] = ly;
    p_rx[0] = rx;
    p_ry[0] = ry;
    for (uint32_t i = 1u; i < platform::kMaxControllers; ++i) {
        if (pad_connected[i]) {
            const auto& sp = pad_samples[i];
            p_nx_btn[i] = button_map_.GuestButtons(sp.buttons, sp.l2, sp.r2);
            p_lx[i] = map_axis(sp.left_x, false);
            p_ly[i] = map_axis(sp.left_y, true);
            p_rx[i] = map_axis(sp.right_x, false);
            p_ry[i] = map_axis(sp.right_y, true);
        }
    }
    if (dbg_state_ != nullptr) {
        constexpr uint64_t kRemotePadMinPresents = 2ull;
        constexpr uint64_t kRemotePadMaxHoldNs = 2'500'000'000ull;
        const uint64_t cur_present = __atomic_load_n(&present_count_, __ATOMIC_RELAXED);
        for (uint32_t i = 0u; i < platform::kMaxControllers; ++i) {
            auto& rp = dbg_state_->remote_pads[i];
            auto& latch = remote_pad_latches_[i];
            const uint64_t until_ns = rp.until_ns.load(std::memory_order_acquire);
            if (until_ns == 0ull) {
                latch.active = false;
                latch.last_until_ns = 0ull;
            } else if (until_ns != latch.last_until_ns) {
                latch.last_until_ns = until_ns;
                latch.until_ns = until_ns;
                latch.start_present = cur_present;
                latch.max_until_ns = monotonic_now_ns + kRemotePadMaxHoldNs;
                latch.btns = rp.btns.load(std::memory_order_relaxed);
                latch.lx = rp.lx.load(std::memory_order_relaxed);
                latch.ly = rp.ly.load(std::memory_order_relaxed);
                latch.rx = rp.rx.load(std::memory_order_relaxed);
                latch.ry = rp.ry.load(std::memory_order_relaxed);
                latch.active = true;
            }
            if (latch.active) {
                const bool time_ok = (monotonic_now_ns < latch.until_ns);
                const bool presents_ok = ((cur_present - latch.start_present) < kRemotePadMinPresents);
                const bool safety_ok = (monotonic_now_ns < latch.max_until_ns);
                if (safety_ok && (time_ok || presents_ok)) {
                    p_remote_active[i] = true;
                    p_nx_btn[i] |= latch.btns;
                    if (latch.lx != 0) p_lx[i] = latch.lx;
                    if (latch.ly != 0) p_ly[i] = latch.ly;
                    if (latch.rx != 0) p_rx[i] = latch.rx;
                    if (latch.ry != 0) p_ry[i] = latch.ry;
                } else {
                    uint64_t expected_until = latch.last_until_ns;
                    (void)rp.until_ns.compare_exchange_strong(expected_until, 0ull, std::memory_order_acq_rel);
                    latch.active = false;
                }
            }
        }
    }
    if (typing) {
        p_nx_btn[keyboard_player] = 0;
        p_lx[keyboard_player] = p_ly[keyboard_player] = p_rx[keyboard_player] = p_ry[keyboard_player] = 0;
    }
    nx_btn = p_nx_btn[0];
    lx = p_lx[0];
    ly = p_ly[0];
    rx = p_rx[0];
    ry = p_ry[0];
    if (!s_script.empty() && nx_btn != s_last_logged_btn) {
        s_last_logged_btn = nx_btn;
        if (nx_btn != 0) {
            platform::Log("hid: script inject present=%llu btn=0x%llx lx=%d ly=%d rx=%d ry=%d",
                          static_cast<unsigned long long>(present_count_),
                          static_cast<unsigned long long>(nx_btn), lx, ly, rx, ry);
        }
    }

#ifndef MARIACHII_PUBLIC_BUILD
    // Optional DualSense input recorder (/data/mariachii/record_inputs.flag -> /data/mariachii/recorded_script.txt)
    // Writes exact script.txt spans (<start_present> <end_present> <btn_hex> <lx> <ly>) on every state change.
    static bool s_rec_checked = false;
    static FILE* s_rec_fp = nullptr;
    static uint64_t s_rec_start = 0;
    static uint64_t s_rec_btn = 0;
    static int32_t s_rec_lx = 0;
    static int32_t s_rec_ly = 0;
    static uint64_t s_rec_last_present = 0;
    if (new_hid_session) {
        if (s_rec_fp != nullptr) {
            std::fclose(s_rec_fp);
            s_rec_fp = nullptr;
        }
        s_rec_checked = false;
        s_rec_start = 0;
        s_rec_btn = 0;
        s_rec_lx = 0;
        s_rec_ly = 0;
        s_rec_last_present = 0;
    }
    if (!s_rec_checked) {
        s_rec_checked = true;
        if (FILE* rf = std::fopen("/data/mariachii/record_inputs.flag", "r")) {
            std::fclose(rf);
            s_rec_fp = std::fopen("/data/mariachii/recorded_script.txt", "w");
            if (s_rec_fp != nullptr) {
                std::fprintf(s_rec_fp, "# Recorded DualSense inputs: <start_present> <end_present> <btn_hex> <lx> <ly>\n");
                std::fflush(s_rec_fp);
                platform::Log("hid: recording DualSense inputs to /data/mariachii/recorded_script.txt");
            }
        }
    }
    if (s_rec_fp != nullptr && present_count_ != s_rec_last_present) {
        const uint64_t cur_p = present_count_;
        const int32_t dlx = lx - s_rec_lx;
        const int32_t dly = ly - s_rec_ly;
        const bool stick_changed = (dlx > 1024 || dlx < -1024 || dly > 1024 || dly < -1024 ||
                                    (lx == 0 && s_rec_lx != 0) || (ly == 0 && s_rec_ly != 0));
        if (nx_btn != s_rec_btn || stick_changed) {
            if (s_rec_btn != 0 || s_rec_lx != 0 || s_rec_ly != 0) {
                const uint64_t end_p = (cur_p > s_rec_start) ? (cur_p - 1u) : s_rec_start;
                std::fprintf(s_rec_fp, "%llu %llu %llx %d %d\n",
                             static_cast<unsigned long long>(s_rec_start),
                             static_cast<unsigned long long>(end_p),
                             static_cast<unsigned long long>(s_rec_btn),
                             s_rec_lx, s_rec_ly);
                std::fflush(s_rec_fp);
            }
            s_rec_start = cur_p;
            s_rec_btn = nx_btn;
            s_rec_lx = lx;
            s_rec_ly = ly;
        }
        s_rec_last_present = cur_p;
    }
#endif

    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    const int64_t now_ns = static_cast<int64_t>(ts.tv_sec) * 1000000000ll + ts.tv_nsec;

    struct NpadStyleCfg {
        uint32_t style = 0u;
        uint32_t dev_type = 0u;
        uint8_t footer = 0u;
        uint32_t attrs = 0u;
        size_t lifo_off = 0x28u;
    };
    NpadStyleCfg docked_cfg{};
    if ((hid_supported_styles_ & 0x1u) != 0u) {
        docked_cfg = {1u, 0x1u, 12u, 0x3u, 0x28u};       // FullKey (Pro Controller)
    } else if ((hid_supported_styles_ & 0x4u) != 0u) {
        docked_cfg = {4u, 0x30u, 5u, 0x15u, 0x6C8u};     // JoyDual
    } else if ((hid_supported_styles_ & 0x8u) != 0u) {
        docked_cfg = {8u, 0x10u, 6u, 0x5u, 0xA18u};      // JoyLeft (single)
    } else if ((hid_supported_styles_ & 0x10u) != 0u) {
        docked_cfg = {16u, 0x20u, 7u, 0x9u, 0xD68u};     // JoyRight (single)
    }
    const bool p1_allowed = (hid_supported_npad_ids_ & 0x1u) != 0u;
    const bool hh_allowed = (hid_supported_npad_ids_ & (1u << 8)) != 0u;
    const bool use_handheld = hh_allowed && (hid_supported_styles_ & 0x2u) != 0u &&
                              (!p1_allowed || docked_cfg.style == 0u);

    NpadStyleCfg slot_cfg[10]{};
    int32_t slot_src[10];
    for (int32_t& s : slot_src) s = -1;

    uint32_t connected_mask = 0u;
    if (use_handheld) {
        slot_cfg[8] = {2u, 0xCu, 4u, 0x3Fu, 0x378u}; // Handheld
        slot_src[8] = 0;
        connected_mask |= (1u << 8);
    } else {
        const NpadStyleCfg eff = (docked_cfg.style != 0u) ? docked_cfg : NpadStyleCfg{1u, 0x1u, 12u, 0x3u, 0x28u};
        for (uint32_t p = 0u; p < platform::kMaxControllers; ++p) {
            if ((hid_supported_npad_ids_ & (1u << p)) == 0u) continue;
            // Keep Player 1 always active for headless/scripted/single-player compatibility;
            // Players 2..8 activate dynamically whenever physically connected or remotely driven.
            const bool active = (p == 0u) || pad_connected[p] || p_remote_active[p];
            if (!active) continue;
            slot_cfg[p] = eff;
            slot_src[p] = static_cast<int32_t>(p);
            connected_mask |= (1u << p);
        }
    }
    hid_connected_player_mask_ = connected_mask;

    if (dbg_state_ != nullptr && pthread_mutex_trylock(&dbg_state_->mtx) == 0) {
        dbg_state_->live_pad_supported_ids = hid_supported_npad_ids_;
        dbg_state_->live_pad_supported_styles = hid_supported_styles_;
        for (uint32_t p = 0u; p < platform::kMaxControllers; ++p) {
            auto& dst = dbg_state_->live_pads[p];
            const auto& sl = pads_.Slot(p);
            dst.user_id = sl.user_id;
            dst.handle = sl.handle;
            dst.port_type = sl.port_type;
            dst.connected = pad_connected[p] || p_remote_active[p];
            dst.npad_style = (p == 0u && use_handheld) ? slot_cfg[8].style : slot_cfg[p].style;
            dst.raw_buttons = pad_samples[p].buttons;
            dst.nx_buttons = p_nx_btn[p];
            dst.lx = p_lx[p];
            dst.ly = p_ly[p];
            dst.rx = p_rx[p];
            dst.ry = p_ry[p];
        }
        pthread_mutex_unlock(&dbg_state_->mtx);
    }

    auto write_lifo = [&](uint8_t* lifo, int64_t sn, uint64_t btn,
                          int32_t slx, int32_t sly, int32_t srx, int32_t sry, uint32_t attrs) {
        const int64_t total_cnt = 17;
        const int64_t tail = sn % total_cnt;
        const int64_t count = sn < (total_cnt - 1) ? sn : (total_cnt - 1);
        uint8_t* entry = lifo + 0x20 + static_cast<size_t>(tail) * 0x30;
        const int64_t atomic_sn = sn << 1;
        const uint32_t pad0 = 0u;
        // Write entry payload first, then publish header tail/count with release barrier
        // so guest threads never read a torn or zeroed RingLifo slot.
        std::memcpy(entry + 0x08, &sn, 8);
        std::memcpy(entry + 0x10, &btn, 8);
        std::memcpy(entry + 0x18, &slx, 4);
        std::memcpy(entry + 0x1C, &sly, 4);
        std::memcpy(entry + 0x20, &srx, 4);
        std::memcpy(entry + 0x24, &sry, 4);
        std::memcpy(entry + 0x28, &attrs, 4);
        std::memcpy(entry + 0x2C, &pad0, 4);
        std::atomic_thread_fence(std::memory_order_release);
        std::memcpy(entry + 0x00, &atomic_sn, 8);
        std::memcpy(lifo + 0x00, &now_ns, 8);
        std::memcpy(lifo + 0x08, &total_cnt, 8);
        std::memcpy(lifo + 0x10, &tail, 8);
        std::memcpy(lifo + 0x18, &count, 8);
    };
    auto write_empty_btn_lifo = [&](uint8_t* lifo) {
        const int64_t total_cnt = 17;
        const int64_t tail = 0;
        const int64_t count = 1;
        std::memset(lifo + 0x20, 0, 0x30);
        std::atomic_thread_fence(std::memory_order_release);
        std::memcpy(lifo + 0x00, &now_ns, 8);
        std::memcpy(lifo + 0x08, &total_cnt, 8);
        std::memcpy(lifo + 0x10, &tail, 8);
        std::memcpy(lifo + 0x18, &count, 8);
    };
    auto write_sixaxis_lifo = [&](uint8_t* lifo, int64_t sn, bool connected) {
        const int64_t total_cnt = 17;
        if (!connected) {
            const int64_t tail = 0;
            const int64_t count = 1;
            std::memset(lifo + 0x20, 0, 0x68);
            std::atomic_thread_fence(std::memory_order_release);
            std::memcpy(lifo + 0x00, &now_ns, 8);
            std::memcpy(lifo + 0x08, &total_cnt, 8);
            std::memcpy(lifo + 0x10, &tail, 8);
            std::memcpy(lifo + 0x18, &count, 8);
            return;
        }
        const int64_t tail = sn % total_cnt;
        const int64_t count = sn < (total_cnt - 1) ? sn : (total_cnt - 1);
        uint8_t* entry = lifo + 0x20 + static_cast<size_t>(tail) * 0x68;
        const int64_t atomic_sn = sn << 1;
        const int64_t delta_ns = 16666667ll;
        const float accel[3] = {0.0f, 0.0f, -1.0f};
        const float zeros[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const float dir[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        const uint32_t sa_attrs = 1u; // is_connected
        const uint32_t pad0 = 0u;
        std::memcpy(entry + 0x08, &delta_ns, 8);
        std::memcpy(entry + 0x10, &sn, 8);
        std::memcpy(entry + 0x18, accel, 12);
        std::memcpy(entry + 0x24, zeros, 24);
        std::memcpy(entry + 0x3C, dir, 36);
        std::memcpy(entry + 0x60, &sa_attrs, 4);
        std::memcpy(entry + 0x64, &pad0, 4);
        std::atomic_thread_fence(std::memory_order_release);
        std::memcpy(entry + 0x00, &atomic_sn, 8);
        std::memcpy(lifo + 0x00, &now_ns, 8);
        std::memcpy(lifo + 0x08, &total_cnt, 8);
        std::memcpy(lifo + 0x10, &tail, 8);
        std::memcpy(lifo + 0x18, &count, 8);
    };

    static constexpr size_t kBtnLifos[6] = {0x28u, 0x378u, 0x6C8u, 0xA18u, 0xD68u, 0x10B8u};
    static constexpr size_t kSixAxisLifos[6] = {0x1758u, 0x1E60u, 0x2568u, 0x2C70u, 0x3378u, 0x3A80u};
    static constexpr uint32_t kPlayerBodyCols[10] = {
        0xFF2D2D2Du, 0xFF3C28E6u, 0xFFE66E1Eu, 0xFF32B428u,
        0xFF1EC8E6u, 0xFFD23CB4u, 0xFF288CF0u, 0xFFB4B43Cu,
        0xFF2D2D2Du, 0xFF2D2D2Du
    };
    const uint32_t no_ctrl = 2u; // ColorAttribute::NoController
    const uint32_t ok_ctrl = 0u; // ColorAttribute::Ok
    const uint32_t btn_col = 0xFFE6E6E6u;

    uint32_t changed_style_mask = 0u;
    for (size_t idx = 0u; idx < 10u; ++idx) {
        uint8_t* e = fastmem_base_ + guest_va + 0x9A00 + idx * 0x5000;
        const uint32_t st = slot_cfg[idx].style;
        if (st != hid_slot_active_style_[idx]) {
            hid_slot_active_style_[idx] = st;
            hid_slot_sample_num_[idx] = 1;
            changed_style_mask |= (1u << idx);
        }
        if (st == 0u || slot_src[idx] < 0) {
            const uint32_t zero32 = 0u;
            const int64_t zero64 = 0ll;
            std::memcpy(e + 0x00, &zero32, 4);
            std::memcpy(e + 0x04, &zero32, 4);
            std::memcpy(e + 0x08, &no_ctrl, 4);
            std::memcpy(e + 0x14, &no_ctrl, 4);
            for (size_t loff : kBtnLifos) write_empty_btn_lifo(e + loff);
            write_empty_btn_lifo(e + 0x1408u); // system_ext_lifo
            for (size_t soff : kSixAxisLifos) write_sixaxis_lifo(e + soff, 0, false);
            std::memcpy(e + 0x4188, &zero32, 4);
            std::memcpy(e + 0x4190, &zero64, 8);
            std::memcpy(e + 0x419C, &zero32, 4);
            std::memcpy(e + 0x41A0, &zero32, 4);
            std::memcpy(e + 0x41A4, &zero32, 4);
            e[0x41AC] = 0u;
            std::memset(e + 0x43F0, 0, 6);
            continue;
        }
        const uint32_t src_p = static_cast<uint32_t>(slot_src[idx]);
        const int64_t sn = hid_slot_sample_num_[idx]++;
        const uint32_t body_col = kPlayerBodyCols[idx];
        const uint32_t assign_mode = (st == 8u || st == 16u) ? 1u : 0u;
        std::memcpy(e + 0x00, &st, 4);
        std::memcpy(e + 0x04, &assign_mode, 4);
        if (st == 1u) {
            std::memcpy(e + 0x08, &ok_ctrl, 4);
            std::memcpy(e + 0x0C, &body_col, 4);
            std::memcpy(e + 0x10, &btn_col, 4);
            std::memcpy(e + 0x14, &no_ctrl, 4);
        } else {
            std::memcpy(e + 0x08, &ok_ctrl, 4);
            std::memcpy(e + 0x0C, &body_col, 4);
            std::memcpy(e + 0x10, &btn_col, 4);
            std::memcpy(e + 0x14, &ok_ctrl, 4);
            std::memcpy(e + 0x18, &body_col, 4);
            std::memcpy(e + 0x1C, &btn_col, 4);
            std::memcpy(e + 0x20, &body_col, 4);
            std::memcpy(e + 0x24, &btn_col, 4);
        }
        for (size_t loff : kBtnLifos) {
            if (loff == slot_cfg[idx].lifo_off) {
                write_lifo(e + loff, sn, p_nx_btn[src_p], p_lx[src_p], p_ly[src_p], p_rx[src_p], p_ry[src_p],
                           slot_cfg[idx].attrs);
            } else {
                write_empty_btn_lifo(e + loff);
            }
        }
        write_lifo(e + 0x1408u, sn, p_nx_btn[src_p], p_lx[src_p], p_ly[src_p], p_rx[src_p], p_ry[src_p],
                   slot_cfg[idx].attrs); // system_ext_lifo
        write_sixaxis_lifo(e + 0x1758u, sn, st == 1u);
        write_sixaxis_lifo(e + 0x1E60u, sn, st == 2u);
        write_sixaxis_lifo(e + 0x2568u, sn, st == 4u);
        write_sixaxis_lifo(e + 0x2C70u, sn, st == 4u);
        write_sixaxis_lifo(e + 0x3378u, sn, st == 8u);
        write_sixaxis_lifo(e + 0x3A80u, sn, st == 16u);
        std::memcpy(e + 0x4188, &slot_cfg[idx].dev_type, 4);
        const int64_t sys_props = 0x6800ll; // is_vertical | use_plus | use_minus
        std::memcpy(e + 0x4190, &sys_props, 8);
        const uint32_t batt = 4u; // Full
        std::memcpy(e + 0x419C, &batt, 4);
        std::memcpy(e + 0x41A0, &batt, 4);
        std::memcpy(e + 0x41A4, &batt, 4);
        e[0x41AC] = slot_cfg[idx].footer;
        std::memset(e + 0x43F0, 0, 6);
        if (st == 1u) e[0x43F0] = 1u;
        else if (st == 2u) e[0x43F1] = 1u;
        else if (st == 4u) { e[0x43F2] = 1u; e[0x43F3] = 1u; }
        else if (st == 8u) e[0x43F4] = 1u;
        else if (st == 16u) e[0x43F5] = 1u;
    }

    // Initialize empty valid LIFO headers (total_buffer_count=17, buffer_count=1/0)
    // for non-Npad HID shared memory sections (DebugPad, TouchScreen, Mouse, Keyboard, buttons, Gesture).
    auto init_empty_lifo = [&](size_t off, int64_t count = 0) {
        uint8_t* p = fastmem_base_ + guest_va + off;
        const int64_t total_cnt = 17;
        const int64_t tail = 0;
        std::memcpy(p + 0x00, &now_ns, 8);
        std::memcpy(p + 0x08, &total_cnt, 8);
        std::memcpy(p + 0x10, &tail, 8);
        std::memcpy(p + 0x18, &count, 8);
    };
    init_empty_lifo(0x000, 0);                              // DebugPad
    init_empty_lifo(0x400, 1);                              // TouchScreen (entry 0: touch_count=0)
    init_empty_lifo(0x3400, hid_mouse_active_ ? 1 : 0);     // Mouse (entry 0: is_connected=0)
    init_empty_lifo(0x3800, hid_keyboard_active_ ? 1 : 0);  // Keyboard
    init_empty_lifo(0x4C00, 0);                             // HomeButton
    init_empty_lifo(0x4E00, 0);                             // SleepButton
    init_empty_lifo(0x5000, 0);                             // CaptureButton
    init_empty_lifo(0x3BA00, 0);                            // Gesture
    init_empty_lifo(0x3DC00, 0);                            // DebugMouse

    // Global NpadCondition at 0x3E200: {_00, is_initialized, hold_type, is_valid}
    const uint32_t cond[4] = {0u, 1u, static_cast<uint32_t>(hid_joy_hold_type_ & 0xFFFFFFFFu), 1u};
    std::memcpy(fastmem_base_ + guest_va + 0x3E200, cond, sizeof(cond));
    uint32_t evs_to_signal[10]{};
    uint32_t ev_cnt = 0u;
    if (changed_style_mask != 0u) {
        for (size_t idx = 0u; idx < 10u; ++idx) {
            if ((changed_style_mask & (1u << idx)) != 0u && hid_style_update_ev_[idx] != 0u) {
                evs_to_signal[ev_cnt++] = hid_style_update_ev_[idx];
            }
        }
    }
    pthread_mutex_unlock(&hid_mtx_);
    if (ev_cnt != 0u && signal_event_fn_) {
        for (uint32_t i = 0u; i < ev_cnt; ++i) {
            signal_event_fn_(signal_event_ctx_, evs_to_signal[i]);
        }
    }
}

void IpcHle::PopulateSharedMemory(uint32_t handle, uint64_t guest_va, size_t size) {
    if (!fastmem_base_ || guest_va == 0 || size == 0) return;
    if (handle == kHidShmemHandle) {
        const size_t clr = size < kHidShmemSize ? size : kHidShmemSize;
        std::memset(fastmem_base_ + guest_va, 0, clr);
        hid_shmem_va_.store(guest_va, std::memory_order_release);
        UpdateHidSharedMemory(guest_va);
        platform::Log("hid: populated shared memory at 0x%llx (%zu bytes)",
                      static_cast<unsigned long long>(guest_va), size);
    } else if (handle == kTimeShmemHandle && size >= 0x1000) {
        auto* base = fastmem_base_ + guest_va;
        std::memset(base, 0, 0x1000);
        struct timespec ts {};
        clock_gettime(CLOCK_REALTIME, &ts);
        const int64_t epoch = static_cast<int64_t>(ts.tv_sec);
        const uint32_t even_cnt = 2u;
        // 0x00: steady_time_points (counter + 2 x 24B SteadyClockTimePoint)
        std::memcpy(base + 0x00, &even_cnt, 4);
        base[0x08 + 8] = 1; // source_id[0] = 1 (slot 0)
        base[0x20 + 8] = 1; // source_id[0] = 1 (slot 1)
        // 0x38: local_system_clock_contexts (counter + 2 x 32B SystemClockContext)
        std::memcpy(base + 0x38, &even_cnt, 4);
        std::memcpy(base + 0x40, &epoch, 8);
        base[0x40 + 16] = 1;
        std::memcpy(base + 0x60, &epoch, 8);
        base[0x60 + 16] = 1;
        // 0x80: network_system_clock_contexts
        std::memcpy(base + 0x80, &even_cnt, 4);
        std::memcpy(base + 0x88, &epoch, 8);
        base[0x88 + 16] = 1;
        std::memcpy(base + 0xA8, &epoch, 8);
        base[0xA8 + 16] = 1;
        // 0xC8: automatic_corrections, 0xD0: continuous_adjustment_time_points (counter + 2 x 0x38B)
        std::memcpy(base + 0xC8, &even_cnt, 4);
        std::memcpy(base + 0xD0, &even_cnt, 4);
        // ContinuousAdjustmentTimePoint: {rtc_offset(+0), diff_scale(+8), shift_amount(+16), lower(+24), upper(+32), clock_source_id(+40)}
        base[0xD8 + 0x28] = 1;  // clock_source_id[0] = 1 (slot 0)
        base[0x110 + 0x28] = 1; // clock_source_id[0] = 1 (slot 1)
        platform::Log("time: populated 4 KiB time shared memory at 0x%llx (epoch=%lld)",
                      static_cast<unsigned long long>(guest_va), static_cast<long long>(epoch));
    } else if (handle == kPlBuiltInFontShmemHandle) {
        ScopedLock lock(ipc_mtx_);
        EnsurePlFontsLoaded();
        auto* base = fastmem_base_ + guest_va;
        const size_t copy_n = std::min(size, pl_font_bytes_.size());
        if (copy_n > 0) std::memcpy(base, pl_font_bytes_.data(), copy_n);
        if (size > copy_n) std::memset(base + copy_n, 0, size - copy_n);
        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), guest_va, size);
        platform::Log("pl: populated built-in font shared memory at 0x%llx (%zu bytes, font=%zu bytes)",
                      static_cast<unsigned long long>(guest_va), size, copy_n);
    } else if (handle == kPlSharedFontShmemHandle && size > 8u) {
        ScopedLock lock(ipc_mtx_);
        EnsurePlFontsLoaded();
        auto* base = fastmem_base_ + guest_va;
        const size_t font_n = std::min(size - 8u, pl_font_bytes_.size());
        const uint32_t expected_result = 0x7F9A0218u;
        const uint32_t expected_magic = 0x36F81A1Eu;
        const uint32_t key = expected_result ^ expected_magic;
        auto bswap32 = [](uint32_t v) -> uint32_t {
            return ((v & 0xFFu) << 24) | ((v & 0xFF00u) << 8) | ((v >> 8) & 0xFF00u) | ((v >> 24) & 0xFFu);
        };
        const uint32_t hdr[2] = {
            bswap32(expected_result),
            bswap32(static_cast<uint32_t>(font_n)) ^ key,
        };
        std::memcpy(base, hdr, 8);
        if (font_n > 0) std::memcpy(base + 8, pl_font_bytes_.data(), font_n);
        const size_t zero_end = std::min(size, font_n + 8u + 0x1000u);
        if (zero_end > font_n + 8u) std::memset(base + font_n + 8u, 0, zero_end - (font_n + 8u));
        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), guest_va, zero_end);
        platform::Log("pl: populated Switch 1 shared font memory at 0x%llx (%zu bytes, font=%zu bytes)",
                      static_cast<unsigned long long>(guest_va), size, font_n);
    }
}

void IpcHle::EnsurePlFontsLoaded() {
    if (!pl_font_bytes_.empty()) return;
    std::vector<uint8_t> packed;
    if (ui::ReadAsset("titles-latin.zst", packed) && !packed.empty()) {
        const unsigned long long fsz = ZSTD_getFrameContentSize(packed.data(), packed.size());
        if (fsz > 0 && fsz != ZSTD_CONTENTSIZE_UNKNOWN && fsz != ZSTD_CONTENTSIZE_ERROR &&
            fsz <= (16ull << 20)) {
            std::vector<uint8_t> raw(static_cast<size_t>(fsz));
            if (ZSTD_decompress(raw.data(), raw.size(), packed.data(), packed.size()) == fsz) {
                pl_font_bytes_ = std::move(raw);
            }
        }
    }
    if (pl_font_bytes_.empty()) {
        // Minimal valid SFNT/TrueType header fallback for asset-less headless unit tests.
        pl_font_bytes_.assign(256u, 0u);
        pl_font_bytes_[0] = 0x00u;
        pl_font_bytes_[1] = 0x01u;
        pl_font_bytes_[2] = 0x00u;
        pl_font_bytes_[3] = 0x00u;
    }
    while ((pl_font_bytes_.size() & 3u) != 0u) pl_font_bytes_.push_back(0u);
    pl_builtin_font_mem_size_ = (static_cast<uint32_t>(pl_font_bytes_.size()) + 0xFFFu) & ~0xFFFu;
    if (pl_builtin_font_mem_size_ < 0x1000u) pl_builtin_font_mem_size_ = 0x1000u;
    platform::Log("pl: loaded built-in TrueType font (%zu bytes, shmem=0x%x)",
                  pl_font_bytes_.size(), pl_builtin_font_mem_size_);
}

namespace {
constexpr uint64_t PackLanguage(const char* code) {
    uint64_t packed = 0;
    for (unsigned i = 0; i < 8 && code[i]; ++i)
        packed |= uint64_t(static_cast<unsigned char>(code[i])) << (8 * i);
    return packed;
}

// Settings IDs have a different order from application control bits. The
// enumeration includes both legacy Chinese aliases, but excludes Polish/Thai.
constexpr uint64_t kSettingsCodes[] = {
    PackLanguage("ja"), PackLanguage("en-US"), PackLanguage("fr"), PackLanguage("de"),
    PackLanguage("it"), PackLanguage("es"), PackLanguage("zh-CN"), PackLanguage("ko"),
    PackLanguage("nl"), PackLanguage("pt"), PackLanguage("ru"), PackLanguage("zh-TW"),
    PackLanguage("en-GB"), PackLanguage("fr-CA"), PackLanguage("es-419"),
    PackLanguage("zh-Hans"), PackLanguage("zh-Hant"), PackLanguage("pt-BR"),
};
} // namespace

void IpcHle::SetSystemLanguage(unsigned slot) {
    system_language_ = loader::SafeGameLanguage(slot);
}

uint64_t IpcHle::ResolveDesiredLanguageCode(uint32_t supported_languages, unsigned preferred) {
    const unsigned slot = loader::SafeGameLanguage(preferred);
    const uint32_t known = supported_languages & ((1u << loader::kControlSlots) - 1u);
    // Missing metadata imposes no restriction. Prefer the same language in
    // another region, then English, then the first supported control slot.
    if (!known || (known & (1u << slot))) return PackLanguage(loader::kTitleLanguages[slot].game_code);
    const unsigned related = loader::kTitleLanguages[slot].related;
    if (known & (1u << related)) return PackLanguage(loader::kTitleLanguages[related].game_code);
    return PackLanguage(loader::kTitleLanguages[std::countr_zero(known)].game_code);
}

bool IpcHle::ReplyLanguageQuery(uint32_t* tls, uint32_t cmd, const uint32_t* args, bool domain) {
    const uint32_t type = tls[0] & 0xffffu;
    uint32_t words[2]{};
    uint32_t count = 1;
    uint32_t result = kResultSuccess;
    auto code = [&](uint64_t value) {
        std::memcpy(words, &value, sizeof(value));
        count = 2;
    };
    switch (cmd) {
    case 0: // GetLanguageCode is independent of the application's supported mask.
        code(PackLanguage(loader::kTitleLanguages[system_language_].game_code));
        break;
    case 2: { // MakeLanguageCode
        const unsigned id = args[0];
        if (id < std::size(kSettingsCodes)) code(kSettingsCodes[id]);
        else if (id == 18 || id == 19) code(kSettingsCodes[id - 18]); // Legacy service aliases.
        else result = kResultHipcNotSupported;
        break;
    }
    case 1: case 5: // GetAvailableLanguageCodes / GetAvailableLanguageCodes2
    case 3: case 6: { // Corresponding counts
        const unsigned available = cmd < 5 ? 15u : std::size(kSettingsCodes);
        if (cmd == 3 || cmd == 6) {
            words[0] = available;
            break;
        }
        uint64_t va = 0, size = 0;
        if (!GetCmifRecvBuffer(tls, 0, &va, &size)) break;
        const auto entries = std::min<uint64_t>(available, size / sizeof(uint64_t));
        const size_t bytes = entries * sizeof(uint64_t);
        if (!bytes || va < 0x100000 || va > memory::kFastmemSize - bytes ||
            (guest_mem_ && !guest_mem_->EnsureFastmemRangeResident(va, bytes))) break;
        std::memcpy(fastmem_base_ + va, kSettingsCodes, bytes);
        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), va, bytes);
        words[0] = static_cast<uint32_t>(entries);
        break;
    }
    default: return false;
    }
    if (type >= 16) WriteTipcResponse(tls, type, result, 0, words, result ? 0 : count);
    else WriteCmifResponse(tls, result, 0, words, result ? 0 : count, domain);
    return true;
}

void IpcHle::MountNupArchive(const loader::NupArchive* nup) {
    nup_ = nup;
    supported_languages_ = 0;
    if (nup_ != nullptr && nup_->IsOpen()) {
        if (!nup_->Selected().display_version.empty()) {
            display_version_ = nup_->Selected().display_version;
            platform::Log("am: NUP display_version=\"%s\"", display_version_.c_str());
        }
        if (nup_->Selected().supported_languages != 0u) {
            supported_languages_ = nup_->Selected().supported_languages;
            const uint64_t code = ResolveDesiredLanguageCode(supported_languages_, system_language_);
            char cstr[9]{};
            std::memcpy(cstr, &code, 8u);
            platform::Log("am: NUP supported_languages=0x%08x -> desired=\"%s\"",
                          supported_languages_, cstr);
        }
    }
}

const loader::VirtualRomFs* IpcHle::GetOrMountDataRomFs(uint64_t data_id) {
    if (auto it = mounted_data_romfs_.find(data_id); it != mounted_data_romfs_.end()) {
        return it->second.get();
    }
    if (data_id == program_id_ && vromfs_ != nullptr && vromfs_->IsMounted()) {
        return vromfs_;
    }
    if (nup_ != nullptr && nup_->IsOpen()) {
        auto collect_layers = [&](uint64_t target_tid) -> std::vector<uint32_t> {
            uint32_t best_base_dir = loader::NupArchive::kNoDir;
            uint32_t best_base_ver = 0;
            uint32_t best_upd_dir = loader::NupArchive::kNoDir;
            uint32_t best_upd_ver = 0;
            for (const auto& p : nup_->Packages()) {
                if (p.title_id != target_tid || p.romfs_dir == loader::NupArchive::kNoDir) continue;
                if (p.kind == loader::NupArchive::kPkgUpdate) {
                    if (best_upd_dir == loader::NupArchive::kNoDir || p.version >= best_upd_ver) {
                        best_upd_dir = p.romfs_dir;
                        best_upd_ver = p.version;
                    }
                } else {
                    if (best_base_dir == loader::NupArchive::kNoDir || p.version >= best_base_ver) {
                        best_base_dir = p.romfs_dir;
                        best_base_ver = p.version;
                    }
                }
            }
            std::vector<uint32_t> layers;
            if (best_base_dir != loader::NupArchive::kNoDir) layers.push_back(best_base_dir);
            if (best_upd_dir != loader::NupArchive::kNoDir) layers.push_back(best_upd_dir);
            return layers;
        };
        std::vector<uint32_t> layers = collect_layers(data_id);
        if (layers.empty() && ((data_id >> 56) & 0xFFu) == 0x04u) {
            const uint64_t sw1_id = (data_id & 0x00FFFFFFFFFFFFFFull) | 0x0100000000000000ull;
            layers = collect_layers(sw1_id);
        }
        if (!layers.empty()) {
            auto fs = std::make_unique<loader::VirtualRomFs>();
            if (fs->MountNupLayers(nup_, layers)) {
                const loader::VirtualRomFs* ptr = fs.get();
                platform::Log("fsp: mounted data storage %016llX (%zu layers, %zu files, %.1f MiB)",
                              static_cast<unsigned long long>(data_id), layers.size(), ptr->FileCount(),
                              static_cast<double>(ptr->TotalSize()) / (1024.0 * 1024.0));
                mounted_data_romfs_.emplace(data_id, std::move(fs));
                return ptr;
            }
        }
    }
    if (auto synth = loader::SynthesizeSystemArchive(data_id)) {
        const loader::VirtualRomFs* ptr = synth.get();
        platform::Log("fsp: mounted synthetic system data %016llX (%zu files, %llu bytes)",
                      static_cast<unsigned long long>(data_id), ptr->FileCount(),
                      static_cast<unsigned long long>(ptr->TotalSize()));
        mounted_data_romfs_.emplace(data_id, std::move(synth));
        return ptr;
    }
    return nullptr;
}

const loader::VirtualRomFs* IpcHle::GetOrMountProgramIndexRomFs(uint8_t program_index) {
    const uint64_t key = 0xFF00000000000000ull | static_cast<uint64_t>(program_index);
    if (auto it = mounted_data_romfs_.find(key); it != mounted_data_romfs_.end()) {
        return it->second.get();
    }
    if (nup_ == nullptr || !nup_->IsOpen()) return nullptr;
    const std::vector<uint32_t> layers = nup_->FindProgramRomFsLayers(program_index);
    if (layers.empty()) return nullptr;
    if (layers == nup_->Selected().romfs_layers && vromfs_ != nullptr && vromfs_->IsMounted()) {
        return vromfs_;
    }
    auto fs = std::make_unique<loader::VirtualRomFs>();
    if (!fs->MountNupLayers(nup_, layers)) return nullptr;
    const loader::VirtualRomFs* ptr = fs.get();
    platform::Log("fsp: mounted program-index=%u storage (%zu layers, %zu files, %.1f MiB)",
                  static_cast<unsigned>(program_index), layers.size(), ptr->FileCount(),
                  static_cast<double>(ptr->TotalSize()) / (1024.0 * 1024.0));
    mounted_data_romfs_.emplace(key, std::move(fs));
    return ptr;
}

uint64_t IpcHle::ResolveNvMapGpuVa(uint32_t nvmap_handle, uint32_t offset) const {
    if (nvmap_handle == 0u) return 0ull;
    const size_t mc = gpu_map_count_.load(std::memory_order_acquire);
    for (size_t i = mc; i > 0; --i) {
        const auto& m = gpu_maps_[i - 1u];
        if (m.handle == nvmap_handle && m.cpu_va != 0 && m.size > 0) {
            if (offset >= m.mem_offset && (offset - m.mem_offset) < m.size) {
                return m.gpu_va + (offset - m.mem_offset);
            }
        }
    }
    return 0ull;
}

void IpcHle::SubmitPresentLocked(uint64_t pres_rt_va, uint32_t swap_interval, uint32_t req_hz,
                                 uint32_t shown_size, uint32_t flags, uint32_t swap_word,
                                 uint64_t request_ns) {
    ++present_count_;
    const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
    if (hva != 0) UpdateHidSharedMemory(hva);
    if (stage1_ == nullptr || recorder_ == nullptr) return;
    EnsureGpuThreadStarted();
    const uint64_t t_pe = platform::NowNs();
    const uint64_t prev_ex = last_pres_exit_ns_.load(std::memory_order_relaxed);
    if (prev_ex != 0 && t_pe >= prev_ex) {
        last_guest_cpu_ns_.store(t_pe - prev_ex, std::memory_order_relaxed);
    }
    last_pres_enter_ns_.store(t_pe, std::memory_order_relaxed);
    pthread_mutex_lock(&gpfifo_submit_mtx_);
    pthread_mutex_lock(&gpu_mtx_);
    while (!gpu_stop_ &&
           (gpu_present_submitted_ >= gpu_present_done_ + 1u ||
            gpu_drain_waiters_.load(std::memory_order_acquire) != 0u)) {
        pthread_mutex_unlock(&gpfifo_submit_mtx_);
        pthread_mutex_unlock(&ipc_mtx_);
        pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
        pthread_mutex_unlock(&gpu_mtx_);
        pthread_mutex_lock(&ipc_mtx_);
        pthread_mutex_lock(&gpfifo_submit_mtx_);
        pthread_mutex_lock(&gpu_mtx_);
    }
    if (gpu_stop_) {
        pthread_mutex_unlock(&gpu_mtx_);
        pthread_mutex_unlock(&gpfifo_submit_mtx_);
        return;
    }
    if (swap_interval < 1u) swap_interval = 1u;
    if (swap_interval > 4u) swap_interval = 4u;
    if (req_hz < 30u || req_hz > 240u) req_hz = 60u;
    const uint32_t prev_sw = last_swap_interval_.exchange(swap_interval, std::memory_order_acq_rel);
    const uint64_t cur_vt0 = vsync_ticks_.load(std::memory_order_acquire);
    if (swap_interval < prev_sw && cur_vt0 > 0u) {
        if (pace_last_vsync_tick_ > cur_vt0) pace_last_vsync_tick_ = cur_vt0;
        if (last_present_pace_vt_ > cur_vt0) last_present_pace_vt_ = cur_vt0;
        pthread_mutex_lock(&vsync_mtx_);
        pthread_cond_broadcast(&vsync_cv_);
        pthread_mutex_unlock(&vsync_mtx_);
    }
    uint64_t target_vt = 0ull;
    uint64_t pres_vt = 0ull;
    if (req_hz == 60u && cur_vt0 > 0u) {
        target_vt = (pace_last_vsync_tick_ != 0u)
                        ? (pace_last_vsync_tick_ + static_cast<uint64_t>(swap_interval))
                        : cur_vt0;
        if (cur_vt0 > target_vt) target_vt = cur_vt0;
        pres_vt = PresentationTick(presentation_vsync_, target_vt, last_present_pace_vt_, swap_interval);
        last_present_pace_vt_ = pres_vt;
    }
    const uint64_t t_pq = platform::NowNs();
    last_pres_wait_ns_.store(t_pq - t_pe, std::memory_order_relaxed);
    last_pres_queued_ns_.store(t_pq, std::memory_order_relaxed);
    const uint64_t my_pres = ++gpu_present_submitted_;
    GpuWorkItem item{};
    item.is_present = true;
    item.present_seq = present_count_;
    const uint64_t seq = item.present_seq;
    timeline::Open(seq);
    timeline::Set(seq, timeline::Request, request_ns);
    timeline::Set(seq, timeline::Enqueue, t_pq);
    timeline::Set(seq, timeline::SwapWord, swap_word);
    timeline::Set(seq, timeline::SwapInterval, swap_interval);
    timeline::Set(seq, timeline::GuestHz, req_hz);
    item.present_rt_va = pres_rt_va;
    item.pace_vsync_tick = pres_vt;
    item.present_shown_size = shown_size;
    item.present_flags = flags;
    if (dirty_pages_ptr_ != nullptr && dirty_idx_ptr_ != nullptr && dirty_ring_[0] != nullptr) {
        const uint32_t cur_didx = dirty_idx_ptr_->load(std::memory_order_relaxed) & 3u;
        item.dirty_table_idx = cur_didx;
        const uint32_t next_didx = (cur_didx + 1u) & 3u;
        dirty_idx_ptr_->store(next_didx, std::memory_order_relaxed);
        dirty_pages_ptr_->store(dirty_ring_[next_didx], std::memory_order_release);
    }
    gpu_queue_.push_back(std::move(item));
    pthread_cond_signal(&gpu_cv_);
    pthread_mutex_unlock(&gpfifo_submit_mtx_);
    pthread_mutex_unlock(&ipc_mtx_);
    const uint32_t async_mode = (dbg_state_ != nullptr)
                                    ? dbg_state_->flag_async_present.load(std::memory_order_relaxed)
                                    : 0u;
    const uint64_t t_sn0 = platform::NowNs();
    if (async_mode == 0u) {
        while (!gpu_stop_ && gpu_present_snapped_ < my_pres) {
            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
        }
    } else if (async_mode == 2u) {
        while (!gpu_stop_ && gpu_present_snapped_ + 1u < my_pres) {
            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
        }
    }
    const uint64_t t_sn1 = platform::NowNs();
    timeline::Set(seq, timeline::GuestWake, t_sn1);
    last_pres_snap_ns_.store(t_sn1 - t_sn0, std::memory_order_relaxed);
    pthread_mutex_unlock(&gpu_mtx_);
    if (!headless_fast_present_) {
        if (req_hz == 60u && target_vt > 0u) {
            uint64_t cur_vt = vsync_ticks_.load(std::memory_order_acquire);
            if (cur_vt < target_vt) {
                pthread_mutex_lock(&vsync_mtx_);
                while (!vsync_stop_.load(std::memory_order_acquire) &&
                       (cur_vt = vsync_ticks_.load(std::memory_order_acquire)) < target_vt) {
                    pthread_cond_wait(&vsync_cv_, &vsync_mtx_);
                }
                pthread_mutex_unlock(&vsync_mtx_);
            }
            pace_last_vsync_tick_ = NextPaceVsyncTick(target_vt, cur_vt, swap_interval);
        }
    }
    const uint64_t t_ex = platform::NowNs();
    timeline::Set(seq, timeline::PaceEnd, t_ex);
    last_pres_pace_ns_.store(t_ex > t_sn1 ? (t_ex - t_sn1) : 0ull, std::memory_order_relaxed);
    last_pres_exit_ns_.store(t_ex, std::memory_order_relaxed);
    pthread_mutex_lock(&ipc_mtx_);
}

uint64_t IpcHle::MapSharedMemory(uint32_t handle, uint64_t guest_va, size_t size) {
    if (handle != kHidShmemHandle || !guest_mem_ || guest_va == 0 || size == 0) {
        return kResultInvalidHandle;
    }
    const size_t units = (size + memory::kUnitSize - 1) / memory::kUnitSize;
    if (units > 8) return kResultInvalidHandle;
    for (size_t i = 0; i < units; ++i) {
        if (!guest_mem_->MapFastmemUnit(guest_va + i * memory::kUnitSize, kHidShmemFirstUnit + i)) {
            return kResultInvalidHandle;
        }
    }
    std::memset(fastmem_base_ + guest_va, 0, units * memory::kUnitSize);
    hid_shmem_va_.store(guest_va, std::memory_order_release);
    UpdateHidSharedMemory(guest_va);
    platform::Log("hid: mapped 256 KiB shared memory at 0x%llx",
                  static_cast<unsigned long long>(guest_va));
    return kResultSuccess;
}

uint32_t IpcHle::AllocHandle(ServiceKind kind) {
    uint32_t free_idx = 0;
    uint32_t active = 0;
    for (uint32_t i = 1; i < kMaxHandles; ++i) {
        if (handles_[i] == ServiceKind::None) {
            if (free_idx == 0) free_idx = i;
        } else {
            ++active;
        }
    }
    if (free_idx != 0) {
        handles_[free_idx] = kind;
        handle_is_domain_[free_idx] = false;
        handle_name_[free_idx][0] = '\0';
        if (!handle_high_water_warned_ && active + 1u > 512u) {
            handle_high_water_warned_ = true;
            platform::Log("ipc: WARNING active handle count reached %u/%zu (kind=%u)",
                          active + 1u, kMaxHandles, static_cast<unsigned>(kind));
        }
        return 0x10000u + free_idx;
    }
    static bool s_exhaust_logged = false;
    if (!s_exhaust_logged) {
        s_exhaust_logged = true;
        uint32_t by_kind[32]{};
        for (uint32_t i = 1; i < kMaxHandles; ++i) {
            const uint32_t k = static_cast<uint32_t>(handles_[i]);
            if (k < 32u) ++by_kind[k];
        }
        platform::Log("ipc: ERROR handle table exhausted (%zu handles)! hid=%u nv=%u fsp=%u am=%u gsv=%u vdec=%u pctl=%u gen=%u",
                      kMaxHandles,
                      by_kind[static_cast<uint32_t>(ServiceKind::Hid)],
                      by_kind[static_cast<uint32_t>(ServiceKind::NvDrv)],
                      by_kind[static_cast<uint32_t>(ServiceKind::FspSrv)],
                      by_kind[static_cast<uint32_t>(ServiceKind::Am)],
                      by_kind[static_cast<uint32_t>(ServiceKind::Nx2Gsv)],
                      by_kind[static_cast<uint32_t>(ServiceKind::Nx2Video)],
                      by_kind[static_cast<uint32_t>(ServiceKind::Pctl)],
                      by_kind[static_cast<uint32_t>(ServiceKind::GenericStub)]);
    }
    return 0;
}

ServiceKind IpcHle::LookupHandle(uint32_t handle) const {
    if (handle <= 0x10000u || handle >= 0x10000u + kMaxHandles) {
        return ServiceKind::None;
    }
    return handles_[handle - 0x10000u];
}

uint64_t IpcHle::ConnectToNamedPort(uint32_t* out_handle, uint64_t name_guest_va) {
    ScopedLock lock(ipc_mtx_);
    char name[32]{};
    std::memcpy(name, fastmem_base_ + name_guest_va, sizeof(name) - 1);
    if (std::strcmp(name, "sm:") == 0) {
        const uint32_t h = AllocHandle(ServiceKind::Sm);
        if (h == 0) return kResultInvalidHandle;
        *out_handle = h;
        platform::Log("ipc: ConnectToNamedPort(\"sm:\") -> handle 0x%x", h);
        return kResultSuccess;
    }
    return kResultNotFound;
}

uint64_t IpcHle::CloseHandle(uint32_t handle) {
    ScopedLock lock(ipc_mtx_);
    if (handle >= 0x20000u && handle < 0x60000u) return kResultSuccess; // shmem, thread, tmem, event
    if (handle <= 0x10000u || handle >= 0x10000u + kMaxHandles) {
        return kResultInvalidHandle;
    }
    if (handles_[handle - 0x10000u] == ServiceKind::AudSmx) {
        pthread_mutex_lock(&audsmx_mtx_);
        auto it = audsmx_handle_to_id_.find(handle);
        if (it != audsmx_handle_to_id_.end()) {
            const uint32_t sid = it->second;
            audsmx_handle_to_id_.erase(it);
            auto sit = audsmx_streams_.find(sid);
            if (sit != audsmx_streams_.end()) {
                sit->second->open = false;
                sit->second->engaged = false;
                audsmx_streams_.erase(sit);
            }
        }
        pthread_mutex_unlock(&audsmx_mtx_);
    }
    if (handles_[handle - 0x10000u] == ServiceKind::AudRen &&
        std::strcmp(handle_name_[handle - 0x10000u], "audren:s") == 0) {
        audren_started_ = false;
        const uint32_t old_ev = audren_event_handle_.exchange(0u, std::memory_order_acq_rel);
        if (old_ev != 0u && clear_event_fn_) clear_event_fn_(signal_event_ctx_, old_ev);
        pthread_mutex_lock(&audren_mtx_);
        audren_mixer_.SetStarted(false);
        audio_out_.ClearAux();
        pthread_mutex_unlock(&audren_mtx_);
    }
    if (handles_[handle - 0x10000u] == ServiceKind::Nx2Video) {
        std::shared_ptr<VdecSession> dead;
        pthread_mutex_lock(&vdec_sessions_mtx_);
        auto vit = vdec_sessions_.find(handle);
        if (vit != vdec_sessions_.end()) {
            dead = std::move(vit->second);
            vdec_sessions_.erase(vit);
        }
        pthread_mutex_unlock(&vdec_sessions_mtx_);
        if (dead) {
            pthread_mutex_lock(&dead->ready_mtx);
            dead->ready_running = false;
            const uint32_t vev = dead->event_handle.load(std::memory_order_acquire);
            if (vev != 0u && clear_event_fn_) clear_event_fn_(signal_event_ctx_, vev);
            pthread_mutex_unlock(&dead->ready_mtx);
            dead->engine.Shutdown();
        }
    }
    if (handles_[handle - 0x10000u] == ServiceKind::GenericStub &&
        std::strcmp(handle_name_[handle - 0x10000u], "nifm:req") == 0) {
        if (auto it = nifm_requests_.find(handle); it != nifm_requests_.end()) {
            FreeEventHandle(it->second.ev0);
            FreeEventHandle(it->second.ev1);
            nifm_requests_.erase(it);
        }
    }
    handles_[handle - 0x10000u] = ServiceKind::None;
    handle_is_domain_[handle - 0x10000u] = false;
    handle_name_[handle - 0x10000u][0] = '\0';
    return kResultSuccess;
}

uint64_t IpcHle::SendSyncRequest(uint32_t session_handle, uint64_t tls_guest_va) {
    ScopedLock lock(ipc_mtx_);
    ++ipc_calls_;
    const ServiceKind svc = LookupHandle(session_handle);
    if (svc == ServiceKind::None) {
        return kResultInvalidHandle;
    }
    const uint32_t svc_idx = static_cast<uint32_t>(svc);
    if (svc_idx < 32u) ++svc_counts_[svc_idx];
    const uint32_t slot = session_handle - 0x10000u;
    const bool is_aoc = svc == ServiceKind::Aoc || svc == ServiceKind::AocPurchaseEvent;
    const bool is_domain = handle_is_domain_[slot];

    auto* tls = reinterpret_cast<uint32_t*>(fastmem_base_ + tls_guest_va);
    const uint32_t msg_type = tls[0] & 0xFFFFu;

    // Horizon TIPC (used by Switch 12.0+ / Switch 2 sm: and newer system services)
    if (msg_type == 15u) { // TIPC_Close
        WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
        return kResultSessionClosed;
    }
    if (msg_type >= 16u) {
        if (is_aoc) {
            WriteTipcResponse(tls, msg_type, kResultHipcNotSupported, 0, nullptr, 0);
            return kResultSuccess;
        }
        const uint32_t tipc_cmd = msg_type - 16u;
        const uint32_t num_ss = (tls[0] >> 16) & 0xFu;
        const uint32_t num_sb = (tls[0] >> 20) & 0xFu;
        const uint32_t num_rb = (tls[0] >> 24) & 0xFu;
        const uint32_t num_eb = (tls[0] >> 28) & 0xFu;
        uint32_t w = 2;
        uint32_t copy_handles[15]{};
        uint32_t num_copy_handles = 0;
        if ((tls[1] >> 31) & 1u) {
            const uint32_t sh = tls[w++];
            if (sh & 1u) w += 2;            // send_pid
            const uint32_t ncopy = (sh >> 1) & 0xFu;
            for (uint32_t ci = 0; ci < ncopy; ++ci) {
                copy_handles[ci] = tls[w++];
            }
            num_copy_handles = ncopy;
            w += ((sh >> 5) & 0xFu);        // move handles
        }
        const uint32_t tipc_desc_w = w;
        w += num_ss * 2u + (num_sb + num_rb + num_eb) * 3u;
        const uint32_t* tipc_args = &tls[w];
        auto tipc_buf_x0 = [&](uint64_t* out_addr, uint64_t* out_sz) -> bool {
            if (num_ss == 0u) return false;
            const uint32_t w0 = tls[tipc_desc_w];
            const uint32_t w1 = tls[tipc_desc_w + 1u];
            *out_sz = (w0 >> 16) & 0xFFFFu;
            *out_addr = static_cast<uint64_t>(w1) |
                        (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                        (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
            return (*out_addr != 0 && *out_sz > 0);
        };
        auto tipc_buf_a0 = [&](uint64_t* out_addr, uint64_t* out_sz) -> bool {
            if (num_sb == 0u) return false;
            const uint32_t ai = tipc_desc_w + num_ss * 2u;
            const uint32_t w0 = tls[ai];
            const uint32_t w1 = tls[ai + 1u];
            const uint32_t w2 = tls[ai + 2u];
            *out_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
            *out_addr = static_cast<uint64_t>(w1) |
                        (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                        (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            return (*out_addr != 0 && *out_sz > 0);
        };
        auto tipc_buf_b0 = [&](uint64_t* out_addr, uint64_t* out_sz) -> bool {
            if (num_rb == 0u) return false;
            const uint32_t bi = tipc_desc_w + num_ss * 2u + num_sb * 3u;
            const uint32_t w0 = tls[bi];
            const uint32_t w1 = tls[bi + 1u];
            const uint32_t w2 = tls[bi + 2u];
            *out_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
            *out_addr = static_cast<uint64_t>(w1) |
                        (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                        (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            return (*out_addr != 0 && *out_sz > 0);
        };

        if (svc == ServiceKind::Set && std::strcmp(handle_name_[slot], "set") == 0 &&
            ReplyLanguageQuery(tls, tipc_cmd, tipc_args, false))
            return kResultSuccess;

        if (svc == ServiceKind::Sm) {
            if (tipc_cmd == 0) { // sm::RegisterClient
                platform::Log("ipc: [TIPC] sm::RegisterClient() -> OK");
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 1) { // sm::GetService
                char svc_name[9]{};
                std::memcpy(svc_name, tipc_args, 8);
                ServiceKind target = ServiceKind::GenericStub;
                if (std::strcmp(svc_name, "vi:u") == 0 || std::strcmp(svc_name, "vi:s") == 0 ||
                    std::strcmp(svc_name, "vi:m") == 0) target = ServiceKind::Vi;
                else if (std::strcmp(svc_name, "hid") == 0) target = ServiceKind::Hid;
                else if (std::strcmp(svc_name, "nvdrv") == 0 || std::strcmp(svc_name, "nvdrv:a") == 0 ||
                         std::strcmp(svc_name, "nvdrv:s") == 0 || std::strcmp(svc_name, "nvdrv:t") == 0) target = ServiceKind::NvDrv;
                else if (std::strcmp(svc_name, "fsp-srv") == 0) target = ServiceKind::FspSrv;
                else if (std::strcmp(svc_name, "appletOE") == 0 || std::strcmp(svc_name, "appletAE") == 0) target = ServiceKind::Am;
                else if (std::strncmp(svc_name, "time:", 5) == 0) target = ServiceKind::Time;
                else if (std::strcmp(svc_name, "set") == 0 || std::strcmp(svc_name, "set:sys") == 0) target = ServiceKind::Set;
                else if (std::strcmp(svc_name, "audout:u") == 0) target = ServiceKind::AudOut;
                else if (std::strcmp(svc_name, "apm") == 0 || std::strncmp(svc_name, "apm:", 4) == 0) target = ServiceKind::Apm;
                else if (std::strncmp(svc_name, "acc:", 4) == 0) target = ServiceKind::Account;
                else if (std::strncmp(svc_name, "pctl", 4) == 0) target = ServiceKind::Pctl;
                else if (std::strcmp(svc_name, "audren:u") == 0 || std::strcmp(svc_name, "aud:u") == 0) target = ServiceKind::AudRen;
                else if (std::strcmp(svc_name, "auddmg:u") == 0) target = ServiceKind::AudDmg;
                else if (std::strcmp(svc_name, "audsmx:u") == 0) target = ServiceKind::AudSmx;
                else if (std::strcmp(svc_name, "ldr:ro") == 0 || std::strcmp(svc_name, "ro:1") == 0) target = ServiceKind::LdrRo;
                else if (std::strcmp(svc_name, "pl:u") == 0 || std::strcmp(svc_name, "pl:s") == 0) target = ServiceKind::Pl;
                else if (std::strcmp(svc_name, "aoc:u") == 0) target = ServiceKind::Aoc;
                else if (std::strncmp(svc_name, "friend:", 7) == 0) target = ServiceKind::Friend;
                else if (std::strcmp(svc_name, "mm:u") == 0) target = ServiceKind::Mm;

                const uint32_t h = AllocHandle(target);
                if (h != 0) {
                    handle_is_domain_[h - 0x10000u] = false;
                    std::memcpy(handle_name_[h - 0x10000u], svc_name, 9);
                    platform::Log("ipc: [TIPC] sm::GetService(\"%s\") -> handle 0x%x (kind=%u)",
                                  svc_name, h, static_cast<unsigned>(target));
                    WriteTipcResponse(tls, msg_type, 0, h, nullptr, 0);
                    return kResultSuccess;
                }
                WriteTipcResponse(tls, msg_type, static_cast<uint32_t>(kResultNotFound), 0, nullptr, 0);
                return kResultSuccess;
            }
        }
        if (svc == ServiceKind::Nx2Gsv) {
            auto open_sub = [&](ServiceKind sub_kind, const char* name) {
                const uint32_t h = AllocHandle(sub_kind);
                if (h != 0) {
                    handle_is_domain_[h - 0x10000u] = false;
                    std::strncpy(handle_name_[h - 0x10000u], name, 15);
                    handle_name_[h - 0x10000u][15] = '\0';
                }
                platform::Log("ipc: [TIPC] nx2:gsv cmd=%u -> session %s (0x%x)", tipc_cmd, name, h);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, h);
            };
            if (tipc_cmd == 0 || tipc_cmd == 115) { // Handshake / QueryGrantedFeatures -> echo u64
                WriteTipcResponse(tls, msg_type, 0, 0, tipc_args, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 202) { open_sub(ServiceKind::Nx2Syncpt, "nx2:syncpt"); return kResultSuccess; }
            if (tipc_cmd == 204) { // AttachSyncptMemory(version, max_syncpoints, copy_h[0]=rw, copy_h[1]=ro) -> (req_ev, notify_ev)
                constexpr uint32_t kSyncptValuesOff = 0x40u;
                constexpr uint32_t kSyncptRwSummaryOff = 0x0u;
                constexpr uint32_t kSyncptRoSummaryOff = 0x1040u;
                constexpr uint32_t kSyncptRwBitsOff = 0x100u;
                constexpr uint32_t kSyncptRoBitsOff = 0x1100u;
                const uint32_t ver_req = tipc_args[0];
                uint32_t max_sp = tipc_args[1];
                const uint32_t cap_sp = (0x1000u - kSyncptValuesOff) / 8u;
                if (max_sp == 0u || max_sp > cap_sp) max_sp = cap_sp;
                uint32_t req_ev = syncpt_req_ev_.load(std::memory_order_relaxed);
                uint32_t notify_ev = syncpt_notify_ev_.load(std::memory_order_relaxed);
                if (req_ev == 0u) req_ev = next_event_handle_++;
                if (notify_ev == 0u) notify_ev = next_event_handle_++;
                uint64_t rw_va = 0, rw_sz = 0, ro_va = 0, ro_sz = 0;
                const bool have_rw = (num_copy_handles >= 1u && tmem_lookup_fn_ &&
                                      tmem_lookup_fn_(tmem_lookup_ctx_, copy_handles[0], &rw_va, &rw_sz));
                const bool have_ro = (num_copy_handles >= 2u && tmem_lookup_fn_ &&
                                      tmem_lookup_fn_(tmem_lookup_ctx_, copy_handles[1], &ro_va, &ro_sz));
                if (have_rw && have_ro && ro_sz >= 0x2000u && fastmem_base_ != nullptr) {
                    uint8_t* ro = fastmem_base_ + ro_va;
                    std::memset(ro, 0, 0x2000u);
                    const uint32_t hdr[8] = {
                        1u,                  // version
                        0u,                  // base id
                        max_sp,              // count
                        kSyncptValuesOff,    // u64 values offset in RO
                        kSyncptRwSummaryOff, // RW summary offset
                        kSyncptRoSummaryOff, // RO summary offset
                        kSyncptRwBitsOff,    // RW armed bits offset
                        kSyncptRoBitsOff,    // RO ack bits offset
                    };
                    std::memcpy(ro, hdr, sizeof(hdr));
                    pthread_mutex_lock(&syncpt_mirror_mtx_);
                    const uint32_t mirror_n = max_sp < kMaxSyncpoints ? max_sp : kMaxSyncpoints;
                    for (uint32_t id = 0; id < mirror_n; ++id) {
                        const uint32_t v = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE);
                        const uint64_t v64 = static_cast<uint64_t>(v);
                        std::memcpy(ro + kSyncptValuesOff + static_cast<size_t>(id) * 8u, &v64, 8);
                        syncpt_mirrored_vals_[id] = v;
                    }
                    syncpt_rw_va_.store(rw_va, std::memory_order_relaxed);
                    syncpt_count_.store(max_sp, std::memory_order_relaxed);
                    syncpt_req_ev_.store(req_ev, std::memory_order_relaxed);
                    syncpt_notify_ev_.store(notify_ev, std::memory_order_relaxed);
                    syncpt_ro_va_.store(ro_va, std::memory_order_release);
                    pthread_mutex_unlock(&syncpt_mirror_mtx_);
                    platform::Log("ipc: [TIPC] nx2:gsv 204 AttachSyncptMemory ver=%u count=%u rw=0x%llx(0x%llx) ro=0x%llx(0x%llx) evs=[0x%x 0x%x]",
                                  ver_req, max_sp,
                                  static_cast<unsigned long long>(rw_va), static_cast<unsigned long long>(rw_sz),
                                  static_cast<unsigned long long>(ro_va), static_cast<unsigned long long>(ro_sz),
                                  req_ev, notify_ev);
                } else {
                    platform::Log("ipc: [TIPC] nx2:gsv 204 AttachSyncptMemory MISSING tmem (ncopy=%u h=[0x%x 0x%x])",
                                  num_copy_handles, copy_handles[0], copy_handles[1]);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, req_ev, notify_ev);
                return kResultSuccess;
            }
            if (tipc_cmd == 305) { open_sub(ServiceKind::Nx2Vi2, "nx2:vi2"); return kResultSuccess; }
            if (tipc_cmd == 497) { open_sub(ServiceKind::Nx2Gpu, "nx2:gpu"); return kResultSuccess; }
            if (tipc_cmd == 602) { open_sub(ServiceKind::GenericStub, "nx2:camera"); return kResultSuccess; }
            if (tipc_cmd == 902 || tipc_cmd == 905 || tipc_cmd == 906 || tipc_cmd == 1002) {
                open_sub(ServiceKind::Nx2Video, tipc_cmd == 1002 ? "nx2:vdec2" : "nx2:vdec");
                return kResultSuccess;
            }
            if (tipc_cmd == 1121) { open_sub(ServiceKind::GenericStub, "nx2:gpu_time"); return kResultSuccess; }
            if (tipc_cmd == 1202) { open_sub(ServiceKind::GenericStub, "nx2:chat"); return kResultSuccess; }
            if (tipc_cmd == 1402) { open_sub(ServiceKind::NvDrv, "nx2:nvsrv"); return kResultSuccess; }
            if (tipc_cmd == 991) { // CalculateDecoderImagePoolBuffer(pref[16], count) -> u64 size, u64 align
                const auto l = CalcDecoderImageLayout(tipc_args);
                const uint32_t count = tipc_args[16] ? tipc_args[16] : 1u;
                const uint64_t sz = l.size * static_cast<uint64_t>(count);
                const uint64_t align = 64ull * 128ull;
                const uint32_t out[4] = {static_cast<uint32_t>(sz), static_cast<uint32_t>(sz >> 32),
                                         static_cast<uint32_t>(align), static_cast<uint32_t>(align >> 32)};
                platform::Log("ipc: [TIPC] nx2:gsv 991 code=%u %ux%u count=%u -> size=0x%llx",
                              l.code, l.width, l.height, count, static_cast<unsigned long long>(sz));
                WriteTipcResponse(tls, msg_type, 0, 0, out, 4);
                return kResultSuccess;
            }
            struct NativeImgLayout {
                uint32_t width = 0;
                uint32_t height = 0;
                uint64_t pitch = 0;
                uint32_t bh_log2 = 7u;
                uint64_t size = 0;
                uint64_t align = 0x1000ull;
            };
            auto calc_native_img_layout = [](const uint32_t* pref, uint32_t count) -> NativeImgLayout {
                NativeImgLayout l{};
                l.width = (pref[2] & 0xFFFFu) + 1u;
                l.height = (pref[2] >> 16) + 1u;
                const uint64_t pitch_gobs = pref[5];
                const uint32_t bh_log2 = pref[4];
                const uint32_t bpp = (pref[6] == 5u) ? 8u : 4u;
                if (bh_log2 <= 8u && pitch_gobs >= (static_cast<uint64_t>(l.width) * bpp + 63ull) / 64ull &&
                    pitch_gobs <= 4096ull) {
                    l.pitch = pitch_gobs * 64ull;
                    l.bh_log2 = bh_log2;
                } else {
                    l.pitch = ((static_cast<uint64_t>(l.width) * bpp) + 63ull) & ~63ull;
                    l.bh_log2 = 7u;
                }
                const uint64_t block_rows = 1ull << l.bh_log2;
                const uint64_t aligned_h = (static_cast<uint64_t>(l.height) + block_rows - 1ull) & ~(block_rows - 1ull);
                l.size = l.pitch * aligned_h;
                l.align = (64ull * block_rows > 0x1000ull) ? (64ull * block_rows) : 0x1000ull;
                bool tail_zero = true;
                for (uint32_t k = 8u; k < 16u; ++k) {
                    if (pref[k] != 0u) { tail_zero = false; break; }
                }
                if (count == 1u && pref[0] == 0u && pref[1] == 2u && pref[3] == 0u &&
                    pref[4] >= 3u && pref[4] <= 8u && pref[6] == 1u &&
                    (pref[7] == 1u || pref[7] == 2u) &&
                    l.pitch == static_cast<uint64_t>(pref[5]) * 64ull && tail_zero) {
                    l.align = 0x1000ull;
                }
                return l;
            };
            auto calc_native_img_size = [&](const uint32_t* pref) -> uint64_t {
                const uint64_t sz = calc_native_img_layout(pref, 1u).size;
                return sz > 0ull ? sz : 0x1000000ull;
            };
            if (tipc_cmd == 435) { // CalculateNativeImageSize(pref[16], count) -> u64 size
                const uint32_t count = tipc_args[16] ? tipc_args[16] : 1u;
                const uint64_t sz = calc_native_img_size(tipc_args) * static_cast<uint64_t>(count);
                const uint32_t out[2] = {static_cast<uint32_t>(sz), static_cast<uint32_t>(sz >> 32)};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 1510 || tipc_cmd == 1291 ||
                tipc_cmd == 391 || tipc_cmd == 691 || tipc_cmd == 891 || tipc_cmd == 1691) {
                const uint32_t count = tipc_args[16] ? tipc_args[16] : 1u;
                const auto l = calc_native_img_layout(tipc_args, count);
                const uint64_t sz = (l.size > 0ull ? l.size : 0x400000ull) * static_cast<uint64_t>(count);
                const uint64_t align = l.align;
                static uint32_t s_gsv_calc_logs = 0u;
                if (++s_gsv_calc_logs <= 16u) {
                    platform::Log("ipc: nx2:gsv %u calc_pool count=%u dims=0x%x fmt=0x%x -> sz=0x%llx align=0x%llx",
                                  tipc_cmd, count, tipc_args[2], tipc_args[1],
                                  static_cast<unsigned long long>(sz), static_cast<unsigned long long>(align));
                }
                const uint32_t out[4] = {static_cast<uint32_t>(sz), static_cast<uint32_t>(sz >> 32),
                                         static_cast<uint32_t>(align), static_cast<uint32_t>(align >> 32)};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 4);
                return kResultSuccess;
            }
            if (tipc_cmd == 111) { // CreateNativeMemory(u8 mode, u64 size) -> u32 id
                const uint32_t id = next_nvmap_handle_++;
                const uint64_t sz = static_cast<uint64_t>(tipc_args[1]) | (static_cast<uint64_t>(tipc_args[2]) << 32);
                pthread_mutex_lock(&vdec_img_mtx_);
                native_mems_.push_back({id, 0ull, sz, 0u, 0ull, false});
                pthread_mutex_unlock(&vdec_img_mtx_);
                static uint32_t s_gsv_cmem_logs = 0u;
                if (++s_gsv_cmem_logs <= 16u) {
                    platform::Log("ipc: nx2:gsv 111 CreateNativeMemory mode=%u sz=0x%llx -> id=%u",
                                  tipc_args[0], static_cast<unsigned long long>(sz), id);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, &id, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 114 || tipc_cmd == 423) { // BindNativeMemory / BindNativeGpuMemory
                const uint32_t id = tipc_args[0];
                const uint64_t addr = static_cast<uint64_t>(tipc_args[1]) | (static_cast<uint64_t>(tipc_args[2]) << 32);
                const uint64_t sz = static_cast<uint64_t>(tipc_args[3]) | (static_cast<uint64_t>(tipc_args[4]) << 32);
                const bool is_gpu_va = (tipc_cmd == 423);
                const uint32_t parent = is_gpu_va ? tipc_args[5] : 0u;
                const uint64_t parent_off = is_gpu_va
                    ? (static_cast<uint64_t>(tipc_args[6]) | (static_cast<uint64_t>(tipc_args[7]) << 32))
                    : 0ull;
                bool found = false;
                pthread_mutex_lock(&vdec_img_mtx_);
                for (auto& m : native_mems_) {
                    if (m.id == id) {
                        m.addr = addr;
                        if (m.size == 0) m.size = sz;
                        m.parent = parent;
                        m.parent_offset = parent_off;
                        m.is_gpu_va = is_gpu_va;
                        found = true;
                        break;
                    }
                }
                if (!found) native_mems_.push_back({id, addr, sz, parent, parent_off, is_gpu_va});
                pthread_mutex_unlock(&vdec_img_mtx_);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 911) { // CreateDecoderImage(pref[16], count, mem_id) -> u32 first id
                const uint32_t count = tipc_args[16] ? tipc_args[16] : 1u;
                const uint32_t mem_id = tipc_args[17];
                const auto l = CalcDecoderImageLayout(tipc_args);
                const uint32_t first = next_nvmap_handle_;
                next_nvmap_handle_ += count;
                uint64_t mem_addr = 0;
                bool mem_is_gpu = false;
                pthread_mutex_lock(&vdec_img_mtx_);
                for (const auto& m : native_mems_) {
                    if (m.id == mem_id) { mem_addr = m.addr; mem_is_gpu = m.is_gpu_va; break; }
                }
                for (uint32_t i = 0; i < count; ++i) {
                    DecoderImgEntry e{};
                    e.id = first + i;
                    e.mem_id = mem_id;
                    e.offset = l.size * static_cast<uint64_t>(i);
                    e.size = l.size;
                    std::memcpy(e.pref, tipc_args, sizeof(e.pref));
                    e.gpu_read = false;
                    decoder_imgs_.push_back(e);
                }
                pthread_mutex_unlock(&vdec_img_mtx_);
                platform::Log("ipc: [TIPC] nx2:gsv 911 decoder images %u..%u %ux%u code=%u mem=%u addr=0x%llx gpuva=%u",
                              first, first + count - 1u, l.width, l.height, l.code, mem_id,
                              static_cast<unsigned long long>(mem_addr), mem_is_gpu ? 1u : 0u);
                WriteTipcResponse(tls, msg_type, 0, 0, &first, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 961) { // GetCpuUserImageDescriptor(id) -> 32 words
                const uint32_t id = tipc_args[0];
                uint32_t words[32]{};
                pthread_mutex_lock(&vdec_img_mtx_);
                for (const auto& img : decoder_imgs_) {
                    if (img.id == id) {
                        const auto l = CalcDecoderImageLayout(img.pref);
                        words[0] = l.is_nv12 ? 0xAu : (l.is_bgra ? 0x9u : 0x8u);
                        words[2] = static_cast<uint32_t>(img.offset);
                        words[4] = static_cast<uint32_t>(l.pitch);
                        if (l.is_nv12) {
                            words[6] = static_cast<uint32_t>(img.offset + l.chroma_offset);
                            words[8] = static_cast<uint32_t>(l.pitch);
                        }
                        break;
                    }
                }
                pthread_mutex_unlock(&vdec_img_mtx_);
                static uint32_t s_961_logs = 0;
                if (s_961_logs < 4u) {
                    ++s_961_logs;
                    platform::Log("ipc: [TIPC] nx2:gsv 961 img=%u -> kind=0x%x off=0x%x pitch=0x%x coff=0x%x",
                                  id, words[0], words[2], words[4], words[6]);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, words, 32);
                return kResultSuccess;
            }
            if (tipc_cmd == 426 || tipc_cmd == 428) { // MapNativeImage / QueryNativeImage(id) -> 37 words
                const uint32_t id = tipc_args[0];
                const bool is_map = (tipc_cmd == 426);
                uint32_t words[37]{};
                auto fill_desc = [&](uint64_t gpu_addr, uint64_t offset, uint64_t size, uint32_t dims) {
                    if (gpu_addr != 0 && size != 0) {
                        const uint64_t last = gpu_addr + size - 1ull;
                        words[0] = static_cast<uint32_t>(gpu_addr);
                        words[1] = static_cast<uint32_t>(gpu_addr >> 32);
                        words[2] = static_cast<uint32_t>(last);
                        words[3] = static_cast<uint32_t>(last >> 32);
                    }
                    uint32_t* desc = words + 4;
                    desc[0] = 1u;
                    desc[2] = dims;
                    desc[8] = 0x01000001u;
                    desc[9] = 1u;
                    desc[10] = is_map ? 0u : static_cast<uint32_t>(offset);
                    desc[11] = static_cast<uint32_t>(size);
                };
                bool found = false;
                uint64_t map_gpu_va = 0;
                uint64_t map_cpu_va = 0;
                uint64_t map_size = 0;
                bool map_is_alias = false;
                bool need_gmmu_map = false;
                bool need_relayout = false;
                uint64_t relayout_cpu_va = 0;
                uint32_t relayout_pref[16]{};
                pthread_mutex_lock(&vdec_img_mtx_);
                for (auto& img : decoder_imgs_) {
                    if (img.id == id) {
                        found = true;
                        img.gpu_read = true;
                        uint64_t cpu_addr = 0;
                        bool mem_is_gpu = false;
                        for (const auto& m : native_mems_) {
                            if (m.id == img.mem_id) {
                                cpu_addr = m.addr != 0 ? (m.addr + img.offset) : 0ull;
                                mem_is_gpu = m.is_gpu_va;
                                break;
                            }
                        }
                        uint64_t gpu_addr = 0;
                        if (is_map && cpu_addr != 0 && img.size != 0) {
                            const uint64_t backing_cpu = mem_is_gpu ? TranslateGpuVaLockFree(cpu_addr) : cpu_addr;
                            if (!img.primary_mapped) {
                                gpu_addr = cpu_addr;
                                img.primary_mapped = true;
                                need_gmmu_map = !mem_is_gpu && (TranslateGpuVaLockFree(cpu_addr) == 0);
                                img.mapped_here |= need_gmmu_map;
                            } else {
                                // Distinct alias GPU VA for simultaneous 426 maps (e.g. different permissions)
                                // so guest address-space mapping trees never collide on duplicate GPU VAs.
                                const uint64_t aligned_sz = (img.size + 0xFFFFull) & ~0xFFFFull;
                                gpu_addr = next_decoder_alias_va_;
                                next_decoder_alias_va_ += aligned_sz;
                                img.alias_gpu_vas.push_back(gpu_addr);
                                ++active_decoder_aliases_;
                                map_is_alias = true;
                                need_gmmu_map = (backing_cpu != 0 && backing_cpu < memory::kFastmemSize);
                            }
                            ++img.gpu_maps;
                            map_gpu_va = gpu_addr;
                            map_cpu_va = backing_cpu;
                            map_size = img.size;
                        }
                        if (img.pitch_frame && cpu_addr != 0) {
                            const uint64_t backing = mem_is_gpu ? TranslateGpuVaLockFree(cpu_addr) : cpu_addr;
                            if (backing >= 0x100000ull && backing < memory::kFastmemSize) {
                                need_relayout = true;
                                relayout_cpu_va = backing;
                                std::memcpy(relayout_pref, img.pref, sizeof(relayout_pref));
                                img.pitch_frame = false;
                            }
                        }
                        fill_desc(gpu_addr, img.offset, img.size, img.pref[2]);
                        break;
                    }
                }
                pthread_mutex_unlock(&vdec_img_mtx_);
                if (need_relayout && fastmem_base_ != nullptr) {
                    const auto rl = CalcDecoderImageLayout(relayout_pref);
                    if (!rl.is_nv12 && rl.size > 0 && rl.size <= 32ull * 1024 * 1024 && rl.pitch >= 4 &&
                        relayout_cpu_va + rl.size < memory::kFastmemSize) {
                        std::vector<uint8_t> lin(static_cast<size_t>(rl.size));
                        std::memcpy(lin.data(), fastmem_base_ + relayout_cpu_va, lin.size());
                        if (rl.is_bgra) {
                            for (size_t k = 0; k + 3 < lin.size(); k += 4) std::swap(lin[k], lin[k + 2]);
                        }
                        std::vector<uint8_t> tiled(lin.size(), 0);
                        gpu::SwizzleBlockLinear(tiled.data(), lin.data(),
                                                static_cast<uint32_t>(rl.pitch / 4u), rl.height, 4u, 16u);
                        std::memcpy(fastmem_base_ + relayout_cpu_va, tiled.data(), tiled.size());
                        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), relayout_cpu_va, tiled.size());
                    }
                }
                if (is_map && need_gmmu_map && map_gpu_va != 0 && map_cpu_va != 0 &&
                    map_cpu_va < memory::kFastmemSize && map_size != 0) {
                    AddGpuMap({map_gpu_va, map_cpu_va, map_size}, true);
                    static uint32_t s_426_logs = 0;
                    if (s_426_logs < 6u) {
                        ++s_426_logs;
                        platform::Log("ipc: [TIPC] nx2:gsv 426 decoder img=%u mapped %s at 0x%llx -> cpu=0x%llx (+0x%llx)",
                                      id, map_is_alias ? "alias" : "primary",
                                      static_cast<unsigned long long>(map_gpu_va),
                                      static_cast<unsigned long long>(map_cpu_va),
                                      static_cast<unsigned long long>(map_size));
                    }
                }
                if (!found) { // 429 / 1211 images (native image pools)
                    pthread_mutex_lock(&vdec_img_mtx_);
                    for (const auto& img : native_imgs_) {
                        if (img.id == id) {
                            uint64_t addr = 0;
                            if (is_map) {
                                for (const auto& m : native_mems_) {
                                    if (m.id == img.mem_id) { addr = m.addr != 0 ? (m.addr + img.offset) : 0ull; break; }
                                }
                            }
                            const auto nl = calc_native_img_layout(img.pref, 1u);
                            fill_desc(addr, img.offset, nl.size > 0 ? nl.size : img.size, img.pref[2]);
                            // Non-decoder native images return image_offset in words[2..3], desc[8]=1, desc[10]=0.
                            words[2] = static_cast<uint32_t>(img.offset);
                            words[3] = static_cast<uint32_t>(img.offset >> 32);
                            words[4 + 1] = img.pref[1];
                            words[4 + 4] = nl.bh_log2;
                            words[4 + 5] = static_cast<uint32_t>(nl.pitch / 64ull);
                            words[4 + 8] = 1u;
                            words[4 + 10] = 0u;
                            static uint32_t s_gsv_nimg_logs = 0u;
                            if (++s_gsv_nimg_logs <= 16u) {
                                platform::Log("ipc: nx2:gsv %u native_img id=%u mem=%u addr=0x%llx off=0x%llx sz=0x%llx dims=0x%x bh=%u pitch64=%u",
                                              tipc_cmd, id, img.mem_id,
                                              static_cast<unsigned long long>(addr),
                                              static_cast<unsigned long long>(img.offset),
                                              static_cast<unsigned long long>(nl.size > 0 ? nl.size : img.size),
                                              img.pref[2], nl.bh_log2, static_cast<uint32_t>(nl.pitch / 64ull));
                            }
                            break;
                        }
                    }
                    pthread_mutex_unlock(&vdec_img_mtx_);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, words, 37);
                return kResultSuccess;
            }
            if (tipc_cmd == 427 || tipc_cmd == 912 || tipc_cmd == 112) {
                // 427 UnmapNativeImage(handle, as, addr, last), 912 DestroyDecoderImage(id), 112 DestroyNativeMemory(id)
                const uint32_t id = tipc_args[0];
                const uint64_t unmap_va =
                    (tipc_cmd == 427) ? (static_cast<uint64_t>(tipc_args[2]) | (static_cast<uint64_t>(tipc_args[3]) << 32)) : 0ull;
                std::vector<std::pair<uint64_t, uint64_t>> unmaps;
                auto drop_all = [&](DecoderImgEntry& img) {
                    img.gpu_maps = 0;
                    img.primary_mapped = false;
                    const uint32_t acnt = static_cast<uint32_t>(img.alias_gpu_vas.size());
                    for (uint64_t ava : img.alias_gpu_vas) {
                        unmaps.emplace_back(ava, img.size);
                    }
                    img.alias_gpu_vas.clear();
                    if (acnt > 0u) {
                        active_decoder_aliases_ = (acnt >= active_decoder_aliases_) ? 0u : (active_decoder_aliases_ - acnt);
                        if (active_decoder_aliases_ == 0u) next_decoder_alias_va_ = 0xB000000000ull;
                    }
                    if (img.mapped_here) {
                        img.mapped_here = false;
                        for (const auto& m : native_mems_) {
                            if (m.id == img.mem_id && m.addr != 0) {
                                unmaps.emplace_back(m.addr + img.offset, img.size);
                                break;
                            }
                        }
                    }
                };
                pthread_mutex_lock(&vdec_img_mtx_);
                if (tipc_cmd == 427) {
                    for (auto& img : decoder_imgs_) {
                        if (img.id == id && img.gpu_maps > 0u) {
                            --img.gpu_maps;
                            auto ait = std::find(img.alias_gpu_vas.begin(), img.alias_gpu_vas.end(), unmap_va);
                            if (ait != img.alias_gpu_vas.end()) {
                                img.alias_gpu_vas.erase(ait);
                                if (active_decoder_aliases_ > 0u && --active_decoder_aliases_ == 0u) {
                                    next_decoder_alias_va_ = 0xB000000000ull;
                                }
                                unmaps.emplace_back(unmap_va, img.size);
                            } else if (img.primary_mapped) {
                                uint64_t cpu_addr = 0;
                                for (const auto& m : native_mems_) {
                                    if (m.id == img.mem_id && m.addr != 0) { cpu_addr = m.addr + img.offset; break; }
                                }
                                if (unmap_va == 0 || unmap_va == cpu_addr) {
                                    img.primary_mapped = false;
                                    if (img.gpu_maps > 0u && img.mapped_here && cpu_addr != 0) {
                                        img.mapped_here = false;
                                        unmaps.emplace_back(cpu_addr, img.size);
                                    }
                                }
                            }
                            if (img.gpu_maps == 0u) {
                                drop_all(img);
                            }
                            break;
                        }
                    }
                } else if (tipc_cmd == 912) {
                    for (auto it = decoder_imgs_.begin(); it != decoder_imgs_.end(); ++it) {
                        if (it->id == id) {
                            drop_all(*it);
                            decoder_imgs_.erase(it);
                            break;
                        }
                    }
                } else { // 112 DestroyNativeMemory
                    for (auto& img : decoder_imgs_) {
                        if (img.mem_id == id && (img.mapped_here || !img.alias_gpu_vas.empty())) {
                            drop_all(img);
                        }
                    }
                    for (auto it = native_mems_.begin(); it != native_mems_.end(); ++it) {
                        if (it->id == id) { native_mems_.erase(it); break; }
                    }
                }
                pthread_mutex_unlock(&vdec_img_mtx_);
                for (const auto& u : unmaps) {
                    if (u.first != 0 && u.second != 0) {
                        AddGpuMap({u.first, 0ull, u.second, 0u, 0ull}, true);
                    }
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 429 || tipc_cmd == 1211 ||
                tipc_cmd == 311 || tipc_cmd == 321 || tipc_cmd == 615 || tipc_cmd == 811 || tipc_cmd == 1611) {
                const uint32_t count = tipc_args[16] ? tipc_args[16] : 1u;
                const uint32_t mem_id = tipc_args[17];
                const uint64_t img_sz = calc_native_img_size(tipc_args);
                const uint32_t id = next_nvmap_handle_;
                next_nvmap_handle_ += count;
                pthread_mutex_lock(&vdec_img_mtx_);
                for (uint32_t i = 0; i < count; ++i) {
                    NativeImgEntry e{};
                    e.id = id + i;
                    e.mem_id = mem_id;
                    e.offset = img_sz * static_cast<uint64_t>(i);
                    e.size = img_sz;
                    std::memcpy(e.pref, tipc_args, sizeof(e.pref));
                    native_imgs_.push_back(e);
                }
                pthread_mutex_unlock(&vdec_img_mtx_);
                platform::Log("ipc: [TIPC] nx2:gsv %u native images %u..%u dims=0x%x size=0x%llx mem=%u",
                              tipc_cmd, id, id + count - 1u, tipc_args[2], static_cast<unsigned long long>(img_sz), mem_id);
                WriteTipcResponse(tls, msg_type, 0, 0, &id, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 901 || tipc_cmd == 903 || tipc_cmd == 1001 || tipc_cmd == 1003 ||
                tipc_cmd == 1111 || tipc_cmd == 430 || tipc_cmd == 314 || tipc_cmd == 315) {
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            platform::Log("ipc: [TIPC] svc=nx2:gsv(0x%x) cmd=%u args=[0x%x 0x%x] -> OK",
                          session_handle, tipc_cmd, tipc_args[0], tipc_args[1]);
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteTipcResponse(tls, msg_type, 0, 0, zero, 4);
            return kResultSuccess;
        }
        if (svc == ServiceKind::Nx2Video) {
            if (tipc_cmd != 109 && tipc_cmd != 213 && tipc_cmd != 311 && tipc_cmd != 314 && tipc_cmd != 400) {
                platform::Log("ipc: [TIPC] svc=%s(0x%x) cmd=%u args=[0x%x 0x%x 0x%x 0x%x]",
                              handle_name_[slot], session_handle, tipc_cmd,
                              tipc_args[0], tipc_args[1], tipc_args[2], tipc_args[3]);
            }
            if (tipc_cmd == 1 && std::strcmp(handle_name_[slot], "nx2:vdecsvc") != 0) { // CreateVideoDecoderService -> copy handle to sub-session
                const uint32_t h = AllocHandle(ServiceKind::Nx2Video);
                uint32_t sp = kVdecSyncptBase;
                if (h != 0) {
                    handle_is_domain_[h - 0x10000u] = false;
                    std::memcpy(handle_name_[h - 0x10000u], "nx2:vdecsvc", 12);
                    auto sess = GetOrCreateVdecSession(h);
                    sp = sess->syncpt;
                    pthread_mutex_lock(&sess->ready_mtx);
                    sess->ready_running = false;
                    const uint32_t old_ev = sess->event_handle.load(std::memory_order_acquire);
                    if (old_ev != 0u && clear_event_fn_) clear_event_fn_(signal_event_ctx_, old_ev);
                    pthread_mutex_unlock(&sess->ready_mtx);
                    pthread_mutex_lock(&vdec_wait_mtx_);
                    std::fill(std::begin(sess->waiters), std::end(sess->waiters), VdecSession::VdecWaiter{});
                    pthread_mutex_unlock(&vdec_wait_mtx_);
                    const uint32_t cur_sp = __atomic_load_n(&syncpoints_[sp], __ATOMIC_ACQUIRE);
                    sess->engine.ResetSession(cur_sp);
                }
                platform::Log("ipc: [TIPC] %s cmd=1 CreateVideoDecoderService -> 0x%x (syncpt=%u)", handle_name_[slot], h, sp);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, h);
                return kResultSuccess;
            }
            auto sess = GetOrCreateVdecSession(session_handle);
            const uint32_t sp = sess->syncpt;
            if (tipc_cmd == 3) { // GetEvent -> submission-ready event copy handle
                pthread_mutex_lock(&sess->ready_mtx);
                uint32_t ev = sess->event_handle.load(std::memory_order_acquire);
                if (ev == 0u) {
                    ev = next_event_handle_++;
                    sess->event_handle.store(ev, std::memory_order_release);
                }
                if (sess->ready_running && signal_event_fn_) {
                    signal_event_fn_(signal_event_ctx_, ev);
                }
                pthread_mutex_unlock(&sess->ready_mtx);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, ev);
                return kResultSuccess;
            }
            if (tipc_cmd == 6) { // Start
                pthread_mutex_lock(&sess->ready_mtx);
                sess->ready_running = true;
                pthread_mutex_unlock(&sess->ready_mtx);
                sess->engine.Start();
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 101) { // Configure(A/X: codec MIME or raw H.264 Annex-B SPS/PPS, u32 w, u32 h, u32 rate, u32)
                char codec[64]{};
                const uint8_t* cfg_ptr = nullptr;
                size_t cfg_sz = 0;
                uint64_t baddr = 0, bsz = 0;
                if ((tipc_buf_a0(&baddr, &bsz) || tipc_buf_x0(&baddr, &bsz)) &&
                    fastmem_base_ != nullptr && baddr >= 0x100000ull && baddr < 0x3F80000000ull && bsz <= 65536ull) {
                    const uint8_t* raw_b = fastmem_base_ + baddr;
                    const size_t raw_n = static_cast<size_t>(bsz);
                    const size_t n = raw_n < 63u ? raw_n : 63u;
                    std::memcpy(codec, raw_b, n);
                    codec[n] = '\0';
                    if (codec[0] == '\0') {
                        // Scan raw buffer for MIME substring if preceded by a NUL byte
                        const char* raw = reinterpret_cast<const char*>(raw_b);
                        static const char* kMimes[] = {"video/av01", "video/av1", "video/vp9", "video/vp8", "video/avc", "video/hevc"};
                        for (const char* m : kMimes) {
                            const size_t ml = std::strlen(m);
                            for (size_t k = 0; k + ml <= raw_n; ++k) {
                                if (std::memcmp(raw + k, m, ml) == 0) {
                                    std::memcpy(codec, m, ml + 1u);
                                    break;
                                }
                            }
                            if (codec[0] != '\0') break;
                        }
                    }
                    // Detect raw H.264 Annex-B SPS/PPS parameter sets passed directly in Configure buffer.
                    if (codec[0] == '\0') {
                        const bool sc3 = (raw_n >= 4u && raw_b[0] == 0 && raw_b[1] == 0 && raw_b[2] == 1 &&
                                          (raw_b[3] & 0x80u) == 0 && (raw_b[3] & 0x1Fu) >= 1u && (raw_b[3] & 0x1Fu) <= 23u);
                        const bool sc4 = (raw_n >= 5u && raw_b[0] == 0 && raw_b[1] == 0 && raw_b[2] == 0 && raw_b[3] == 1 &&
                                          (raw_b[4] & 0x80u) == 0 && (raw_b[4] & 0x1Fu) >= 1u && (raw_b[4] & 0x1Fu) <= 23u);
                        if (sc3 || sc4) {
                            std::strcpy(codec, "video/avc");
                            cfg_ptr = raw_b;
                            cfg_sz = raw_n;
                        }
                    }
                }
                pthread_mutex_lock(&sess->ready_mtx);
                sess->ready_running = false;
                const uint32_t old_ev = sess->event_handle.load(std::memory_order_acquire);
                if (old_ev != 0u && clear_event_fn_) clear_event_fn_(signal_event_ctx_, old_ev);
                pthread_mutex_unlock(&sess->ready_mtx);
                pthread_mutex_lock(&vdec_wait_mtx_);
                std::fill(std::begin(sess->waiters), std::end(sess->waiters), VdecSession::VdecWaiter{});
                pthread_mutex_unlock(&vdec_wait_mtx_);
                const uint32_t cur_sp = __atomic_load_n(&syncpoints_[sp], __ATOMIC_ACQUIRE);
                sess->engine.Configure(codec, tipc_args[0], tipc_args[1], cur_sp, cfg_ptr, cfg_sz);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 311 || tipc_cmd == 314) { // RegisterBuffer / ReleaseBuffer -> NativeSyncHandle
                const uint32_t img_id = tipc_args[0];
                const bool is_rel = (tipc_cmd == 314);
                const uint32_t rel_sp = is_rel ? ~tipc_args[2] : 0u;
                const uint32_t rel_val = is_rel ? tipc_args[4] : 0u;
                const uint32_t val = sess->engine.RegisterOrReleaseBuffer(
                    img_id, is_rel, present_count_, is_rel, rel_sp, rel_val);
                static uint32_t s_vbuf_logs = 0;
                if (s_vbuf_logs < 8u) {
                    ++s_vbuf_logs;
                    platform::Log("ipc: [TIPC] nx2:vdec(0x%x) cmd=%u img=%u -> syncpt=%u val=%u (cur=%u)",
                                  session_handle, tipc_cmd, img_id, sp, val, sess->engine.CompletedSyncpt());
                }
                const uint32_t out[4] = {~sp, 0u, val, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 4);
                return kResultSuccess;
            }
            if (tipc_cmd == 212) { // UnregisterBuffer
                sess->engine.UnregisterBuffer(tipc_args[0]);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 109 || tipc_cmd == 400) { // SubmitInput / SubmitInputWithInfo
                const uint64_t pts = static_cast<uint64_t>(tipc_args[0]) | (static_cast<uint64_t>(tipc_args[1]) << 32);
                const bool eos = (tipc_args[2] & 0xFFu) != 0;
                uint64_t baddr = 0, bsz = 0;
                const uint8_t* pkt_ptr = nullptr;
                size_t pkt_sz = 0;
                if (tipc_buf_a0(&baddr, &bsz) && fastmem_base_ != nullptr &&
                    baddr >= 0x100000ull && baddr < 0x3F80000000ull && bsz <= 0x4000000ull) {
                    pkt_ptr = fastmem_base_ + baddr;
                    pkt_sz = static_cast<size_t>(bsz);
                }
                uint64_t sub_id = 0;
                if (!sess->engine.SubmitInput(pkt_ptr, pkt_sz, pts, eos, &sub_id)) {
                    // Input queue full: return ResultDecoderBusy (0x1c266f) so client waits on ready event.
                    WriteTipcResponse(tls, msg_type, 0x1c266fu, 0, nullptr, 0);
                    return kResultSuccess;
                }
                if (sub_id <= 4u || eos) {
                    platform::Log("ipc: [TIPC] nx2:vdec(0x%x) cmd=%u submit #%llu bytes=%zu pts=%llu eos=%u syncpt=%u/%u",
                                  session_handle, tipc_cmd, static_cast<unsigned long long>(sub_id), pkt_sz,
                                  static_cast<unsigned long long>(pts), eos ? 1u : 0u,
                                  sess->engine.CompletedSyncpt(), sess->engine.HandedSyncpt());
                }
                const uint32_t out[2] = {static_cast<uint32_t>(sub_id), static_cast<uint32_t>(sub_id >> 32)};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 213) { // GetOutputInfo -> 16 words or 0x1c286f if empty
                video::VdecOutputInfo o{};
                if (!sess->engine.GetOutputInfo(&o, present_count_)) {
                    WriteTipcResponse(tls, msg_type, 0x1c286fu, 0, nullptr, 0);
                    return kResultSuccess;
                }
                const uint64_t pts_ns = o.pts_us * 1000ull;
                const uint32_t out[16] = {
                    o.image, o.width, o.height, o.width, o.height, 0u,
                    static_cast<uint32_t>(pts_ns), static_cast<uint32_t>(pts_ns >> 32),
                    o.end ? 1u : 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 16);
                return kResultSuccess;
            }
            if (tipc_cmd == 8 || tipc_cmd == 207 || tipc_cmd == 115) { // Flush / Stop / Finalize
                if (tipc_cmd == 8) {
                    sess->engine.Flush();
                } else {
                    // Stop (207) and Finalize (115) must disarm & clear the submission-ready event
                    // before returning so guest teardown never wakes ClearSystemEvent on a destroyed event.
                    pthread_mutex_lock(&sess->ready_mtx);
                    sess->ready_running = false;
                    const uint32_t vev = sess->event_handle.load(std::memory_order_acquire);
                    if (vev != 0u && clear_event_fn_) clear_event_fn_(signal_event_ctx_, vev);
                    pthread_mutex_unlock(&sess->ready_mtx);
                    if (tipc_cmd == 207) {
                        sess->engine.Stop();
                    } else {
                        sess->engine.Finalize();
                    }
                }
                platform::Log("ipc: [TIPC] nx2:vdec(0x%x) cmd=%u (%s) decoded=%llu syncpt=%u/%u",
                              session_handle, tipc_cmd,
                              tipc_cmd == 8 ? "Flush" : (tipc_cmd == 207 ? "Stop" : "Finalize"),
                              static_cast<unsigned long long>(sess->engine.DecodedFrames()),
                              sess->engine.CompletedSyncpt(), sess->engine.HandedSyncpt());
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            // Initialize (200/201/202/210) or any other command -> OK
            WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
            return kResultSuccess;
        }
        if (svc == ServiceKind::Nx2Syncpt) {
            if (tipc_cmd != 103 && tipc_cmd != 201 && tipc_cmd != 202) {
                platform::Log("ipc: [TIPC] svc=nx2:syncpt(0x%x) cmd=%u args=[0x%x 0x%x]",
                              session_handle, tipc_cmd, tipc_args[0], tipc_args[1]);
            }
            auto syncpt_event_for = [&](uint32_t slot_id) -> uint32_t {
                const uint32_t idx = slot_id & 31u;
                if (nx2_syncpt_events_[idx] == 0) nx2_syncpt_events_[idx] = next_event_handle_++;
                return nx2_syncpt_events_[idx];
            };
            if (tipc_cmd == 0) {
                WriteTipcResponse(tls, msg_type, 0, 0, tipc_args, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 1) { // GetCount -> 32
                const uint32_t out[1] = {32u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 22) { // GetSlotEvent -> copy handle event
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, syncpt_event_for(tipc_args[0]));
                return kResultSuccess;
            }
            if (tipc_cmd == 103) { // QueryCounter(~syncpt) -> (u64 value, u8 valid)
                const uint32_t sp = (~tipc_args[0]) % kMaxSyncpoints;
                const uint32_t val = __atomic_load_n(&syncpoints_[sp], __ATOMIC_ACQUIRE);
                if (IsGpuSyncpt(sp) && val < __atomic_load_n(&submitted_gpu_syncpt_[sp], __ATOMIC_ACQUIRE)) {
                    syncpt1_poll_req_.store(true, std::memory_order_release);
                    pthread_mutex_lock(&gpu_mtx_);
                    pthread_cond_signal(&gpu_cv_);
                    pthread_mutex_unlock(&gpu_mtx_);
                }
                const uint32_t out[3] = {val, 0u, 1u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 3);
                return kResultSuccess;
            }
            if (tipc_cmd == 201) { // RequestSlotEvent(slot, ~syncpt, u64 value, mode)
                const uint32_t slot_id = tipc_args[0];
                const uint32_t widx_clr = slot_id & 31u;
                const uint32_t ev = syncpt_event_for(slot_id);
                const uint32_t sp = (~tipc_args[1]) % kMaxSyncpoints;
                const uint32_t target = tipc_args[2];
                // Disarm any stale waiter previously attached to this slot across all syncpoint
                // backends before clearing and re-arming ev, preventing cross-syncpt spurious wakes.
                pthread_mutex_lock(&vdec_sessions_mtx_);
                pthread_mutex_lock(&vdec_wait_mtx_);
                for (const auto& kv : vdec_sessions_) {
                    if (kv.second) {
                        kv.second->waiters[widx_clr].active = false;
                        kv.second->waiters[widx_clr].val = 0u;
                        kv.second->waiters[widx_clr].ev = 0u;
                    }
                }
                pthread_mutex_unlock(&vdec_wait_mtx_);
                pthread_mutex_unlock(&vdec_sessions_mtx_);
                pthread_mutex_lock(&gpu_mtx_);
                if (syncpt1_waiters_[widx_clr].active) {
                    syncpt1_waiters_[widx_clr].active = false;
                    if (active_syncpt1_waiters_ > 0u) --active_syncpt1_waiters_;
                }
                pthread_mutex_unlock(&gpu_mtx_);
                pthread_mutex_lock(&vi2_pace_mtx_);
                if (vi2_rel_waiters_[widx_clr].active) {
                    vi2_rel_waiters_[widx_clr].active = false;
                    if (active_vi2_rel_waiters_ > 0u) --active_vi2_rel_waiters_;
                }
                pthread_mutex_unlock(&vi2_pace_mtx_);
                if (clear_event_fn_) clear_event_fn_(signal_event_ctx_, ev);
                if (sp >= kVdecSyncptBase && sp < kVdecSyncptBase + kVdecSyncptCount) {
                    std::shared_ptr<VdecSession> vsess;
                    pthread_mutex_lock(&vdec_sessions_mtx_);
                    for (const auto& kv : vdec_sessions_) {
                        if (kv.second && kv.second->syncpt == sp) { vsess = kv.second; break; }
                    }
                    pthread_mutex_unlock(&vdec_sessions_mtx_);
                    pthread_mutex_lock(&vdec_wait_mtx_);
                    const uint32_t cur_v = __atomic_load_n(&syncpoints_[sp], __ATOMIC_ACQUIRE);
                    const bool reached = (cur_v >= target) || !vsess;
                    if (!reached) {
                        vsess->waiters[slot_id & 31u] = {true, target, ev};
                    }
                    pthread_mutex_unlock(&vdec_wait_mtx_);
                    if (!reached && vsess) {
                        vsess->engine.NotifySyncptWaiter();
                    }
                    if (reached && signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                } else if (IsGpuSyncpt(sp)) {
                    const uint32_t cur_sp = __atomic_load_n(&syncpoints_[sp], __ATOMIC_ACQUIRE);
                    const uint32_t sub_sp = __atomic_load_n(&submitted_gpu_syncpt_[sp], __ATOMIC_ACQUIRE);
                    if (cur_sp >= target || target > sub_sp) {
                        if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                    } else {
                        const uint32_t widx = slot_id & 31u;
                        pthread_mutex_lock(&gpu_mtx_);
                        const uint32_t recheck = __atomic_load_n(&syncpoints_[sp], __ATOMIC_ACQUIRE);
                        if (recheck >= target) {
                            pthread_mutex_unlock(&gpu_mtx_);
                            if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                        } else {
                            if (!syncpt1_waiters_[widx].active) ++active_syncpt1_waiters_;
                            syncpt1_waiters_[widx] = {true, sp, target, ev};
                            if (!gpu_wait_mask_.fetch_or(1u << sp, std::memory_order_relaxed))
                                gpu_wait_armed_ns_.store(platform::NowNs(), std::memory_order_relaxed);
                            sync_trace::Record(
                                sync_trace::Kind::WaitArmed, gpu_present_submitted_, 0ull,
                                submit_seq_counter_, 0u, widx,
                                sync_trace::PackSpScope(static_cast<uint8_t>(sp), 1u, 0u, 0u),
                                target, recheck, ev, 0u);
                            pthread_cond_signal(&gpu_cv_);
                            pthread_mutex_unlock(&gpu_mtx_);
                        }
                    }
                } else if (sp == kVi2ReleaseSyncpt) {
                    vi2_rel_wait_seen_.store(true, std::memory_order_release);
                    const uint32_t cur_rel = __atomic_load_n(&syncpoints_[kVi2ReleaseSyncpt], __ATOMIC_ACQUIRE);
                    const uint32_t issued = vi2_rel_issued_.load(std::memory_order_acquire);
                    if (cur_rel >= target || target > issued || vsync_stop_.load(std::memory_order_acquire)) {
                        if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                    } else {
                        vi2_rel_wait_seen_.store(true, std::memory_order_release);
                        const uint32_t widx = slot_id & 31u;
                        pthread_mutex_lock(&vi2_pace_mtx_);
                        const uint32_t recheck = __atomic_load_n(&syncpoints_[kVi2ReleaseSyncpt], __ATOMIC_ACQUIRE);
                        if (recheck >= target || vsync_stop_.load(std::memory_order_acquire)) {
                            pthread_mutex_unlock(&vi2_pace_mtx_);
                            if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                        } else {
                            if (!vi2_rel_waiters_[widx].active) ++active_vi2_rel_waiters_;
                            vi2_rel_waiters_[widx] = {true, target, ev};
                            pthread_mutex_unlock(&vi2_pace_mtx_);
                        }
                    }
                } else {
                    if (syncpoints_[sp] < target) {
                        syncpoints_[sp] = target;
                        MirrorSyncptValue(sp, target);
                    }
                    if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 202) { // CancelSlotEvent: nn::syncpt ALWAYS waits on the slot event after cancel!
                const uint32_t slot_id = tipc_args[0];
                const uint32_t widx = slot_id & 31u;
                pthread_mutex_lock(&vdec_sessions_mtx_);
                pthread_mutex_lock(&vdec_wait_mtx_);
                for (const auto& kv : vdec_sessions_) {
                    if (kv.second) {
                        kv.second->waiters[widx].active = false;
                        kv.second->waiters[widx].val = 0u;
                        kv.second->waiters[widx].ev = 0u;
                    }
                }
                pthread_mutex_unlock(&vdec_wait_mtx_);
                pthread_mutex_unlock(&vdec_sessions_mtx_);
                pthread_mutex_lock(&gpu_mtx_);
                if (syncpt1_waiters_[widx].active) {
                    syncpt1_waiters_[widx].active = false;
                    if (active_syncpt1_waiters_ > 0u) --active_syncpt1_waiters_;
                }
                pthread_mutex_unlock(&gpu_mtx_);
                pthread_mutex_lock(&vi2_pace_mtx_);
                if (vi2_rel_waiters_[widx].active) {
                    vi2_rel_waiters_[widx].active = false;
                    if (active_vi2_rel_waiters_ > 0u) --active_vi2_rel_waiters_;
                }
                pthread_mutex_unlock(&vi2_pace_mtx_);
                const uint32_t ev = syncpt_event_for(slot_id);
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteTipcResponse(tls, msg_type, 0, 0, zero, 4);
            return kResultSuccess;
        }
        if (svc == ServiceKind::Nx2Gpu) {
            if (ipc_calls_ > 150 && tipc_cmd != 101 && tipc_cmd != 102 &&
                !(tipc_cmd >= 211 && tipc_cmd <= 216)) {
                platform::Log("ipc: [TIPC] svc=nx2:gpu(0x%x) cmd=%u args=[0x%x 0x%x]",
                              session_handle, tipc_cmd, tipc_args[0], tipc_args[1]);
            }
            auto gpu_event_for = [&](uint32_t id) -> uint32_t {
                const uint32_t idx = id & 31u;
                if (nx2_gpu_events_[idx] == 0) nx2_gpu_events_[idx] = next_event_handle_++;
                return nx2_gpu_events_[idx];
            };
            constexpr uint64_t kGpuVaStart = 0x8000000ull;
            constexpr uint64_t kGpuVaSize = 0xC000000000ull - kGpuVaStart;
            if (tipc_cmd == 0) { WriteTipcResponse(tls, msg_type, 0, 0, tipc_args, 2); return kResultSuccess; }
            if (tipc_cmd == 11) { const uint32_t out[2] = {0u, 31u}; WriteTipcResponse(tls, msg_type, 0, 0, out, 2); return kResultSuccess; }
            if (tipc_cmd == 12) {
                const uint32_t ev = gpu_event_for(tipc_args[0]);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, ev);
                return kResultSuccess;
            }
            if (tipc_cmd == 21) { // Start(id) -> signal completion event immediately!
                const uint32_t ev = gpu_event_for(tipc_args[0]);
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 22) { // OpenSubSession -> copy handle to nx2:gpu
                const uint32_t h = AllocHandle(ServiceKind::Nx2Gpu);
                if (h != 0) {
                    handle_is_domain_[h - 0x10000u] = false;
                    std::memcpy(handle_name_[h - 0x10000u], "nx2:gpu:sub", 12);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, h);
                return kResultSuccess;
            }
            if (tipc_cmd == 33 || tipc_cmd == 41) {
                const uint32_t out[1] = {1u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 201) { // GetUserPartition
                const uint32_t out[4] = {static_cast<uint32_t>(kGpuVaStart), static_cast<uint32_t>(kGpuVaStart >> 32),
                                         static_cast<uint32_t>(kGpuVaSize), static_cast<uint32_t>(kGpuVaSize >> 32)};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 4);
                return kResultSuccess;
            }
            if (tipc_cmd == 202) { // GetGsvPartition (empty: min=~0, max=0)
                const uint32_t out[4] = {~0u, ~0u, 0u, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 4);
                return kResultSuccess;
            }
            if (tipc_cmd == 203) { // GetVmUserRanges -> u32 count=1, pad=0, GsvGpuVaRange[4] {first, last}
                constexpr uint64_t kGpuVaLast = 0xC000000000ull - 1ull;
                const uint32_t out[18] = {
                    1u, 0u,
                    static_cast<uint32_t>(kGpuVaStart), static_cast<uint32_t>(kGpuVaStart >> 32),
                    static_cast<uint32_t>(kGpuVaLast), static_cast<uint32_t>(kGpuVaLast >> 32),
                    0u, 0u, 0u, 0u,
                    0u, 0u, 0u, 0u,
                    0u, 0u, 0u, 0u,
                };
                WriteTipcResponse(tls, msg_type, 0, 0, out, 18);
                return kResultSuccess;
            }
            if (tipc_cmd == 101) { // SubRegisterMemory(start u64, last u64) -> returns u32 GpuMemoryHandle
                const uint64_t start = static_cast<uint64_t>(tipc_args[0]) | (static_cast<uint64_t>(tipc_args[1]) << 32);
                const uint64_t last = static_cast<uint64_t>(tipc_args[2]) | (static_cast<uint64_t>(tipc_args[3]) << 32);
                const uint64_t sz = (last > start) ? (last - start + 1ull) : 0ull;
                const uint32_t h = next_nvmap_handle_++;
                if (sz > 0) {
                    AddGpuReg(h, start, sz);
                    AddGpuMap({start, start, sz, h, 0ull}, true);
                    if (sz == 0x2000ull) {
                        AddSemRegion(start);
                        if (sem_region_count_ <= 16 || (sem_region_count_ % 256u) == 0u) {
                            platform::Log("nx2:gpu: registered 2-page semaphore region #%zu at 0x%llx (regs=%zu maps=%zu)",
                                          sem_region_count_, static_cast<unsigned long long>(start),
                                          gpu_reg_count_, gpu_map_count_.load(std::memory_order_relaxed));
                        }
                    }
                }
                const uint32_t out[1] = {h};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 102) { // SubDestroyMemory(handle, slot)
                const uint32_t h = tipc_args[0];
                pthread_mutex_unlock(&ipc_mtx_);
                DrainGpuThread();
                pthread_mutex_lock(&ipc_mtx_);
                GpuMemReg removed{};
                if (RemoveGpuReg(h, &removed) && removed.size > 0ull) {
                    const size_t mc = gpu_map_count_.load(std::memory_order_acquire);
                    std::vector<std::pair<uint64_t, uint64_t>> tombs;
                    for (size_t i = 0; i < mc; ++i) {
                        const auto& om = gpu_maps_[i];
                        if (om.handle == h && om.cpu_va != 0ull && om.size > 0ull &&
                            gpu_map_overlapped_[i].load(std::memory_order_relaxed) == 0u) {
                            bool dup = false;
                            for (const auto& t : tombs) {
                                if (t.first == om.gpu_va && t.second == om.size) { dup = true; break; }
                            }
                            if (!dup && tombs.size() < 256u) {
                                tombs.push_back({om.gpu_va, om.size});
                            }
                        }
                    }
                    for (const auto& t : tombs) {
                        AddGpuMap({t.first, 0ull, t.second, 0u, 0ull}, false);
                    }
                    if (!tombs.empty()) {
                        gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                    }
                    if (removed.size == 0x2000ull) {
                        RemoveSemRegion(removed.cpu_va);
                    }
                }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, gpu_event_for(tipc_args[1]));
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 211) { // SubSubmitJob(map): a=args[1..2], b=args[3..4], handle=args[5], ofs=args[6..7], slot=args[15]
                const uint64_t gpu_first = static_cast<uint64_t>(tipc_args[1]) | (static_cast<uint64_t>(tipc_args[2]) << 32);
                const uint64_t gpu_last = static_cast<uint64_t>(tipc_args[3]) | (static_cast<uint64_t>(tipc_args[4]) << 32);
                const uint32_t h = tipc_args[5];
                const uint64_t ofs = static_cast<uint64_t>(tipc_args[6]) | (static_cast<uint64_t>(tipc_args[7]) << 32);
                if (gpu_last > gpu_first) {
                    const uint64_t sz = gpu_last - gpu_first + 1ull;
                    if (const GpuMemReg* reg = FindGpuReg(h)) {
                        const uint8_t kind = static_cast<uint8_t>(tipc_args[10] & 0xFFu);
                        const uint32_t mflags = tipc_args[0];
                        static std::atomic<uint32_t> s_sub211_logs{0};
                        if (s_sub211_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                            platform::Log("nx2:gpu: SubMap211 gva=0x%llx sz=0x%llx a0=0x%x a8=0x%x a9=0x%x a10=0x%x a11=0x%x a12=0x%x a13=0x%x a14=0x%x",
                                          static_cast<unsigned long long>(gpu_first),
                                          static_cast<unsigned long long>(sz),
                                          tipc_args[0], tipc_args[8], tipc_args[9], tipc_args[10],
                                          tipc_args[11], tipc_args[12], tipc_args[13], tipc_args[14]);
                        }
                        AddGpuMap({gpu_first, reg->cpu_va + ofs, sz, h, ofs, 0u, mflags, 0u, kind}, true);
                    }
                }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, gpu_event_for(tipc_args[15]));
                const uint32_t out_kind = tipc_args[10] & 0xFFu;
                WriteTipcResponse(tls, msg_type, 0, 0, &out_kind, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 212) { // SubModifyKind: kind = tipc_args[5], slot = tipc_args[8]
                const uint32_t kind = tipc_args[5] & 0xFFu;
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, gpu_event_for(tipc_args[8]));
                WriteTipcResponse(tls, msg_type, 0, 0, &kind, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 213) { // SubUnmapJob: words 3-4 first GPU VA, 5-6 last GPU VA, slot = word 8 (tipc_args[6])
                const uint64_t gpu_first = static_cast<uint64_t>(tipc_args[1]) | (static_cast<uint64_t>(tipc_args[2]) << 32);
                const uint64_t gpu_last = static_cast<uint64_t>(tipc_args[3]) | (static_cast<uint64_t>(tipc_args[4]) << 32);
                pthread_mutex_unlock(&ipc_mtx_);
                DrainGpuThread();
                pthread_mutex_lock(&ipc_mtx_);
                if (gpu_last > gpu_first) {
                    AddGpuMap({gpu_first, 0ull, gpu_last - gpu_first + 1ull, 0u, 0ull}, true);
                }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, gpu_event_for(tipc_args[6]));
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 214) { // SubCreateGpuOnlyRegion: slot = cmd_buf[11] = tipc_args[9]
                const uint64_t r_first = static_cast<uint64_t>(tipc_args[1]) | (static_cast<uint64_t>(tipc_args[2]) << 32);
                const uint64_t r_last = static_cast<uint64_t>(tipc_args[3]) | (static_cast<uint64_t>(tipc_args[4]) << 32);
                if (r_last > r_first && r_first >= 0x100000ull) {
                    const size_t cnt = gpu_only_region_count_.load(std::memory_order_relaxed);
                    if (cnt < kMaxGpuOnlyRegions) {
                        gpu_only_regions_[cnt] = {r_first, r_last + 1ull};
                        gpu_only_region_count_.store(cnt + 1u, std::memory_order_release);
                        gpu_tlb_epoch_.fetch_add(1u, std::memory_order_release);
                    }
                }
                static std::atomic<uint32_t> s_sub214_logs{0};
                if (s_sub214_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                    platform::Log("nx2:gpu: SubCreateGpuOnlyRegion a0=0x%x first=0x%llx last=0x%llx a5=0x%x a6=0x%x a7=0x%x a8=0x%x",
                                  tipc_args[0], static_cast<unsigned long long>(r_first),
                                  static_cast<unsigned long long>(r_last),
                                  tipc_args[5], tipc_args[6], tipc_args[7], tipc_args[8]);
                }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, gpu_event_for(tipc_args[9]));
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 215) { // SubDestroySparseRegion: words 3-6 inclusive range, slot = word 8 (tipc_args[6])
                const uint64_t gpu_first = static_cast<uint64_t>(tipc_args[1]) | (static_cast<uint64_t>(tipc_args[2]) << 32);
                const uint64_t gpu_last = static_cast<uint64_t>(tipc_args[3]) | (static_cast<uint64_t>(tipc_args[4]) << 32);
                pthread_mutex_unlock(&ipc_mtx_);
                DrainGpuThread();
                pthread_mutex_lock(&ipc_mtx_);
                if (gpu_last > gpu_first) {
                    AddGpuMap({gpu_first, 0ull, gpu_last - gpu_first + 1ull, 0u, 0ull}, true);
                }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, gpu_event_for(tipc_args[6]));
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 216) { // SubSparseMap (ExecuteSparseMapRequests)
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t a_start = dw + num_x * 2u;
                const uint32_t b_start = a_start + num_a * 3u;
                uint64_t a_addr = 0, a_sz = 0, b_addr = 0, b_sz = 0;
                if (num_a > 0) {
                    const uint32_t w0 = tls[a_start], w1 = tls[a_start + 1], w2 = tls[a_start + 2];
                    a_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    b_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                const uint64_t count = (a_addr != 0 && a_sz >= 40) ? (a_sz / 40ull) : 0ull;
                bool changed_any_map = false;
                uint64_t unmap_run_va = 0;
                uint64_t unmap_run_sz = 0;
                auto flush_unmap_run = [&]() {
                    if (unmap_run_sz > 0ull) {
                        AddGpuMap({unmap_run_va, 0ull, unmap_run_sz, 0u, 0ull}, false);
                        changed_any_map = true;
                        unmap_run_va = 0;
                        unmap_run_sz = 0;
                    }
                };
                for (uint64_t i = 0; i < count; ++i) {
                    const uint8_t* req = fastmem_base_ + a_addr + i * 40ull;
                    const uint8_t kind = req[0x13];
                    if (b_addr != 0 && i < b_sz) fastmem_base_[b_addr + i] = kind;
                    uint64_t gpu_va = 0, rsz = 0, ofs = 0;
                    uint32_t mh = 0;
                    std::memcpy(&gpu_va, req + 0x00, 8);
                    std::memcpy(&rsz, req + 0x08, 8);
                    std::memcpy(&mh, req + 0x18, 4);
                    std::memcpy(&ofs, req + 0x20, 8);
                    if (rsz == 0ull) continue;
                    if (mh != 0u) {
                        flush_unmap_run();
                        if (const GpuMemReg* reg = FindGpuReg(mh)) {
                            AddGpuMap({gpu_va, reg->cpu_va + ofs, rsz, mh, ofs, 0u, 0u, 0u, kind}, false);
                            changed_any_map = true;
                        }
                    } else {
                        if (unmap_run_sz > 0ull && gpu_va == unmap_run_va + unmap_run_sz) {
                            unmap_run_sz += rsz;
                        } else {
                            flush_unmap_run();
                            unmap_run_va = gpu_va;
                            unmap_run_sz = rsz;
                        }
                    }
                }
                flush_unmap_run();
                if (changed_any_map) {
                    gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, gpu_event_for(tls[14]));
                const uint32_t out[2] = {static_cast<uint32_t>(count & 0xFFFFFFFFu),
                                         static_cast<uint32_t>(count >> 32)};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 2);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteTipcResponse(tls, msg_type, 0, 0, zero, 4);
            return kResultSuccess;
        }
        if (svc == ServiceKind::Nx2Vi2) {
            if (tipc_cmd < kVi2CmdStatsCap) {
                vi2_cmd_counts_[tipc_cmd].fetch_add(1u, std::memory_order_relaxed);
            } else {
                vi2_cmd_other_count_.fetch_add(1u, std::memory_order_relaxed);
            }
            const bool is_always_quiet_vi2 =
                (tipc_cmd == 21 || tipc_cmd == 53 || tipc_cmd == 103 || tipc_cmd == 104 ||
                 tipc_cmd == 105 || tipc_cmd == 106 || tipc_cmd == 212 ||
                 tipc_cmd == 228 || tipc_cmd == 229);
            bool log_vi2 = !is_always_quiet_vi2;
            if (tipc_cmd == 107) log_vi2 = (vi2_log_107_++ < 16u);
            else if (tipc_cmd == 301) log_vi2 = (vi2_log_301_++ < 16u);
            else if (tipc_cmd == 354) log_vi2 = (vi2_log_354_++ < 16u);
            if (log_vi2) {
                platform::Log("ipc: [TIPC] svc=nx2:vi2(0x%x) cmd=%u args=[0x%x 0x%x]",
                              session_handle, tipc_cmd, tipc_args[0], tipc_args[1]);
            }
            auto post_vi2_notif = [&](uint32_t idx) {
                if (idx < 1024u) {
                    pthread_mutex_lock(&vi2_pace_mtx_);
                    vi2_notif_bits_[idx >> 5] |= (1u << (idx & 31u));
                    pthread_mutex_unlock(&vi2_pace_mtx_);
                    const uint32_t nev = nx2_vi2_notif_ev_.load(std::memory_order_acquire);
                    if (nev != 0u && signal_event_fn_) {
                        signal_event_fn_(signal_event_ctx_, nev);
                    }
                }
            };
            if (tipc_cmd == 0) { WriteTipcResponse(tls, msg_type, 0, 0, tipc_args, 2); return kResultSuccess; }
            if (tipc_cmd == 1) { const uint32_t out[1] = {255u}; WriteTipcResponse(tls, msg_type, 0, 0, out, 1); return kResultSuccess; }
            if (tipc_cmd == 3 || tipc_cmd == 5) { const uint32_t out[1] = {7u}; WriteTipcResponse(tls, msg_type, 0, 0, out, 1); return kResultSuccess; }
            if (tipc_cmd == 53) { // GetRecordedTimestamps(B buf, u32 recorder, u64 checkpoints, u64 max_count)
                const uint32_t recorder = tipc_args[0];
                const uint64_t checkpoints =
                    (static_cast<uint64_t>(tipc_args[1]) | (static_cast<uint64_t>(tipc_args[2]) << 32)) & 0x1Full;
                const uint64_t max_count =
                    static_cast<uint64_t>(tipc_args[3]) | (static_cast<uint64_t>(tipc_args[4]) << 32);
                if (recorder >= 15u || !vi2_recorded_valid_[recorder]) {
                    const uint32_t out[3] = {0u, 0u, 1u};
                    WriteTipcResponse(tls, msg_type, 0, 0, out, 3);
                    return kResultSuccess;
                }
                const uint64_t nbits = static_cast<uint64_t>(__builtin_popcountll(checkpoints));
                const uint64_t count = nbits < max_count ? nbits : max_count;
                uint64_t ticks[5]{};
                const uint64_t ts = vi2_recorded_ticks_[recorder];
                for (uint64_t i = 0; i < count && i < 5u; ++i) ticks[i] = ts;
                uint64_t baddr = 0, bsz = 0;
                uint64_t written = 0;
                if (count > 0u && tipc_buf_b0(&baddr, &bsz) && fastmem_base_ != nullptr &&
                    baddr >= 0x100000ull && baddr + bsz <= memory::kFastmemSize) {
                    const uint64_t want = (count < 5u ? count : 5u) * sizeof(uint64_t);
                    written = want < bsz ? want : bsz;
                    std::memcpy(fastmem_base_ + baddr, ticks, static_cast<size_t>(written));
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), baddr, static_cast<size_t>(written));
                }
                const uint32_t out[3] = {static_cast<uint32_t>(written), static_cast<uint32_t>(written >> 32), 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 3);
                return kResultSuccess;
            }
            if (tipc_cmd == 21) { // CollectNotifications -> rb[0] (128 bytes = 1024-bit notification bitmap)
                uint32_t bits_copy[32]{};
                pthread_mutex_lock(&vi2_pace_mtx_);
                std::memcpy(bits_copy, vi2_notif_bits_, sizeof(bits_copy));
                std::memset(vi2_notif_bits_, 0, sizeof(vi2_notif_bits_));
                pthread_mutex_unlock(&vi2_pace_mtx_);
                uint64_t baddr = 0, bsz = 0;
                if (tipc_buf_b0(&baddr, &bsz) && fastmem_base_ != nullptr && baddr >= 0x100000ull &&
                    baddr + bsz <= memory::kFastmemSize) {
                    const size_t n = bsz < sizeof(bits_copy) ? static_cast<size_t>(bsz) : sizeof(bits_copy);
                    std::memcpy(fastmem_base_ + baddr, bits_copy, n);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), baddr, n);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 101) { // OpenDisplay(u64 name, u32 notif_idx)
                const uint64_t dname = static_cast<uint64_t>(tipc_args[0]) | (static_cast<uint64_t>(tipc_args[1]) << 32);
                const uint32_t nidx = tipc_args[2];
                bool updated = false;
                for (auto& d : vi2_displays_) {
                    if (d.name == dname) { d.notif_idx = nidx; updated = true; break; }
                }
                if (!updated) vi2_displays_.push_back({dname, nidx});
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 102) { // CloseDisplay(u64 name) -> post display close notification
                const uint64_t dname = static_cast<uint64_t>(tipc_args[0]) | (static_cast<uint64_t>(tipc_args[1]) << 32);
                for (auto it = vi2_displays_.begin(); it != vi2_displays_.end(); ++it) {
                    if (it->name == dname) {
                        post_vi2_notif(it->notif_idx);
                        vi2_displays_.erase(it);
                        break;
                    }
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 103) { const uint32_t out[2] = {60u, 0u}; WriteTipcResponse(tls, msg_type, 0, 0, out, 2); return kResultSuccess; }
            if (tipc_cmd == 201) { // CreateLayer(u64 token, u32 destroy_notif, u32 avail_notif)
                const uint64_t tok = static_cast<uint64_t>(tipc_args[0]) | (static_cast<uint64_t>(tipc_args[1]) << 32);
                const uint32_t d_notif = tipc_args[2];
                const uint32_t a_notif = tipc_args[3];
                pthread_mutex_lock(&vi2_pace_mtx_);
                bool updated = false;
                for (auto& l : vi2_layers_) {
                    if (l.token == tok) {
                        l.destroy_notif = d_notif;
                        l.avail_notif = a_notif;
                        l.held_slots = 0ull;
                        updated = true;
                        break;
                    }
                }
                if (!updated) vi2_layers_.push_back({tok, d_notif, a_notif, 0ull});
                pthread_mutex_unlock(&vi2_pace_mtx_);
                post_vi2_notif(a_notif);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 202) { // CloseLayer(u64 token) -> post layer destroy notification
                const uint64_t tok = static_cast<uint64_t>(tipc_args[0]) | (static_cast<uint64_t>(tipc_args[1]) << 32);
                uint32_t d_notif = 0xFFFFFFFFu;
                uint32_t max_erased_rel = 0;
                pthread_mutex_lock(&vi2_pace_mtx_);
                for (auto it = vi2_pending_flips_.begin(); it != vi2_pending_flips_.end(); ) {
                    if (it->layer_token == tok) {
                        if (it->rel_val > max_erased_rel) max_erased_rel = it->rel_val;
                        it = vi2_pending_flips_.erase(it);
                    } else ++it;
                }
                for (auto it = vi2_layers_.begin(); it != vi2_layers_.end(); ++it) {
                    if (it->token == tok) {
                        d_notif = it->destroy_notif;
                        vi2_layers_.erase(it);
                        break;
                    }
                }
                pthread_mutex_unlock(&vi2_pace_mtx_);
                if (max_erased_rel != 0u) AdvanceVi2ReleaseSyncpt(max_erased_rel);
                if (d_notif < 1024u) post_vi2_notif(d_notif);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            // QueryDisplayHdrStatus: SDR, peak 300 nits (Switch 2 HDR calibration default; paper white 200 = ceil(peak / 1.5)).
            if (tipc_cmd == 104) { const uint32_t out[3] = {1u, 0u, 300u}; WriteTipcResponse(tls, msg_type, 0, 0, out, 3); return kResultSuccess; }
            if (tipc_cmd == 105) { const uint32_t out[1] = {200u}; WriteTipcResponse(tls, msg_type, 0, 0, out, 1); return kResultSuccess; }
            if (tipc_cmd == 106) { const uint32_t out[2] = {4u, 0u}; WriteTipcResponse(tls, msg_type, 0, 0, out, 2); return kResultSuccess; }
            if (tipc_cmd == 212) {
                const uint64_t cur_vt = vsync_ticks_.load(std::memory_order_acquire);
                uint32_t due_rel = 0;
                pthread_mutex_lock(&vi2_pace_mtx_);
                while (!vi2_pending_flips_.empty() && vi2_pending_flips_.front().target_vt <= cur_vt) {
                    const auto f = vi2_pending_flips_.front();
                    vi2_pending_flips_.pop_front();
                    if (f.rel_val > due_rel) due_rel = f.rel_val;
                }
                pthread_mutex_unlock(&vi2_pace_mtx_);
                if (due_rel != 0u) AdvanceVi2ReleaseSyncpt(due_rel);
                const uint32_t out[2] = {0x7FFFu, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 228 || tipc_cmd == 229) {
                const uint64_t request_ns = tipc_cmd == 229 ? platform::NowNs() : 0;
                uint64_t seq = 0;
                uint64_t snap_guest_ticks = 0;
                uint64_t avail_mask = 0x7FFFull;
                uint32_t paced_rel_val = 0u;
                const uint64_t layer_tok = static_cast<uint64_t>(tipc_args[0]) | (static_cast<uint64_t>(tipc_args[1]) << 32);
                const uint32_t req_slot = tipc_args[2] & 0x3Fu;
                if (tipc_cmd == 228) {
                    uint32_t a_notif = 0xFFFFFFFFu;
                    uint32_t erased_rel = 0;
                    pthread_mutex_lock(&vi2_pace_mtx_);
                    for (auto it = vi2_pending_flips_.begin(); it != vi2_pending_flips_.end(); ) {
                        if (it->layer_token == layer_tok && it->slot == req_slot) {
                            if (it->rel_val > erased_rel) erased_rel = it->rel_val;
                            it = vi2_pending_flips_.erase(it);
                        } else ++it;
                    }
                    for (auto& l : vi2_layers_) {
                        if (l.token == layer_tok) {
                            l.held_slots &= ~(1ull << req_slot);
                            a_notif = l.avail_notif;
                            break;
                        }
                    }
                    pthread_mutex_unlock(&vi2_pace_mtx_);
                    if (erased_rel != 0u) AdvanceVi2ReleaseSyncpt(erased_rel);
                    if (a_notif < 1024u) post_vi2_notif(a_notif);
                }
                if (tipc_cmd == 229) ++present_count_;
                const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                if (hva != 0) UpdateHidSharedMemory(hva);
                if (tipc_cmd == 229 && stage1_ != nullptr && recorder_ != nullptr) {
                    EnsureGpuThreadStarted();
                    // Enqueue PresentClientBuffer under ipc_mtx_ -> gpu_mtx_ so next-frame GPFIFO submits
                    // from other threads can never slip ahead of this frame's present (F7), then release
                    // ipc_mtx_ before waiting on gpu_done_cv_ so audio/HID/RomFS/vsync never stall.
                    const uint64_t t_pe = platform::NowNs();
                    const uint64_t prev_ex = last_pres_exit_ns_.load(std::memory_order_relaxed);
                    if (prev_ex != 0 && t_pe >= prev_ex) {
                        last_guest_cpu_ns_.store(t_pe - prev_ex, std::memory_order_relaxed);
                    }
                    last_pres_enter_ns_.store(t_pe, std::memory_order_relaxed);
                    // Wait for previous present without holding ipc_mtx_ so audio/HID/RomFS/vsync never stall,
                    // then enqueue PresentClientBuffer under ipc_mtx_ -> gpu_mtx_ so no SubmitGpfifo from
                    // another thread can slip ahead of this frame's present (F7).
                    pthread_mutex_lock(&gpfifo_submit_mtx_);
                    pthread_mutex_lock(&gpu_mtx_);
                    while (!gpu_stop_ &&
                           (gpu_present_submitted_ >= gpu_present_done_ + 1u ||
                            gpu_drain_waiters_.load(std::memory_order_acquire) != 0u)) {
                        pthread_mutex_unlock(&gpfifo_submit_mtx_);
                        pthread_mutex_unlock(&ipc_mtx_);
                        pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                        pthread_mutex_unlock(&gpu_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                        pthread_mutex_lock(&gpfifo_submit_mtx_);
                        pthread_mutex_lock(&gpu_mtx_);
                    }
                    if (gpu_stop_) {
                        pthread_mutex_unlock(&gpu_mtx_);
                        pthread_mutex_unlock(&gpfifo_submit_mtx_);
                        const uint32_t rel_val = static_cast<uint32_t>(present_count_);
                        const bool emit_dep = g_ounce_tipc_move_handles.load(std::memory_order_relaxed);
                        const uint32_t sp = emit_dep ? kOunceVi2ReleaseSyncpt : kVi2ReleaseSyncpt;
                        __atomic_store_n(&syncpoints_[sp], rel_val, __ATOMIC_RELEASE);
                        MirrorSyncptValue(sp, rel_val);
                        const uint32_t out[6] = {0x7FFFu, 0u, emit_dep ? ~kOunceVi2ReleaseSyncpt : 0u,
                                                 emit_dep ? 1u : 0u, emit_dep ? rel_val : 0u, 0u};
                        WriteTipcResponse(tls, msg_type, 0, 0, out, 6);
                        return kResultSuccess;
                    }
                    const uint32_t w12 = tipc_args[10];
                    const uint32_t swap_interval = ((w12 >> 16) < 1u) ? 1u : (((w12 >> 16) > 4u) ? 4u : (w12 >> 16));
                    const uint32_t req_hz = ((w12 & 0xFFFFu) >= 30u && (w12 & 0xFFFFu) <= 240u) ? (w12 & 0xFFFFu) : 60u;
                    const uint32_t prev_sw = last_swap_interval_.exchange(swap_interval, std::memory_order_acq_rel);
                    if (w12 != last_swap_word_) {
                        last_swap_word_ = w12;
                        platform::Log("nx2:vi2: present #%llu swap_interval=%u at %u Hz (word12=0x%08x)",
                                      static_cast<unsigned long long>(present_count_), swap_interval, req_hz, w12);
                    }
                    const uint64_t cur_vt0 = vsync_ticks_.load(std::memory_order_acquire);
                    if (swap_interval < prev_sw && cur_vt0 > 0u) {
                        uint64_t max_q_vt = cur_vt0;
                        pthread_mutex_lock(&vi2_pace_mtx_);
                        for (size_t fi = 0; fi < vi2_pending_flips_.size(); ++fi) {
                            const uint64_t cap_vt = cur_vt0 + 1ull + static_cast<uint64_t>(fi);
                            if (vi2_pending_flips_[fi].target_vt > cap_vt) {
                                vi2_pending_flips_[fi].target_vt = cap_vt;
                            }
                            if (vi2_pending_flips_[fi].target_vt > max_q_vt) {
                                max_q_vt = vi2_pending_flips_[fi].target_vt;
                            }
                        }
                        pthread_mutex_unlock(&vi2_pace_mtx_);
                        if (pace_last_vsync_tick_ > max_q_vt) pace_last_vsync_tick_ = max_q_vt;
                        if (last_present_pace_vt_ > max_q_vt) last_present_pace_vt_ = max_q_vt;
                        pthread_mutex_lock(&vsync_mtx_);
                        pthread_cond_broadcast(&vsync_cv_);
                        pthread_mutex_unlock(&vsync_mtx_);
                    }
                    uint64_t target_vt = 0ull;
                    uint64_t pres_vt = 0ull;
                    if (req_hz == 60u && cur_vt0 > 0u) {
                        target_vt = (pace_last_vsync_tick_ != 0u)
                                        ? (pace_last_vsync_tick_ + static_cast<uint64_t>(swap_interval))
                                        : cur_vt0;
                        if (cur_vt0 > target_vt) target_vt = cur_vt0;
                        pres_vt = PresentationTick(presentation_vsync_, target_vt, last_present_pace_vt_, swap_interval);
                        last_present_pace_vt_ = pres_vt;
                    }
                    const uint64_t pres_rt_va = ResolveNativeImageGpuVa(tipc_args[3]);
                    const uint64_t t_pq = platform::NowNs();
                    last_pres_wait_ns_.store(t_pq - t_pe, std::memory_order_relaxed);
                    last_pres_queued_ns_.store(t_pq, std::memory_order_relaxed);
                    const uint64_t my_pres = ++gpu_present_submitted_;
                    GpuWorkItem item{};
                    item.is_present = true;
                    item.present_seq = present_count_;
                    seq = item.present_seq;
                    timeline::Open(seq);
                    timeline::Set(seq, timeline::Request, request_ns);
                    timeline::Set(seq, timeline::Enqueue, t_pq);
                    timeline::Set(seq, timeline::SwapWord, w12);
                    timeline::Set(seq, timeline::SwapInterval, swap_interval);
                    timeline::Set(seq, timeline::GuestHz, req_hz);
                    timeline::Set(seq, timeline::GpuWaitArmed, gpu_wait_armed_ns_.exchange(0, std::memory_order_relaxed));
                    timeline::Set(seq, timeline::GpuWaitMask, gpu_wait_mask_.exchange(0, std::memory_order_relaxed));
                    timeline::Set(seq, timeline::GpuMapCount, gpu_map_count_.load(std::memory_order_relaxed));
                    timeline::Set(seq, timeline::GpuMapEpoch, gpu_tlb_epoch_.load(std::memory_order_relaxed));
                    item.present_rt_va = pres_rt_va;
                    item.pace_vsync_tick = pres_vt;
                    item.present_shown_size = tipc_args[5];
                    item.present_flags = tipc_args[6];
                    if (dirty_pages_ptr_ != nullptr && dirty_idx_ptr_ != nullptr && dirty_ring_[0] != nullptr) {
                        const uint32_t cur_didx = dirty_idx_ptr_->load(std::memory_order_relaxed) & 3u;
                        item.dirty_table_idx = cur_didx;
                        const uint32_t next_didx = (cur_didx + 1u) & 3u;
                        dirty_idx_ptr_->store(next_didx, std::memory_order_relaxed);
                        dirty_pages_ptr_->store(dirty_ring_[next_didx], std::memory_order_release);
                    }
                    gpu_queue_.push_back(std::move(item));
                    pthread_cond_signal(&gpu_cv_);
                    pthread_mutex_unlock(&gpfifo_submit_mtx_);
                    pthread_mutex_unlock(&ipc_mtx_);
                    const uint32_t async_mode = (dbg_state_ != nullptr)
                                                    ? dbg_state_->flag_async_present.load(std::memory_order_relaxed)
                                                    : 0u;
                    // async_mode: 0 = safe sync (default: wait for my_pres to snapshot guest RAM before returning,
                    //                 preventing single-buffered UI UBO/texture and stall races on Frame N+1),
                    //             1 = fully async (no present backpressure, debug A/B only),
                    //             2 = 1-frame pipelined overlap (debug A/B only).
                    const uint64_t t_sn0 = platform::NowNs();
                    cpu_trace::Span wait_snapshot(cpu_trace::Work::WaitGuest);
                    if (async_mode == 0u) {
                        while (!gpu_stop_ && gpu_present_snapped_ < my_pres) {
                            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                        }
                    } else if (async_mode == 2u) {
                        while (!gpu_stop_ && gpu_present_snapped_ + 1u < my_pres) {
                            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                        }
                    }
                    const uint64_t t_sn1 = platform::NowNs();
                    wait_snapshot.Finish();
                    snap_guest_ticks = GuestNowTicks();
                    timeline::Set(seq, timeline::GuestWake, t_sn1);
                    last_pres_snap_ns_.store(t_sn1 - t_sn0, std::memory_order_relaxed);
                    pthread_mutex_unlock(&gpu_mtx_);
                    bool has_paced_layer = false;
                    if (!headless_fast_present_ && req_hz == 60u && target_vt > 0u &&
                        !g_ounce_tipc_move_handles.load(std::memory_order_relaxed)) {
                        pthread_mutex_lock(&vi2_pace_mtx_);
                        for (const auto& l : vi2_layers_) {
                            if (l.token == layer_tok) { has_paced_layer = true; break; }
                        }
                        pthread_mutex_unlock(&vi2_pace_mtx_);
                    }
                    if (has_paced_layer) {
                        // Real Switch 2 nx2:vi2 PresentClientBuffer returns immediately with all
                        // slots acquirable and a NativeSyncHandle release fence (kVi2ReleaseSyncpt)
                        // signaled by TickVsync() at target_vt. Engines that wait on window_acquire_sync
                        // inside swapBuffer_() (outside draw-time measurement) sleep cleanly on the
                        // release fence at 60 Hz; engines that ignore the release fence fall back to
                        // tight 1-frame VBlank pacing here once startup probing finishes.
                        // Only fall back to blocking inside PresentClientBuffer if the guest has
                        // repeatedly overflowed the 4-frame pending-flip queue without ever waiting
                        // on kVi2ReleaseSyncpt; slow boot frames must never lock a release-fence
                        // engine out of non-blocking present pacing.
                        const bool guest_uses_rel =
                            vi2_rel_wait_seen_.load(std::memory_order_acquire) || (vi2_rel_overflow_count_ < 4u);
                        if (guest_uses_rel) {
                            for (;;) {
                                uint64_t wait_vt = 0ull;
                                uint32_t due_rel = 0u;
                                const uint64_t cur_vt = vsync_ticks_.load(std::memory_order_acquire);
                                pthread_mutex_lock(&vi2_pace_mtx_);
                                while (!vi2_pending_flips_.empty() && vi2_pending_flips_.front().target_vt <= cur_vt) {
                                    const auto f = vi2_pending_flips_.front();
                                    vi2_pending_flips_.pop_front();
                                    if (f.rel_val > due_rel) due_rel = f.rel_val;
                                }
                                size_t layer_queued = 0;
                                uint64_t layer_front_vt = 0;
                                for (const auto& f : vi2_pending_flips_) {
                                    if (f.layer_token == layer_tok) {
                                        if (layer_queued == 0) layer_front_vt = f.target_vt;
                                        ++layer_queued;
                                    }
                                }
                                if (layer_queued >= 4u && !vsync_stop_.load(std::memory_order_acquire)) {
                                    if (!vi2_rel_wait_seen_.load(std::memory_order_acquire) &&
                                        vi2_rel_overflow_count_ < 4u) {
                                        ++vi2_rel_overflow_count_;
                                    }
                                    wait_vt = layer_front_vt;
                                    pthread_mutex_unlock(&vi2_pace_mtx_);
                                    if (due_rel != 0u) AdvanceVi2ReleaseSyncpt(due_rel);
                                    pthread_mutex_lock(&vsync_mtx_);
                                    while (!vsync_stop_.load(std::memory_order_acquire) &&
                                           vsync_ticks_.load(std::memory_order_acquire) < wait_vt) {
                                        pthread_cond_wait(&vsync_cv_, &vsync_mtx_);
                                    }
                                    pthread_mutex_unlock(&vsync_mtx_);
                                    continue;
                                }
                                paced_rel_val = ++vi2_rel_seq_;
                                vi2_rel_issued_.store(paced_rel_val, std::memory_order_release);
                                if (target_vt > cur_vt && !vsync_stop_.load(std::memory_order_acquire)) {
                                    vi2_pending_flips_.push_back({target_vt, layer_tok, req_slot, 0xFFFFFFFFu, paced_rel_val});
                                } else {
                                    if (paced_rel_val > due_rel) due_rel = paced_rel_val;
                                }
                                pthread_mutex_unlock(&vi2_pace_mtx_);
                                if (due_rel != 0u) AdvanceVi2ReleaseSyncpt(due_rel);
                                pace_last_vsync_tick_ = NextPaceVsyncTick(target_vt, cur_vt, swap_interval);
                                break;
                            }
                        } else {
                            uint64_t cur_vt = vsync_ticks_.load(std::memory_order_acquire);
                            if (cur_vt < target_vt) {
                                pthread_mutex_lock(&vsync_mtx_);
                                while (!vsync_stop_.load(std::memory_order_acquire) &&
                                       (cur_vt = vsync_ticks_.load(std::memory_order_acquire)) < target_vt) {
                                    pthread_cond_wait(&vsync_cv_, &vsync_mtx_);
                                }
                                pthread_mutex_unlock(&vsync_mtx_);
                            }
                            uint32_t due_rel = 0u;
                            pthread_mutex_lock(&vi2_pace_mtx_);
                            while (!vi2_pending_flips_.empty() && vi2_pending_flips_.front().target_vt <= cur_vt) {
                                const auto f = vi2_pending_flips_.front();
                                vi2_pending_flips_.pop_front();
                                if (f.rel_val > due_rel) due_rel = f.rel_val;
                            }
                            paced_rel_val = ++vi2_rel_seq_;
                            vi2_rel_issued_.store(paced_rel_val, std::memory_order_release);
                            if (paced_rel_val > due_rel) due_rel = paced_rel_val;
                            pthread_mutex_unlock(&vi2_pace_mtx_);
                            if (due_rel != 0u) AdvanceVi2ReleaseSyncpt(due_rel);
                            pace_last_vsync_tick_ = NextPaceVsyncTick(target_vt, cur_vt, swap_interval);
                        }
                    } else if (!headless_fast_present_) {
                        if (req_hz == 60u && target_vt > 0u) {
                            uint64_t cur_vt = vsync_ticks_.load(std::memory_order_acquire);
                            if (cur_vt < target_vt) {
                                pthread_mutex_lock(&vsync_mtx_);
                                while (!vsync_stop_.load(std::memory_order_acquire) &&
                                       (cur_vt = vsync_ticks_.load(std::memory_order_acquire)) < target_vt) {
                                    pthread_cond_wait(&vsync_cv_, &vsync_mtx_);
                                }
                                pthread_mutex_unlock(&vsync_mtx_);
                            }
                            pace_last_vsync_tick_ = NextPaceVsyncTick(target_vt, cur_vt, swap_interval);
                        } else {
                            const uint64_t interval_ns =
                                (req_hz == 60u && host_vblank_ns_ >= 16'000'000ull && host_vblank_ns_ <= 17'000'000ull)
                                    ? (host_vblank_ns_ * static_cast<uint64_t>(swap_interval))
                                    : ((1'000'000'000ull * static_cast<uint64_t>(swap_interval)) / req_hz);
                            const uint64_t now_p = platform::NowNs();
                            uint64_t deadline = (pace_last_deadline_ns_ != 0)
                                                    ? (pace_last_deadline_ns_ + interval_ns)
                                                    : now_p;
                            if (pace_last_deadline_ns_ == 0 || now_p > deadline + interval_ns) {
                                deadline = now_p;
                            }
                            pace_last_deadline_ns_ = deadline;
                            if (!vsync_stop_.load(std::memory_order_acquire) && now_p < deadline) {
                                const uint64_t rem_ns = deadline - now_p;
                                if (rem_ns > 150'000ull) {
#ifndef MARIACHII_HOST_BUILD
                                    sceKernelUsleep(static_cast<uint32_t>((rem_ns - 100'000ull) / 1000ull));
#else
                                    ::usleep(static_cast<useconds_t>((rem_ns - 100'000ull) / 1000ull));
#endif
                                }
                                while (platform::NowNs() < deadline) {
                                    _mm_pause();
                                }
                            }
                        }
                    }
                    const uint64_t t_ex = platform::NowNs();
                    timeline::Set(seq, timeline::PaceEnd, t_ex);
                    last_pres_pace_ns_.store(t_ex > t_sn1 ? (t_ex - t_sn1) : 0ull, std::memory_order_relaxed);
                    last_pres_exit_ns_.store(t_ex, std::memory_order_relaxed);
                    pthread_mutex_lock(&ipc_mtx_);
                } else if (present_count_ <= 10 || (present_count_ % 60) == 0) {
                    platform::Log("nx2:vi2: PresentClientBuffer #%llu (cmd=%u args=[0x%x 0x%x])",
                                  static_cast<unsigned long long>(present_count_), tipc_cmd, tipc_args[0], tipc_args[1]);
                }
                uint32_t rel_tok = 0u, rel_mode = 0u, rel_lo = 0u;
                if (tipc_cmd == 229) {
                    const uint32_t recorder = tipc_args[16] & 0xFu;
                    if (recorder != 0u && recorder <= 15u) {
                        vi2_recorded_ticks_[recorder - 1u] =
                            (snap_guest_ticks != 0ull) ? snap_guest_ticks : GuestNowTicks();
                        vi2_recorded_valid_[recorder - 1u] = true;
                    }
                    if (g_ounce_tipc_move_handles.load(std::memory_order_relaxed)) {
                        const uint32_t rel_val = static_cast<uint32_t>(present_count_);
                        __atomic_store_n(&syncpoints_[kOunceVi2ReleaseSyncpt], rel_val, __ATOMIC_RELEASE);
                        MirrorSyncptValue(kOunceVi2ReleaseSyncpt, rel_val);
                        rel_tok = ~kOunceVi2ReleaseSyncpt;
                        rel_mode = 1u;
                        rel_lo = rel_val;
                    } else if (paced_rel_val != 0u) {
                        // Double-buffered release fence at 60 Hz (swap_interval == 1): return the
                        // previous frame's scanout fence (N-1) so engines overlap Frame N+1 with
                        // Frame N's Vulkan record & GPU execution without queuing extra frames in
                        // the WSI swapchain during swap_interval >= 2 (30 Hz) intervals.
                        const uint32_t cur_sw = last_swap_interval_.load(std::memory_order_relaxed);
                        if (cur_sw == 1u) {
                            if (paced_rel_val > 1u) {
                                rel_tok = ~kVi2ReleaseSyncpt;
                                rel_mode = 0u;
                                rel_lo = paced_rel_val - 1u;
                            }
                        } else {
                            rel_tok = ~kVi2ReleaseSyncpt;
                            rel_mode = 0u;
                            rel_lo = paced_rel_val;
                        }
                    } else {
                        const uint32_t rel_val = static_cast<uint32_t>(present_count_);
                        AdvanceVi2ReleaseSyncpt(rel_val);
                    }
                }
                const uint32_t out[6] = {static_cast<uint32_t>(avail_mask),
                                         static_cast<uint32_t>(avail_mask >> 32),
                                         rel_tok, rel_mode, rel_lo, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 6);
                if (seq) timeline::Set(seq, timeline::GuestExit, platform::NowNs());
                return kResultSuccess;
            }
            auto vi2_event_for = [&](uint32_t idx) -> uint32_t {
                const uint32_t i = idx & 15u;
                uint32_t ev = nx2_vi2_events_[i].load(std::memory_order_relaxed);
                if (ev == 0) {
                    ev = next_event_handle_++;
                    nx2_vi2_events_[i].store(ev, std::memory_order_release);
                }
                return ev;
            };
            if (tipc_cmd == 11) {
                uint32_t nev = nx2_vi2_notif_ev_.load(std::memory_order_relaxed);
                if (nev == 0u) {
                    nev = next_event_handle_++;
                    nx2_vi2_notif_ev_.store(nev, std::memory_order_release);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, nev);
                return kResultSuccess;
            }
            if (tipc_cmd == 354) { // QueryDisplayRefreshRate -> bit 0 = 60 Hz, bit 63 = VRR (0)
                const uint32_t out[2] = {1u, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 355) { // QueryDisplayBufferMaxResolution -> level 2 (in 0..3)
                const uint32_t out[2] = {2u, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 356) { // QueryDisplayModeCapability -> {60Hz, SDR, 60Hz}
                const uint32_t out[6] = {1u, 0u, 1u, 0u, 1u, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 6);
                return kResultSuccess;
            }
            if (tipc_cmd == 31 || tipc_cmd == 32) { // AcquireNativeEvent / DuplicateNativeEvent
                uint32_t idx = tipc_args[0];
                if (tipc_cmd == 32 && ((tls[1] >> 31) & 1u)) {
                    const uint32_t sh = tls[2];
                    const uint32_t off = 3u + ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu) + ((sh & 1u) ? 2u : 0u);
                    idx = tls[off];
                }
                const uint32_t ev = vi2_event_for(idx);
                nx2_vi2_vsync_mask_.fetch_or(1u << (idx & 15u), std::memory_order_release);
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, ev);
                return kResultSuccess;
            }
            if (tipc_cmd == 261) { // BindVsync(display_name u64, slot u32)
                const uint32_t slot_idx = tipc_args[2] & 15u;
                const uint32_t ev = vi2_event_for(slot_idx);
                nx2_vi2_vsync_mask_.fetch_or(1u << slot_idx, std::memory_order_release);
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd >= 262 && tipc_cmd <= 272) {
                const uint32_t slot_idx = tipc_args[2] & 15u;
                nx2_vi2_vsync_mask_.fetch_and(~(1u << slot_idx), std::memory_order_release);
                if ((tipc_cmd & 1u) != 0) {
                    const uint32_t ev = vi2_event_for(slot_idx);
                    if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteTipcResponse(tls, msg_type, 0, 0, zero, 4);
            return kResultSuccess;
        }
        if (std::strcmp(handle_name_[slot], "nx2:gpu_time") == 0) {
            if (tipc_cmd == 0) { // Handshake: echo 64-bit token
                WriteTipcResponse(tls, msg_type, 0, 0, tipc_args, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 11) { // QueryApplicationGpuTimeSpan -> ResultNotSupported (HIPC=11, desc=1)
                WriteTipcResponse(tls, msg_type, kResultHipcNotSupported, 0, nullptr, 0);
                return kResultSuccess;
            }
        }
        if (std::strcmp(handle_name_[slot], "nx2:chat") == 0) {
            // nn::chat::gsv (gsv 1202): cmd 1 returns a u32 id (<= 0x3ff); cmd 11(id) returns an event handle
            // that NX2 applications attach as a system event at boot.
            if (tipc_cmd == 1) {
                const uint32_t id[1] = {0};
                WriteTipcResponse(tls, msg_type, 0, 0, id, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 11) {
                uint32_t& ev = nx2_chat_events_[tipc_args[0] & 7u];
                if (ev == 0) ev = next_event_handle_++;
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, ev);
                return kResultSuccess;
            }
            if (tipc_cmd == 103) { // OpenVirtualDisplay -> empty ResultSuccess
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
#ifndef MARIACHII_PUBLIC_BUILD
            const uint32_t num_move_handles = ((tls[1] >> 31) & 1u) ? ((tls[2] >> 5) & 0xFu) : 0u;
            platform::Log("ipc: [TIPC] svc=%s(0x%x) cmd=%u msg_type=%u tls1=0x%08x args=[0x%08x 0x%08x 0x%08x 0x%08x 0x%08x] h=%u/%u -> zero32",
                          handle_name_[slot], session_handle, tipc_cmd, msg_type, tls[1],
                          tipc_args[0], tipc_args[1], tipc_args[2], tipc_args[3], tipc_args[4],
                          num_copy_handles, num_move_handles);
#endif
            uint32_t zero[32]{};
            WriteTipcResponse(tls, msg_type, 0, 0, zero, 32);
            return kResultSuccess;
        }
        platform::Log("ipc: [TIPC] svc=%s(0x%x) cmd=%u -> stub OK", handle_name_[slot], session_handle, tipc_cmd);
        WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
        return kResultSuccess;
    }

    // CMIF Close (type 2)
    if (msg_type == 2u) {
        WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
        return kResultSessionClosed;
    }

    // CMIF Domain CloseVirtualHandle (CmifDomainInHeader.command == 2) carries NO "SFCI" magic.
    if (is_domain && (msg_type == 4u || msg_type == 6u)) {
        const uint32_t num_x = (tls[0] >> 16) & 0xFu;
        const uint32_t num_a = (tls[0] >> 20) & 0xFu;
        const uint32_t num_b = (tls[0] >> 24) & 0xFu;
        const uint32_t num_w = (tls[0] >> 28) & 0xFu;
        uint32_t dw = 2u;
        if ((tls[1] >> 31) & 1u) {
            const uint32_t sh = tls[dw++];
            if (sh & 1u) dw += 2u;
            dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
        }
        dw += num_x * 2u + (num_a + num_b + num_w) * 3u;
        dw = (dw + 3u) & ~3u;
        if (dw + 4u <= 64u && (tls[dw] & 0xFFu) == 2u) {
            const uint32_t close_id = tls[dw + 1u];
            const bool is_save_obj = (close_id < kMaxDomainObjs) &&
                                     (domain_objs_[close_id] == DomainObjKind::FspSaveFile ||
                                      domain_objs_[close_id] == DomainObjKind::FspSaveDir);
            if (auto it = am_applets_.find(close_id); it != am_applets_.end()) {
                if (it->second.keyboard) keyboard_.Close(it->second.keyboard);
                FreeEventHandle(it->second.state_changed_ev);
                FreeEventHandle(it->second.pop_out_ev);
                FreeEventHandle(it->second.pop_interactive_ev);
                FreeEventHandle(it->second.unknown170_ev);
                am_applets_.erase(it);
            }
            if (auto it = nifm_requests_.find(close_id); it != nifm_requests_.end()) {
                FreeEventHandle(it->second.ev0);
                FreeEventHandle(it->second.ev1);
                nifm_requests_.erase(it);
            }
            am_storages_.erase(close_id);
            if (close_id < kMaxDomainObjs && domain_objs_[close_id] == DomainObjKind::AudSmxStream) {
                pthread_mutex_lock(&audsmx_mtx_);
                auto it = audsmx_dom_to_id_.find(close_id);
                if (it != audsmx_dom_to_id_.end()) {
                    const uint32_t sid = it->second;
                    audsmx_dom_to_id_.erase(it);
                    auto sit = audsmx_streams_.find(sid);
                    if (sit != audsmx_streams_.end()) {
                        sit->second->open = false;
                        sit->second->engaged = false;
                        audsmx_streams_.erase(sit);
                    }
                }
                pthread_mutex_unlock(&audsmx_mtx_);
            }
            if (is_save_obj) {
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                if (save_fds_[close_id] >= 0) {
                    close(save_fds_[close_id]);
                    save_fds_[close_id] = -1;
                }
                save_dirs_.erase(close_id);
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
            }
            if (close_id < kMaxDomainObjs && close_id >= 2u) {
                domain_objs_[close_id] = DomainObjKind::Root;
                domain_romfs_[close_id] = nullptr;
                domain_obj_used_[close_id] = false;
                domain_save_roots_.erase(close_id);
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
            return kResultSuccess;
        }
    }

    uint32_t sfci_pos = 0;
    for (uint32_t w = 2; w < 48; ++w) {
        if (tls[w] == kSfciMagic) {
            sfci_pos = w;
            break;
        }
    }
    if (sfci_pos == 0) {
        if (msg_type != 6u) {
            platform::Log("ipc: [RAW] svc=%s(0x%x) type=%u hdr=[%08x %08x %08x %08x]",
                          handle_name_[slot], session_handle, msg_type, tls[0], tls[1], tls[2], tls[3]);
        }
        WriteCmifResponse(tls, is_aoc ? kResultHipcNotSupported : kResultSuccess, 0, nullptr, 0, is_domain);
        return kResultSuccess;
    }

    const uint32_t cmd_id = tls[sfci_pos + 2];
    const uint32_t* args = &tls[sfci_pos + 4];

    // CMIF Control (type 5 / 7): ConvertCurrentObjectToDomain, CloneCurrentObject, QueryPointerBufferSize
    if (msg_type == 5u || msg_type == 7u) {
        if (cmd_id == 0) { // ConvertCurrentObjectToDomain
            handle_is_domain_[slot] = true;
            const uint32_t out[2] = {1u, 0u};
            platform::Log("ipc: [CTRL] ConvertCurrentObjectToDomain(%s 0x%x) -> id=1", handle_name_[slot], session_handle);
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, false);
            return kResultSuccess;
        }
        if (cmd_id == 2 || cmd_id == 4) { // CloneCurrentObject / CloneCurrentObjectEx
            const uint32_t h = AllocHandle(svc);
            if (h != 0) {
                handle_is_domain_[h - 0x10000u] = handle_is_domain_[slot];
                std::memcpy(handle_name_[h - 0x10000u], handle_name_[slot], 16);
            }
            WriteCmifResponse(tls, h != 0 ? kResultSuccess : kResultInvalidHandle, h, nullptr, 0, false);
            return kResultSuccess;
        }
        if (cmd_id == 3) { // QueryPointerBufferSize
            const uint32_t out[2] = {0x500u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, false);
            return kResultSuccess;
        }
        WriteCmifResponse(tls, is_aoc ? kResultHipcNotSupported : kResultSuccess, 0, nullptr, 0, false);
        return kResultSuccess;
    }

    const uint32_t in_dom_obj_id = (is_domain && sfci_pos >= 4) ? tls[sfci_pos - 3] : 1u;
    const DomainObjKind dom_kind =
        (is_domain && in_dom_obj_id < kMaxDomainObjs) ? domain_objs_[in_dom_obj_id] : DomainObjKind::Root;

#ifndef MARIACHII_PUBLIC_BUILD
    if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::HleServiceHook)) {
        uint32_t hargs[4] = {
            (sfci_pos + 4u < 64u) ? args[0] : 0u,
            (sfci_pos + 5u < 64u) ? args[1] : 0u,
            (sfci_pos + 6u < 64u) ? args[2] : 0u,
            (sfci_pos + 7u < 64u) ? args[3] : 0u,
        };
        int32_t out_rc = 0;
        bool hot_ok = false;
        bool hot_handled = false;
        MARIACHII_HOT_CALL_GUARDED(
            hot::HotSlot::HleServiceHook, hot::HotHleOps, UINT32_MAX, on_service_call,
            hot_ok, hot_handled,
            handle_name_[slot], cmd_id, static_cast<uint32_t>(dom_kind), hargs, &out_rc);
        hot::GlobalHotConfig().RecordHleHookCall();
        if (hot_ok && hot_handled) {
            WriteCmifResponse(tls, static_cast<uint32_t>(out_rc), 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
    }
#endif

    auto alloc_dom_obj = [&](DomainObjKind kind) -> uint32_t {
        for (size_t step = 0; step < kMaxDomainObjs - 2u; ++step) {
            const uint32_t id = 2u + static_cast<uint32_t>((next_domain_obj_id_ - 2u + step) % (kMaxDomainObjs - 2u));
            if (!domain_obj_used_[id]) {
                domain_obj_used_[id] = true;
                domain_objs_[id] = kind;
                next_domain_obj_id_ = 2u + ((id - 1u) % static_cast<uint32_t>(kMaxDomainObjs - 2u));
                return id;
            }
        }
        return 0;
    };

    if (svc == ServiceKind::FspSrv &&
        !(dom_kind == DomainObjKind::FspRomFsStorage && cmd_id == 0 && vromfs_reads_ > 8) &&
        dom_kind != DomainObjKind::FspSaveFile) {
        static int s_fsp_log = 0;
        if (s_fsp_log < 120) {
            ++s_fsp_log;
            platform::Log("ipc: [FSP%s] obj=%u/%u cmd=%u args=[0x%x 0x%x]",
                          is_domain ? "/DOM" : "", in_dom_obj_id, static_cast<unsigned>(dom_kind),
                          cmd_id, args[0], args[1]);
        }
    }
    static int s_early_cmif = 0;
    static int s_late_cmif = 0;
    if (svc != ServiceKind::Sm && svc != ServiceKind::NvDrv && svc != ServiceKind::FspSrv &&
        svc != ServiceKind::AudRen && svc != ServiceKind::AudOut && svc != ServiceKind::Time &&
        !(svc == ServiceKind::Hid && cmd_id == 214) &&
        !(svc == ServiceKind::Am && dom_kind == DomainObjKind::AmCommonStateGetter && cmd_id == 1) &&
        ((ipc_calls_ <= 500 && s_early_cmif < 250) ||
         (ipc_calls_ > 500 && ipc_calls_ <= 4000) ||
         (ipc_calls_ > 4000 && s_late_cmif < 80))) {
        if (ipc_calls_ <= 500) ++s_early_cmif;
        else if (ipc_calls_ > 4000) ++s_late_cmif;
        platform::Log("ipc: [CMIF%s] svc=%s(0x%x obj=%u/%u) cmd=%u args=[0x%x 0x%x]",
                      is_domain ? "/DOM" : "", handle_name_[slot], session_handle,
                      in_dom_obj_id, static_cast<unsigned>(dom_kind), cmd_id, args[0], args[1]);
    }
    const uint32_t log_lvl = HOT_PARAM(hle_log_level);
    if (log_lvl >= 1u) {
        static std::atomic<uint64_t> s_hl2{0u}, s_hl3{0u}, s_hl4{0u};
        if ((ipc_calls_ % 2000u) == 1u) {
            platform::Log("ipc: [HOT_LOG L1] calls=%llu svc=%s cmd=%u",
                          static_cast<unsigned long long>(ipc_calls_), handle_name_[slot], cmd_id);
        }
        if (log_lvl >= 4u) {
            if ((s_hl4.fetch_add(1u, std::memory_order_relaxed) % 8u) == 0u) {
                platform::Log("ipc: [HOT_LOG L4] svc=%s(0x%x obj=%u/%u) cmd=%u args=[0x%x 0x%x]",
                              handle_name_[slot], session_handle, in_dom_obj_id,
                              static_cast<unsigned>(dom_kind), cmd_id, args[0], args[1]);
            }
        } else if (log_lvl >= 3u && (svc == ServiceKind::FspSrv || svc == ServiceKind::NvDrv)) {
            if ((s_hl3.fetch_add(1u, std::memory_order_relaxed) % 32u) == 0u) {
                platform::Log("ipc: [HOT_LOG L3] svc=%s obj=%u/%u cmd=%u args=[0x%x 0x%x]",
                              handle_name_[slot], in_dom_obj_id, static_cast<unsigned>(dom_kind),
                              cmd_id, args[0], args[1]);
            }
        } else if (log_lvl >= 2u && svc != ServiceKind::Hid) {
            if ((s_hl2.fetch_add(1u, std::memory_order_relaxed) % 64u) == 0u) {
                platform::Log("ipc: [HOT_LOG L2] svc=%s obj=%u cmd=%u args=[0x%x 0x%x]",
                              handle_name_[slot], in_dom_obj_id, cmd_id, args[0], args[1]);
            }
        }
    }

    if (svc == ServiceKind::Sm) {
        if (cmd_id == 0) {
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0);
            return kResultSuccess;
        }
        if (cmd_id == 1) {
            char svc_name[9]{};
            std::memcpy(svc_name, args, 8);
            ServiceKind target = ServiceKind::GenericStub;
            if (std::strcmp(svc_name, "vi:u") == 0 || std::strcmp(svc_name, "vi:s") == 0 ||
                std::strcmp(svc_name, "vi:m") == 0) {
                target = ServiceKind::Vi;
            } else if (std::strcmp(svc_name, "hid") == 0) {
                target = ServiceKind::Hid;
            } else if (std::strcmp(svc_name, "nvdrv") == 0 || std::strcmp(svc_name, "nvdrv:a") == 0 ||
                       std::strcmp(svc_name, "nvdrv:s") == 0 || std::strcmp(svc_name, "nvdrv:t") == 0) {
                target = ServiceKind::NvDrv;
            } else if (std::strcmp(svc_name, "fsp-srv") == 0) {
                target = ServiceKind::FspSrv;
            } else if (std::strcmp(svc_name, "appletOE") == 0 || std::strcmp(svc_name, "appletAE") == 0) {
                target = ServiceKind::Am;
            } else if (std::strncmp(svc_name, "time:", 5) == 0) {
                target = ServiceKind::Time;
            } else if (std::strcmp(svc_name, "set") == 0 || std::strcmp(svc_name, "set:sys") == 0) {
                target = ServiceKind::Set;
            } else if (std::strcmp(svc_name, "audout:u") == 0) {
                target = ServiceKind::AudOut;
            } else if (std::strcmp(svc_name, "apm") == 0 || std::strncmp(svc_name, "apm:", 4) == 0) {
                target = ServiceKind::Apm;
            } else if (std::strncmp(svc_name, "acc:", 4) == 0) {
                target = ServiceKind::Account;
            } else if (std::strncmp(svc_name, "pctl", 4) == 0) {
                target = ServiceKind::Pctl;
            } else if (std::strcmp(svc_name, "audren:u") == 0 || std::strcmp(svc_name, "aud:u") == 0) {
                target = ServiceKind::AudRen;
            } else if (std::strcmp(svc_name, "auddmg:u") == 0) {
                target = ServiceKind::AudDmg;
            } else if (std::strcmp(svc_name, "audsmx:u") == 0) {
                target = ServiceKind::AudSmx;
            } else if (std::strcmp(svc_name, "ldr:ro") == 0 || std::strcmp(svc_name, "ro:1") == 0) {
                target = ServiceKind::LdrRo;
            } else if (std::strcmp(svc_name, "pl:u") == 0 || std::strcmp(svc_name, "pl:s") == 0) {
                target = ServiceKind::Pl;
            } else if (std::strcmp(svc_name, "aoc:u") == 0) {
                target = ServiceKind::Aoc;
            } else if (std::strncmp(svc_name, "friend:", 7) == 0) {
                target = ServiceKind::Friend;
            } else if (std::strcmp(svc_name, "mm:u") == 0) {
                target = ServiceKind::Mm;
            }
            const uint32_t h = AllocHandle(target);
            if (h != 0) {
                handle_is_domain_[h - 0x10000u] = false;
                std::memcpy(handle_name_[h - 0x10000u], svc_name, 9);
                platform::Log("ipc: sm::GetService(\"%s\") -> handle 0x%x", svc_name, h);
                WriteCmifResponse(tls, kResultSuccess, h, nullptr, 0);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultNotFound, 0, nullptr, 0);
            return kResultSuccess;
        }
    } else if (svc == ServiceKind::Vi) {
        // Horizon Switch 1 VI stack: vi:{u,s,m} root -> IApplicationDisplayService ->
        // ISystemDisplayService / IManagerDisplayService / IHOSBinderDriver (IGraphicBufferProducer).
        auto reply_sub = [&](DomainObjKind dkind, const char* sname) {
            if (is_domain) {
                const uint32_t dom_id = alloc_dom_obj(dkind);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, dom_id);
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::Vi);
                if (sub_h != 0) {
                    handle_is_domain_[sub_h - 0x10000u] = false;
                    std::snprintf(handle_name_[sub_h - 0x10000u], 16, "%s", sname);
                }
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
        };
        auto write_native_window_parcel = [&](uint64_t dst_va, uint64_t dst_sz, int32_t binder_id) -> uint64_t {
            uint8_t parcel[0x3C]{};
            const uint32_t hdr[4] = {0x28u, 0x10u, 4u, 0x38u}; // ParcelHeader
            std::memcpy(parcel + 0x00, hdr, 16);
            const uint32_t magic = 2u, pid = 1u;
            const uint64_t bid = static_cast<uint64_t>(binder_id);
            std::memcpy(parcel + 0x10, &magic, 4);
            std::memcpy(parcel + 0x14, &pid, 4);
            std::memcpy(parcel + 0x18, &bid, 8);
            std::memcpy(parcel + 0x28, "dispdrv", 8);
            if (dst_va != 0 && dst_sz > 0 && fastmem_base_ != nullptr) {
                const size_t n = std::min<size_t>(static_cast<size_t>(dst_sz), sizeof(parcel));
                std::memcpy(fastmem_base_ + dst_va, parcel, n);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst_va, n);
            }
            return sizeof(parcel);
        };

        DomainObjKind vkind = DomainObjKind::Root;
        if (is_domain) {
            vkind = dom_kind;
        } else if (std::strcmp(handle_name_[slot], "vi:disp") == 0) {
            vkind = DomainObjKind::ViAppDisplay;
        } else if (std::strcmp(handle_name_[slot], "vi:sys") == 0) {
            vkind = DomainObjKind::ViSysDisplay;
        } else if (std::strcmp(handle_name_[slot], "vi:mgr") == 0) {
            vkind = DomainObjKind::ViMgrDisplay;
        } else if (std::strcmp(handle_name_[slot], "vi:binder") == 0) {
            vkind = DomainObjKind::ViBinder;
        }

        if (vkind == DomainObjKind::Root) {
            // vi:u cmd 0, vi:s cmd 1, vi:m cmd 2/3 -> GetDisplayService -> IApplicationDisplayService
            if (cmd_id == 0 || cmd_id == 1 || cmd_id == 2 || cmd_id == 3) {
                platform::Log("vi: %s::GetDisplayService(cmd=%u) -> IApplicationDisplayService",
                              handle_name_[slot], cmd_id);
                reply_sub(DomainObjKind::ViAppDisplay, "vi:disp");
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }

        if (vkind == DomainObjKind::ViAppDisplay) {
            if (cmd_id == 100 || cmd_id == 103) { // GetRelayService / GetIndirectDisplayTransactionService
                reply_sub(DomainObjKind::ViBinder, "vi:binder");
                return kResultSuccess;
            }
            if (cmd_id == 101) { // GetSystemDisplayService
                reply_sub(DomainObjKind::ViSysDisplay, "vi:sys");
                return kResultSuccess;
            }
            if (cmd_id == 102) { // GetManagerDisplayService
                reply_sub(DomainObjKind::ViMgrDisplay, "vi:mgr");
                return kResultSuccess;
            }
            if (cmd_id == 1000) { // ListDisplays
                uint64_t out_va = 0, out_sz = 0;
                uint64_t count = 0;
                if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && out_sz >= 0x60 && fastmem_base_) {
                    uint8_t info[0x60]{};
                    std::memcpy(info, "Default", 8);
                    info[0x40] = 1; // has_limited_layers
                    const uint64_t max_layers = 1, w = 1920, h = 1080;
                    std::memcpy(info + 0x48, &max_layers, 8);
                    std::memcpy(info + 0x50, &w, 8);
                    std::memcpy(info + 0x58, &h, 8);
                    std::memcpy(fastmem_base_ + out_va, info, sizeof(info));
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, sizeof(info));
                    count = 1;
                }
                const uint32_t out[2] = {static_cast<uint32_t>(count), 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 1010 || cmd_id == 1011) { // OpenDisplay / OpenDefaultDisplay -> display_id=1
                const uint32_t out[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 1102) { // GetDisplayResolution -> 1280x720 (s64, s64)
                const uint32_t out[4] = {1280u, 0u, 720u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 4, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2020) { // OpenLayer -> NativeWindow parcel + u64 size
                uint64_t out_va = 0, out_sz = 0;
                (void)GetCmifRecvBuffer(tls, 0, &out_va, &out_sz);
                const uint64_t psz = write_native_window_parcel(out_va, out_sz, 1);
                platform::Log("vi: OpenLayer -> binder_id=1 parcel=%llu bytes",
                              static_cast<unsigned long long>(psz));
                const uint32_t out[2] = {static_cast<uint32_t>(psz), 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2030) { // CreateStrayLayer -> (u64 layer_id=1, u64 size) + NativeWindow parcel
                uint64_t out_va = 0, out_sz = 0;
                (void)GetCmifRecvBuffer(tls, 0, &out_va, &out_sz);
                const uint64_t psz = write_native_window_parcel(out_va, out_sz, 1);
                platform::Log("vi: CreateStrayLayer -> layer_id=1 binder_id=1 parcel=%llu bytes",
                              static_cast<unsigned long long>(psz));
                const uint32_t out[4] = {1u, 0u, static_cast<uint32_t>(psz), 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 4, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2102) { // ConvertScalingMode
                static constexpr uint32_t kMap[5] = {3u, 0u, 1u, 2u, 4u};
                const uint32_t m = args[0] < 5u ? kMap[args[0]] : 1u;
                const uint32_t out[2] = {m, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2460) { // GetIndirectLayerImageRequiredMemoryInfo(s64 w, s64 h) -> (s64 sz, s64 align)
                const uint64_t w = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                const uint64_t h = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                const uint64_t sz = ((w * h * 4ull) + 0x1FFFFull) & ~0x1FFFFull;
                const uint32_t out[4] = {static_cast<uint32_t>(sz), static_cast<uint32_t>(sz >> 32), 0x1000u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 4, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 5202) { // GetDisplayVsyncEvent -> copy event handle (signaled at 60 Hz)
                uint32_t ev = vi_vsync_ev_.load(std::memory_order_relaxed);
                if (ev == 0u) {
                    ev = next_event_handle_++;
                    vi_vsync_ev_.store(ev, std::memory_order_release);
                }
                platform::Log("vi: GetDisplayVsyncEvent -> event=0x%x", ev);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, ev);
                return kResultSuccess;
            }
            const uint32_t zero[6]{};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 6, is_domain);
            return kResultSuccess;
        }

        if (vkind == DomainObjKind::ViSysDisplay || vkind == DomainObjKind::ViMgrDisplay) {
            if (cmd_id == 2010) { // CreateManagedLayer -> u64 layer_id=1
                const uint32_t out[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 1200) { const uint32_t out[2] = {0u, 0u}; WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain); return kResultSuccess; }
            if (cmd_id == 1202) { const uint32_t out[2] = {100u, 0u}; WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain); return kResultSuccess; }
            if (cmd_id == 1203) { const uint32_t out[2] = {1920u, 1080u}; WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain); return kResultSuccess; }
            if (cmd_id == 3000) { // ListDisplayModes
                uint64_t out_va = 0, out_sz = 0;
                uint64_t cnt = 0;
                if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && out_sz >= 16 && fastmem_base_) {
                    const uint32_t dm[4] = {1920u, 1080u, 0x42700000u, 0u}; // 1920x1080 @ 60.0f
                    std::memcpy(fastmem_base_ + out_va, dm, sizeof(dm));
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, sizeof(dm));
                    cnt = 1;
                }
                const uint32_t out[2] = {static_cast<uint32_t>(cnt), 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 3200) { // GetDisplayMode -> DisplayMode(16B)
                const uint32_t dm[4] = {1920u, 1080u, 0x42700000u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, dm, 4, is_domain);
                return kResultSuccess;
            }
            const uint32_t zero[4]{};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
            return kResultSuccess;
        }

        if (vkind == DomainObjKind::ViBinder) {
            if (cmd_id == 1) { // AdjustRefcount
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2) { // GetNativeHandle -> BufferQueue wait event
                if (vi_binder_ev_ == 0u) {
                    vi_binder_ev_ = next_event_handle_++;
                    if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, vi_binder_ev_);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, vi_binder_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 0 || cmd_id == 3) { // TransactParcel / TransactParcelAuto
                const uint32_t txn_id = args[1];
                uint64_t in_va = 0, in_sz = 0, out_va = 0, out_sz = 0;
                const bool have_in = GetCmifSendBuffer(tls, 0, &in_va, &in_sz);
                const bool have_out = GetCmifRecvBuffer(tls, 0, &out_va, &out_sz);
                const uint8_t* pin = (have_in && fastmem_base_) ? (fastmem_base_ + in_va) : nullptr;
                size_t rpos = 0;
                if (pin && in_sz >= 16) {
                    uint32_t data_off = 0;
                    std::memcpy(&data_off, pin + 4, 4);
                    rpos = data_off;
                    // Skip Android InterfaceToken: u32 strict_policy, u32 utf16_len, (len+1)*u16, align4
                    if (rpos + 8 <= in_sz) {
                        uint32_t tlen = 0;
                        std::memcpy(&tlen, pin + rpos + 4, 4);
                        rpos += 8u + static_cast<size_t>(tlen + 1u) * 2u;
                        rpos = (rpos + 3u) & ~3u;
                    }
                }
                auto read_u32 = [&]() -> uint32_t {
                    uint32_t v = 0;
                    if (pin && rpos + 4 <= in_sz) std::memcpy(&v, pin + rpos, 4);
                    rpos += 4;
                    return v;
                };
                auto read_s64 = [&]() -> int64_t {
                    int64_t v = 0;
                    if (pin && rpos + 8 <= in_sz) std::memcpy(&v, pin + rpos, 8);
                    rpos += 8;
                    return v;
                };
                std::vector<uint8_t> pout;
                pout.reserve(512);
                auto write_bytes = [&](const void* src, size_t n) {
                    const size_t aligned = (n + 3u) & ~3u;
                    const size_t old = pout.size();
                    pout.resize(old + aligned, 0u);
                    if (n > 0) std::memcpy(pout.data() + old, src, n);
                };
                auto write_u32 = [&](uint32_t v) { write_bytes(&v, 4); };
                auto write_s64 = [&](int64_t v) { write_bytes(&v, 8); };

                int32_t status = 0; // Status::NoError
                if (txn_id == 1u) { // REQUEST_BUFFER(slot)
                    const int32_t slot_idx = static_cast<int32_t>(read_u32());
                    if (slot_idx >= 0 && slot_idx < 64 && bq_slots_[slot_idx].prealloc) {
                        write_u32(1u);
                        write_s64(0x16C);
                        write_bytes(bq_slots_[slot_idx].raw, 0x16C);
                    } else {
                        write_u32(0u);
                    }
                } else if (txn_id == 2u) { // SET_BUFFER_COUNT
                    bq_buffer_count_ = read_u32();
                    if (vi_binder_ev_ && signal_event_fn_) signal_event_fn_(signal_event_ctx_, vi_binder_ev_);
                } else if (txn_id == 3u) { // DEQUEUE_BUFFER(async, w, h, fmt, usage)
                    (void)read_u32(); // async
                    const uint32_t dw = read_u32();
                    const uint32_t dh = read_u32();
                    (void)read_u32(); // fmt
                    (void)read_u32(); // usage
                    if (dw > 0) bq_w_ = dw;
                    if (dh > 0) bq_h_ = dh;
                    int32_t chosen = -1;
                    for (uint32_t tries = 0; tries < 64u; ++tries) {
                        const uint32_t cand = (bq_next_slot_ + tries) & 63u;
                        if (bq_slots_[cand].prealloc && !bq_slots_[cand].dequeued) {
                            chosen = static_cast<int32_t>(cand);
                            bq_next_slot_ = (cand + 1u) & 63u;
                            break;
                        }
                    }
                    if (chosen < 0) {
                        chosen = static_cast<int32_t>(bq_next_slot_ % 3u);
                        bq_next_slot_ = (bq_next_slot_ + 1u) % 3u;
                    }
                    bq_slots_[chosen].dequeued = true;
                    write_u32(static_cast<uint32_t>(chosen));
                    // Flattened Fence::NoFence() (36 bytes)
                    write_u32(1u);
                    write_s64(36);
                    uint32_t fence[9]{};
                    fence[0] = 0u; // num_fences = 0
                    fence[1] = 0xFFFFFFFFu; fence[3] = 0xFFFFFFFFu;
                    fence[5] = 0xFFFFFFFFu; fence[7] = 0xFFFFFFFFu;
                    write_bytes(fence, sizeof(fence));
                } else if (txn_id == 4u || txn_id == 8u) { // DETACH_BUFFER / CANCEL_BUFFER
                    const int32_t slot_idx = static_cast<int32_t>(read_u32());
                    if (slot_idx >= 0 && slot_idx < 64) bq_slots_[slot_idx].dequeued = false;
                } else if (txn_id == 7u) { // QUEUE_BUFFER(slot, QueueBufferInput)
                    const uint64_t req_ns = platform::NowNs();
                    const int32_t slot_idx = static_cast<int32_t>(read_u32());
                    const int64_t qbi_sz = read_s64();
                    uint32_t swap_iv = 1u;
                    uint32_t qb_transform = 0u;
                    if (pin && qbi_sz >= 84 && rpos + 84 <= in_sz) {
                        std::memcpy(&qb_transform, pin + rpos + 32, 4); // offset of NativeWindowTransform
                        int32_t siv = 1;
                        std::memcpy(&siv, pin + rpos + 44, 4); // offset of swap_interval in QueueBufferInput
                        if (siv >= 1 && siv <= 4) swap_iv = static_cast<uint32_t>(siv);
                    }
                    const uint32_t pres_flags = ((qb_transform & 0x02u) != 0u) ? (1u << 18) : 0u;
                    uint32_t pw = bq_w_, ph = bq_h_;
                    uint64_t pres_rt_va = 0ull;
                    if (slot_idx >= 0 && slot_idx < 64) {
                        bq_slots_[slot_idx].dequeued = false;
                        if (bq_slots_[slot_idx].width > 0) pw = bq_slots_[slot_idx].width;
                        if (bq_slots_[slot_idx].height > 0) ph = bq_slots_[slot_idx].height;
                        pres_rt_va = ResolveNvMapGpuVa(bq_slots_[slot_idx].nvmap_handle, bq_slots_[slot_idx].offset);
                    }
                    if (present_count_ < 10) {
                        platform::Log("vi:binder: QueueBuffer #%llu slot=%d %ux%u swap_iv=%u xform=0x%x rt_va=0x%llx",
                                      static_cast<unsigned long long>(present_count_ + 1), slot_idx, pw, ph,
                                      swap_iv, qb_transform, static_cast<unsigned long long>(pres_rt_va));
                    }
                    SubmitPresentLocked(pres_rt_va, swap_iv, 60u,
                                        (pw & 0xFFFFu) | ((ph & 0xFFFFu) << 16), pres_flags,
                                        (swap_iv << 16) | 60u, req_ns);
                    if (vi_binder_ev_ && signal_event_fn_) signal_event_fn_(signal_event_ctx_, vi_binder_ev_);
                    const uint32_t qbo[4] = {pw, ph, 0u, 0u};
                    write_bytes(qbo, sizeof(qbo));
                } else if (txn_id == 9u) { // QUERY(what)
                    const int32_t what = static_cast<int32_t>(read_u32());
                    int32_t val = 0;
                    switch (what) {
                    case 0: case 6: val = static_cast<int32_t>(bq_w_); break;
                    case 1: case 7: val = static_cast<int32_t>(bq_h_); break;
                    case 2: val = 1; break; // RGBA8888
                    case 3: val = 2; break; // MinUndequeuedBuffers
                    case 4: val = 1; break; // QueuesToWindowComposer
                    case 5: val = 1; break; // ConcreteType
                    default: val = 0; break;
                    }
                    write_u32(static_cast<uint32_t>(val));
                } else if (txn_id == 10u) { // CONNECT
                    const uint32_t qbo[4] = {bq_w_, bq_h_, 0u, 0u};
                    write_bytes(qbo, sizeof(qbo));
                } else if (txn_id == 11u) { // DISCONNECT
                    for (auto& s : bq_slots_) s.dequeued = false;
                    if (vi_binder_ev_ && signal_event_fn_) signal_event_fn_(signal_event_ctx_, vi_binder_ev_);
                } else if (txn_id == 14u) { // SET_PREALLOCATED_BUFFER(slot, NvGraphicBuffer)
                    const int32_t slot_idx = static_cast<int32_t>(read_u32());
                    const uint32_t is_valid = read_u32();
                    if (slot_idx >= 0 && slot_idx < 64) {
                        bq_slots_[slot_idx] = BqSlot{};
                        if (is_valid != 0u) {
                            const int64_t gbsz = read_s64();
                            if (pin && gbsz >= 0x16C && rpos + 0x16C <= in_sz) {
                                auto& s = bq_slots_[slot_idx];
                                s.prealloc = true;
                                std::memcpy(s.raw, pin + rpos, 0x16C);
                                std::memcpy(&s.width, s.raw + 0x04, 4);
                                std::memcpy(&s.height, s.raw + 0x08, 4);
                                std::memcpy(&s.nvmap_handle, s.raw + 0x74, 4);
                                std::memcpy(&s.offset, s.raw + 0x78, 4);
                                if (s.width > 0) bq_w_ = s.width;
                                if (s.height > 0) bq_h_ = s.height;
                                platform::Log("vi:binder: SetPreallocatedBuffer slot=%d %ux%u nvmap=0x%x ofs=0x%x",
                                              slot_idx, s.width, s.height, s.nvmap_handle, s.offset);
                            }
                        }
                    }
                    if (vi_binder_ev_ && signal_event_fn_) signal_event_fn_(signal_event_ctx_, vi_binder_ev_);
                } else if (txn_id == 17u) { // GET_BUFFER_HISTORY
                    write_u32(0u);
                    write_u32(0u);
                }
                write_u32(static_cast<uint32_t>(status));

                if (have_out && out_sz >= 16 && fastmem_base_) {
                    const uint32_t hdr[4] = {
                        static_cast<uint32_t>(pout.size()), 16u, 0u,
                        static_cast<uint32_t>(16u + pout.size())
                    };
                    std::memcpy(fastmem_base_ + out_va, hdr, 16);
                    const size_t body_n = std::min<size_t>(pout.size(), static_cast<size_t>(out_sz) - 16u);
                    if (body_n > 0) std::memcpy(fastmem_base_ + out_va + 16u, pout.data(), body_n);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, 16u + body_n);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
    } else if (svc == ServiceKind::Hid) {
        if (!is_domain) {
            if (std::strcmp(handle_name_[slot], "hid:vib") == 0) {
                // IActiveVibrationDeviceList::ActivateVibrationDevice(cmd=0) — must not fall through
                // to hid::CreateAppletResource (cmd=0), which would leak one handle per vibration call.
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
                return kResultSuccess;
            }
            if (std::strcmp(handle_name_[slot], "hid:applet") == 0) {
                if (cmd_id == 0) { // IAppletResource::GetSharedMemoryHandle -> copy handle kHidShmemHandle
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false, 0, kHidShmemHandle);
                    return kResultSuccess;
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
                return kResultSuccess;
            }
            if (cmd_id == 0 && (args[0] != 0 || ((tls[1] >> 31) & 1u) != 0)) {
                // Real Horizon hid::CreateAppletResource(aruid) -> move handle to IAppletResource
                const uint32_t h = AllocHandle(ServiceKind::Hid);
                if (h != 0) {
                    handle_is_domain_[h - 0x10000u] = false;
                    std::memcpy(handle_name_[h - 0x10000u], "hid:applet", 11);
                }
                WriteCmifResponse(tls, kResultSuccess, h, nullptr, 0, false);
                return kResultSuccess;
            }
            if (cmd_id == 0) { // Synthetic Phase 2 test: Poll DualSense buttons
                const uint32_t buttons[2] = {PollDualSenseButtons(), 0};
                const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                if (hva != 0) UpdateHidSharedMemory(hva);
                WriteCmifResponse(tls, kResultSuccess, 0, buttons, 2);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // Synthetic Phase 2 test: GetSharedMemoryHandle -> 0x20001
                WriteCmifResponse(tls, kResultSuccess, kHidShmemHandle, nullptr, 0);
                return kResultSuccess;
            }
            if (cmd_id == 21) { // ActivateMouse
                hid_mouse_active_ = true;
                const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                if (hva != 0) UpdateHidSharedMemory(hva);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
                return kResultSuccess;
            }
            if (cmd_id == 31) { // ActivateKeyboard
                hid_keyboard_active_ = true;
                const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                if (hva != 0) UpdateHidSharedMemory(hva);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
                return kResultSuccess;
            }
            if (cmd_id == 100) { // SetSupportedNpadStyleSet
                hid_supported_styles_ = args[0];
                const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                if (hva != 0) UpdateHidSharedMemory(hva);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
                return kResultSuccess;
            }
            if (cmd_id == 101) { // GetSupportedNpadStyleSet
                const uint32_t out[2] = {hid_supported_styles_, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, false);
                return kResultSuccess;
            }
            if (cmd_id == 102) { // SetSupportedNpadIdType
                uint64_t bva = 0, bsz = 0;
                if (GetCmifSendBuffer(tls, 0, &bva, &bsz) && fastmem_base_ != nullptr && bsz >= 4u) {
                    uint32_t mask = 0u;
                    const size_t cnt = std::min<size_t>(static_cast<size_t>(bsz / 4u), 10u);
                    for (size_t i = 0; i < cnt; ++i) {
                        uint32_t nid = 0u;
                        std::memcpy(&nid, fastmem_base_ + bva + i * 4u, 4);
                        if (nid < 8u) mask |= (1u << nid);
                        else if (nid == 0x20u) mask |= (1u << 8);
                        else if (nid == 0x10u) mask |= (1u << 9);
                    }
                    if (mask != 0u) hid_supported_npad_ids_ = mask;
                }
                const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                if (hva != 0) UpdateHidSharedMemory(hva);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
                return kResultSuccess;
            }
            if (cmd_id == 106) { // AcquireNpadStyleSetUpdateEventHandle -> signaled copy event handle
                const uint32_t nid = args[0];
                const size_t nidx = (nid < 8u) ? nid : (nid == 0x20u ? 8u : (nid == 0x10u ? 9u : 8u));
                if (hid_style_update_ev_[nidx] == 0u) hid_style_update_ev_[nidx] = next_event_handle_++;
                const uint32_t ev = hid_style_update_ev_[nidx];
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false, 0, ev);
                return kResultSuccess;
            }
            if (cmd_id == 108) { // GetPlayerLedPattern
                const uint32_t led[2] = {PlayerLedPatternForNpadId(args[0]), 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, led, 2, false);
                return kResultSuccess;
            }
            if (cmd_id == 120) { // SetNpadJoyHoldType
                hid_joy_hold_type_ = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                if (hva != 0) UpdateHidSharedMemory(hva);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
                return kResultSuccess;
            }
            if (cmd_id == 200) { // GetVibrationDeviceInfo -> {LinearResonantActuator(1), Left(1)/Right(2)}
                const uint32_t dev_idx = (args[0] >> 16) & 0xFFu;
                const uint32_t out[2] = {1u, (dev_idx == 0u) ? 1u : 2u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, false);
                return kResultSuccess;
            }
            if (cmd_id == 121) { // GetNpadJoyHoldType
                const uint32_t out[2] = {static_cast<uint32_t>(hid_joy_hold_type_ & 0xFFFFFFFFu),
                                         static_cast<uint32_t>(hid_joy_hold_type_ >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, false);
                return kResultSuccess;
            }
            if (cmd_id == 128) { // SetNpadHandheldActivationMode
                hid_handheld_mode_ = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
                return kResultSuccess;
            }
            if (cmd_id == 129) { // GetNpadHandheldActivationMode
                const uint32_t out[2] = {static_cast<uint32_t>(hid_handheld_mode_ & 0xFFFFFFFFu),
                                         static_cast<uint32_t>(hid_handheld_mode_ >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, false);
                return kResultSuccess;
            }
            if (cmd_id == 203) { // CreateActiveVibrationDeviceList -> move handle IActiveVibrationDeviceList
                const uint32_t h = AllocHandle(ServiceKind::Hid);
                if (h != 0) {
                    handle_is_domain_[h - 0x10000u] = false;
                    std::memcpy(handle_name_[h - 0x10000u], "hid:vib", 8);
                }
                WriteCmifResponse(tls, kResultSuccess, h, nullptr, 0, false);
                return kResultSuccess;
            }
            if (cmd_id == 213) { // SendVibrationValueInMode (Switch 2)
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
                return kResultSuccess;
            }
            if (cmd_id == 220) { // IsOunceVibrationDeviceMounted (Switch 2)
                const uint32_t out[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, false);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, false);
            return kResultSuccess;
        } else {
            if (dom_kind == DomainObjKind::Root && cmd_id == 0) { // CreateAppletResource
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true,
                                  alloc_dom_obj(DomainObjKind::HidAppletResource));
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 21) {
                hid_mouse_active_ = true;
                const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                if (hva != 0) UpdateHidSharedMemory(hva);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 31) {
                hid_keyboard_active_ = true;
                const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                if (hva != 0) UpdateHidSharedMemory(hva);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 100) {
                hid_supported_styles_ = args[0];
                const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                if (hva != 0) UpdateHidSharedMemory(hva);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 101) {
                const uint32_t out[2] = {hid_supported_styles_, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 102) {
                uint64_t bva = 0, bsz = 0;
                if (GetCmifSendBuffer(tls, 0, &bva, &bsz) && fastmem_base_ != nullptr && bsz >= 4u) {
                    uint32_t mask = 0u;
                    const size_t cnt = std::min<size_t>(static_cast<size_t>(bsz / 4u), 10u);
                    for (size_t i = 0; i < cnt; ++i) {
                        uint32_t nid = 0u;
                        std::memcpy(&nid, fastmem_base_ + bva + i * 4u, 4);
                        if (nid < 8u) mask |= (1u << nid);
                        else if (nid == 0x20u) mask |= (1u << 8);
                        else if (nid == 0x10u) mask |= (1u << 9);
                    }
                    if (mask != 0u) hid_supported_npad_ids_ = mask;
                }
                const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                if (hva != 0) UpdateHidSharedMemory(hva);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 106) {
                const uint32_t nid = args[0];
                const size_t nidx = (nid < 8u) ? nid : (nid == 0x20u ? 8u : (nid == 0x10u ? 9u : 8u));
                if (hid_style_update_ev_[nidx] == 0u) hid_style_update_ev_[nidx] = next_event_handle_++;
                const uint32_t ev = hid_style_update_ev_[nidx];
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, ev);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 108) {
                const uint32_t led[2] = {PlayerLedPatternForNpadId(args[0]), 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, led, 2, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 120) {
                hid_joy_hold_type_ = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                if (hva != 0) UpdateHidSharedMemory(hva);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 200) {
                const uint32_t dev_idx = (args[0] >> 16) & 0xFFu;
                const uint32_t out[2] = {1u, (dev_idx == 0u) ? 1u : 2u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 121) {
                const uint32_t out[2] = {static_cast<uint32_t>(hid_joy_hold_type_ & 0xFFFFFFFFu),
                                         static_cast<uint32_t>(hid_joy_hold_type_ >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 128) {
                hid_handheld_mode_ = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 129) {
                const uint32_t out[2] = {static_cast<uint32_t>(hid_handheld_mode_ & 0xFFFFFFFFu),
                                         static_cast<uint32_t>(hid_handheld_mode_ >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 203) {
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::Generic));
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 213) { // SendVibrationValueInMode (Switch 2)
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 220) { // IsOunceVibrationDeviceMounted (Switch 2)
                const uint32_t out[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::HidAppletResource && cmd_id == 0) { // GetSharedMemoryHandle
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, kHidShmemHandle);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, true);
            return kResultSuccess;
        }
    } else if (svc == ServiceKind::FspSrv) {
        // cmd 201: ReadRomFs(path_va: u64, dst_va: u64, max_len: u32) -> bytes_read: u32
        if (!is_domain && cmd_id == 201 && romfs_) {
            const uint64_t path_va = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
            const uint64_t dst_va = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
            const uint32_t max_len = args[4];
            char path_buf[128]{};
            std::memcpy(path_buf, fastmem_base_ + path_va, sizeof(path_buf) - 1);
            loader::RomFsView::FileSpan span{};
            if (romfs_->FindFile(path_buf, &span) && dst_va != 0) {
                const uint32_t take = span.size < max_len ? static_cast<uint32_t>(span.size) : max_len;
                std::memcpy(fastmem_base_ + dst_va, span.data, take);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst_va, take);
                const uint32_t out[2] = {take, 0};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultNotFound, 0, nullptr, 0);
            return kResultSuccess;
        }
        // Domain mode fsp-srv: handle IStorage (RomFS) reads & GetSize directly from VirtualRomFs
        if (is_domain && dom_kind == DomainObjKind::FspRomFsStorage) {
            const loader::VirtualRomFs* cur_vromfs =
                (in_dom_obj_id < kMaxDomainObjs && domain_romfs_[in_dom_obj_id] != nullptr)
                    ? domain_romfs_[in_dom_obj_id]
                    : vromfs_;
            if (cmd_id == 0) { // IStorage::Read(s64 offset, s64 length) -> B[0] receive buffer
                const uint64_t offset = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                const uint64_t req_len = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                // Decode first B (receive) buffer descriptor from CMIF header
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                uint32_t w = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[w++];
                    if (sh & 1u) w += 2;
                    w += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                w += num_x * 2u + num_a * 3u;
                const bool have_vromfs = (cur_vromfs != nullptr && cur_vromfs->IsMounted());
                const bool have_romfs_slice = (!have_vromfs && romfs_ != nullptr && romfs_->RawData() != nullptr &&
                                               romfs_->RawSize() > 0);
                if (num_b > 0 && (have_vromfs || have_romfs_slice)) {
                    const uint32_t bw0 = tls[w];
                    const uint32_t bw1 = tls[w + 1];
                    const uint32_t bw2 = tls[w + 2];
                    const uint64_t b_size = static_cast<uint64_t>(bw0) | (static_cast<uint64_t>((bw2 >> 24) & 0xFu) << 32);
                    const uint64_t b_addr = static_cast<uint64_t>(bw1) |
                                            (static_cast<uint64_t>((bw2 >> 28) & 0xFu) << 32) |
                                            (static_cast<uint64_t>((bw2 >> 2) & 0x7u) << 36);
                    const size_t to_read = static_cast<size_t>(req_len < b_size ? req_len : b_size);
                    bool read_ok = true;
                    const uint64_t r_t0 = platform::NowNs();
                    uint64_t pinned = r_t0, copied = r_t0, unlocked = r_t0;
                    memory::GuestMemory::HostIoPin io_pin{};
                    if (b_addr != 0 && to_read > 0) {
                        pthread_mutex_unlock(&ipc_mtx_);
                        auto read_source = [&](uint64_t pos, uint8_t* dst, size_t size) -> size_t {
                            if (have_vromfs) return cur_vromfs->Read(pos, dst, size);
                            if (pos >= romfs_->RawSize()) return 0;
                            const size_t take = std::min(size, romfs_->RawSize() - static_cast<size_t>(pos));
                            std::memcpy(dst, romfs_->RawData() + pos, take);
                            return take;
                        };
                        auto tag_source = [&](uint64_t addr, uint64_t pos, const uint8_t* bytes, size_t length) {
                            if (!guest_mem_ || !have_vromfs) return;
                            while (length) {
                                const size_t inner = addr & (memory::kUnitSize - 1);
                                const size_t take = std::min(length, memory::kUnitSize - inner);
                                int fd = -1;
                                uint64_t base = 0, generation = 0;
                                const char* src_path = nullptr;
                                if (pos >= inner) {
                                    cur_vromfs->LookupRawFileBacking(pos - inner, memory::kUnitSize,
                                                                     &fd, &base, &generation, &src_path);
                                }
                                guest_mem_->NoteCleanRoRead(addr, take, fd, generation, base, bytes, src_path);
                                addr += take;
                                pos += take;
                                bytes += take;
                                length -= take;
                            }
                        };
                        ReadStage* stage = nullptr;
                        // Classify a page only from private bytes. Even while
                        // pinned, the destination can change before hashing.
                        const auto file_candidate = [&] {
                            if (!guest_mem_ || !have_vromfs) return false;
                            const size_t inner = b_addr & (memory::kUnitSize - 1);
                            int fd = -1;
                            uint64_t base = 0;
                            if (offset >= inner && cur_vromfs->LookupRawFileBacking(
                                    offset - inner, memory::kUnitSize, &fd, &base)) return true;
                            const size_t next = memory::kUnitSize - inner;
                            return to_read > next && offset <= UINT64_MAX - next &&
                                   cur_vromfs->LookupRawFileBacking(offset + next, memory::kUnitSize, &fd, &base);
                        };
                        const bool overwrite = guest_mem_ && read_stages_ &&
                                               guest_mem_->HasPackedOverwrite(b_addr, to_read);
                        const bool track = !overwrite && file_candidate();
                        if (read_stages_ && (overwrite || track)) {
                            for (size_t i = 0; i < 4; ++i) {
                                if (!read_stages_[i].busy.test_and_set(std::memory_order_acquire)) {
                                    stage = &read_stages_[i];
                                    break;
                                }
                            }
                        }
                        if (stage) {
                            // Read before replacing a unit. Never discard old bytes on a failed or short read.
                            if (!overwrite) read_ok = guest_mem_->BeginHostIoRange(b_addr, to_read, &io_pin);
                            uint64_t source_ns = 0;
                            size_t done = 0;
                            while (read_ok && done < to_read) {
                                const size_t misalignment = (b_addr + done) & (memory::kUnitSize - 1);
                                const size_t n = std::min(to_read - done, kReadStageBytes - misalignment);
                                const uint64_t begin = platform::NowNs();
                                const size_t got = read_source(offset + done, stage->bytes, n);
                                source_ns += platform::NowNs() - begin;
                                size_t written = got;
                                if (overwrite) {
                                    written = guest_mem_->WriteStagedHostIo(
                                        b_addr + done, stage->bytes, got, &io_pin.timings);
                                } else if (got) {
                                    std::memcpy(fastmem_base_ + b_addr + done, stage->bytes, got);
                                }
                                if (written) {
                                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), b_addr + done, written);
                                    tag_source(b_addr + done, offset + done, stage->bytes, written);
                                }
                                done += written;
                                if (written != n) break;
                            }
                            stage->busy.clear(std::memory_order_release);
                            if (!overwrite) guest_mem_->EndHostIoRange(io_pin);
                            read_ok = done == to_read;
                            copied = platform::NowNs();
                            pinned = copied - source_ns;
                            io_pin.count = ((b_addr & (memory::kUnitSize - 1)) + done + memory::kUnitSize - 1) /
                                           memory::kUnitSize;
                        } else {
                            if (guest_mem_) read_ok = guest_mem_->BeginHostIoRange(b_addr, to_read, &io_pin);
                            pinned = platform::NowNs();
                            const size_t got = read_ok ? read_source(offset, fastmem_base_ + b_addr, to_read) : 0;
                            copied = platform::NowNs();
                            read_ok = got == to_read;
                            if (got) {
                                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), b_addr, got);
                                if (guest_mem_ && have_vromfs) guest_mem_->NoteUntrackedRead(got, track);
                            }
                            if (guest_mem_) guest_mem_->EndHostIoRange(io_pin);
                        }
                        // Model realistic Switch 2 UFS 3.1 serialized storage burst throughput so
                        // multi-threaded async loaders hitting PS5 NVMe/page-cache (~3 GiB/s) do not
                        // flood fixed-capacity guest decompression job pools faster than worker
                        // threads can drain them. First ~64 MiB of any burst has zero added latency.
                        if (read_ok && to_read >= 16384u) {
                            constexpr uint64_t kBurstNs = 64'000'000ull; // ~64 MiB zero-wait burst
                            constexpr uint64_t kNsPerByte = 1ull;        // ~1,000 MiB/s sustained
                            const uint64_t cost_ns = static_cast<uint64_t>(to_read) * kNsPerByte;
                            const uint64_t pace_now = platform::NowNs();
                            const uint64_t floor_ns = (pace_now > kBurstNs) ? (pace_now - kBurstNs) : 0ull;
                            uint64_t prev = storage_pace_until_ns_.load(std::memory_order_relaxed);
                            uint64_t target_ns = 0;
                            for (;;) {
                                const uint64_t base = (prev > floor_ns) ? prev : floor_ns;
                                target_ns = base + cost_ns;
                                if (storage_pace_until_ns_.compare_exchange_weak(
                                        prev, target_ns, std::memory_order_relaxed)) {
                                    break;
                                }
                            }
                            while (!vsync_stop_.load(std::memory_order_acquire)) {
                                const uint64_t cur_ns = platform::NowNs();
                                if (cur_ns >= target_ns) break;
                                uint64_t rem_ns = target_ns - cur_ns;
                                if (rem_ns > 10'000'000ull) rem_ns = 10'000'000ull;
                                struct timespec ts{};
                                ts.tv_sec = 0;
                                ts.tv_nsec = static_cast<long>(rem_ns);
                                nanosleep(&ts, nullptr);
                            }
                        }
                        unlocked = platform::NowNs();
                        pthread_mutex_lock(&ipc_mtx_);
                    }
                    const uint64_t r_end = platform::NowNs();
                    const double r_ms = static_cast<double>(r_end - r_t0) / 1e6;
                    ++vromfs_reads_;
                    const uint64_t old_overwritten = overwritten_units_;
                    overwritten_units_ += io_pin.timings.overwritten;
                    if (overwritten_units_ / 256 != old_overwritten / 256 || (!old_overwritten && overwritten_units_)) {
                        platform::Log("romfs: replaced %llu complete packed units without restoring obsolete bytes",
                                      static_cast<unsigned long long>(overwritten_units_));
                    }
                    if (have_vromfs && (vromfs_reads_ <= 8 || (vromfs_reads_ % 5000u) == 0u || r_ms >= 50.0)) {
                        char desc[160]{};
                        cur_vromfs->DescribeOffset(offset, desc, sizeof(desc));
                        if (pinned - r_t0 >= 5'000'000ull) {
                            const auto& t = io_pin.timings;
                            platform::Log("romfs: pin #%llu units=%zu lock=%.2f alloc=%.2f map=%.2f swap=%.2f unpack=%.2f ms swapped=%u fallback=%u overwritten=%u",
                                          static_cast<unsigned long long>(vromfs_reads_), io_pin.count,
                                          t.lock_ns / 1e6, t.alloc_ns / 1e6, t.map_ns / 1e6, t.swap_ns / 1e6,
                                          t.unpack_ns / 1e6, t.swap_units, t.fallback_units, t.overwritten);
                        }
                        platform::Log("romfs: Read #%llu (ofs=0x%llx len=0x%zx) %.2f ms pin=%.2f read=%.2f dirty+unpin=%.2f relock=%.2f [%s]",
                                      static_cast<unsigned long long>(vromfs_reads_),
                                      static_cast<unsigned long long>(offset), to_read, r_ms,
                                      static_cast<double>(pinned - r_t0) / 1e6, static_cast<double>(copied - pinned) / 1e6,
                                      static_cast<double>(unlocked - copied) / 1e6, static_cast<double>(r_end - unlocked) / 1e6, desc);
                    }
                    if (!read_ok) {
                        platform::Log("romfs: Read FAIL | ofs=0x%llx len=0x%zx req=0x%llx b_addr=0x%llx b_sz=0x%llx total=0x%llx",
                                      static_cast<unsigned long long>(offset), to_read,
                                      static_cast<unsigned long long>(req_len),
                                      static_cast<unsigned long long>(b_addr),
                                      static_cast<unsigned long long>(b_size),
                                      static_cast<unsigned long long>(have_vromfs ? cur_vromfs->TotalSize() : romfs_->RawSize()));
                        WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                        return kResultSuccess;
                    }
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 4) { // IStorage::GetSize() -> s64
                const uint64_t sz = (cur_vromfs != nullptr && cur_vromfs->IsMounted())
                                        ? cur_vromfs->TotalSize()
                                        : ((romfs_ != nullptr) ? static_cast<uint64_t>(romfs_->RawSize()) : 0ull);
                const uint32_t out[2] = {static_cast<uint32_t>(sz & 0xFFFFFFFFu),
                                         static_cast<uint32_t>(sz >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, true);
            return kResultSuccess;
        }
        if (is_domain && (dom_kind == DomainObjKind::FspSaveFs || dom_kind == DomainObjKind::FspSdmcFs)) {
            const char* fs_root_dir = (dom_kind == DomainObjKind::FspSdmcFs) ? sdmc_dir_ : save_dir_;
            if (dom_kind == DomainObjKind::FspSaveFs) {
                auto rit = domain_save_roots_.find(in_dom_obj_id);
                if (rit != domain_save_roots_.end() && !rit->second.empty()) {
                    fs_root_dir = rit->second.c_str();
                }
            }
            constexpr uint64_t kFsPathNotFound = 0x202ull;      // mod=2, desc=1
            constexpr uint64_t kFsPathAlreadyExists = 0x402ull; // mod=2, desc=2
            constexpr uint64_t kFsDirectoryNotEmpty = 0x1002ull; // mod=2, desc=8
            auto read_save_path_idx = [&](uint32_t idx, char* out_path, size_t out_cap) -> bool {
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                uint64_t p_addr = 0, p_sz = 0;
                if (idx < num_x) {
                    const uint32_t w0 = tls[dw + idx * 2u], w1 = tls[dw + idx * 2u + 1u];
                    p_sz = (w0 >> 16) & 0xFFFFu;
                    p_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
                } else if (idx - num_x < num_a) {
                    const uint32_t a_dw = dw + num_x * 2u + (idx - num_x) * 3u;
                    const uint32_t w0 = tls[a_dw], w1 = tls[a_dw + 1u], w2 = tls[a_dw + 2u];
                    p_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    p_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if (p_addr == 0 || p_sz == 0) return false;
                char rel[256]{};
                const size_t n = p_sz < sizeof(rel) - 1 ? static_cast<size_t>(p_sz) : (sizeof(rel) - 1);
                std::memcpy(rel, fastmem_base_ + p_addr, n);
                // Refuse silently truncated paths so Delete/Rename can never act on a shorter prefix.
                if (p_sz >= sizeof(rel) && std::memchr(rel, '\0', n) == nullptr) return false;
                rel[n] = '\0';
                return JoinSavePath(fs_root_dir, rel, out_path, out_cap);
            };
            auto read_save_path = [&](char* out_path, size_t out_cap) -> bool {
                return read_save_path_idx(0u, out_path, out_cap);
            };
            char full[384]{};
            if (cmd_id == 0) { // CreateFile(mode, size: u64, path)
                if (!read_save_path(full, sizeof(full))) {
                    WriteCmifResponse(tls, kFsPathNotFound, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                const uint64_t sz = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                int fd = open(full, O_CREAT | O_EXCL | O_RDWR, 0666);
                if (fd >= 0) {
                    (void)chmod(full, 0666);
                    if (sz > 0) (void)ftruncate(fd, static_cast<off_t>(sz));
                    close(fd);
                    platform::Log("savefs: CreateFile(\"%s\", size=%llu)", full, static_cast<unsigned long long>(sz));
                }
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                WriteCmifResponse(tls, (fd >= 0) ? kResultSuccess : kFsPathAlreadyExists, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // DeleteFile
                bool ok = false;
                if (read_save_path(full, sizeof(full))) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    pthread_mutex_lock(&save_fs_mtx_);
                    ok = (unlink(full) == 0);
                    pthread_mutex_unlock(&save_fs_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                WriteCmifResponse(tls, ok ? kResultSuccess : kFsPathNotFound, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 2) { // CreateDirectory
                uint64_t rc = kFsPathNotFound;
                if (read_save_path(full, sizeof(full))) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    pthread_mutex_lock(&save_fs_mtx_);
                    if (mkdir(full, 0777) == 0) {
                        (void)chmod(full, 0777);
                        rc = kResultSuccess;
                    } else {
                        rc = (errno == EEXIST) ? kFsPathAlreadyExists : kFsPathNotFound;
                    }
                    pthread_mutex_unlock(&save_fs_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                WriteCmifResponse(tls, rc, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 3 || cmd_id == 4) { // DeleteDirectory / DeleteDirectoryRecursively
                uint64_t rc = kFsPathNotFound;
                if (read_save_path(full, sizeof(full))) {
                    const bool is_root = std::strcmp(full, fs_root_dir) == 0;
                    pthread_mutex_unlock(&ipc_mtx_);
                    pthread_mutex_lock(&save_fs_mtx_);
                    struct stat st {};
                    if (stat(full, &st) == 0 && S_ISDIR(st.st_mode)) {
                        if (cmd_id == 4) {
                            rc = RemoveSaveTree(full, is_root) ? kResultSuccess : kFsDirectoryNotEmpty;
                        } else if (is_root) {
                            rc = kFsDirectoryNotEmpty;
                        } else if (rmdir(full) == 0) {
                            rc = kResultSuccess;
                        } else {
                            rc = (errno == ENOTEMPTY || errno == EEXIST) ? kFsDirectoryNotEmpty : kFsPathNotFound;
                        }
                    }
                    pthread_mutex_unlock(&save_fs_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                WriteCmifResponse(tls, rc, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 5 || cmd_id == 6) { // RenameFile / RenameDirectory
                char dst_full[384]{};
                bool ok = false;
                if (read_save_path_idx(0u, full, sizeof(full)) && read_save_path_idx(1u, dst_full, sizeof(dst_full))) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    pthread_mutex_lock(&save_fs_mtx_);
                    ok = (rename(full, dst_full) == 0);
                    pthread_mutex_unlock(&save_fs_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                WriteCmifResponse(tls, ok ? kResultSuccess : kFsPathNotFound, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 7) { // GetEntryType -> 0=Dir, 1=File, else PathNotFound
                bool found = false;
                bool is_dir = false;
                if (read_save_path(full, sizeof(full))) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    pthread_mutex_lock(&save_fs_mtx_);
                    struct stat st {};
                    if (stat(full, &st) == 0) {
                        found = true;
                        is_dir = S_ISDIR(st.st_mode);
                    }
                    pthread_mutex_unlock(&save_fs_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                if (found) {
                    const uint32_t et[2] = {is_dir ? 0u : 1u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, et, 2, true);
                } else {
                    WriteCmifResponse(tls, kFsPathNotFound, 0, nullptr, 0, true);
                }
                return kResultSuccess;
            }
            if (cmd_id == 8) { // OpenFile(mode, path) -> IFile or PathNotFound
                if (!read_save_path(full, sizeof(full))) {
                    WriteCmifResponse(tls, kFsPathNotFound, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                const bool want_write = (args[0] & 2u) != 0u;
                const uint32_t dom_id = alloc_dom_obj(DomainObjKind::FspSaveFile);
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                int fd = open(full, want_write ? O_RDWR : O_RDONLY);
                if (fd < 0 && want_write) fd = open(full, O_RDONLY);
                if (fd >= 0) {
                    if (dom_id < kMaxDomainObjs) save_fds_[dom_id] = fd;
                    else close(fd);
                }
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                if (fd < 0) {
                    static int s_open_miss_log = 0;
                    if (s_open_miss_log < 16) {
                        ++s_open_miss_log;
                        platform::Log("savefs: OpenFile miss \"%s\" (obj=%u mode=0x%x)", full, in_dom_obj_id, args[0]);
                    }
                    if (dom_id >= 2u && dom_id < kMaxDomainObjs) {
                        domain_objs_[dom_id] = DomainObjKind::Root;
                        domain_obj_used_[dom_id] = false;
                    }
                    WriteCmifResponse(tls, kFsPathNotFound, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, dom_id);
                return kResultSuccess;
            }
            if (cmd_id == 9) { // OpenDirectory(mode, path) -> IDirectory
                if (!read_save_path(full, sizeof(full))) {
                    WriteCmifResponse(tls, kFsPathNotFound, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                const uint32_t mode = args[0] ? args[0] : 3u; // bit 0 = dirs, bit 1 = files
                const uint32_t dom_id = alloc_dom_obj(DomainObjKind::FspSaveDir);
                bool ok_dir = false;
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                struct stat st {};
                if (stat(full, &st) == 0 && S_ISDIR(st.st_mode)) {
                    ok_dir = true;
                    SaveDirState ds{};
                    if (DIR* d = opendir(full)) {
                        while (struct dirent* ent = readdir(d)) {
                            if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) continue;
                            char child[512]{};
                            std::snprintf(child, sizeof(child), "%s/%s", full, ent->d_name);
                            struct stat cst {};
                            if (stat(child, &cst) != 0) continue;
                            const bool is_dir = S_ISDIR(cst.st_mode);
                            if (is_dir && (mode & 1u) == 0u) continue;
                            if (!is_dir && (mode & 2u) == 0u) continue;
                            SaveDirEntry sde{};
                            std::snprintf(sde.name, sizeof(sde.name), "%s", ent->d_name);
                            sde.type = is_dir ? 0u : 1u;
                            sde.size = is_dir ? 0 : static_cast<int64_t>(cst.st_size);
                            ds.entries.push_back(sde);
                        }
                        closedir(d);
                    }
                    platform::Log("savefs: OpenDirectory(\"%s\", mode=%u) -> %zu entries (obj=%u)",
                                  full, mode, ds.entries.size(), dom_id);
                    save_dirs_[dom_id] = std::move(ds);
                }
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                if (ok_dir) {
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, dom_id);
                } else {
                    if (dom_id >= 2u && dom_id < kMaxDomainObjs) {
                        domain_objs_[dom_id] = DomainObjKind::Root;
                        domain_obj_used_[dom_id] = false;
                    }
                    WriteCmifResponse(tls, kFsPathNotFound, 0, nullptr, 0, true);
                }
                return kResultSuccess;
            }
            if (cmd_id == 10) { // Commit
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 11 || cmd_id == 12) { // GetFreeSpaceSize / GetTotalSpaceSize -> 64 MiB
                const uint32_t sz[2] = {0x4000000u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, sz, 2, true);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::FspSaveFile) {
            if (cmd_id == 0) { // IFile::Read(option, offset: u64, size: u64, OutBuffer B) -> bytes_read: u64
                const uint64_t ofs = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                const uint64_t req = static_cast<uint64_t>(args[4]) | (static_cast<uint64_t>(args[5]) << 32);
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                uint64_t b_addr = 0;
                size_t n = 0;
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    const uint64_t b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    b_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    n = static_cast<size_t>(req < b_sz ? req : b_sz);
                }
                uint64_t rd = 0;
                bool io_ok = true;
                if (b_addr != 0 && n > 0) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    pthread_mutex_lock(&save_fs_mtx_);
                    const int fd = (in_dom_obj_id < kMaxDomainObjs) ? save_fds_[in_dom_obj_id] : -1;
                    if (fd >= 0) {
                        memory::GuestMemory::HostIoPin io_pin{};
                        if (guest_mem_ != nullptr) {
                            io_ok = guest_mem_->BeginHostIoRange(b_addr, n, &io_pin);
                        }
                        if (io_ok) {
                            size_t got = 0;
                            while (got < n) {
                                const ssize_t r = pread(fd, fastmem_base_ + b_addr + got, n - got,
                                                        static_cast<off_t>(ofs + got));
                                if (r > 0) {
                                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), b_addr + got, static_cast<uint64_t>(r));
                                    got += static_cast<size_t>(r);
                                } else if (r == 0) {
                                    break;
                                } else if (errno == EINTR) {
                                    continue;
                                } else {
                                    io_ok = false;
                                    break;
                                }
                            }
                            rd = static_cast<uint64_t>(got);
                        }
                        if (guest_mem_ != nullptr) {
                            guest_mem_->EndHostIoRange(io_pin);
                        }
                    }
                    pthread_mutex_unlock(&save_fs_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                const uint32_t out[2] = {static_cast<uint32_t>(rd & 0xFFFFFFFFu), static_cast<uint32_t>(rd >> 32)};
                WriteCmifResponse(tls, io_ok ? kResultSuccess : 0x3E8002ull, 0, out, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // IFile::Write(option, offset: u64, size: u64, InBuffer A)
                const uint64_t ofs = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                const uint64_t req = static_cast<uint64_t>(args[4]) | (static_cast<uint64_t>(args[5]) << 32);
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t a_start = dw + num_x * 2u;
                uint64_t a_addr = 0;
                size_t n = 0;
                if (num_a > 0) {
                    const uint32_t w0 = tls[a_start], w1 = tls[a_start + 1], w2 = tls[a_start + 2];
                    const uint64_t a_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    n = static_cast<size_t>(req < a_sz ? req : a_sz);
                }
                bool io_ok = true;
                if (a_addr != 0 && n > 0) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    pthread_mutex_lock(&save_fs_mtx_);
                    const int fd = (in_dom_obj_id < kMaxDomainObjs) ? save_fds_[in_dom_obj_id] : -1;
                    if (fd >= 0) {
                        memory::GuestMemory::HostIoPin io_pin{};
                        if (guest_mem_ != nullptr) {
                            io_ok = guest_mem_->BeginHostIoRange(a_addr, n, &io_pin);
                        }
                        if (io_ok) {
                            size_t put = 0;
                            while (put < n) {
                                const ssize_t r = pwrite(fd, fastmem_base_ + a_addr + put, n - put,
                                                         static_cast<off_t>(ofs + put));
                                if (r > 0) {
                                    put += static_cast<size_t>(r);
                                } else if (r < 0 && errno == EINTR) {
                                    continue;
                                } else {
                                    io_ok = false;
                                    break;
                                }
                            }
                        }
                        if (guest_mem_ != nullptr) {
                            guest_mem_->EndHostIoRange(io_pin);
                        }
                    }
                    pthread_mutex_unlock(&save_fs_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                WriteCmifResponse(tls, io_ok ? kResultSuccess : 0x3E8002ull, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 2) { // Flush
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                const int fd = (in_dom_obj_id < kMaxDomainObjs) ? save_fds_[in_dom_obj_id] : -1;
                if (fd >= 0) (void)fsync(fd);
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 3) { // SetSize(size: u64)
                const uint64_t sz = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                const int fd = (in_dom_obj_id < kMaxDomainObjs) ? save_fds_[in_dom_obj_id] : -1;
                if (fd >= 0) (void)ftruncate(fd, static_cast<off_t>(sz));
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 4) { // GetSize -> s64
                uint64_t sz = 0;
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                const int fd = (in_dom_obj_id < kMaxDomainObjs) ? save_fds_[in_dom_obj_id] : -1;
                struct stat st {};
                if (fd >= 0 && fstat(fd, &st) == 0 && st.st_size > 0) sz = static_cast<uint64_t>(st.st_size);
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                const uint32_t out[2] = {static_cast<uint32_t>(sz & 0xFFFFFFFFu), static_cast<uint32_t>(sz >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::FspSaveDir) {
            if (cmd_id == 0) { // IDirectory::Read(OutBuffer B) -> s64 entries_read
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                uint64_t b_addr = 0, b_sz = 0;
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    b_addr = static_cast<uint64_t>(w1) |
                             (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                uint64_t written = 0;
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                auto it = save_dirs_.find(in_dom_obj_id);
                if (it != save_dirs_.end() && b_addr != 0) {
                    constexpr size_t kDirEntrySize = 0x310u;
                    const size_t max_ent = static_cast<size_t>(b_sz / kDirEntrySize);
                    auto& ds = it->second;
                    while (written < max_ent && ds.cursor < ds.entries.size()) {
                        uint8_t entry[kDirEntrySize]{};
                        const auto& sde = ds.entries[ds.cursor++];
                        std::memcpy(entry, sde.name, sizeof(sde.name));
                        entry[0x304] = sde.type;
                        std::memcpy(entry + 0x308, &sde.size, sizeof(sde.size));
                        std::memcpy(fastmem_base_ + b_addr + written * kDirEntrySize, entry, kDirEntrySize);
                        ++written;
                    }
                }
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                const uint32_t out[2] = {static_cast<uint32_t>(written & 0xFFFFFFFFu), static_cast<uint32_t>(written >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // IDirectory::GetEntryCount() -> s64 count
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                auto it = save_dirs_.find(in_dom_obj_id);
                const uint64_t cnt = (it != save_dirs_.end()) ? static_cast<uint64_t>(it->second.entries.size()) : 0ull;
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                const uint32_t out[2] = {static_cast<uint32_t>(cnt & 0xFFFFFFFFu), static_cast<uint32_t>(cnt >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, true);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::FspSaveDataInfoReader) {
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, true);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && cmd_id == 18) {
            // OpenSdCardFileSystem -> virtual SD card directory (PS5 /data/mariachii/sdmc or host temp dir)
            char sdmc_copy[256]{};
            std::snprintf(sdmc_copy, sizeof(sdmc_copy), "%s", sdmc_dir_);
            pthread_mutex_unlock(&ipc_mtx_);
            pthread_mutex_lock(&save_fs_mtx_);
            EnsureDirHierarchy(sdmc_copy);
            pthread_mutex_unlock(&save_fs_mtx_);
            pthread_mutex_lock(&ipc_mtx_);
            const uint32_t dom_id = alloc_dom_obj(DomainObjKind::FspSdmcFs);
            platform::Log("sdmcfs: mounted %s (obj=%u)", sdmc_dir_, dom_id);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, dom_id);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && cmd_id == 200) {
            // OpenDataStorageByCurrentProcess -> RomFS IStorage
            const uint32_t dom_id = alloc_dom_obj(DomainObjKind::FspRomFsStorage);
            if (dom_id < kMaxDomainObjs) domain_romfs_[dom_id] = vromfs_;
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, dom_id);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && cmd_id == 202) {
            // OpenDataStorageByDataId(StorageId storage_id, u32 pad, u64 data_id) -> IStorage
            const uint32_t storage_id = args[0] & 0xFFu;
            const uint64_t data_id = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
            const loader::VirtualRomFs* dfs = GetOrMountDataRomFs(data_id);
            if (dfs != nullptr) {
                const uint32_t dom_id = alloc_dom_obj(DomainObjKind::FspRomFsStorage);
                if (dom_id < kMaxDomainObjs) domain_romfs_[dom_id] = dfs;
                platform::Log("fsp: OpenDataStorageByDataId(storage=%u, data_id=%016llX) -> obj=%u",
                              storage_id, static_cast<unsigned long long>(data_id), dom_id);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, dom_id);
                return kResultSuccess;
            }
            platform::Log("fsp: OpenDataStorageByDataId(storage=%u, data_id=%016llX) -> NOT FOUND",
                          storage_id, static_cast<unsigned long long>(data_id));
            WriteCmifResponse(tls, 0x7D402ull, 0, nullptr, 0, true); // FileSys::ResultTargetNotFound
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && cmd_id == 205) {
            // OpenDataStorageWithProgramIndex(u8 program_index) -> IStorage
            const uint8_t prog_idx = static_cast<uint8_t>(args[0] & 0xFFu);
            const loader::VirtualRomFs* pfs = GetOrMountProgramIndexRomFs(prog_idx);
            if (pfs != nullptr) {
                const uint32_t dom_id = alloc_dom_obj(DomainObjKind::FspRomFsStorage);
                if (dom_id < kMaxDomainObjs) domain_romfs_[dom_id] = pfs;
                platform::Log("fsp: OpenDataStorageWithProgramIndex(%u) -> obj=%u",
                              static_cast<unsigned>(prog_idx), dom_id);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, dom_id);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, 0x202ull, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && cmd_id == 34) {
            // GetCacheStorageSize(index) -> (data_size: s64, journal_size: s64)
            const uint32_t sz[4] = {0x4000000u, 0u, 0x4000000u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, sz, 4, true);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && (cmd_id == 60 || cmd_id == 61 || cmd_id == 62)) {
            // OpenSaveDataInfoReader{,BySaveDataSpaceId,OnlyCacheStorage}
            const uint32_t dom_id = alloc_dom_obj(DomainObjKind::FspSaveDataInfoReader);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, dom_id);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && (cmd_id == 51 || cmd_id == 52 || cmd_id == 53)) {
            // OpenSaveDataFileSystem / OpenSaveDataFileSystemBySystemSaveDataId / OpenReadOnlySaveDataFileSystem
            // Horizon ABI: u8 space_id (8B padded) + SaveDataAttribute { u64 prog_id, u128 uid, u64 sys_id, u8 type, u8 rank, u16 idx }
            constexpr uint64_t kFsTargetNotFound = (1002ull << 9) | 2ull; // FileSys::ResultTargetNotFound (0x7D402)
            const uint32_t space_id = args[0] & 0xFFu;
            const uint64_t attr_prog_id = (sfci_pos + 14u < 64u)
                                              ? (static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32))
                                              : 0ull;
            const uint64_t attr_sys_id = (sfci_pos + 14u < 64u)
                                             ? (static_cast<uint64_t>(args[8]) | (static_cast<uint64_t>(args[9]) << 32))
                                             : 0ull;
            const uint32_t attr_type = (sfci_pos + 14u < 64u) ? (args[10] & 0xFFu) : 1u;
            const uint32_t attr_rank = (sfci_pos + 14u < 64u) ? ((args[10] >> 8) & 0xFFu) : 0u;
            const uint32_t attr_idx = (sfci_pos + 14u < 64u) ? ((args[10] >> 16) & 0xFFFFu) : 0u;
            const bool foreign_prog = (attr_prog_id != 0ull && attr_prog_id != program_id_);
            const bool is_bcat = (attr_type == 2u || attr_type == 6u);
            char sdir_copy[256]{};
            if (foreign_prog) {
                const char* slash = std::strrchr(save_dir_, '/');
                if (slash != nullptr && slash > save_dir_) {
                    const size_t parent_len = static_cast<size_t>(slash - save_dir_);
                    std::snprintf(sdir_copy, sizeof(sdir_copy), "%.*s/%016llX",
                                  static_cast<int>(parent_len), save_dir_,
                                  static_cast<unsigned long long>(attr_prog_id));
                } else {
                    std::snprintf(sdir_copy, sizeof(sdir_copy), "/data/mariachii/save/%016llX",
                                  static_cast<unsigned long long>(attr_prog_id));
                }
            } else {
                std::snprintf(sdir_copy, sizeof(sdir_copy), "%s", save_dir_);
            }
            platform::Log("savefs: open cmd=%u space=%u prog=%016llX sys=%016llX type=%u rank=%u idx=%u -> %s",
                          cmd_id, space_id, static_cast<unsigned long long>(attr_prog_id),
                          static_cast<unsigned long long>(attr_sys_id), attr_type, attr_rank, attr_idx, sdir_copy);
            if (is_bcat) {
                WriteCmifResponse(tls, kFsTargetNotFound, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            bool exists = true;
            pthread_mutex_unlock(&ipc_mtx_);
            pthread_mutex_lock(&save_fs_mtx_);
            if (foreign_prog) {
                struct stat fst {};
                exists = (stat(sdir_copy, &fst) == 0 && S_ISDIR(fst.st_mode));
            } else {
                EnsureDirHierarchy(sdir_copy);
                if (DIR* d = opendir(sdir_copy)) {
                    while (struct dirent* ent = readdir(d)) {
                        if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) continue;
                        char child[512]{};
                        std::snprintf(child, sizeof(child), "%s/%s", sdir_copy, ent->d_name);
                        struct stat cst {};
                        if (stat(child, &cst) == 0) {
                            (void)chmod(child, S_ISDIR(cst.st_mode) ? 0777 : 0666);
                        }
                    }
                    closedir(d);
                }
            }
            pthread_mutex_unlock(&save_fs_mtx_);
            pthread_mutex_lock(&ipc_mtx_);
            if (!exists) {
                platform::Log("savefs: target not found for foreign prog=%016llX", static_cast<unsigned long long>(attr_prog_id));
                WriteCmifResponse(tls, kFsTargetNotFound, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            const uint32_t dom_id = alloc_dom_obj(DomainObjKind::FspSaveFs);
            if (dom_id >= 2u && dom_id < kMaxDomainObjs) {
                domain_save_roots_[dom_id] = sdir_copy;
            }
            platform::Log("savefs: mounted %s (obj=%u)", sdir_copy, dom_id);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, dom_id);
            return kResultSuccess;
        }
        // In domain mode: cmd 1 (SetCurrentProcess) & cmd 1005 (GetGlobalAccessLogMode) return no object
        const bool returns_obj = is_domain && (cmd_id != 1 && cmd_id != 1005);
        const uint32_t dom_id = returns_obj ? alloc_dom_obj(DomainObjKind::FspGeneric) : 0;
        const uint32_t zero[2] = {0, 0};
        WriteCmifResponse(tls, kResultSuccess, 0, returns_obj ? nullptr : zero, returns_obj ? 0 : 2, is_domain, dom_id);
        return kResultSuccess;
    } else if (svc == ServiceKind::Apm) {
        if (!is_domain) {
            if (cmd_id == 0 && std::strcmp(handle_name_[slot], "apm:s") != 0 && (tls[1] & 0x3FFu) >= 8u) {
                const uint32_t sub_h = AllocHandle(ServiceKind::Apm);
                if (sub_h != 0) {
                    handle_is_domain_[sub_h - 0x10000u] = false;
                    std::memcpy(handle_name_[sub_h - 0x10000u], "apm:s", 6);
                }
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                return kResultSuccess;
            }
            const uint32_t mode[2] = {1, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, mode, 2);
            return kResultSuccess;
        }
        // Domain apm: cmd 0 = OpenSession -> sub-object; else return 0/1
        if (dom_kind == DomainObjKind::Root && cmd_id == 0) {
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::Generic));
            return kResultSuccess;
        }
        const uint32_t mode[2] = {1, 0};
        WriteCmifResponse(tls, kResultSuccess, 0, mode, 2, true);
        return kResultSuccess;
    } else if (svc == ServiceKind::Account) {
        static constexpr uint32_t kUid[4] = {0x4D415249u, 0x41434849u, 1u, 0u};
        if (is_domain && dom_kind == DomainObjKind::Root) {
            if (cmd_id == 0 || cmd_id == 1) { // GetUserCount=1, GetUserExistence=true
                const uint32_t one[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, one, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 2 || cmd_id == 3 || cmd_id == 60 || cmd_id == 131 || cmd_id == 141) { // ListAll/Open/OpenContextStored/QualifiedUsers
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                const uint32_t raw_words = tls[1] & 0x3FFu;
                const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
                uint64_t dst_addr = 0, dst_sz = 0;
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    dst_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    dst_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if ((dst_addr == 0 || dst_sz == 0) && num_c > 0) {
                    const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                    dst_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                    dst_sz = (w1 >> 16) & 0xFFFFu;
                }
                if (dst_addr != 0 && dst_sz >= 16) {
                    std::memset(fastmem_base_ + dst_addr, 0, static_cast<size_t>(dst_sz));
                    std::memcpy(fastmem_base_ + dst_addr, kUid, 16);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 5) { // GetProfile -> IProfile
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::AccProfile));
                return kResultSuccess;
            }
            if (cmd_id == 101) { // GetBaasAccountManagerForApplication -> IManagerForApplication
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::AccManager));
                return kResultSuccess;
            }
            if (cmd_id == 4 || cmd_id == 51 || cmd_id == 52) { // GetLastOpenedUser / TrySelectUserWithoutInteraction*
                WriteCmifResponse(tls, kResultSuccess, 0, kUid, 4, true);
                return kResultSuccess;
            }
            if (cmd_id == 50 || cmd_id == 100 || cmd_id == 140 || cmd_id == 150 || cmd_id == 160) {
                const uint32_t zero[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, true);
                return kResultSuccess;
            }
        }
        if (is_domain && dom_kind == DomainObjKind::AccProfile) {
            if (cmd_id == 0 || cmd_id == 1) {
                // IProfile::Get(0) writes 0x80-byte UserData out-buffer + returns ProfileBase (0x38B);
                // IProfile::GetBase(1) returns ProfileBase (0x38B = 14 words): uuid(16), ts(8), nickname(32).
                if (cmd_id == 0) {
                    const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                    const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                    const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                    const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                    const uint32_t raw_words = tls[1] & 0x3FFu;
                    const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                    const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
                    uint32_t dw = 2;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                    const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
                    uint64_t dst_addr = 0, dst_sz = 0;
                    if (num_b > 0) {
                        const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                        dst_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                        dst_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                                   (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    }
                    if ((dst_addr == 0 || dst_sz == 0) && num_c > 0) {
                        const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                        dst_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                        dst_sz = (w1 >> 16) & 0xFFFFu;
                    }
                    if (dst_addr != 0 && dst_sz > 0 && fastmem_base_ != nullptr) {
                        std::memset(fastmem_base_ + dst_addr, 0, static_cast<size_t>(dst_sz));
                    }
                }
                uint32_t base[14]{};
                std::memcpy(base, kUid, 16);
                base[4] = 1u;
                std::memcpy(reinterpret_cast<char*>(base) + 24, "Mariachii", 10);
                WriteCmifResponse(tls, kResultSuccess, 0, base, 14, true);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0u, 0u, 0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, true);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::AccManager) {
            // Standard Horizon OS offline response (Module 124, Desc 200: NetworkServiceAccountUnavailable).
            // Returning Success without an IAsyncContext on EnsureIdTokenCacheAsync (cmd 2) causes nnSdk's
            // online fiber to dereference obj=1/h=0 and call SetTerminateResult + svcBreak while holding
            // an internal nnSdk mutex, deadlocking later thread/vdec teardown on loading screens.
            constexpr uint64_t kResultNsaUnavailable = (200ull << 9) | 124ull;
            WriteCmifResponse(tls, kResultNsaUnavailable, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        WriteCmifResponse(tls, kResultSuccess, 0, kUid, cmd_id == 0 ? 2 : 4, is_domain);
        return kResultSuccess;
    } else if (svc == ServiceKind::Pctl) {
        const bool is_pctl_root = is_domain ? (dom_kind == DomainObjKind::Root)
                                            : (std::strcmp(handle_name_[slot], "pctl:svc") != 0);
        if ((cmd_id == 0 || cmd_id == 1) && is_pctl_root) { // CreateService / CreateServiceEx -> IParentalControlService
            if (is_domain) {
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::Generic));
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::Pctl);
                if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "pctl:svc", 9);
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
            return kResultSuccess;
        }
        const uint32_t zero[4] = {0, 0, 0, 0};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
        return kResultSuccess;
    } else if (svc == ServiceKind::AudRen) {
        static int s_aud_log = 0;
        if (s_aud_log < 30) {
            ++s_aud_log;
            platform::Log("aud: svc=%s(0x%x dom=%d) cmd=%u args=[0x%x 0x%x]",
                          handle_name_[slot], session_handle, is_domain ? 1 : 0, cmd_id, args[0], args[1]);
        }
        if (std::strcmp(handle_name_[slot], "aud:u") == 0) {
            // Switch 2 INx2AudioUserClient: cmd 0=In, 1=Out, 2=Renderer manager
            const ServiceKind sub_kind = (cmd_id == 1) ? ServiceKind::AudOut : ServiceKind::AudRen;
            if (is_domain) {
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::Generic));
            } else {
                const uint32_t sub_h = AllocHandle(sub_kind);
                if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], (cmd_id == 1) ? "audout:u" : "audren:u", 9);
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
            return kResultSuccess;
        }
        if (std::strcmp(handle_name_[slot], "audren:u") == 0) {
            if (cmd_id == 0 || cmd_id == 2 || cmd_id == 3 || cmd_id == 4) {
                if (cmd_id == 0 || cmd_id == 3) {
                    const uint32_t sr = args[0];
                    const uint32_t sc = args[1];
                    const uint32_t mb = args[2];
                    if (sr >= 8000u && sr <= 192000u) audren_sample_rate_ = sr;
                    if (sc >= 32u && sc <= 2048u) audren_sample_count_ = sc;
                    if (mb >= 1u && mb <= 256u) audren_mix_buffer_count_ = mb;
                    static int s_audren_open_log = 0;
                    if (s_audren_open_log < 8) {
                        ++s_audren_open_log;
                        const uint32_t tmem_h = GetCmifCopyHandle(tls, 0);
                        uint64_t tmem_va = 0u, tmem_sz = 0u;
                        if (tmem_h != 0u && tmem_lookup_fn_) {
                            tmem_lookup_fn_(tmem_lookup_ctx_, tmem_h, &tmem_va, &tmem_sz);
                        }
                        if (tmem_sz == 0u && sfci_pos + 4u + 16u <= 64u) {
                            tmem_sz = static_cast<uint64_t>(args[14]) |
                                      (static_cast<uint64_t>(args[15]) << 32);
                        }
                        platform::Log("audren: OpenAudioRenderer(tmem=0x%x va=0x%llx sz=0x%llx)",
                                      tmem_h, static_cast<unsigned long long>(tmem_va),
                                      static_cast<unsigned long long>(tmem_sz));
                    }
                    audren_started_ = false;
                    pthread_mutex_lock(&audren_mtx_);
                    audren_mixer_.SetStarted(false);
                    audio_out_.ClearAux();
                    pthread_mutex_unlock(&audren_mtx_);
                }
                if (is_domain) {
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::Generic));
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::AudRen);
                    const char* sub_name = (cmd_id == 2 || cmd_id == 4) ? "auddev:s" : "audren:s";
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], sub_name, 9);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            if (cmd_id == 1) { // GetWorkBufferSize(AudioRendererParameterInternal)
                AudioRendererParameterInternal ap{};
                if (sfci_pos + 4u + 13u <= 64u) {
                    std::memcpy(static_cast<void*>(&ap), args, sizeof(ap));
                } else {
                    ap.sample_rate = audren_sample_rate_;
                    ap.sample_count = audren_sample_count_;
                    ap.mixes = audren_mix_buffer_count_;
                }
                const uint64_t wb_sz = ComputeAudioRendererWorkBufferSize(ap);
                static int s_audren_gwb_log = 0;
                if (s_audren_gwb_log < 8) {
                    ++s_audren_gwb_log;
                    platform::Log(
                        "audren: GetWorkBufferSize(rev=0x%x sr=%u sc=%u mix=%u sub=%u v=%u sk=%u eff=%u pf=%u vd=%u si=%u sd=%d ext=%u) -> 0x%llx",
                        ap.revision, ap.sample_rate, ap.sample_count, ap.mixes, ap.sub_mixes,
                        ap.voices, ap.sinks, ap.effects, ap.perf_frames,
                        static_cast<unsigned>(ap.voice_drop_enabled), ap.splitter_infos,
                        ap.splitter_destinations, ap.external_context_size,
                        static_cast<unsigned long long>(wb_sz));
                }
                const uint32_t sz[2] = {
                    static_cast<uint32_t>(wb_sz & 0xFFFFFFFFull),
                    static_cast<uint32_t>(wb_sz >> 32),
                };
                WriteCmifResponse(tls, kResultSuccess, 0, sz, 2, is_domain);
                return kResultSuccess;
            }
        }
        if (std::strcmp(handle_name_[slot], "auddev:s") == 0) {
            if (cmd_id == 0 || cmd_id == 3 || cmd_id == 6 || cmd_id == 10 || cmd_id == 13 || cmd_id == 14) {
                // ListAudioDeviceName{,Auto} (0,6,14) -> "AudioTvOutput" + out_count=1
                // GetActiveAudio{,Output}DeviceName{,Auto} (3,10,13) -> "AudioTvOutput"
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                const uint32_t raw_words = tls[1] & 0x3FFu;
                const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
                uint64_t dst_addr = 0, dst_sz = 0;
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    dst_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    dst_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if ((dst_addr == 0 || dst_sz == 0) && num_c > 0) {
                    const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                    dst_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                    dst_sz = (w1 >> 16) & 0xFFFFu;
                }
                if (fastmem_base_ != nullptr && dst_addr != 0 && dst_sz >= 0x100u &&
                    dst_sz <= memory::kFastmemSize && dst_addr <= memory::kFastmemSize - dst_sz) {
                    std::memset(fastmem_base_ + dst_addr, 0, static_cast<size_t>(dst_sz));
                    std::memcpy(fastmem_base_ + dst_addr, "AudioTvOutput", 14);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst_addr, static_cast<size_t>(dst_sz));
                }
                if (cmd_id == 0 || cmd_id == 6 || cmd_id == 14) {
                    const uint32_t one[2] = {1u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, one, 2, is_domain);
                } else {
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                }
                return kResultSuccess;
            }
            if (cmd_id == 4 || cmd_id == 11 || cmd_id == 12) {
                // QueryAudioDeviceSystemEvent / InputEvent / OutputEvent -> dedicated event (never collide with 0x50000!)
                if (auddev_event_handle_ == 0u) {
                    auddev_event_handle_ = next_event_handle_++;
                    if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, auddev_event_handle_);
                } else if (cmd_id == 4 && signal_event_fn_) {
                    signal_event_fn_(signal_event_ctx_, auddev_event_handle_);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, auddev_event_handle_);
                return kResultSuccess;
            }
            if (cmd_id == 15 || cmd_id == 17) {
                // AcquireAudioInputDeviceNotification / AcquireAudioOutputDeviceNotification (FW 17.0.0+)
                if (auddev_notif_event_handle_ == 0u) {
                    auddev_notif_event_handle_ = next_event_handle_++;
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, auddev_notif_event_handle_);
                return kResultSuccess;
            }
            if (cmd_id == 5) { // GetActiveChannelCount -> 2
                const uint32_t ch[2] = {2u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, ch, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2 || cmd_id == 8) { // GetAudioDeviceOutputVolume{,Auto} -> 1.0f
                const uint32_t vol[2] = {0x3f800000u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, vol, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 1 || cmd_id == 7 || cmd_id == 16 || cmd_id == 18 || cmd_id == 19) {
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        // IAudioRenderer session (audren:s)
        if (cmd_id == 0) { // GetSampleRate
            const uint32_t v[2] = {audren_sample_rate_, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, v, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1) { // GetSampleCount
            const uint32_t v[2] = {audren_sample_count_, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, v, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2) { // GetMixBufferCount
            const uint32_t v[2] = {audren_mix_buffer_count_, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, v, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 3) { // GetState: 0=Started, 1=Stopped
            const uint32_t v[2] = {audren_started_ ? 0u : 1u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, v, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 4 || cmd_id == 10) { // RequestUpdate / RequestUpdateAuto
            const uint32_t num_x = (tls[0] >> 16) & 0xFu;
            const uint32_t num_a = (tls[0] >> 20) & 0xFu;
            const uint32_t num_b = (tls[0] >> 24) & 0xFu;
            const uint32_t num_w = (tls[0] >> 28) & 0xFu;
            const uint32_t raw_words = tls[1] & 0x3FFu;
            const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
            const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
            uint32_t dw = 2;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[dw++];
                if (sh & 1u) dw += 2;
                dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
            }
            const uint32_t x_start = dw;
            const uint32_t a_start = x_start + num_x * 2u;
            const uint32_t b_start = a_start + num_a * 3u;
            const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
            uint64_t a_addr = 0, a_sz = 0, b_addr = 0, b_sz = 0;
            if (num_a > 0) {
                const uint32_t w0 = tls[a_start], w1 = tls[a_start + 1], w2 = tls[a_start + 2];
                a_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            }
            if ((a_addr == 0 || a_sz == 0) && num_x > 0) {
                const uint32_t w0 = tls[x_start], w1 = tls[x_start + 1];
                a_sz = (w0 >> 16) & 0xFFFFu;
                a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
            }
            if (num_b > 0) {
                const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                b_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            }
            if ((b_addr == 0 || b_sz == 0) && num_c > 0) {
                const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                b_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                b_sz = (w1 >> 16) & 0xFFFFu;
            }
            int16_t stereo_240[audio::AudrenMixer::kFrameSamples * 2u]{};
            audio::AudrenMixer::UpdateStats astats{};
            pthread_mutex_unlock(&ipc_mtx_);
            pthread_mutex_lock(&audren_mtx_);
            const bool mixed = audren_mixer_.ProcessUpdate(fastmem_base_, a_addr, a_sz, b_addr, b_sz, stereo_240, &astats);
            if (mixed) {
                // Blend any concurrently pumped audsmx:u output frames into the audren grain.
                if (pthread_mutex_trylock(&audsmx_mtx_) == 0) {
                    const size_t mix_n = std::min<size_t>(audsmx_mix_cnt_, audio::AudrenMixer::kFrameSamples);
                    for (size_t fi = 0; fi < mix_n; ++fi) {
                        const size_t rp = (audsmx_mix_r_ + fi) & (kAudSmxMixFrames - 1u);
                        const int32_t l = static_cast<int32_t>(stereo_240[fi * 2u]) +
                                          static_cast<int32_t>(audsmx_mix_ring_[rp * 2u]);
                        const int32_t r = static_cast<int32_t>(stereo_240[fi * 2u + 1u]) +
                                          static_cast<int32_t>(audsmx_mix_ring_[rp * 2u + 1u]);
                        stereo_240[fi * 2u] = static_cast<int16_t>(std::clamp(l, -32768, 32767));
                        stereo_240[fi * 2u + 1u] = static_cast<int16_t>(std::clamp(r, -32768, 32767));
                    }
                    audsmx_mix_r_ = (audsmx_mix_r_ + mix_n) & (kAudSmxMixFrames - 1u);
                    audsmx_mix_cnt_ -= mix_n;
                    pthread_mutex_unlock(&audsmx_mtx_);
                }
                audio_out_.PushAuxStereoS16(stereo_240, audio::AudrenMixer::kFrameSamples);
            }
            pthread_mutex_unlock(&audren_mtx_);
            if (mixed) {
                const size_t buf_now = audio_out_.AuxBufferedFrames();
                if (audio_out_.IsRunning() && buf_now < 720u && signal_event_fn_) {
                    const uint32_t aev = audren_event_handle_.load(std::memory_order_acquire);
                    if (aev != 0u) signal_event_fn_(signal_event_ctx_, aev);
                }
                if (astats.frames_elapsed == 1u || (astats.frames_elapsed % 1000u) == 0u) {
                    platform::Log("audren: tick #%llu voices=%u/%u(adpcm=%u pcm=%u) mp=%u eff=%u sinks=%u peak=%u | buf=%zu out=%llu underruns=%llu hwopus=%llu",
                                  static_cast<unsigned long long>(astats.frames_elapsed),
                                  astats.active_voices, astats.total_voices,
                                  astats.adpcm_voices, astats.pcm_voices,
                                  astats.mem_pools, astats.effects, astats.sinks, astats.peak_abs_s16,
                                  buf_now,
                                  static_cast<unsigned long long>(audio_out_.TotalFramesOutput()),
                                  static_cast<unsigned long long>(audio_out_.UnderrunGrains()),
                                  static_cast<unsigned long long>(hwopus_pool_.TotalPacketsDecoded()));
                }
            }
            pthread_mutex_lock(&ipc_mtx_);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 5) { // Start
            audren_started_ = true;
            pthread_mutex_unlock(&ipc_mtx_);
            pthread_mutex_lock(&audren_mtx_);
            audren_mixer_.SetStarted(true);
            pthread_mutex_unlock(&audren_mtx_);
            pthread_mutex_lock(&ipc_mtx_);
            const uint32_t aev = audren_event_handle_.load(std::memory_order_acquire);
            if (aev != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, aev);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 6) { // Stop
            audren_started_ = false;
            pthread_mutex_unlock(&ipc_mtx_);
            pthread_mutex_lock(&audren_mtx_);
            audren_mixer_.SetStarted(false);
            pthread_mutex_unlock(&audren_mtx_);
            pthread_mutex_lock(&ipc_mtx_);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 7) { // QuerySystemEvent -> 200Hz hardware-paced audio event
            uint32_t ev = audren_event_handle_.load(std::memory_order_acquire);
            if (ev == 0u) {
                ev = next_event_handle_++;
                audren_event_handle_.store(ev, std::memory_order_release);
            }
            if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, ev);
            return kResultSuccess;
        }
        if (cmd_id == 8) { // SetRenderingTimeLimit
            const uint32_t lim = args[0];
            if (lim > 0u && lim <= 100u) audren_time_limit_ = lim;
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 9) { // GetRenderingTimeLimit
            const uint32_t v[2] = {audren_time_limit_, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, v, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 12) { // SetVoiceDropParameter
            audren_voice_drop_param_ = args[0];
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 13) { // GetVoiceDropParameter
            const uint32_t v[2] = {audren_voice_drop_param_, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, v, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 14) { // SetAsyncMemoryPoolControlEnabled (FW 23+)
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        const uint32_t zero_cfg[2] = {0u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, zero_cfg, 2, is_domain);
        return kResultSuccess;
    } else if (svc == ServiceKind::AudDmg) {
        constexpr uint64_t kAudResNotFound = 153u | (1u << 9);
        constexpr uint64_t kAudResOpFailed = 153u | (2u << 9);
        constexpr uint64_t kAudResNotSupported = 153u | (513u << 9);
        const bool is_mgr = is_domain ? (dom_kind == DomainObjKind::AudDmgMgr)
                                      : (std::strcmp(handle_name_[slot], "auddmg:m") == 0);
        if (!is_mgr) {
            if (cmd_id == 0) { // OpenVirtualDeviceManager
                if (is_domain) {
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::AudDmgMgr));
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::AudDmg);
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "auddmg:m", 9);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        auto copy_dev_name = [](uint8_t* dst, const char* s) {
            const size_t n = std::min<size_t>(std::strlen(s), 0xFFu);
            std::memcpy(dst, s, n);
            dst[n] = '\0';
        };
        if (cmd_id == 0) { // ListVirtualOutputDevices(u32 functionality)
            const uint32_t func = args[0];
            uint64_t out_va = 0, out_sz = 0;
            uint32_t cnt = 0;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && out_sz >= 0x100u &&
                out_va + 0x100u <= memory::kFastmemSize) {
                std::memset(fastmem_base_ + out_va, 0, 0x100u);
                copy_dev_name(fastmem_base_ + out_va, (func == 2u) ? "AudioVirtualInput0" : "AudioVirtualOutput0");
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, 0x100u);
                cnt = 1u;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, &cnt, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 100) { // GetDefaultVirtualOutputDevice(u32 functionality)
            const uint32_t func = args[0];
            uint64_t out_va = 0, out_sz = 0;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && out_sz > 0 &&
                out_va + out_sz <= memory::kFastmemSize) {
                const size_t n = std::min<size_t>(static_cast<size_t>(out_sz), 0x100u);
                std::memset(fastmem_base_ + out_va, 0, n);
                const char* nm = (func == 2u) ? "AudioVirtualInput0" : "AudioVirtualOutput0";
                const size_t cn = std::min<size_t>(std::strlen(nm), n > 0 ? n - 1u : 0u);
                std::memcpy(fastmem_base_ + out_va, nm, cn);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, n);
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 300) { // IsVirtualOutputDeviceStreamFormatSupported(u32 type, u32 ch, u32 rate, u32 func)
            const uint32_t stype = args[0];
            const uint32_t ch = args[1];
            const uint32_t rate = args[2];
            const uint32_t func = args[3];
            const bool fmt_ok = (stype == 2u || stype == 5u) && rate == 48000u;
            const bool supported = fmt_ok && ((func == 2u && (ch == 1u || ch == 2u)) ||
                                              (func == 1u && (ch == 2u || ch == 6u)));
            WriteCmifResponse(tls, supported ? kResultSuccess : kAudResNotSupported, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 401) { // GetVirtualOutputDeviceProperties(u32 functionality)
            const uint32_t func = args[0];
            const bool input = (func == 2u);
            uint8_t block[0x228]{};
            uint64_t in_va = 0, in_sz = 0;
            if (GetCmifSendBuffer(tls, 0, &in_va, &in_sz) && in_sz > 0 &&
                in_va + in_sz <= memory::kFastmemSize) {
                const size_t cn = std::min<size_t>(static_cast<size_t>(in_sz), 0xFFu);
                std::memcpy(block, fastmem_base_ + in_va, cn);
            }
            if (block[0] == 0) {
                copy_dev_name(block, input ? "AudioVirtualInput0" : "AudioVirtualOutput0");
            }
            auto put32 = [&](size_t off, uint32_t v) { std::memcpy(block + off, &v, 4u); };
            put32(0x100u, 3u);
            put32(0x104u, 2u);
            put32(0x108u, 2u); // matches auddev:s GetActiveChannelCount -> 2
            put32(0x10cu, 48000u);
            copy_dev_name(block + 0x110u, input ? "AudioBuiltInMicrophone" : "AudioTvOutput");
            const uint64_t latency_ns = 10'000'000ull;
            std::memcpy(block + 0x218u, &latency_ns, 8u);
            put32(0x220u, input ? 2u : 1u); // nonzero device id required by CreateStream
            uint64_t out_va = 0, out_sz = 0;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && out_sz > 0 &&
                out_va + out_sz <= memory::kFastmemSize) {
                const size_t n = std::min<size_t>(static_cast<size_t>(out_sz), sizeof(block));
                std::memcpy(fastmem_base_ + out_va, block, n);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, n);
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 500) { // AcquireStateChangeEvent
            if (auddmg_state_ev_ == 0u) auddmg_state_ev_ = next_event_handle_++;
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, auddmg_state_ev_);
            return kResultSuccess;
        }
        if (cmd_id == 700 || cmd_id == 800) { // AttachStream(id, func) / DetachStream(id)
            const uint32_t sid = args[0];
            const uint32_t func = args[1];
            uint64_t res = kResultSuccess;
            uint32_t sig_ev = 0;
            pthread_mutex_lock(&audsmx_mtx_);
            auto it = audsmx_streams_.find(sid);
            if (it == audsmx_streams_.end()) {
                res = kAudResNotFound;
            } else {
                auto& s = *it->second;
                if (cmd_id == 700 && func != (s.input_stream ? 2u : 1u)) {
                    res = kAudResNotSupported;
                } else if (!s.open || s.faulted) {
                    res = kAudResOpFailed;
                } else {
                    const bool want = (cmd_id == 700);
                    if (s.engaged != want) {
                        s.engaged = want;
                        sig_ev = s.state_event;
                    }
                }
            }
            pthread_mutex_unlock(&audsmx_mtx_);
            if (sig_ev != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, sig_ev);
            WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        const uint32_t zero[4] = {0, 0, 0, 0};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
        return kResultSuccess;
    } else if (svc == ServiceKind::AudSmx) {
        constexpr uint64_t kAudResNotFound = 153u | (1u << 9);
        constexpr uint64_t kAudResOpFailed = 153u | (2u << 9);
        constexpr uint64_t kAudResInsuffBuf = 153u | (4u << 9);
        constexpr uint64_t kAudResInvalidAddr = 153u | (42u << 9);
        constexpr uint64_t kAudResNotSupported = 153u | (513u << 9);
        constexpr uint64_t kAudResInvalidArg = 153u | (900u << 9);
        constexpr uint64_t kReadOff = 0x44u;
        constexpr uint64_t kWriteOff = 0x1004u;
        constexpr uint64_t kPayloadOff = 0x1040u;

        const bool is_root = is_domain ? (dom_kind == DomainObjKind::Root)
                                       : (std::strcmp(handle_name_[slot], "audsmx:u") == 0);
        const bool is_sess = is_domain ? (dom_kind == DomainObjKind::AudSmxSession)
                                       : (std::strcmp(handle_name_[slot], "audsmx:s") == 0);
        if (is_root) {
            if (cmd_id == 0) { // OpenUserSession
                if (is_domain) {
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::AudSmxSession));
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::AudSmx);
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "audsmx:s", 9);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (is_sess) {
            if (cmd_id == 1) { // CreateStream(u32 device, u32 flags, u64 aruid, u64 buffer, u64 size)
                const uint32_t device = args[0];
                const uint32_t flags = args[1];
                const uint64_t buf = static_cast<uint64_t>(args[4]) | (static_cast<uint64_t>(args[5]) << 32);
                const uint64_t sz = static_cast<uint64_t>(args[6]) | (static_cast<uint64_t>(args[7]) << 32);
                const bool input = (device == 2u);
                uint64_t res = kResultSuccess;
                if (device != 1u && device != 2u) {
                    res = kAudResInvalidArg;
                } else if (flags != (input ? 2u : 0x24u)) {
                    res = kAudResNotSupported;
                } else if (buf == 0 || (buf & 0xFFFu) != 0 || (sz & 0xFFFu) != 0 || sz < 0x2000u ||
                           buf + sz < buf || buf + sz > memory::kFastmemSize) {
                    res = kAudResInvalidAddr;
                }
                if (res != kResultSuccess) {
                    WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                if (guest_mem_ != nullptr) {
                    (void)guest_mem_->EnsureFastmemRangeResident(buf, static_cast<size_t>(sz));
                }
                auto st = std::make_shared<AudSmxStream>();
                st->buffer = buf;
                st->size = sz;
                st->creation_flags = flags;
                st->input_stream = input;
                st->state_event = next_event_handle_++;
                st->data_event = next_event_handle_++;
                pthread_mutex_lock(&audsmx_mtx_);
                const uint32_t sid = audsmx_next_id_++;
                st->id = sid;
                audsmx_streams_.emplace(sid, st);
                pthread_mutex_unlock(&audsmx_mtx_);
                platform::Log("audsmx: CreateStream id=%u dev=%u flags=0x%x buf=0x%llx sz=0x%llx",
                              sid, device, flags, static_cast<unsigned long long>(buf),
                              static_cast<unsigned long long>(sz));
                if (is_domain) {
                    const uint32_t dom_id = alloc_dom_obj(DomainObjKind::AudSmxStream);
                    pthread_mutex_lock(&audsmx_mtx_);
                    audsmx_dom_to_id_[dom_id] = sid;
                    pthread_mutex_unlock(&audsmx_mtx_);
                    WriteCmifResponse(tls, kResultSuccess, 0, &sid, 1, true, dom_id);
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::AudSmx);
                    if (sub_h != 0) {
                        std::memcpy(handle_name_[sub_h - 0x10000u], "audsmx:t", 9);
                        pthread_mutex_lock(&audsmx_mtx_);
                        audsmx_handle_to_id_[sub_h] = sid;
                        pthread_mutex_unlock(&audsmx_mtx_);
                    }
                    WriteCmifResponse(tls, kResultSuccess, sub_h, &sid, 1, false);
                }
                return kResultSuccess;
            }
            if (cmd_id == 2 || cmd_id == 3) { // EngageStreams / DisengageStreams
                const bool want = (cmd_id == 2);
                uint64_t in_va = 0, in_sz = 0;
                uint64_t res = kAudResInvalidArg;
                uint32_t sig_evs[16]{};
                uint32_t sig_cnt = 0;
                if (GetCmifSendBuffer(tls, 0, &in_va, &in_sz) && (in_sz % 4u) == 0 &&
                    in_va + in_sz <= memory::kFastmemSize) {
                    res = kResultSuccess;
                    pthread_mutex_lock(&audsmx_mtx_);
                    for (uint64_t off = 0; off < in_sz; off += 4u) {
                        uint32_t sid = 0;
                        std::memcpy(&sid, fastmem_base_ + in_va + off, 4u);
                        auto it = audsmx_streams_.find(sid);
                        if (it == audsmx_streams_.end()) {
                            res = kAudResNotFound;
                            break;
                        }
                        auto& s = *it->second;
                        if (!s.open || s.faulted) {
                            res = kAudResOpFailed;
                            break;
                        }
                        if (s.engaged != want) {
                            s.engaged = want;
                            if (sig_cnt < 16u && s.state_event != 0u) sig_evs[sig_cnt++] = s.state_event;
                        }
                    }
                    pthread_mutex_unlock(&audsmx_mtx_);
                }
                if (signal_event_fn_) {
                    for (uint32_t i = 0; i < sig_cnt; ++i) signal_event_fn_(signal_event_ctx_, sig_evs[i]);
                }
                WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        // Stream session (nx2:audsmx:u:stream)
        std::shared_ptr<AudSmxStream> st;
        pthread_mutex_lock(&audsmx_mtx_);
        if (is_domain) {
            auto dit = audsmx_dom_to_id_.find(in_dom_obj_id);
            if (dit != audsmx_dom_to_id_.end()) {
                auto sit = audsmx_streams_.find(dit->second);
                if (sit != audsmx_streams_.end()) st = sit->second;
            }
        } else {
            auto hit = audsmx_handle_to_id_.find(session_handle);
            if (hit != audsmx_handle_to_id_.end()) {
                auto sit = audsmx_streams_.find(hit->second);
                if (sit != audsmx_streams_.end()) st = sit->second;
            }
        }
        pthread_mutex_unlock(&audsmx_mtx_);
        if (!st) {
            WriteCmifResponse(tls, kAudResNotFound, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        auto align_up64 = [](uint64_t v, uint64_t a) { return (v + a - 1ull) & ~(a - 1ull); };
        if (cmd_id == 0) { // OpenStream(u32 sample_type, u32 ch, u32 rate, u32 frames, u32 prefill, u32 flags)
            const uint32_t stype = args[0];
            const uint32_t ch = args[1];
            const uint32_t rate = args[2];
            const uint32_t frames = args[3];
            const uint32_t prefill = args[4];
            const uint32_t flags = args[5];
            uint64_t res = kResultSuccess;
            uint32_t sig_state = 0, sig_data = 0;
            pthread_mutex_lock(&audsmx_mtx_);
            const bool fmt_ok = (stype == 2u || stype == 5u) && rate == 48000u &&
                                (st->input_stream ? (ch == 1u || ch == 2u) : (ch == 2u || ch == 6u));
            if (st->open) {
                res = kAudResOpFailed;
            } else if (!fmt_ok || prefill != 0u || flags != 0u) {
                res = kAudResNotSupported;
            } else if (frames == 0u || frames >= 0x7FFFFFFFu) {
                res = kAudResInvalidArg;
            } else {
                const uint64_t slots = static_cast<uint64_t>(frames) + 1ull;
                const uint32_t fbytes = ch * (stype == 2u ? 2u : 4u);
                const uint64_t ts_bytes = st->input_stream ? 0ull : (std::min<uint64_t>(16ull, slots) * 8ull);
                const uint64_t min_sz = align_up64(0x1000ull + align_up64(0x40ull + ts_bytes, 64ull) +
                                                   align_up64(slots * fbytes, 64ull), 0x1000ull);
                if (st->size < min_sz || kPayloadOff + slots * fbytes > st->size) {
                    res = kAudResInsuffBuf;
                } else {
                    const uint32_t r = __atomic_load_n(reinterpret_cast<uint32_t*>(fastmem_base_ + st->buffer + kReadOff), __ATOMIC_ACQUIRE);
                    const uint32_t w = __atomic_load_n(reinterpret_cast<uint32_t*>(fastmem_base_ + st->buffer + kWriteOff), __ATOMIC_ACQUIRE);
                    if (r >= slots || w >= slots) {
                        res = kAudResInvalidAddr;
                    } else {
                        st->sample_type = stype;
                        st->channels = ch;
                        st->sample_rate = rate;
                        st->frame_bytes = fbytes;
                        st->slots = static_cast<uint32_t>(slots);
                        st->consumer = st->input_stream ? w : r;
                        st->faulted = false;
                        st->open = true;
                        st->engaged = false;
                        st->gain = 1.0f;
                        sig_state = st->state_event;
                        const uint32_t filled = static_cast<uint32_t>((static_cast<uint64_t>(w) + slots - r) % slots);
                        const uint32_t avail = st->input_stream ? filled : (st->slots - 1u - filled);
                        if (st->data_mode == 2u && avail >= static_cast<uint32_t>(st->threshold)) {
                            sig_data = st->data_event;
                        }
                    }
                }
            }
            pthread_mutex_unlock(&audsmx_mtx_);
            if (signal_event_fn_) {
                if (sig_state != 0u) signal_event_fn_(signal_event_ctx_, sig_state);
                if (sig_data != 0u) signal_event_fn_(signal_event_ctx_, sig_data);
            }
            platform::Log("audsmx: OpenStream id=%u type=%u ch=%u rate=%u frames=%u -> 0x%llx",
                          st->id, stype, ch, rate, frames, static_cast<unsigned long long>(res));
            WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1) { // CloseStream
            uint32_t sig_state = 0;
            pthread_mutex_lock(&audsmx_mtx_);
            st->open = false;
            st->engaged = false;
            st->data_mode = 0u;
            sig_state = st->state_event;
            pthread_mutex_unlock(&audsmx_mtx_);
            if (sig_state != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, sig_state);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2) { // GetStreamState
            pthread_mutex_lock(&audsmx_mtx_);
            const uint32_t state = (st->open && !st->faulted) ? (st->engaged ? 2u : 1u) : 0u;
            pthread_mutex_unlock(&audsmx_mtx_);
            WriteCmifResponse(tls, kResultSuccess, 0, &state, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 3) { // GetStreamGain
            pthread_mutex_lock(&audsmx_mtx_);
            const float g = st->gain;
            pthread_mutex_unlock(&audsmx_mtx_);
            uint32_t bits = 0;
            std::memcpy(&bits, &g, 4u);
            WriteCmifResponse(tls, kResultSuccess, 0, &bits, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 4) { // SetStreamGain(f32 gain, u32 pad, s64 ramp_ns)
            float g = 1.0f;
            std::memcpy(&g, &args[0], 4u);
            const int64_t ramp = static_cast<int64_t>(static_cast<uint64_t>(args[2]) |
                                                      (static_cast<uint64_t>(args[3]) << 32));
            uint64_t res = kResultSuccess;
            if (ramp != 0) {
                res = kAudResNotSupported;
            } else if (!std::isfinite(g) || g < 0.0f || g > 128.0f) {
                res = kAudResInvalidArg;
            } else {
                pthread_mutex_lock(&audsmx_mtx_);
                st->gain = g;
                pthread_mutex_unlock(&audsmx_mtx_);
            }
            WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 5) { // AcquireStateChangeEvent
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, st->state_event);
            return kResultSuccess;
        }
        if (cmd_id == 6 || cmd_id == 12) { // ReleaseStateChangeEvent / RenameStream
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 7) { // AcquireDataEvent(u32 mode, s32 threshold)
            const uint32_t mode = args[0];
            const int32_t thresh = static_cast<int32_t>(args[1]);
            uint64_t res = kResultSuccess;
            uint32_t sig_data = 0;
            uint32_t copy_ev = 0;
            pthread_mutex_lock(&audsmx_mtx_);
            if (mode != 0u && mode != 2u) {
                res = kAudResNotSupported;
            } else if (!st->open || st->faulted || thresh < 0 || static_cast<uint32_t>(thresh) >= st->slots) {
                res = kAudResInvalidArg;
            } else {
                const uint32_t r = __atomic_load_n(reinterpret_cast<uint32_t*>(fastmem_base_ + st->buffer + kReadOff), __ATOMIC_ACQUIRE);
                const uint32_t w = __atomic_load_n(reinterpret_cast<uint32_t*>(fastmem_base_ + st->buffer + kWriteOff), __ATOMIC_ACQUIRE);
                if ((st->input_stream ? w : r) != st->consumer || r >= st->slots || w >= st->slots) {
                    st->faulted = true;
                    st->engaged = false;
                    res = kAudResInvalidAddr;
                } else {
                    st->data_mode = mode;
                    st->threshold = thresh;
                    copy_ev = st->data_event;
                    const uint32_t filled = static_cast<uint32_t>((static_cast<uint64_t>(w) + st->slots - r) % st->slots);
                    const uint32_t avail = st->input_stream ? filled : (st->slots - 1u - filled);
                    if (mode == 2u && avail >= static_cast<uint32_t>(thresh)) {
                        sig_data = st->data_event;
                    }
                }
            }
            pthread_mutex_unlock(&audsmx_mtx_);
            if (sig_data != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, sig_data);
            WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain, 0, copy_ev);
            return kResultSuccess;
        }
        if (cmd_id == 8) { // ReleaseDataEvent
            pthread_mutex_lock(&audsmx_mtx_);
            st->data_mode = 0u;
            st->threshold = 0;
            pthread_mutex_unlock(&audsmx_mtx_);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 9 || cmd_id == 10) { // ClockStream / PrimeStream -> NotSupported
            WriteCmifResponse(tls, kAudResNotSupported, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 11) { // PurgeStream(u32 frames) -> u32 purged
            const uint32_t req = args[0];
            uint32_t purged = 0;
            uint64_t res = kAudResOpFailed;
            uint32_t sig_data = 0;
            pthread_mutex_lock(&audsmx_mtx_);
            if (st->open && !st->faulted) {
                auto* rptr = reinterpret_cast<uint32_t*>(fastmem_base_ + st->buffer + kReadOff);
                auto* wptr = reinterpret_cast<uint32_t*>(fastmem_base_ + st->buffer + kWriteOff);
                for (uint32_t attempt = 0; attempt < 8u; ++attempt) {
                    uint32_t r = __atomic_load_n(rptr, __ATOMIC_ACQUIRE);
                    const uint32_t w = __atomic_load_n(wptr, __ATOMIC_ACQUIRE);
                    if ((st->input_stream ? w : r) != st->consumer || r >= st->slots || w >= st->slots) {
                        st->faulted = true;
                        st->engaged = false;
                        res = kAudResInvalidAddr;
                        break;
                    }
                    const uint32_t filled = static_cast<uint32_t>((static_cast<uint64_t>(w) + st->slots - r) % st->slots);
                    const uint32_t cnt = (req == 0u) ? filled : std::min(req, filled);
                    const uint32_t next = (r + cnt) % st->slots;
                    if (!__atomic_compare_exchange_n(rptr, &r, next, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                        continue;
                    }
                    if (!st->input_stream) st->consumer = next;
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), st->buffer + kReadOff, 4u);
                    purged = cnt;
                    res = kResultSuccess;
                    const uint32_t filled2 = static_cast<uint32_t>((static_cast<uint64_t>(w) + st->slots - next) % st->slots);
                    const uint32_t avail = st->input_stream ? filled2 : (st->slots - 1u - filled2);
                    if (st->data_mode == 2u && avail >= static_cast<uint32_t>(st->threshold)) {
                        sig_data = st->data_event;
                    }
                    break;
                }
            }
            pthread_mutex_unlock(&audsmx_mtx_);
            if (sig_data != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, sig_data);
            WriteCmifResponse(tls, res, 0, &purged, 1, is_domain);
            return kResultSuccess;
        }
        WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
        return kResultSuccess;
    } else if (svc == ServiceKind::Am) {
        if (!is_domain) {
            // Non-domain unit-test fast path: cmd 0 -> InFocus (1)
            const uint32_t focus[2] = {1, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, focus, 2);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::Root) {
            // IApplicationProxyService: cmd 0 / cmd 10 -> OpenApplicationProxy
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::AmProxy));
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmProxy) {
            DomainObjKind sub = DomainObjKind::AmGeneric;
            if (cmd_id == 0) sub = DomainObjKind::AmCommonStateGetter;
            else if (cmd_id == 1) sub = DomainObjKind::AmSelfController;
            else if (cmd_id == 2) sub = DomainObjKind::AmWindowController;
            else if (cmd_id == 3) sub = DomainObjKind::AmAudioController;
            else if (cmd_id == 4) sub = DomainObjKind::AmDisplayController;
            else if (cmd_id == 11) sub = DomainObjKind::AmLibraryAppletCreator;
            else if (cmd_id == 20) sub = DomainObjKind::AmAppFunctions;
            else if (cmd_id == 60) sub = DomainObjKind::AmGraphicsScaleController;
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(sub));
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmLibraryAppletCreator) {
            if (cmd_id == 0 || cmd_id == 3) { // CreateLibraryApplet / CreateLibraryAppletEx
                const uint32_t raw_id = args[0];
                const uint32_t norm_id = (raw_id > 0xFFu) ? (raw_id & 0xFFu) : raw_id;
                const uint32_t mode = args[1];
                const uint32_t acc_id = alloc_dom_obj(DomainObjKind::AmLibraryAppletAccessor);
                LibraryAppletState st{};
                st.applet_id = norm_id;
                st.mode = mode;
                st.state_changed_ev = AllocEventHandle();
                st.pop_out_ev = AllocEventHandle();
                st.pop_interactive_ev = AllocEventHandle();
                st.unknown170_ev = AllocEventHandle();
                if (norm_id == 0x11u) {
                    st.keyboard = keyboard_.Create(mode, {
                        st.state_changed_ev, st.pop_out_ev, st.pop_interactive_ev,
                        signal_event_ctx_, signal_event_fn_, clear_event_fn_, &am_focus_msg_sent_}, button_map_);
                }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, st.unknown170_ev);
                if (am_launchable_ev_ != 0 && signal_event_fn_) {
                    signal_event_fn_(signal_event_ctx_, am_launchable_ev_);
                }
                am_applets_[acc_id] = st;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, acc_id);
                return kResultSuccess;
            }
            if (cmd_id == 10 || cmd_id == 11 || cmd_id == 12) { // CreateStorage / CreateTransferMemoryStorage / CreateHandleStorage
                const uint64_t raw_sz = (cmd_id == 11)
                                            ? (static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32))
                                            : (static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32));
                const size_t sz = (raw_sz <= 4ull * 1024 * 1024) ? static_cast<size_t>(raw_sz) : (4ull * 1024 * 1024);
                const uint32_t st_id = alloc_dom_obj(DomainObjKind::AmStorage);
                am_storages_[st_id] = std::make_shared<std::vector<uint8_t>>(sz, 0u);
                uint64_t tmem_va = 0, tmem_sz = 0;
                if (cmd_id == 11 && tmem_lookup_fn_ && fastmem_base_ && sz &&
                    tmem_lookup_fn_(tmem_lookup_ctx_, GetCmifCopyHandle(tls, 0), &tmem_va, &tmem_sz)) {
                    const size_t bytes = std::min<uint64_t>(sz, tmem_sz);
                    if (bytes && tmem_va <= memory::kFastmemSize - bytes)
                        std::memcpy(am_storages_[st_id]->data(), fastmem_base_ + tmem_va, bytes);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, st_id);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmLibraryAppletAccessor) {
            auto& st = am_applets_[in_dom_obj_id];
            if (st.keyboard && (cmd_id == 1 || cmd_id == 10 || cmd_id == 20 || cmd_id == 25 ||
                               cmd_id == 30 || (cmd_id >= 100 && cmd_id <= 104))) {
                SoftwareKeyboard::Storage input;
                if ((cmd_id == 100 || cmd_id == 103) && sfci_pos >= 4u) {
                    const auto header = tls[sfci_pos - 4u];
                    const auto pos = sfci_pos + (((header >> 16) + 3u) >> 2);
                    if ((header & 0xff00u) && pos < 64u) {
                        auto it = am_storages_.find(tls[pos]);
                        if (it != am_storages_.end()) input = it->second;
                    }
                }
                auto reply = keyboard_.Command(st.keyboard, cmd_id, input, platform::NowNs());
#ifndef MARIACHII_HOST_BUILD
                if (recorder_ && perf_overlay_ && keyboard_.Visible() && !gpu_thread_started_)
                    EnsureGpuThreadStarted();
#endif
                uint32_t obj = 0;
                if (reply.storage) {
                    obj = alloc_dom_obj(DomainObjKind::AmStorage);
                    am_storages_[obj] = std::move(reply.storage);
                }
                const uint32_t value[]{reply.value, 0u};
                WriteCmifResponse(tls, reply.result, 0, cmd_id == 1 ? value : nullptr,
                                  cmd_id == 1 ? 2u : 0u, true, obj);
                return kResultSuccess;
            }
            if (cmd_id == 0) { // GetAppletStateChangedEvent
                if (st.state_changed_ev == 0) st.state_changed_ev = AllocEventHandle();
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, st.state_changed_ev);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // IsCompleted
                const uint32_t out[2] = {st.completed ? 1u : 0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 10) { // Start -> complete immediately & signal state + pop-out + focus regained
                st.completed = true;
                am_focus_msg_sent_ = false;
                if (st.state_changed_ev != 0 && signal_event_fn_) signal_event_fn_(signal_event_ctx_, st.state_changed_ev);
                if (st.pop_out_ev != 0 && signal_event_fn_) signal_event_fn_(signal_event_ctx_, st.pop_out_ev);
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, 0x50000u);
                platform::Log("am: LibraryApplet Start(obj=%u id=0x%x) -> completed", in_dom_obj_id, st.applet_id);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 20 || cmd_id == 25 || cmd_id == 30) { // RequestExit / Terminate / GetResult
                st.completed = true;
                if (st.state_changed_ev != 0 && signal_event_fn_) signal_event_fn_(signal_event_ctx_, st.state_changed_ev);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 100 || cmd_id == 102 || cmd_id == 103) { // PushInData / PushExtraStorage / PushInteractiveInData
                if (cmd_id == 100 && st.applet_id == 0x0Cu && is_domain && sfci_pos >= 4u) {
                    const uint32_t dom_hdr0 = tls[sfci_pos - 4u];
                    const uint32_t num_in_objs = (dom_hdr0 >> 8) & 0xFFu;
                    const uint32_t data_len = (dom_hdr0 >> 16) & 0xFFFFu;
                    const uint32_t obj_pos = sfci_pos + ((data_len + 3u) >> 2);
                    if (num_in_objs >= 1u && obj_pos < 64u) {
                        const uint32_t st_obj = tls[obj_pos];
                        auto sit = am_storages_.find(st_obj);
                        if (sit != am_storages_.end() && sit->second != nullptr) {
                            const auto& d = *sit->second;
                            // ControllerSupportArgOld (0x21C) / ControllerSupportArgNew (0x430+)
                            if (d.size() == 0x21Cu || d.size() >= 0x430u) {
                                st.ctrl_min_players = static_cast<int8_t>(d[0]);
                                st.ctrl_max_players = static_cast<int8_t>(d[1]);
                                st.ctrl_single_mode = (d[5] != 0u);
                                st.ctrl_has_user_arg = true;
                            }
                        }
                    }
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 101) { // PopOutData -> IStorage
                if (st.out_data_popped) {
                    WriteCmifResponse(tls, 0x480ull, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                st.out_data_popped = true;
                const uint32_t out_st = alloc_dom_obj(DomainObjKind::AmStorage);
                auto buf = std::make_shared<std::vector<uint8_t>>();
                if (st.applet_id == 0x0Cu) {
                    // Refresh live pads before computing ControllerSupportResultInfo (12B):
                    // { s8 player_count; pad[3]; u32 selected_id; u32 result; }
                    const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                    if (hva != 0u) UpdateHidSharedMemory(hva);
                    pthread_mutex_lock(&hid_mtx_);
                    const uint32_t conn_mask = hid_connected_player_mask_;
                    const uint32_t phys_connected = pads_.ConnectedCount();
                    const bool is_hh = (hid_slot_active_style_[8] != 0u && hid_slot_active_style_[0] == 0u);
                    pthread_mutex_unlock(&hid_mtx_);
                    uint32_t active_players = 0u;
                    for (uint32_t p = 0u; p < platform::kMaxControllers; ++p) {
                        if ((conn_mask & (1u << p)) != 0u) ++active_players;
                    }
                    if (!st.ctrl_single_mode && phys_connected > active_players) {
                        active_players = phys_connected;
                    }
                    if (active_players == 0u) active_players = 1u;
                    uint32_t player_count = 1u;
                    uint32_t res_code = 0u; // ControllerSupportResult::Success
                    if (st.ctrl_single_mode) {
                        player_count = 1u;
                    } else {
                        const uint32_t min_p = (st.ctrl_has_user_arg && st.ctrl_min_players > 0)
                                                   ? static_cast<uint32_t>(st.ctrl_min_players)
                                                   : 1u;
                        const uint32_t max_p = (st.ctrl_has_user_arg && st.ctrl_max_players > 0)
                                                   ? static_cast<uint32_t>(st.ctrl_max_players)
                                                   : platform::kMaxControllers;
                        player_count = (active_players < max_p) ? active_players : max_p;
                        if (player_count < min_p) {
                            res_code = 2u; // ControllerSupportResult::Cancel
                        }
                    }
                    const uint32_t sel_id = is_hh ? 0x20u : 0u;
                    buf->assign(12u, 0u);
                    (*buf)[0] = static_cast<uint8_t>(player_count);
                    std::memcpy(buf->data() + 4u, &sel_id, sizeof(sel_id));
                    std::memcpy(buf->data() + 8u, &res_code, sizeof(res_code));
                    platform::Log("am: ControllerSupport result=%u player_count=%u selected_id=0x%x (req min=%d max=%d single=%u active=%u)",
                                  res_code, player_count, sel_id,
                                  static_cast<int>(st.ctrl_min_players), static_cast<int>(st.ctrl_max_players),
                                  st.ctrl_single_mode ? 1u : 0u, active_players);
                } else if (st.applet_id == 0x10u) {
                    // ProfileSelect UiReturnArg (24B): result=0, uuid=kUid
                    static constexpr uint32_t kUid[4] = {0x4D415249u, 0x41434849u, 1u, 0u};
                    buf->assign(24u, 0u);
                    std::memcpy(buf->data() + 8, kUid, 16);
                } else {
                    buf->assign(16u, 0u);
                }
                am_storages_[out_st] = std::move(buf);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, out_st);
                return kResultSuccess;
            }
            if (cmd_id == 104) { // PopInteractiveOutData -> ResultNoDataInChannel
                WriteCmifResponse(tls, 0x480ull, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 105) { // GetPopOutDataEvent
                if (st.pop_out_ev == 0) st.pop_out_ev = AllocEventHandle();
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, st.pop_out_ev);
                return kResultSuccess;
            }
            if (cmd_id == 106) { // GetPopInteractiveOutDataEvent
                if (st.pop_interactive_ev == 0) st.pop_interactive_ev = AllocEventHandle();
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, st.pop_interactive_ev);
                return kResultSuccess;
            }
            if (cmd_id == 120) { // GetLibraryAppletInfo
                const uint32_t info[2] = {st.applet_id, st.mode};
                WriteCmifResponse(tls, kResultSuccess, 0, info, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 160) { // GetIndirectLayerConsumerHandle
                const uint32_t out[2] = {0xdeadbeefu, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 170) { // Unknown170 (FW 22.0.0+ ready/startable event)
                if (st.unknown170_ev == 0) st.unknown170_ev = AllocEventHandle();
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, st.unknown170_ev);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, st.unknown170_ev);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0u, 0u, 0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmGraphicsScaleController) {
            if (cmd_id == 10) { // Switch 2 GetCurrentGraphicsScale -> 10 (scale enum 0), 0, 0
                const uint32_t out[3] = {10u, 0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 3, true);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmCommonStateGetter) {
            if (cmd_id == 0) { // GetEventHandle -> 0x50000 (initially signaled for initial focus message!)
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, 0x50000u);
                return kResultSuccess;
            }
            if (cmd_id == 90) { // GetAcquireSleepLockEvent
                if (am_sleep_lock_ev_ == 0u) am_sleep_lock_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_sleep_lock_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // ReceiveMessage -> 15 (InFocusStateChanged) once, then clear 0x50000 & return ResultNoMessages (0x680)
                if (!am_focus_msg_sent_) {
                    am_focus_msg_sent_ = true;
                    const uint32_t msg[2] = {15u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, msg, 2, true);
                } else {
                    if (clear_event_fn_) clear_event_fn_(signal_event_ctx_, 0x50000u);
                    WriteCmifResponse(tls, 0x680ull, 0, nullptr, 0, true);
                }
                return kResultSuccess;
            }
            if (cmd_id == 5 || cmd_id == 6 || cmd_id == 9) { // OperationMode=1, PerformanceMode=1, FocusState=1
                const uint32_t val[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, val, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 60) { // GetDefaultDisplayResolution -> 1920x1080
                const uint32_t res[2] = {1920u, 1080u};
                WriteCmifResponse(tls, kResultSuccess, 0, res, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 61) { // GetDefaultDisplayResolutionChangeEvent -> event copy handle (never signaled)
                if (am_disp_res_change_ev_ == 0u) am_disp_res_change_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_disp_res_change_ev_);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmWindowController) {
            if (cmd_id == 1) { // GetAppletResourceUserId -> 1
                const uint32_t aruid[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, aruid, 2, true);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmSelfController) {
            if (cmd_id == 9) { // GetLibraryAppletLaunchableEvent -> signaled event handle
                if (am_launchable_ev_ == 0) am_launchable_ev_ = next_event_handle_++;
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, am_launchable_ev_);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_launchable_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 40 || cmd_id == 41) { // CreateManagedDisplayLayer -> layer_id = 1
                const uint32_t layer[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, layer, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 44) { // CreateManagedDisplaySeparableLayer -> {layer_id=1, recording_layer_id=0}
                const uint32_t layers[4] = {1u, 0u, 0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, layers, 4, true);
                return kResultSuccess;
            }
            if (cmd_id == 0 || cmd_id == 91) { // Exit / GetAccumulatedSuspendedTickChangedEvent
                uint32_t ev = 0u;
                if (cmd_id == 91) {
                    if (am_susp_tick_ev_ == 0u) am_susp_tick_ev_ = next_event_handle_++;
                    ev = am_susp_tick_ev_;
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, ev);
                return kResultSuccess;
            }
            if (cmd_id == 2000) { // Switch 2 GetNx2GraphicsSystemSession -> raw copy handle (TIPC nx2:gsv)
                const uint32_t h = AllocHandle(ServiceKind::Nx2Gsv);
                if (h != 0) {
                    handle_is_domain_[h - 0x10000u] = false;
                    std::memcpy(handle_name_[h - 0x10000u], "nx2:gsv", 8);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, h);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmAppFunctions) {
            if (cmd_id == 1) { // PopLaunchParameter(LaunchParameterKind: 1=UserChannel, 2=AccountPreselectedUser)
                const uint32_t kind = args[0];
                if (kind != 2u || am_preselected_user_popped_) {
                    platform::Log("am: PopLaunchParameter(kind=%u) -> ResultNoDataInChannel", kind);
                    WriteCmifResponse(tls, 0x480ull, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                am_preselected_user_popped_ = true;
                struct PreselectedUserParam {
                    uint32_t magic;
                    uint32_t is_account_selected;
                    uint32_t uid[4];
                    uint8_t pad[0x70];
                };
                PreselectedUserParam param{};
                param.magic = 0xC79497CAu;
                param.is_account_selected = 1u;
                param.uid[0] = 0x4D415249u;
                param.uid[1] = 0x41434849u;
                param.uid[2] = 1u;
                param.uid[3] = 0u;
                const uint32_t st_id = alloc_dom_obj(DomainObjKind::AmStorage);
                auto buf = std::make_shared<std::vector<uint8_t>>(sizeof(param), 0u);
                std::memcpy(buf->data(), &param, sizeof(param));
                am_storages_[st_id] = std::move(buf);
                platform::Log("am: PopLaunchParameter(kind=%u) -> PreselectedUser obj=%u", kind, st_id);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, st_id);
                return kResultSuccess;
            }
            if (cmd_id == 123) { // GetPreviousProgramIndex -> -1 (not launched from another program)
                const uint32_t neg1[2] = {0xFFFFFFFFu, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, neg1, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 21) { // GetDesiredLanguage
                const uint64_t code = ResolveDesiredLanguageCode(supported_languages_, system_language_);
                const uint32_t lang[2] = {static_cast<uint32_t>(code & 0xFFFFFFFFull),
                                          static_cast<uint32_t>(code >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, lang, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 23) { // GetDisplayVersion -> DisplayVersion (16-byte NUL-terminated string)
                uint32_t ver_words[4]{};
                const std::string& v = display_version_.empty() ? std::string("1.0.0") : display_version_;
                const size_t n = std::min<size_t>(v.size(), 15u);
                std::memcpy(ver_words, v.data(), n);
                platform::Log("am: GetDisplayVersion -> \"%s\"", reinterpret_cast<const char*>(ver_words));
                WriteCmifResponse(tls, kResultSuccess, 0, ver_words, 4, true);
                return kResultSuccess;
            }
            if (cmd_id == 27) { // CreateCacheStorage -> (target_media=1 NAND, required_size=0)
                const uint32_t out[4] = {1u, 0u, 0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 4, true);
                return kResultSuccess;
            }
            if (cmd_id == 28) { // GetSaveDataSizeMax -> (max_normal_size, max_journal_size)
                const uint32_t out[4] = {0x0FFFFFFFu, 0u, 0x0FFFFFFFu, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 4, true);
                return kResultSuccess;
            }
            if (cmd_id == 29) { // GetCacheStorageMax -> (index_max=1, max_data_and_journal_size=64MiB)
                const uint32_t out[4] = {1u, 0u, 0x4000000u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 4, true);
                return kResultSuccess;
            }
            if (cmd_id == 37) { // GetLimitedApplicationLicenseUpgradableEvent
                if (am_license_upgrade_ev_ == 0u) am_license_upgrade_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_license_upgrade_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 130) { // GetGpuErrorDetectedSystemEvent -> copy event handle
                if (am_gpu_err_ev_ == 0u) am_gpu_err_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_gpu_err_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 140) { // GetFriendInvitationStorageChannelEvent
                if (am_friend_invite_ev_ == 0u) am_friend_invite_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_friend_invite_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 141 || cmd_id == 151) { // TryPopFrom{FriendInvitation,Notification}StorageChannel -> ResultNoDataInChannel
                WriteCmifResponse(tls, 0x480ull, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 150) { // GetNotificationStorageChannelEvent
                if (am_notif_channel_ev_ == 0u) am_notif_channel_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_notif_channel_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 160) { // GetHealthWarningDisappearedSystemEvent (already disappeared -> signaled)
                if (am_health_warning_ev_ == 0u) {
                    am_health_warning_ev_ = next_event_handle_++;
                    if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, am_health_warning_ev_);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_health_warning_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 22) { // SetTerminateResult
                const uint32_t term_res = args[0];
                platform::Log("am: SetTerminateResult(0x%08x mod=%u desc=%u)",
                              term_res, term_res & 0x1ffu, term_res >> 9);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 210) { // GetOperationModeRefreshEvent
                if (am_op_mode_refresh_ev_ == 0u) am_op_mode_refresh_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_op_mode_refresh_ev_);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmStorage) {
            if (cmd_id == 0 || cmd_id == 1) { // IStorage::Open / OpenTransferStorage -> IStorageAccessor
                const uint32_t acc_id = alloc_dom_obj(DomainObjKind::AmStorageAccessor);
                auto it = am_storages_.find(in_dom_obj_id);
                if (it != am_storages_.end()) am_storages_[acc_id] = it->second;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, acc_id);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmStorageAccessor) {
            auto it = am_storages_.find(in_dom_obj_id);
            const std::shared_ptr<std::vector<uint8_t>> buf =
                (it != am_storages_.end()) ? it->second : nullptr;
            if (cmd_id == 0) { // GetSize
                const uint64_t sz = buf ? static_cast<uint64_t>(buf->size()) : 0ull;
                const uint32_t out[2] = {static_cast<uint32_t>(sz & 0xFFFFFFFFu), static_cast<uint32_t>(sz >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 10) { // Write(InBuffer<AutoSelect>, s64 offset)
                const uint64_t ofs = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t a_start = dw + num_x * 2u;
                uint64_t src_addr = 0, src_sz = 0;
                if (num_a > 0) {
                    const uint32_t w0 = tls[a_start], w1 = tls[a_start + 1], w2 = tls[a_start + 2];
                    src_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    src_addr = static_cast<uint64_t>(w1) |
                               (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if ((src_addr == 0 || src_sz == 0) && num_x > 0) {
                    const uint32_t w0 = tls[dw], w1 = tls[dw + 1];
                    src_sz = (w0 >> 16) & 0xFFFFu;
                    src_addr = static_cast<uint64_t>(w1) |
                               (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
                }
                if (buf && src_addr != 0 && src_sz > 0 && ofs < buf->size()) {
                    const size_t avail = buf->size() - static_cast<size_t>(ofs);
                    const size_t n = src_sz < avail ? static_cast<size_t>(src_sz) : avail;
                    std::memcpy(buf->data() + ofs, fastmem_base_ + src_addr, n);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 11) { // Read(OutBuffer<AutoSelect>, s64 offset)
                const uint64_t ofs = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                const uint32_t raw_words = tls[1] & 0x3FFu;
                const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
                const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
                uint64_t dst_addr = 0, dst_sz = 0;
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    dst_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    dst_addr = static_cast<uint64_t>(w1) |
                               (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if ((dst_addr == 0 || dst_sz == 0) && num_c > 0) {
                    const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                    dst_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                    dst_sz = (w1 >> 16) & 0xFFFFu;
                }
                if (buf && dst_addr != 0 && dst_sz > 0 && ofs < buf->size()) {
                    const size_t avail = buf->size() - static_cast<size_t>(ofs);
                    const size_t n = dst_sz < avail ? static_cast<size_t>(dst_sz) : avail;
                    std::memcpy(fastmem_base_ + dst_addr, buf->data() + ofs, n);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst_addr, n);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        const uint32_t zero[4] = {0, 0, 0, 0};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, true);
        return kResultSuccess;
    } else if (svc == ServiceKind::Time) {
        DomainObjKind eff_kind = dom_kind;
        if (!is_domain) {
            if (std::strcmp(handle_name_[slot], "time:tz") == 0) eff_kind = DomainObjKind::TimeZone;
            else if (std::strcmp(handle_name_[slot], "time:stdy") == 0) eff_kind = DomainObjKind::TimeSteadyClock;
            else if (std::strcmp(handle_name_[slot], "time:clk") == 0) eff_kind = DomainObjKind::TimeClock;
            else {
                eff_kind = DomainObjKind::Root;
                if (cmd_id == 0 && (tls[1] & 0x3FFu) == 4u) { // Synthetic Phase 2 test fast path
                    struct timespec ts {};
                    clock_gettime(CLOCK_REALTIME, &ts);
                    const uint64_t epoch = static_cast<uint64_t>(ts.tv_sec);
                    const uint32_t out[2] = {static_cast<uint32_t>(epoch & 0xFFFFFFFFu),
                                             static_cast<uint32_t>(epoch >> 32)};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                    return kResultSuccess;
                }
            }
        }
        auto reply_time_sub = [&](DomainObjKind sub_dom, const char* sub_name) {
            if (is_domain) {
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(sub_dom));
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::Time);
                if (sub_h != 0) {
                    handle_is_domain_[sub_h - 0x10000u] = false;
                    std::strncpy(handle_name_[sub_h - 0x10000u], sub_name, 15);
                    handle_name_[sub_h - 0x10000u][15] = '\0';
                }
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
        };
        if (eff_kind == DomainObjKind::Root) {
            if (cmd_id == 20) { // GetSharedMemoryNativeHandle
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, kTimeShmemHandle);
                return kResultSuccess;
            }
            if (cmd_id == 3) { // GetTimeZoneService
                reply_time_sub(DomainObjKind::TimeZone, "time:tz");
                return kResultSuccess;
            }
            if (cmd_id == 2) { // GetStandardSteadyClock
                reply_time_sub(DomainObjKind::TimeSteadyClock, "time:stdy");
                return kResultSuccess;
            }
            if (cmd_id == 0 || cmd_id == 1 || cmd_id == 4 || cmd_id == 5 || cmd_id == 6) {
                reply_time_sub(DomainObjKind::TimeClock, "time:clk");
                return kResultSuccess;
            }
        }
        if (eff_kind == DomainObjKind::TimeZone) {
            if (cmd_id == 0) { // GetDeviceLocationName -> "UTC\0" (36 bytes = 9 words)
                uint32_t name[9]{};
                name[0] = 0x00435455u; // "UTC\0"
                WriteCmifResponse(tls, kResultSuccess, 0, name, 9, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 4) { // LoadTimeZoneRule -> not supported
                WriteCmifResponse(tls, kResultHipcNotSupported, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 100 || cmd_id == 101) { // ToCalendarTime / ToCalendarTimeWithMyRule
                const int64_t in_posix = static_cast<int64_t>(
                    static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32));
                time_t tt = static_cast<time_t>(in_posix);
                if (in_posix == 0) {
                    struct timespec ts {};
                    clock_gettime(CLOCK_REALTIME, &ts);
                    tt = static_cast<time_t>(ts.tv_sec);
                }
                struct tm gmt {};
                gmtime_r(&tt, &gmt);
                struct CalendarResp {
                    int16_t year;
                    int8_t month;
                    int8_t day;
                    int8_t hour;
                    int8_t minute;
                    int8_t second;
                    int8_t pad;
                    uint32_t day_of_week;
                    uint32_t day_of_year;
                    char tz_name[8];
                    uint32_t is_dst;
                    int32_t utc_offset;
                } resp{};
                resp.year = static_cast<int16_t>(gmt.tm_year + 1900);
                resp.month = static_cast<int8_t>(gmt.tm_mon + 1);
                resp.day = static_cast<int8_t>(gmt.tm_mday);
                resp.hour = static_cast<int8_t>(gmt.tm_hour);
                resp.minute = static_cast<int8_t>(gmt.tm_min);
                resp.second = static_cast<int8_t>(gmt.tm_sec);
                resp.day_of_week = static_cast<uint32_t>(gmt.tm_wday);
                resp.day_of_year = static_cast<uint32_t>(gmt.tm_yday);
                std::memcpy(resp.tz_name, "UTC", 4);
                uint32_t out[8]{};
                std::memcpy(out, &resp, sizeof(resp));
                WriteCmifResponse(tls, kResultSuccess, 0, out, 8, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 201 || cmd_id == 202) { // ToPosixTime / ToPosixTimeWithMyRule
                const int16_t year = static_cast<int16_t>(args[0] & 0xFFFFu);
                const int8_t month = static_cast<int8_t>((args[0] >> 16) & 0xFFu);
                const int8_t day = static_cast<int8_t>((args[0] >> 24) & 0xFFu);
                const int8_t hour = static_cast<int8_t>(args[1] & 0xFFu);
                const int8_t minute = static_cast<int8_t>((args[1] >> 8) & 0xFFu);
                const int8_t second = static_cast<int8_t>((args[1] >> 16) & 0xFFu);
                const int64_t y = static_cast<int64_t>(year) - (month <= 2 ? 1 : 0);
                const int64_t era = (y >= 0 ? y : y - 399) / 400;
                const int64_t yoe = y - era * 400;
                const int64_t m_adj = static_cast<int64_t>(month) + (month > 2 ? -3 : 9);
                const int64_t doy = (153 * m_adj + 2) / 5 + static_cast<int64_t>(day) - 1;
                const int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
                const int64_t days = era * 146097 + doe - 719468;
                const int64_t posix = days * 86400 + static_cast<int64_t>(hour) * 3600 +
                                      static_cast<int64_t>(minute) * 60 + static_cast<int64_t>(second);
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                const uint32_t raw_words = tls[1] & 0x3FFu;
                const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
                uint64_t dst_addr = 0, dst_sz = 0;
                if (num_c > 0) {
                    const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                    dst_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                    dst_sz = (w1 >> 16) & 0xFFFFu;
                }
                if ((dst_addr == 0 || dst_sz < 8u) && num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    dst_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    dst_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                uint32_t out_cnt = 0;
                if (dst_addr >= 0x100000ull && dst_addr < 0x3F80000000ull && dst_sz >= 8u && fastmem_base_) {
                    std::memcpy(fastmem_base_ + dst_addr, &posix, sizeof(posix));
                    out_cnt = 1u;
                }
                const uint32_t out[2] = {out_cnt, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
        }
        struct timespec ts {};
        clock_gettime(CLOCK_REALTIME, &ts);
        const uint64_t epoch = static_cast<uint64_t>(ts.tv_sec);
        if (eff_kind == DomainObjKind::TimeSteadyClock) {
            if (cmd_id == 0) { // GetCurrentTimePoint -> SteadyClockTimePoint (24B = 6 words: s64 tp, 16B source_id)
                const uint64_t up_s = platform::NowNs() / 1'000'000'000ull;
                const uint32_t out[6] = {static_cast<uint32_t>(up_s & 0xFFFFFFFFu),
                                         static_cast<uint32_t>(up_s >> 32), 1u, 0u, 0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 6, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 3) { // IsResetDetected -> bool false
                const uint32_t out[1] = {0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain);
                return kResultSuccess;
            }
            const uint32_t out[2] = {static_cast<uint32_t>(epoch & 0xFFFFFFFFu),
                                     static_cast<uint32_t>(epoch >> 32)};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (eff_kind == DomainObjKind::TimeClock && cmd_id == 2) {
            // GetSystemClockContext -> SystemClockContext (32B = 8 words: s64 offset, s64 tp, 16B source_id)
            const uint32_t out[8] = {static_cast<uint32_t>(epoch & 0xFFFFFFFFu),
                                     static_cast<uint32_t>(epoch >> 32), 0u, 0u, 1u, 0u, 0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 8, is_domain);
            return kResultSuccess;
        }
        const uint32_t out[4] = {static_cast<uint32_t>(epoch & 0xFFFFFFFFu),
                                 static_cast<uint32_t>(epoch >> 32), 1u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, out, 4, is_domain);
        return kResultSuccess;
    } else if (svc == ServiceKind::Set) {
        const bool system = std::strcmp(handle_name_[slot], "set:sys") == 0;
        if (!system && ReplyLanguageQuery(tls, cmd_id, args, is_domain)) return kResultSuccess;
        if (system && cmd_id == 0) { // SetLanguageCode cannot change the player's preference.
            WriteCmifResponse(tls, kResultHipcNotSupported, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if ((cmd_id == 3 || cmd_id == 4) && system) {
            // GetFirmwareVersion / GetFirmwareVersion2 -> 0x100-byte SetSysFirmwareVersion in B[0] or C[0]
            const uint32_t num_x = (tls[0] >> 16) & 0xFu;
            const uint32_t num_a = (tls[0] >> 20) & 0xFu;
            const uint32_t num_b = (tls[0] >> 24) & 0xFu;
            const uint32_t num_w = (tls[0] >> 28) & 0xFu;
            const uint32_t raw_words = tls[1] & 0x3FFu;
            const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
            const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
            uint32_t dw = 2;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[dw++];
                if (sh & 1u) dw += 2;
                dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
            }
            const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
            const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
            uint64_t out_va = 0, out_len = 0;
            if (num_b > 0) {
                const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1u], w2 = tls[b_start + 2u];
                out_len = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                out_va = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            } else if (num_c > 0) {
                const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1u];
                out_va = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                out_len = (w1 >> 16) & 0xFFFFu;
            }
            if (out_va >= 0x100000ull && out_len > 0 && out_va + out_len <= memory::kFastmemSize) {
                uint8_t fw[0x100]{};
                fw[0] = 20u; // major
                fw[1] = 0u;  // minor
                fw[2] = 0u;  // micro
                std::memcpy(fw + 0x08, "NX", 3);
                std::memcpy(fw + 0x68, "20.0.0", 7);
                std::memcpy(fw + 0x80, "Switch2 20.0.0", 15);
                const size_t n = out_len < sizeof(fw) ? static_cast<size_t>(out_len) : sizeof(fw);
                std::memcpy(fastmem_base_ + out_va, fw, n);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, n);
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        // GetRegionCode stays independent of language. Other settings remain unset.
        const uint32_t reply[2] = {!system && cmd_id == 4 ? 1u : 0u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, reply, 2, is_domain);
        return kResultSuccess;
    } else if (svc == ServiceKind::AudOut) {
        static int s_aout_log = 0;
        if (s_aout_log < 20) {
            ++s_aout_log;
            platform::Log("audout: svc=%s(0x%x dom=%d) cmd=%u args=[0x%x 0x%x]",
                          handle_name_[slot], session_handle, is_domain ? 1 : 0, cmd_id, args[0], args[1]);
        }
        if (std::strcmp(handle_name_[slot], "audout:u") == 0 && (cmd_id == 0 || cmd_id == 2)) {
            // ListAudioOuts(0) / ListAudioOutsAuto(2) -> writes "DeviceOut" (0x100 B) + device count
            uint64_t out_va = 0, out_sz = 0;
            uint32_t count = 0u;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && fastmem_base_ != nullptr &&
                out_sz >= 0x100u && out_va <= memory::kFastmemSize - 0x100u) {
                std::memset(fastmem_base_ + out_va, 0, 0x100u);
                std::memcpy(fastmem_base_ + out_va, "DeviceOut", 10);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, 0x100u);
                count = 1u;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, &count, 1, is_domain);
            return kResultSuccess;
        }
        if (std::strcmp(handle_name_[slot], "audout:u") == 0 && (cmd_id == 1 || cmd_id == 3)) {
            // OpenAudioOut(1) / OpenAudioOutAuto(3) -> (sample_rate, channels, pcm_format, state) + IAudioOut handle
            uint64_t out_va = 0, out_sz = 0;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && fastmem_base_ != nullptr &&
                out_sz >= 0x100u && out_va <= memory::kFastmemSize - 0x100u) {
                std::memset(fastmem_base_ + out_va, 0, 0x100u);
                std::memcpy(fastmem_base_ + out_va, "DeviceOut", 10);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, 0x100u);
            }
            const uint32_t cfg[4] = {48000, 2, 2, 1};
            if (is_domain) {
                WriteCmifResponse(tls, kResultSuccess, 0, cfg, 4, true, alloc_dom_obj(DomainObjKind::Generic));
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::AudOut);
                if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "audout:s", 9);
                WriteCmifResponse(tls, kResultSuccess, sub_h, cfg, 4, false);
            }
            return kResultSuccess;
        }
        if (std::strcmp(handle_name_[slot], "audout:s") == 0) {
            const uint32_t num_x = (tls[0] >> 16) & 0xFu;
            const uint32_t num_a = (tls[0] >> 20) & 0xFu;
            const uint32_t num_b = (tls[0] >> 24) & 0xFu;
            const uint32_t num_w = (tls[0] >> 28) & 0xFu;
            const uint32_t raw_words = tls[1] & 0x3FFu;
            const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
            const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
            uint32_t dw = 2;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[dw++];
                if (sh & 1u) dw += 2;
                dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
            }
            const uint32_t x_start = dw;
            const uint32_t a_start = x_start + num_x * 2u;
            const uint32_t b_start = a_start + num_a * 3u;
            const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
            auto get_in_buf = [&](uint64_t* addr, uint64_t* sz) -> bool {
                if (num_a > 0) {
                    const uint32_t w0 = tls[a_start], w1 = tls[a_start + 1], w2 = tls[a_start + 2];
                    *sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    *addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                            (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    if (*addr != 0 && *sz > 0) return true;
                }
                if (num_x > 0) {
                    const uint32_t w0 = tls[x_start], w1 = tls[x_start + 1];
                    *sz = (w0 >> 16) & 0xFFFFu;
                    *addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                            (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
                    if (*addr != 0 && *sz > 0) return true;
                }
                return false;
            };
            auto get_out_buf = [&](uint64_t* addr, uint64_t* sz) -> bool {
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    *sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    *addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                            (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    if (*addr != 0 && *sz > 0) return true;
                }
                if (num_c > 0) {
                    const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                    *addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                    *sz = (w1 >> 16) & 0xFFFFu;
                    if (*addr != 0 && *sz > 0) return true;
                }
                return false;
            };
            if (cmd_id == 0) { // GetAudioOutState
                pthread_mutex_lock(&audout_mtx_);
                const uint32_t st[1] = {audout_state_};
                pthread_mutex_unlock(&audout_mtx_);
                WriteCmifResponse(tls, kResultSuccess, 0, st, 1, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // Start
                pthread_mutex_lock(&audout_mtx_);
                audout_state_ = 0u;
                pthread_mutex_unlock(&audout_mtx_);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2) { // Stop
                bool released_any = false;
                pthread_mutex_lock(&audout_mtx_);
                audout_state_ = 1u;
                while (!audout_registered_.empty()) {
                    audout_released_.push_back(audout_registered_.front().client_ptr);
                    audout_registered_.pop_front();
                    released_any = true;
                }
                while (!audout_appended_.empty()) {
                    audout_released_.push_back(audout_appended_.front().client_ptr);
                    audout_appended_.pop_front();
                    released_any = true;
                }
                pthread_mutex_unlock(&audout_mtx_);
                if (released_any) {
                    const uint32_t ev = audout_event_handle_.load(std::memory_order_acquire);
                    if (ev != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 3 || cmd_id == 7) { // AppendAudioOutBuffer / AppendAudioOutBufferAuto
                const uint64_t client_ptr = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                AudOutBuf entry{};
                entry.client_ptr = client_ptr;
                uint64_t in_addr = 0, in_sz = 0;
                if (get_in_buf(&in_addr, &in_sz) && in_sz >= 0x28 && fastmem_base_ != nullptr &&
                    in_addr >= 0x100000ull && in_addr < 0x3F80000000ull) {
                    uint64_t buf_desc[5]{};
                    std::memcpy(buf_desc, fastmem_base_ + in_addr, 0x28);
                    entry.samples_va = buf_desc[1];
                    entry.data_sz = buf_desc[3];
                    entry.frames_total = static_cast<size_t>(entry.data_sz / 4u);
                }
                if (entry.frames_total == 0u) entry.frames_total = 256u;
                constexpr uint64_t kResultAudOutFull = (153ull << 9) | 8ull;
                bool ok = false;
                pthread_mutex_lock(&audout_mtx_);
                if (audout_appended_.size() + audout_registered_.size() < 32u) {
                    audout_appended_.push_back(entry);
                    ok = true;
                }
                pthread_mutex_unlock(&audout_mtx_);
                WriteCmifResponse(tls, ok ? kResultSuccess : kResultAudOutFull, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 4) { // RegisterBufferEvent
                uint32_t ev = audout_event_handle_.load(std::memory_order_acquire);
                if (ev == 0u) {
                    ev = next_event_handle_++;
                    audout_event_handle_.store(ev, std::memory_order_release);
                }
                pthread_mutex_lock(&audout_mtx_);
                const bool has_rel = !audout_released_.empty();
                pthread_mutex_unlock(&audout_mtx_);
                if (has_rel && signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, ev);
                return kResultSuccess;
            }
            if (cmd_id == 5 || cmd_id == 8) { // GetReleasedAudioOutBuffers / Auto
                uint64_t out_addr = 0, out_sz = 0;
                uint32_t cnt = 0;
                if (get_out_buf(&out_addr, &out_sz) && fastmem_base_ != nullptr &&
                    out_addr >= 0x100000ull && out_addr < 0x3F80000000ull) {
                    const uint32_t max_cnt = static_cast<uint32_t>(out_sz / 8u);
                    bool more_rel = false;
                    pthread_mutex_lock(&audout_mtx_);
                    while (cnt < max_cnt && !audout_released_.empty()) {
                        const uint64_t ptr = audout_released_.front();
                        audout_released_.pop_front();
                        std::memcpy(fastmem_base_ + out_addr + static_cast<size_t>(cnt) * 8u, &ptr, 8);
                        ++cnt;
                    }
                    more_rel = !audout_released_.empty();
                    pthread_mutex_unlock(&audout_mtx_);
                    if (more_rel) {
                        const uint32_t oev = audout_event_handle_.load(std::memory_order_acquire);
                        if (oev != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, oev);
                    }
                }
                WriteCmifResponse(tls, kResultSuccess, 0, &cnt, 1, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 6) { // ContainsAudioOutBuffer
                const uint64_t client_ptr = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                uint32_t found = 0u;
                pthread_mutex_lock(&audout_mtx_);
                for (const auto& b : audout_appended_) {
                    if (b.client_ptr == client_ptr) { found = 1u; break; }
                }
                if (!found) {
                    for (const auto& b : audout_registered_) {
                        if (b.client_ptr == client_ptr) { found = 1u; break; }
                    }
                }
                pthread_mutex_unlock(&audout_mtx_);
                WriteCmifResponse(tls, kResultSuccess, 0, &found, 1, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 9) { // GetAudioOutBufferCount
                pthread_mutex_lock(&audout_mtx_);
                const uint32_t cnt = static_cast<uint32_t>(audout_appended_.size() + audout_registered_.size());
                pthread_mutex_unlock(&audout_mtx_);
                WriteCmifResponse(tls, kResultSuccess, 0, &cnt, 1, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 10) { // GetAudioOutPlayedSampleCount
                pthread_mutex_lock(&audout_mtx_);
                const uint64_t played = audout_played_samples_;
                pthread_mutex_unlock(&audout_mtx_);
                const uint32_t out[2] = {static_cast<uint32_t>(played),
                                         static_cast<uint32_t>(played >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 11) { // FlushAudioOutBuffers
                bool flushed = false;
                pthread_mutex_lock(&audout_mtx_);
                while (!audout_registered_.empty()) {
                    audout_released_.push_back(audout_registered_.front().client_ptr);
                    audout_registered_.pop_front();
                    flushed = true;
                }
                while (!audout_appended_.empty()) {
                    audout_released_.push_back(audout_appended_.front().client_ptr);
                    audout_appended_.pop_front();
                    flushed = true;
                }
                const uint32_t fl[1] = {(flushed || !audout_released_.empty()) ? 1u : 0u};
                pthread_mutex_unlock(&audout_mtx_);
                if (flushed) {
                    const uint32_t ev = audout_event_handle_.load(std::memory_order_acquire);
                    if (ev != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, fl, 1, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 12) { // SetAudioOutVolume(f32 vol)
                float v = 1.0f;
                std::memcpy(&v, &args[0], 4);
                audio_out_.SetMasterVolume(v);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 13) { // GetAudioOutVolume -> 1.0f
                const uint32_t one_f = 0x3f800000u;
                WriteCmifResponse(tls, kResultSuccess, 0, &one_f, 1, is_domain);
                return kResultSuccess;
            }
        }
        const uint32_t cfg[4] = {0, 0, 0, 0};
        WriteCmifResponse(tls, kResultSuccess, 0, cfg, 4, is_domain);
        return kResultSuccess;
    } else if (svc == ServiceKind::NvDrv) {
        // Check CMIF buffer descriptors (A = send/in, B = receive/out) for real Horizon INvDrvServices
        const uint32_t num_x = (tls[0] >> 16) & 0xFu;
        const uint32_t num_a = (tls[0] >> 20) & 0xFu;
        const uint32_t num_b = (tls[0] >> 24) & 0xFu;
        uint32_t desc_w = 2;
        if ((tls[1] >> 31) & 1u) {
            const uint32_t sh = tls[desc_w++];
            if (sh & 1u) desc_w += 2;
            desc_w += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
        }
        const uint32_t a_start = desc_w + num_x * 2u;
        const uint32_t b_start = a_start + num_a * 3u;
        auto decode_ab = [&](uint32_t w_idx, uint64_t* out_addr, uint64_t* out_sz) {
            const uint32_t w0 = tls[w_idx];
            const uint32_t w1 = tls[w_idx + 1];
            const uint32_t w2 = tls[w_idx + 2];
            *out_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
            *out_addr = static_cast<uint64_t>(w1) |
                        (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                        (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
        };

        if (cmd_id == 0) { // Open(InBuffer path) -> (fd, nv_err)
            uint64_t p_addr = 0, p_sz = 0;
            if (num_a > 0) {
                decode_ab(a_start, &p_addr, &p_sz);
            } else if (num_x > 0) {
                const uint32_t w0 = tls[desc_w];
                const uint32_t w1 = tls[desc_w + 1u];
                p_sz = (w0 >> 16) & 0xFFFFu;
                p_addr = static_cast<uint64_t>(w1) |
                         (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
            }
            char dev[64]{};
            if (p_addr != 0 && p_sz > 0) {
                const size_t n = p_sz < 63 ? static_cast<size_t>(p_sz) : 63;
                std::memcpy(dev, fastmem_base_ + p_addr, n);
                dev[n] = '\0';
            }
            const uint32_t fd = next_nvmap_handle_++;
            NvDevKind dkind = NvDevKind::Unknown;
            if (std::strcmp(dev, "/dev/nvmap") == 0) dkind = NvDevKind::NvMap;
            else if (std::strcmp(dev, "/dev/nvhost-as-gpu") == 0) dkind = NvDevKind::AsGpu;
            else if (std::strcmp(dev, "/dev/nvhost-ctrl-gpu") == 0) dkind = NvDevKind::CtrlGpu;
            else if (std::strcmp(dev, "/dev/nvhost-ctrl") == 0) dkind = NvDevKind::Ctrl;
            else if (std::strcmp(dev, "/dev/nvhost-gpu") == 0) dkind = NvDevKind::HostGpu;
            else if (std::strcmp(dev, "/dev/nvhost-tsg-gpu") == 0) dkind = NvDevKind::Tsg;
            else if (std::strcmp(dev, "/dev/nvhost-nvdec") == 0) dkind = NvDevKind::NvDec;
            else if (std::strcmp(dev, "/dev/nvhost-vic") == 0) dkind = NvDevKind::Vic;
            nv_fd_kind_[fd] = dkind;
            if (dkind == NvDevKind::NvDec || dkind == NvDevKind::Vic) {
                uint32_t pref = (dkind == NvDevKind::NvDec) ? 30u : 31u;
                uint32_t used_mask = 0u;
                for (const auto& kv : nv_fd_host1x_sp_) {
                    if (kv.second >= 30u && kv.second < 46u) used_mask |= (1u << (kv.second - 30u));
                }
                uint32_t sp = pref;
                if ((used_mask & (1u << (pref - 30u))) != 0u) {
                    sp = 30u + ((host1x_next_sp_++ - 30u) % 16u);
                    for (uint32_t si = 0; si < 16u; ++si) {
                        if ((used_mask & (1u << si)) == 0u) { sp = 30u + si; break; }
                    }
                }
                nv_fd_host1x_sp_[fd] = sp;
                const auto kind = (dkind == NvDevKind::NvDec)
                    ? video::Host1xChannelKind::NvDec
                    : video::Host1xChannelKind::Vic;
                nv_fd_host1x_ch_[fd] = host1x_video_.OpenChannel(kind, sp);
            }
            platform::Log("nvdrv: Open(\"%s\") -> fd=%u (kind=%u)", dev, fd, static_cast<unsigned>(dkind));
            const uint32_t out[2] = {fd, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 3 || cmd_id == 8 || cmd_id == 9 || cmd_id == 13) {
            // Initialize(3), SetAruid(8), DumpGraphicsMemoryInfo(9), SetGraphicsFirmwareMemoryMarginEnabled(13)
            const uint32_t out[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 4) { // QueryEvent(fd, event_id) -> (nv_err=0, copy_handle=event)
            const uint32_t qfd = args[0];
            const uint32_t qev_id = args[1];
            const uint64_t qkey = (static_cast<uint64_t>(qfd) << 32) | static_cast<uint64_t>(qev_id);
            uint32_t& qev = nv_query_events_[qkey];
            if (qev == 0u) qev = next_event_handle_++;
            static uint32_t s_nv_qev_logs = 0u;
            if (++s_nv_qev_logs <= 32u) {
                platform::Log("nvdrv: QueryEvent(fd=%u event_id=0x%x) -> h=0x%x", qfd, qev_id, qev);
            }
            const uint32_t out[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain, 0, qev);
            return kResultSuccess;
        }
        if ((cmd_id == 1 || cmd_id == 11 || cmd_id == 12) &&
            (num_a > 0 || num_b > 0 || num_x > 0 || ((tls[1] >> 10) & 0xFu) >= 2u)) {
            const uint32_t fd = args[0];
            const uint32_t ioctl_id = args[1];
            const uint32_t num_w = (tls[0] >> 28) & 0xFu;
            const uint32_t raw_words = tls[1] & 0x3FFu;
            const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
            const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
            const uint32_t x_start = desc_w;
            const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;

            auto decode_x = [&](uint32_t idx, uint64_t* out_addr, uint64_t* out_sz) {
                const uint32_t w0 = tls[x_start + idx * 2u];
                const uint32_t w1 = tls[x_start + idx * 2u + 1u];
                *out_sz = (w0 >> 16) & 0xFFFFu;
                *out_addr = static_cast<uint64_t>(w1) |
                            (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                            (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
            };
            auto decode_c = [&](uint32_t idx, uint64_t* out_addr, uint64_t* out_sz) {
                const uint32_t w0 = tls[c_start + idx * 2u];
                const uint32_t w1 = tls[c_start + idx * 2u + 1u];
                *out_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                *out_sz = (w1 >> 16) & 0xFFFFu;
            };

            // Pick first non-zero in buffer (A[0] or X[0]), inline in buffer (Ioctl2: A[1] or X[1]), and out buffers (B[0..1] or C[0..1])
            uint64_t in_addr = 0, in_sz = 0, inl_in_addr = 0, inl_in_sz = 0;
            uint64_t out_addr = 0, out_sz = 0, inl_out_addr = 0, inl_out_sz = 0;
            if (num_a > 0) decode_ab(a_start, &in_addr, &in_sz);
            if (in_sz == 0 && num_x > 0) decode_x(0, &in_addr, &in_sz);
            if (cmd_id == 11) {
                if (num_a > 1) decode_ab(a_start + 3, &inl_in_addr, &inl_in_sz);
                if (inl_in_sz == 0 && num_x > 1) decode_x(1, &inl_in_addr, &inl_in_sz);
                if (inl_in_sz == 0 && num_x == 1 && num_a > 0 && in_sz != 0) decode_x(0, &inl_in_addr, &inl_in_sz);
            }
            if (num_b > 0) decode_ab(b_start, &out_addr, &out_sz);
            if (cmd_id == 12) {
                if (num_b > 1) decode_ab(b_start + 3, &inl_out_addr, &inl_out_sz);
                if (out_sz == 0 && num_c > 0) decode_c(0, &out_addr, &out_sz);
                if (inl_out_sz == 0 && num_c > 1) decode_c(1, &inl_out_addr, &inl_out_sz);
                if (inl_out_sz == 0 && num_c == 1 && out_sz != 0 && num_b > 0) decode_c(0, &inl_out_addr, &inl_out_sz);
            } else {
                if (out_sz == 0 && num_c > 0) decode_c(0, &out_addr, &out_sz);
            }

            static uint32_t s_nvdrv_ioctl_logs = 0u;
            const bool suppress_noisy_io =
                (((ioctl_id & 0xFFFFu) == 0x481Bu || (ioctl_id & 0xFFFFu) == 0x4817u) && gpfifo_submits_ > 16u);
            if (ipc_calls_ > 150 && !suppress_noisy_io && s_nvdrv_ioctl_logs < 96u) {
                ++s_nvdrv_ioctl_logs;
                platform::Log("nvdrv: Ioctl%s(fd=%u ioctl=0x%08x in=0x%llx(%llu) out=0x%llx(%llu) inl_out=0x%llx(%llu))",
                              cmd_id == 1 ? "" : (cmd_id == 11 ? "2" : "3"), fd, ioctl_id,
                              static_cast<unsigned long long>(in_addr), static_cast<unsigned long long>(in_sz),
                              static_cast<unsigned long long>(out_addr), static_cast<unsigned long long>(out_sz),
                              static_cast<unsigned long long>(inl_out_addr), static_cast<unsigned long long>(inl_out_sz));
            }

            if (in_addr != 0 && out_addr != 0 && in_sz > 0 && out_sz > 0) {
                const size_t n = static_cast<size_t>(in_sz < out_sz ? in_sz : out_sz);
                std::memcpy(fastmem_base_ + out_addr, fastmem_base_ + in_addr, n);
            }

            const uint32_t io_code = ioctl_id & 0xFFFFu;
            const auto dkit = nv_fd_kind_.find(fd);
            const NvDevKind dev_kind = (dkit != nv_fd_kind_.end()) ? dkit->second : NvDevKind::Unknown;
            uint32_t nv_err = 0u;
            if (io_code == 0x4701u) { // NVGPU_GPU_IOCTL_ZCULL_GET_CTX_SIZE
                const uint32_t zcull_sz = 0x1000u;
                if (out_addr != 0 && out_sz >= 4) std::memcpy(fastmem_base_ + out_addr, &zcull_sz, 4);
            } else if (io_code == 0x4702u) { // NVGPU_GPU_IOCTL_ZCULL_GET_INFO
                const uint32_t zinfo[10] = {32u, 32u, 1024u, 2048u, 32u, 32u, 192u, 32u, 64u, 16u};
                if (out_addr != 0 && out_sz >= sizeof(zinfo)) std::memcpy(fastmem_base_ + out_addr, zinfo, sizeof(zinfo));
            } else if (io_code == 0x4705u) { // NVGPU_GPU_IOCTL_GET_CHARACTERISTICS (Switch 1 GM20B vs Switch 2 GA10F)
                uint64_t req_bsz = 0;
                if (in_addr != 0 && in_sz >= 8) {
                    std::memcpy(&req_bsz, fastmem_base_ + in_addr, 8);
                }
                const bool is_nx2_gc = (req_bsz >= 0xD0ull) ||
                                       (req_bsz == 0 && ((program_id_ >> 56) & 0xFFu) == 0x04u);
                uint8_t gc[0xD8]{};
                auto w32 = [&](size_t off, uint32_t v) { std::memcpy(gc + off, &v, 4); };
                auto w64 = [&](size_t off, uint64_t v) { std::memcpy(gc + off, &v, 8); };
                if (is_nx2_gc) {
                    w32(0x00, 0x170u);      // arch = Ampere
                    w32(0x04, 0xEu);        // impl = 0x17E
                    w32(0x08, 0xA1u);       // rev
                    w32(0x0C, 1u);          // num_gpc
                    w64(0x10, 0x40000ull);  // l2_cache_size
                    w64(0x18, 0ull);        // on_board_video_memory_size
                    w32(0x20, 6u);          // num_tpc_per_gpc
                    w32(0x24, 0x20u);       // bus_type = AXI
                    w32(0x28, 0u);          // big_page_size (0 on Switch 2 T239 unified VMM)
                    w32(0x2C, 0x20000u);    // compression_page_size
                    w32(0x30, 0x1Bu);       // pde_coverage_bit_count
                    w32(0x34, 0u);          // available_big_page_sizes (0 on Switch 2 T239)
                    w32(0x38, 1u);          // gpc_mask
                    w32(0x3C, 0x808u);      // sm_arch_sm_version (0x808)
                    w32(0x40, 0x806u);      // sm_arch_spa_version (SM 8.6 = 0x806)
                    w32(0x44, 0x60u);       // sm_arch_warp_count (96 warps)
                    w32(0x48, 0x28u);       // gpu_va_bit_count
                    w32(0x4C, 0u);          // reserved
                    const uint64_t flags = 0x55ull | 0x100ull | (1ull << 22) | (1ull << 26) |
                                           (1ull << 34) | (1ull << 35) | (0x1Full << 40);
                    w64(0x50, flags);
                    w32(0x58, 0x902Du);     // twod_class
                    w32(0x5C, 0xC797u);     // threed_class = AMPERE_B
                    w32(0x60, 0xC7C0u);     // compute_class = AMPERE_COMPUTE_B
                    w32(0x64, 0xC76Fu);     // gpfifo_class = AMPERE_CHANNEL_GPFIFO_B
                    w32(0x68, 0xA140u);     // inline_to_memory_class
                    w32(0x6C, 0xC7B5u);     // dma_copy_class = AMPERE_DMA_COPY_B
                    for (size_t off = 0x70; off <= 0x80; off += 2) {
                        const int16_t ver = 0x40;
                        std::memcpy(gc + off, &ver, 2);
                    }
                    w32(0x84, 1u);          // max_gpc_count (legacy offset)
                    w32(0x88, 0x21D70u);    // rop_l2_en_mask_0
                    w64(0x90, 0x6631306167ull); // chipname = "ga10f"
                    w32(0x98, 1u);          // max_gpc_count (Switch 2 0xD8 struct offset)
                    w32(0xB4, 64u);         // max_subcontexts (Ampere VEIDs)
                } else {
                    // Switch 1 Tegra X1 GM20B (Maxwell 2nd gen)
                    w32(0x00, 0x120u);      // arch = Maxwell
                    w32(0x04, 0xBu);        // impl = GM20B
                    w32(0x08, 0xA1u);       // rev
                    w32(0x0C, 1u);          // num_gpc
                    w64(0x10, 0x40000ull);  // l2_cache_size
                    w64(0x18, 0ull);        // on_board_video_memory_size
                    w32(0x20, 2u);          // num_tpc_per_gpc
                    w32(0x24, 0x20u);       // bus_type = AXI
                    w32(0x28, 0x20000u);    // big_page_size = 128 KiB
                    w32(0x2C, 0x20000u);    // compression_page_size
                    w32(0x30, 0x1Bu);       // pde_coverage_bit_count
                    w32(0x34, 0x30000u);    // available_big_page_sizes (64K | 128K)
                    w32(0x38, 1u);          // gpc_mask
                    w32(0x3C, 0x503u);      // sm_arch_sm_version = SM 5.3
                    w32(0x40, 0x503u);      // sm_arch_spa_version = SM 5.3
                    w32(0x44, 0x80u);       // sm_arch_warp_count
                    w32(0x48, 0x28u);       // gpu_va_bit_count
                    w32(0x4C, 0u);          // reserved
                    w64(0x50, 0x55ull);     // flags
                    w32(0x58, 0x902Du);     // twod_class
                    w32(0x5C, 0xB197u);     // threed_class = MAXWELL_B
                    w32(0x60, 0xB1C0u);     // compute_class = MAXWELL_COMPUTE_B
                    w32(0x64, 0xB06Fu);     // gpfifo_class = MAXWELL_CHANNEL_GPFIFO_A
                    w32(0x68, 0xA140u);     // inline_to_memory_class
                    w32(0x6C, 0xB0B5u);     // dma_copy_class = MAXWELL_DMA_COPY_A
                    w32(0x70, 1u);          // max_fbps_count
                    w32(0x74, 0u);          // fbp_en_mask
                    w32(0x78, 2u);          // max_ltc_per_fbp
                    w32(0x7C, 1u);          // max_lts_per_ltc
                    w32(0x80, 0u);          // max_tex_per_tpc
                    w32(0x84, 1u);          // max_gpc_count
                    w32(0x88, 0x21D70u);    // rop_l2_en_mask_0
                    w64(0x90, 0x6230326D67ull); // chipname = "gm20b"
                }
                const uint64_t gc_cap = is_nx2_gc ? sizeof(gc) : 0xA0ull;
                if (out_addr != 0 && out_sz >= 16) {
                    const uint64_t bsz = (req_bsz > 0 && req_bsz < gc_cap) ? req_bsz : gc_cap;
                    uint64_t baddr = 0xdeadbeefull;
                    if (in_addr != 0 && in_sz >= 16) {
                        std::memcpy(&baddr, fastmem_base_ + in_addr + 8, 8);
                        if (baddr == 0) baddr = 0xdeadbeefull;
                    }
                    std::memcpy(fastmem_base_ + out_addr, &bsz, 8);
                    std::memcpy(fastmem_base_ + out_addr + 8, &baddr, 8);
                    if (out_sz > 16) {
                        const size_t n = static_cast<size_t>((out_sz - 16) < gc_cap ? (out_sz - 16) : gc_cap);
                        std::memcpy(fastmem_base_ + out_addr + 16, gc, n);
                    }
                }
                if (inl_out_addr != 0 && inl_out_sz > 0) {
                    const size_t n = static_cast<size_t>(inl_out_sz < gc_cap ? inl_out_sz : gc_cap);
                    std::memcpy(fastmem_base_ + inl_out_addr, gc, n);
                }
            } else if (io_code == 0x4706u) { // NVGPU_GPU_IOCTL_GET_TPC_MASKS
                const uint32_t mask = (((program_id_ >> 56) & 0xFFu) == 0x04u) ? 0x3Fu : 3u;
                if (out_addr != 0 && out_sz >= 20) std::memcpy(fastmem_base_ + out_addr + 16, &mask, 4);
                if (inl_out_addr != 0 && inl_out_sz >= 4) std::memcpy(fastmem_base_ + inl_out_addr, &mask, 4);
            } else if (io_code == 0x4713u && inl_out_addr != 0 && inl_out_sz >= 2) { // VSMS_MAPPING
                for (size_t i = 0; i + 1 < static_cast<size_t>(inl_out_sz); i += 2) {
                    fastmem_base_[inl_out_addr + i] = 0;
                    fastmem_base_[inl_out_addr + i + 1] = static_cast<uint8_t>(i / 4);
                }
            } else if (ioctl_id == 0x40084714u) { // NVGPU_IOCTL_CHANNEL_SET_USER_DATA
                if (in_addr != 0 && in_sz >= 8) {
                    uint64_t udata = 0;
                    std::memcpy(&udata, fastmem_base_ + in_addr, 8);
                    nv_ch_user_data_[fd] = udata;
                }
            } else if (io_code == 0x4715u) { // NVGPU_IOCTL_CHANNEL_GET_USER_DATA
                const auto it = nv_ch_user_data_.find(fd);
                const uint64_t udata = (it != nv_ch_user_data_.end()) ? it->second : 0ull;
                if (out_addr != 0 && out_sz >= 8) std::memcpy(fastmem_base_ + out_addr, &udata, 8);
            } else if (io_code == 0x4714u && dev_kind == NvDevKind::HostGpu) { // NVGPU_IOCTL_CHANNEL_SET_USER_DATA
                const uint64_t src_addr = (in_addr != 0 && in_sz >= 8) ? in_addr
                                        : ((out_addr != 0 && out_sz >= 8) ? out_addr : 0ull);
                if (src_addr != 0) {
                    uint64_t udata = 0;
                    std::memcpy(&udata, fastmem_base_ + src_addr, 8);
                    nv_ch_user_data_[fd] = udata;
                }
            } else if (io_code == 0x4714u && dev_kind == NvDevKind::CtrlGpu) { // ZBC_GET_ACTIVE_SLOT_MASK
                const uint32_t sm[2] = {7u, 1u};
                if (out_addr != 0 && out_sz >= 8) std::memcpy(fastmem_base_ + out_addr, sm, 8);
            } else if (io_code == 0x4714u || io_code == 0x471Cu) { // NVGPU_GPU_IOCTL_GET_GPU_TIME
                const uint64_t ns = GuestNowNs();
                if (out_addr != 0 && out_sz >= 8) std::memcpy(fastmem_base_ + out_addr, &ns, 8);
            } else if (io_code == 0x471Fu) { // Nx2GetEngineInfo
                const uint32_t items[8] = {0, 0, 0, 0, 2, 0, 1, 0}; // GR + ASYNC_COPY
                const uint32_t needed = sizeof(items);
                if (out_addr != 0 && out_sz >= 4) std::memcpy(fastmem_base_ + out_addr, &needed, 4);
                if (inl_out_addr != 0 && inl_out_sz >= needed) std::memcpy(fastmem_base_ + inl_out_addr, items, needed);
            } else if (io_code == 0x4109u) { // NVGPU_AS_IOCTL_ALLOC_AS_EX
                if (in_addr != 0 && in_sz >= 40) {
                    uint32_t flags = 0, big_ps = 0;
                    uint64_t vs = 0, ve = 0, vsp = 0;
                    std::memcpy(&flags, fastmem_base_ + in_addr + 0, 4);
                    std::memcpy(&big_ps, fastmem_base_ + in_addr + 8, 4);
                    std::memcpy(&vs, fastmem_base_ + in_addr + 16, 8);
                    std::memcpy(&ve, fastmem_base_ + in_addr + 24, 8);
                    std::memcpy(&vsp, fastmem_base_ + in_addr + 32, 8);
                    auto& as = nv_as_state_[fd];
                    if (big_ps != 0u) {
                        as.big_page_size = big_ps;
                        as_big_page_size_ = big_ps;
                    }
                    if (vs != 0) {
                        as.va_start = vs;
                        as.va_split = vsp;
                        as.va_end = ve;
                        as.has_big_pages = (big_ps != 0u || vsp != 0ull);
                        if (as.va_split == 0 && as.has_big_pages) {
                            as.va_split = as.va_end;
                            as.va_end += 4ull << 30;
                        }
                        as_va_start_ = as.va_start;
                        as_va_split_ = as.va_split;
                        as_va_end_ = as.va_end;
                        as_has_big_pages_ = as.has_big_pages;
                    }
                    platform::Log("nvdrv: AllocAsEx(fd=%u flags=%u big_ps=0x%x va=[0x%llx, 0x%llx) split=0x%llx)",
                                  fd, flags, big_ps, static_cast<unsigned long long>(as.va_start),
                                  static_cast<unsigned long long>(as.va_end),
                                  static_cast<unsigned long long>(as.va_split));
                }
            } else if (io_code == 0x410Bu) { // NVGPU_AS_IOCTL_NX2_GET_SYNCPOINT_SHIM_INFO
                struct ShimInfo { uint64_t addr; uint32_t stride; uint32_t count; };
                const auto as_it = nv_as_state_.find(fd);
                const uint64_t va_end = (as_it != nv_as_state_.end()) ? as_it->second.va_end : as_va_end_;
                const uint64_t shim_reserve = 0x10000000ull; // 256 MiB syncpoint shim window at top of AS
                const uint64_t shim_addr = (va_end > shim_reserve) ? (va_end - shim_reserve) : 0xBFF0000000ull;
                const ShimInfo si{shim_addr, 0x1000u, kMaxSyncpoints};
                if (out_addr != 0 && out_sz >= sizeof(si)) std::memcpy(fastmem_base_ + out_addr, &si, sizeof(si));
            } else if (io_code == 0x4108u) { // NVGPU_AS_IOCTL_GET_VA_REGIONS
                struct VaRegion { uint64_t offset; uint32_t page_size; uint32_t pad; uint64_t pages; };
                const auto as_it = nv_as_state_.find(fd);
                const NvAsState as = (as_it != nv_as_state_.end())
                                         ? as_it->second
                                         : NvAsState{as_va_start_, as_va_split_, as_va_end_, as_big_page_size_, as_has_big_pages_};
                if (!as.has_big_pages) {
                    const uint64_t shim_reserve = 0x10000000ull;
                    const uint64_t va_top = (as.va_end > shim_reserve) ? (as.va_end - shim_reserve) : as.va_end;
                    const uint64_t small_pages = (va_top > as.va_start) ? ((va_top - as.va_start) / 0x1000ull) : 0x3FC000ull;
                    const VaRegion reg{as.va_start, 0x1000u, 0u, small_pages};
                    const uint32_t bsz = sizeof(reg);
                    if (out_addr != 0 && out_sz >= 16) {
                        std::memcpy(fastmem_base_ + out_addr + 8, &bsz, 4);
                        if (out_sz >= 16 + sizeof(reg)) {
                            std::memcpy(fastmem_base_ + out_addr + 16, &reg, sizeof(reg));
                        }
                    }
                    if (inl_out_addr != 0 && inl_out_sz >= sizeof(reg)) {
                        std::memcpy(fastmem_base_ + inl_out_addr, &reg, sizeof(reg));
                    }
                } else {
                    const uint32_t bps = as.big_page_size ? as.big_page_size : 0x20000u;
                    const uint64_t small_pages = (as.va_split > as.va_start) ? ((as.va_split - as.va_start) / 0x1000ull) : 0x3FC000ull;
                    const uint64_t big_pages = (as.va_end > as.va_split) ? ((as.va_end - as.va_split) / bps) : 0x80000ull;
                    const VaRegion regs[2] = {
                        {as.va_start, 0x1000u, 0u, small_pages},
                        {as.va_split, bps, 0u, big_pages},
                    };
                    const uint32_t bsz = sizeof(regs);
                    if (out_addr != 0 && out_sz >= 16) {
                        std::memcpy(fastmem_base_ + out_addr + 8, &bsz, 4);
                        if (out_sz >= 16 + sizeof(regs)) {
                            std::memcpy(fastmem_base_ + out_addr + 16, regs, sizeof(regs));
                        }
                    }
                    if (inl_out_addr != 0 && inl_out_sz >= sizeof(regs)) {
                        std::memcpy(fastmem_base_ + inl_out_addr, regs, sizeof(regs));
                    }
                }
            } else if (io_code == 0x4102u) { // NVGPU_AS_IOCTL_ALLOC_SPACE
                if (out_addr != 0 && out_sz >= 24) {
                    uint32_t pages = 0, page_size = 0, flags = 0;
                    uint64_t align_or_ofs = 0;
                    std::memcpy(&pages, fastmem_base_ + out_addr + 0, 4);
                    std::memcpy(&page_size, fastmem_base_ + out_addr + 4, 4);
                    std::memcpy(&flags, fastmem_base_ + out_addr + 8, 4);
                    std::memcpy(&align_or_ofs, fastmem_base_ + out_addr + 16, 8);
                    if ((flags & 1u) == 0) { // not fixed -> allocate VA
                        const uint64_t align = align_or_ofs >= 0x10000 ? align_or_ofs : 0x10000ull;
                        const uint64_t va = (next_gpu_iova_ + align - 1) & ~(align - 1);
                        const uint64_t bytes = static_cast<uint64_t>(pages) * (page_size ? page_size : 0x1000u);
                        next_gpu_iova_ = va + (bytes ? bytes : 0x10000ull);
                        std::memcpy(fastmem_base_ + out_addr + 16, &va, 8);
                    }
                }
            } else if (io_code == 0x4105u) { // NVGPU_AS_IOCTL_UNMAP_BUFFER
                if (in_addr != 0 && in_sz >= 8) {
                    uint64_t gpu_va = 0;
                    std::memcpy(&gpu_va, fastmem_base_ + in_addr, 8);
                    if (nv_as_mappings_.find(gpu_va) != nv_as_mappings_.end()) {
                        pthread_mutex_lock(&gpu_mtx_);
                        while (!gpu_stop_ && gpu_present_snapped_ < gpu_present_submitted_) {
                            pthread_mutex_unlock(&ipc_mtx_);
                            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                            pthread_mutex_unlock(&gpu_mtx_);
                            pthread_mutex_lock(&ipc_mtx_);
                            pthread_mutex_lock(&gpu_mtx_);
                        }
                        pthread_mutex_unlock(&gpu_mtx_);
                    }
                    auto mit = nv_as_mappings_.find(gpu_va);
                    if (mit != nv_as_mappings_.end()) {
                        AddGpuMap({mit->second.gpu_va, 0ull, mit->second.size, 0u, 0ull}, false);
                        gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                        nv_as_mappings_.erase(mit);
                    }
                }
            } else if (io_code == 0x4106u) { // NVGPU_AS_IOCTL_MAP_BUFFER_EX
                if (out_addr != 0 && out_sz >= 40) {
                    uint32_t flags = 0, handle = 0, page_size = 0;
                    uint64_t buf_ofs = 0, map_sz = 0, gpu_va = 0;
                    std::memcpy(&flags, fastmem_base_ + out_addr + 0, 4);
                    std::memcpy(&handle, fastmem_base_ + out_addr + 8, 4);
                    std::memcpy(&page_size, fastmem_base_ + out_addr + 12, 4);
                    std::memcpy(&buf_ofs, fastmem_base_ + out_addr + 16, 8);
                    std::memcpy(&map_sz, fastmem_base_ + out_addr + 24, 8);
                    std::memcpy(&gpu_va, fastmem_base_ + out_addr + 32, 8);
                    auto hit = nv_nvmap_handles_.find(handle);
                    uint64_t cpu_va = 0;
                    uint64_t eff_sz = map_sz;
                    if (hit != nv_nvmap_handles_.end()) {
                        if (eff_sz == 0 && hit->second.size > buf_ofs) {
                            eff_sz = hit->second.size - buf_ofs;
                        }
                        if (hit->second.cpu_addr != 0) {
                            cpu_va = hit->second.cpu_addr + buf_ofs;
                        }
                    }
                    if (eff_sz == 0) eff_sz = 0x10000ull;
                    if ((flags & 1u) == 0u && (flags & 0x100u) == 0u) {
                        const uint64_t align = (page_size >= 0x10000u) ? static_cast<uint64_t>(page_size)
                                                                       : static_cast<uint64_t>(as_big_page_size_);
                        gpu_va = (next_gpu_iova_ + align - 1ull) & ~(align - 1ull);
                        next_gpu_iova_ = gpu_va + eff_sz;
                        std::memcpy(fastmem_base_ + out_addr + 32, &gpu_va, 8);
                    }
                    if (gpu_va != 0 && cpu_va != 0 && eff_sz > 0) {
                        const uint32_t aflags = (hit != nv_nvmap_handles_.end()) ? hit->second.alloc_flags : 0u;
                        const uint32_t hmask = (hit != nv_nvmap_handles_.end()) ? hit->second.heap_mask : 0u;
                        const uint8_t nkind = (hit != nv_nvmap_handles_.end()) ? hit->second.kind : 0u;
                        AddGpuMap({gpu_va, cpu_va, eff_sz, handle, buf_ofs, aflags, flags, hmask, nkind}, false);
                        gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                        nv_as_mappings_[gpu_va] = {gpu_va, eff_sz, handle};
                    }
                }
            } else if (io_code == 0x4114u) { // NVGPU_AS_IOCTL_REMAP
                if (in_addr != 0 && in_sz >= 20) {
                    pthread_mutex_lock(&gpu_mtx_);
                    while (!gpu_stop_ && gpu_present_snapped_ < gpu_present_submitted_) {
                        pthread_mutex_unlock(&ipc_mtx_);
                        pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                        pthread_mutex_unlock(&gpu_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                        pthread_mutex_lock(&gpu_mtx_);
                    }
                    pthread_mutex_unlock(&gpu_mtx_);
                    const size_t n = static_cast<size_t>(in_sz / 20u);
                    const uint64_t bp = as_big_page_size_ ? static_cast<uint64_t>(as_big_page_size_) : 0x20000ull;
                    bool any = false;
                    for (size_t i = 0; i < n; ++i) {
                        const uint8_t* ent = fastmem_base_ + in_addr + i * 20u;
                        uint32_t rflags = 0, handle = 0, h_ofs = 0, as_ofs = 0, pages = 0;
                        std::memcpy(&rflags, ent + 0, 4);
                        std::memcpy(&handle, ent + 4, 4);
                        std::memcpy(&h_ofs, ent + 8, 4);
                        std::memcpy(&as_ofs, ent + 12, 4);
                        std::memcpy(&pages, ent + 16, 4);
                        const uint64_t gpu_va = static_cast<uint64_t>(as_ofs) * bp;
                        const uint64_t sz = static_cast<uint64_t>(pages) * bp;
                        if (sz == 0) continue;
                        if (handle == 0u) {
                            AddGpuMap({gpu_va, 0ull, sz, 0u, 0ull}, false);
                            any = true;
                        } else if (auto hit = nv_nvmap_handles_.find(handle);
                                   hit != nv_nvmap_handles_.end() && hit->second.cpu_addr != 0) {
                            const uint64_t buf_ofs = static_cast<uint64_t>(h_ofs) * bp;
                            AddGpuMap({gpu_va, hit->second.cpu_addr + buf_ofs, sz, handle, buf_ofs,
                                       hit->second.alloc_flags, rflags, hit->second.heap_mask, hit->second.kind}, false);
                            any = true;
                        }
                    }
                    if (any) gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                }
            } else if (io_code == 0x4803u && dev_kind == NvDevKind::HostGpu) { // NVGPU_CHANNEL_IOCTL_SET_TIMEOUT
                // Accepted.
            } else if (io_code == 0x4809u && dev_kind == NvDevKind::HostGpu) { // NVGPU_CHANNEL_IOCTL_ALLOC_OBJ_CTX
                // Accepted (preserve guest class_num/flags; Switch 2 uses native Ampere classes).
            } else if (io_code == 0x480Bu && dev_kind == NvDevKind::HostGpu) { // NVGPU_CHANNEL_IOCTL_ZCULL_BIND
                // Accepted.
            } else if (io_code == 0x480Cu && dev_kind == NvDevKind::HostGpu) { // NVGPU_CHANNEL_IOCTL_SET_ERROR_NOTIFIER
                // Accepted.
            } else if (io_code == 0x4817u) { // NVGPU_GPU_IOCTL_GET_ERROR_NOTIFICATION
                if (out_addr != 0 && out_sz >= 16) {
                    std::memset(fastmem_base_ + out_addr, 0, 16);
                }
            } else if (io_code == 0x4818u || io_code == 0x481Au) { // ALLOC_GPFIFO_EX / ALLOC_GPFIFO_EX2
                if (out_addr != 0 && out_sz >= 20) {
                    const uint32_t ch_sp = GetOrAllocGpuChannelSyncpt(fd);
                    const uint32_t cur_sub = __atomic_load_n(&submitted_gpu_syncpt_[ch_sp], __ATOMIC_ACQUIRE);
                    const uint32_t fence[2] = {ch_sp, cur_sub};
                    std::memcpy(fastmem_base_ + out_addr + 12, fence, 8);
                }
            } else if (io_code == 0x481Eu) { // NVGPU_CHANNEL_IOCTL_GET_USER_SYNCPOINT
                if (out_addr != 0 && out_sz >= 16) {
                    const uint32_t ch_sp = GetOrAllocGpuChannelSyncpt(fd);
                    const uint64_t shim_base = (as_va_end_ > 0x10000000ull) ? (as_va_end_ - 0x10000000ull) : 0xBFF0000000ull;
                    const uint64_t sp_va = shim_base + static_cast<uint64_t>(ch_sp) * 0x1000ull;
                    const uint32_t sp_max = 0x7FFFFFFFu;
                    std::memcpy(fastmem_base_ + out_addr + 0, &sp_va, 8);
                    std::memcpy(fastmem_base_ + out_addr + 8, &ch_sp, 4);
                    std::memcpy(fastmem_base_ + out_addr + 12, &sp_max, 4);
                }
            } else if (io_code == 0x481Bu || io_code == 0x4808u) { // NVGPU_CHANNEL_IOCTL_KICKOFF_PB / SUBMIT_GPFIFO
                if (out_addr != 0 && out_sz >= 24) {
                    if (gpu_drain_waiters_.load(std::memory_order_acquire) != 0u) {
                        pthread_mutex_lock(&gpu_mtx_);
                        while (!gpu_stop_ && gpu_drain_waiters_.load(std::memory_order_acquire) != 0u) {
                            pthread_mutex_unlock(&ipc_mtx_);
                            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                            pthread_mutex_unlock(&gpu_mtx_);
                            pthread_mutex_lock(&ipc_mtx_);
                            pthread_mutex_lock(&gpu_mtx_);
                        }
                        pthread_mutex_unlock(&gpu_mtx_);
                    }
                    const uint64_t submit_ns = platform::NowNs();
                    uint32_t num_entries = 0, flags = 0, fv_in = 0;
                    std::memcpy(&num_entries, fastmem_base_ + out_addr + 8, 4);
                    std::memcpy(&flags, fastmem_base_ + out_addr + 12, 4);
                    std::memcpy(&fv_in, fastmem_base_ + out_addr + 20, 4);
                    const uint32_t ch_sp = GetOrAllocGpuChannelSyncpt(fd);
                    // Exact Tegra NVDRV SubmitGpfifo syncpoint increment:
                    // bit 1 (fence_increment) appends +2; bit 8 (increment_value) adds fv_in (0 when fv_in==0).
                    const uint32_t sp_inc = (((flags & 2u) != 0u) ? 2u : 0u) +
                                            (((flags & 0x100u) != 0u) ? fv_in : 0u);
                    const bool bumped_sp1 = (sp_inc > 0u);
                    const uint32_t post_sp1 = __atomic_add_fetch(&submitted_gpu_syncpt_[ch_sp], sp_inc, __ATOMIC_ACQ_REL);
                    const uint32_t fence[2] = {ch_sp, post_sp1};
                    std::memcpy(fastmem_base_ + out_addr + 16, fence, 8);
                    // Switch 2 hardware preserves SubmitGpfifo args.flags (do NOT zero out_addr+12).
                    ++gpfifo_submits_;
                    uint64_t ent_addr =
                        (inl_in_addr != 0 && inl_in_sz >= 8)
                            ? inl_in_addr
                            : ((in_addr != 0 && in_sz > 24) ? (in_addr + 24ull) : 0ull);
                    uint64_t ent_sz =
                        (inl_in_addr != 0 && inl_in_sz >= 8)
                            ? inl_in_sz
                            : ((in_addr != 0 && in_sz > 24) ? (in_sz - 24ull) : 0ull);
                    uint64_t kickoff_va = 0;
                    if (io_code == 0x481Bu && inl_in_addr == 0 && (in_addr == 0 || in_sz <= 24) && num_entries > 0) {
                        std::memcpy(&kickoff_va, fastmem_base_ + out_addr + 0, 8);
                        const uint64_t need_sz = static_cast<uint64_t>(num_entries) * 8ull;
                        if (kickoff_va >= 0x100000ull && num_entries <= 65536u &&
                            kickoff_va <= memory::kFastmemSize && need_sz <= memory::kFastmemSize - kickoff_va) {
                            ent_addr = kickoff_va;
                            ent_sz = need_sz;
                        }
                    }
                    if (gpfifo_submits_ <= 15) {
                        platform::Log("nvdrv: SubmitGpfifo #%llu (fd=%u entries=%u flags=0x%x fv_in=%u inl_in=0x%llx(%llu) ent=0x%llx(%llu) -> syncpt[%u]=%u)",
                                      static_cast<unsigned long long>(gpfifo_submits_), fd, num_entries, flags, fv_in,
                                      static_cast<unsigned long long>(inl_in_addr), static_cast<unsigned long long>(inl_in_sz),
                                      static_cast<unsigned long long>(ent_addr), static_cast<unsigned long long>(ent_sz),
                                      ch_sp, post_sp1);
                    }
                    if (ent_addr == 0 && num_entries > 0) {
                        static uint32_t s_drop_no_ent_logs = 0u;
                        if (s_drop_no_ent_logs++ < 16u) {
                            platform::Log("nvdrv: WARNING SubmitGpfifo dropped %u entries (io=0x%x fd=%u in=0x%llx(%llu) inl=0x%llx(%llu) kickoff_va=0x%llx)",
                                          num_entries, io_code, fd,
                                          static_cast<unsigned long long>(in_addr), static_cast<unsigned long long>(in_sz),
                                          static_cast<unsigned long long>(inl_in_addr), static_cast<unsigned long long>(inl_in_sz),
                                          static_cast<unsigned long long>(kickoff_va));
                        }
                    }
                    if (ent_addr != 0 && ent_sz >= 8 && num_entries > 0) {
                        const uint32_t max_e = static_cast<uint32_t>(ent_sz / 8);
                        const uint32_t n = num_entries < max_e ? num_entries : max_e;
                        EnsureGpuThreadStarted();
                        // Release global ipc_mtx_ under dedicated gpfifo_submit_mtx_ so Cores 1-5 audio/HID/fs/vi2
                        // never stall during large pushbuffer copies while preserving strict submit/present order!
                        pthread_mutex_lock(&gpfifo_submit_mtx_);
                        pthread_mutex_unlock(&ipc_mtx_);
                        constexpr size_t kMaxSubmitChunkWords = 2097152u;
                        constexpr size_t kChunkReserveCap = 2097152u;
                        const uint32_t pre_sp1 = post_sp1 - sp_inc;
                        const uint8_t* const ent_ptr = fastmem_base_ + ent_addr;
                        auto init_chunk = [&](GpuWorkItem& w, uint32_t rem_e) {
                            w.is_present = false;
                            w.is_offscreen_flush = false;
                            w.syncpt_id = ch_sp;
                            w.pre_syncpt1 = pre_sp1;
                            w.post_syncpt1 = post_sp1;
                            w.channel = static_cast<int32_t>(fd);
                            const size_t er = rem_e < 65536u ? rem_e : 65536u;
                            w.entry_lengths.clear();
                            w.entry_gvas.clear();
                            if (w.entry_lengths.capacity() < er) w.entry_lengths.reserve(er);
                            if (w.entry_gvas.capacity() < er) w.entry_gvas.reserve(er);
                            const size_t est_w = static_cast<size_t>(rem_e) * 48u;
                            const size_t want_w = est_w < kChunkReserveCap ? est_w : kChunkReserveCap;
                            if (w.words.capacity() < want_w) w.words.reserve(want_w);
                        };
                        auto pop_best_from = [&](std::vector<GpuWorkItem>& pool, uint32_t rem_e) -> GpuWorkItem {
                            GpuWorkItem out{};
                            if (pool.empty()) return out;
                            const size_t est_w = static_cast<size_t>(rem_e) * 48u;
                            const size_t target = (est_w < kChunkReserveCap) ? est_w : kChunkReserveCap;
                            size_t best_fit = SIZE_MAX;
                            size_t best_fit_cap = SIZE_MAX;
                            size_t largest_idx = 0u;
                            size_t largest_cap = 0u;
                            for (size_t pi = 0u; pi < pool.size(); ++pi) {
                                const size_t c = pool[pi].words.capacity();
                                if (c >= target && c < best_fit_cap) {
                                    best_fit = pi;
                                    best_fit_cap = c;
                                }
                                if (c >= largest_cap) {
                                    largest_cap = c;
                                    largest_idx = pi;
                                }
                            }
                            const size_t pick = (best_fit != SIZE_MAX) ? best_fit : largest_idx;
                            out = std::move(pool[pick]);
                            if (pick + 1u < pool.size()) {
                                pool[pick] = std::move(pool.back());
                            }
                            pool.pop_back();
                            out.words.clear();
                            out.entry_lengths.clear();
                            out.entry_gvas.clear();
                            return out;
                        };
                        auto pop_local_or_refill = [&](uint32_t rem_e) -> GpuWorkItem {
                            if (gpu_local_free_pool_.empty()) {
                                pthread_mutex_lock(&gpu_mtx_);
                                if (!gpu_free_pool_.empty()) {
                                    gpu_local_free_pool_.swap(gpu_free_pool_);
                                }
                                pthread_mutex_unlock(&gpu_mtx_);
                            }
                            return pop_best_from(gpu_local_free_pool_, rem_e);
                        };
                        uint64_t pend_cva = 0ull;
                        size_t pend_words = 0u;
                        auto flush_pend = [&](GpuWorkItem& w) {
                            if (pend_words != 0u) {
                                const auto* src_w = reinterpret_cast<const uint32_t*>(fastmem_base_ + pend_cva);
                                w.words.append_fast(src_w, pend_words);
                                pend_words = 0u;
                                pend_cva = 0ull;
                            }
                        };
                        auto append_ent = [&](GpuWorkItem& w, uint32_t wl, uint64_t eg) {
                            if (__builtin_expect(w.entry_lengths.size() < w.entry_lengths.capacity() &&
                                                 w.entry_gvas.size() < w.entry_gvas.capacity(), 1)) {
                                w.entry_lengths.push_back_unchecked(wl);
                                w.entry_gvas.push_back_unchecked(eg);
                            } else {
                                w.entry_lengths.push_back(wl);
                                w.entry_gvas.push_back(eg);
                            }
                        };
                        auto flush_mid_chunk = [&](GpuWorkItem& w, uint32_t rem_entries_after) {
                            flush_pend(w);
                            w.pre_syncpt1 = pre_sp1;
                            w.post_syncpt1 = pre_sp1;
                            w.submit_ns = submit_ns;
                            w.queued_ns = platform::NowNs();
                            pthread_mutex_lock(&gpu_mtx_);
                            gpu_queue_.push_back(std::move(w));
                            pthread_cond_signal(&gpu_cv_);
                            if (gpu_local_free_pool_.empty() && !gpu_free_pool_.empty()) {
                                gpu_local_free_pool_.swap(gpu_free_pool_);
                            }
                            pthread_mutex_unlock(&gpu_mtx_);
                            w = pop_best_from(gpu_local_free_pool_, rem_entries_after);
                            init_chunk(w, rem_entries_after);
                        };
                        GpuWorkItem item = pop_local_or_refill(n);
                        init_chunk(item, n);
                        const uint64_t cur_span_ep = gpu_tlb_epoch_.load(std::memory_order_acquire);
                        if (gpfifo_span_epoch_ != cur_span_ep) {
                            for (auto& gse : gpfifo_span_cache_) gse = {};
                            gpfifo_span_mru_ = {};
                            gpfifo_span_epoch_ = cur_span_ep;
                        }
                        auto& span_cache = gpfifo_span_cache_;
                        auto& span_mru = gpfifo_span_mru_;
                        for (uint32_t ei = 0; ei < n; ++ei) {
                            uint64_t raw = 0;
                            std::memcpy(&raw, ent_ptr + static_cast<size_t>(ei) * 8u, 8);
                            const uint64_t gva = raw & 0xFFFFFFFFFCull;
                            const uint32_t words = static_cast<uint32_t>((raw >> 42) & 0x1FFFFFull);
                            if (words == 0 || words > 0x1FFFFFu) {
                                static uint32_t s_skip_words_logs = 0u;
                                if (s_skip_words_logs++ < 16u) {
                                    platform::Log("nvdrv: WARNING SubmitGpfifo skipped entry %u/%u (fd=%u raw=0x%llx gva=0x%llx words=%u)",
                                                  ei, n, fd, static_cast<unsigned long long>(raw),
                                                  static_cast<unsigned long long>(gva), words);
                                }
                                continue;
                            }
                            if (!item.entry_lengths.empty() && item.words.size() + pend_words + words > kMaxSubmitChunkWords) {
                                flush_mid_chunk(item, n - ei);
                            }
                            const uint64_t total_bytes = static_cast<uint64_t>(words) * 4ull;
                            const uint64_t gva_end = gva + total_bytes;
                            uint64_t hit_cva = 0;
                            if (__builtin_expect(gva >= span_mru.gva && gva_end <= span_mru.end && span_mru.cva >= 0x100000ull, 1)) {
                                hit_cva = span_mru.cva + (gva - span_mru.gva);
                            } else {
                                const size_t sslot = static_cast<size_t>(((gva >> 16) ^ (gva >> 28)) & 511u);
                                const auto& se = span_cache[sslot];
                                if (gva >= se.gva && gva_end <= se.end && se.cva >= 0x100000ull) {
                                    hit_cva = se.cva + (gva - se.gva);
                                    span_mru = se;
                                } else {
                                    uint64_t sb = 0, send = 0, scva = 0;
                                    if (TranslateGpuVaFullSpanIpc(gva, &sb, &send, &scva) && scva >= 0x100000ull) {
                                        const GpfifoSpanEnt ent{sb, send, scva};
                                        span_cache[sslot] = ent;
                                        span_mru = ent;
                                        if (gva_end <= send) {
                                            hit_cva = scva + (gva - sb);
                                        }
                                    }
                                }
                            }
                            if (__builtin_expect(hit_cva != 0, 1)) {
                                if (pend_words != 0u && hit_cva == pend_cva + static_cast<uint64_t>(pend_words) * 4ull) {
                                    pend_words += words;
                                } else {
                                    flush_pend(item);
                                    pend_cva = hit_cva;
                                    pend_words = words;
                                }
                                append_ent(item, words, gva);
                            } else {
                                flush_pend(item);
                                const size_t base_w = item.words.size();
                                uint64_t copied = 0;
                                bool span_ok = true;
                                while (copied < total_bytes) {
                                    uint64_t contig = 0;
                                    const uint64_t cur_gva = gva + copied;
                                    uint64_t sb = 0, send = 0, scva = 0;
                                    uint64_t cva = 0;
                                    if (TranslateGpuVaFullSpanIpc(cur_gva, &sb, &send, &scva) && scva >= 0x100000ull) {
                                        cva = scva + (cur_gva - sb);
                                        contig = send - cur_gva;
                                        const GpfifoSpanEnt ent{sb, send, scva};
                                        span_cache[((cur_gva >> 16) ^ (cur_gva >> 28)) & 511u] = ent;
                                        span_mru = ent;
                                    }
                                    if (cva < 0x100000ull || cva >= 0x4000000000ull || contig == 0) {
                                        span_ok = false;
                                        break;
                                    }
                                    const uint64_t rem = total_bytes - copied;
                                    const uint64_t chunk = (rem < contig) ? rem : contig;
                                    const size_t cw = static_cast<size_t>(chunk >> 2);
                                    if (cw > 0u) {
                                        const auto* src_w = reinterpret_cast<const uint32_t*>(fastmem_base_ + cva);
                                        item.words.append_fast(src_w, cw);
                                        copied += static_cast<uint64_t>(cw) * 4ull;
                                    } else {
                                        uint8_t tail_b[4]{};
                                        uint64_t got = 0;
                                        while (got < 4ull && copied + got < total_bytes) {
                                            uint64_t tc = 0;
                                            const uint64_t tcva = TranslateGpuVaSpanIpc(gva + copied + got, &tc);
                                            if (tcva < 0x100000ull || tcva >= 0x4000000000ull || tc == 0) {
                                                span_ok = false;
                                                break;
                                            }
                                            const uint64_t take = (4ull - got < tc) ? (4ull - got) : tc;
                                            std::memcpy(tail_b + got, fastmem_base_ + tcva, static_cast<size_t>(take));
                                            got += take;
                                        }
                                        if (!span_ok) break;
                                        uint32_t tw = 0;
                                        std::memcpy(&tw, tail_b, 4);
                                        item.words.push_back(tw);
                                        copied += 4ull;
                                    }
                                }
                                if (!span_ok) {
                                    static uint32_t s_bad_span_logs = 0u;
                                    if (s_bad_span_logs++ < 16u) {
                                        platform::Log("nvdrv: WARNING SubmitGpfifo unmapped GPFIFO entry %u/%u (fd=%u gva=0x%llx words=%u copied=%llu/%llu)",
                                                      ei, n, fd, static_cast<unsigned long long>(gva), words,
                                                      static_cast<unsigned long long>(copied),
                                                      static_cast<unsigned long long>(total_bytes));
                                    }
                                    item.words.resize_shrink(base_w);
                                    continue;
                                }
                                append_ent(item, words, gva);
                            }
                            if (item.words.size() + pend_words >= kMaxSubmitChunkWords && ei + 1u < n) {
                                flush_mid_chunk(item, n - (ei + 1u));
                            }
                        }
                        flush_pend(item);
                        if (!item.entry_lengths.empty() || bumped_sp1) {
                            item.pre_syncpt1 = pre_sp1;
                            item.post_syncpt1 = post_sp1;
                            pthread_mutex_lock(&gpu_mtx_);
                            item.submit_ns = submit_ns;
                            item.queued_ns = platform::NowNs();
                            gpu_queue_.push_back(std::move(item));
                            pthread_cond_signal(&gpu_cv_);
                            if (gpu_local_free_pool_.empty() && !gpu_free_pool_.empty()) {
                                gpu_local_free_pool_.swap(gpu_free_pool_);
                            }
                            pthread_mutex_unlock(&gpu_mtx_);
                        } else if (item.words.capacity() > 0u) {
                            if (gpu_local_free_pool_.size() < 24u) {
                                gpu_local_free_pool_.push_back(std::move(item));
                            }
                        }
                        pthread_mutex_unlock(&gpfifo_submit_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                    } else if (bumped_sp1) {
                        EnsureGpuThreadStarted();
                        GpuWorkItem item{};
                        item.is_present = false;
                        item.syncpt_id = ch_sp;
                        item.pre_syncpt1 = post_sp1 - sp_inc;
                        item.post_syncpt1 = post_sp1;
                        item.channel = static_cast<int32_t>(fd);
                        pthread_mutex_lock(&gpfifo_submit_mtx_);
                        pthread_mutex_lock(&gpu_mtx_);
                        item.submit_ns = submit_ns;
                        item.queued_ns = platform::NowNs();
                        gpu_queue_.push_back(std::move(item));
                        pthread_cond_signal(&gpu_cv_);
                        pthread_mutex_unlock(&gpu_mtx_);
                        pthread_mutex_unlock(&gpfifo_submit_mtx_);
                    }
                }
            } else if (io_code == 0x0101u) { // NVMAP_IOC_CREATE
                if (out_addr != 0 && out_sz >= 8) {
                    uint32_t req_sz = 0;
                    std::memcpy(&req_sz, fastmem_base_ + out_addr, 4);
                    const uint32_t h = next_nvmap_handle_++;
                    NvMapHandleObj ent{};
                    ent.orig_size = req_sz;
                    ent.size = (req_sz + 0xFFFu) & ~0xFFFu;
                    nv_nvmap_handles_[h] = ent;
                    std::memcpy(fastmem_base_ + out_addr + 4, &h, 4);
                }
            } else if (io_code == 0x0104u) { // NVMAP_IOC_ALLOC
                if (in_addr != 0 && in_sz >= 32) {
                    uint32_t h = 0, heap_mask = 0, alloc_flags = 0, align = 0x1000u;
                    uint8_t kind = 0;
                    uint64_t addr = 0;
                    std::memcpy(&h, fastmem_base_ + in_addr + 0, 4);
                    std::memcpy(&heap_mask, fastmem_base_ + in_addr + 4, 4);
                    std::memcpy(&alloc_flags, fastmem_base_ + in_addr + 8, 4);
                    std::memcpy(&align, fastmem_base_ + in_addr + 12, 4);
                    std::memcpy(&kind, fastmem_base_ + in_addr + 16, 1);
                    std::memcpy(&addr, fastmem_base_ + in_addr + 24, 8);
                    auto hit = nv_nvmap_handles_.find(h);
                    if (hit != nv_nvmap_handles_.end()) {
                        hit->second.heap_mask = heap_mask;
                        hit->second.alloc_flags = alloc_flags;
                        hit->second.align = (align < 0x1000u) ? 0x1000u : align;
                        hit->second.kind = kind;
                        hit->second.cpu_addr = addr;
                        hit->second.allocated = true;
                    }
                }
            } else if (io_code == 0x0105u) { // NVMAP_IOC_FREE
                if (out_addr != 0 && out_sz >= 24) {
                    uint32_t h = 0;
                    std::memcpy(&h, fastmem_base_ + out_addr, 4);
                    auto hit = nv_nvmap_handles_.find(h);
                    if (hit != nv_nvmap_handles_.end()) {
                        host1x_video_.FreeNvMapHandle(h);
                        std::memcpy(fastmem_base_ + out_addr + 8, &hit->second.cpu_addr, 8);
                        std::memcpy(fastmem_base_ + out_addr + 16, &hit->second.size, 4);
                        nv_nvmap_handles_.erase(hit);
                    }
                }
            } else if (io_code == 0x0109u) { // NVMAP_IOC_PARAM
                if (out_addr != 0 && out_sz >= 12) {
                    uint32_t h = 0, ptype = 0, rval = 0;
                    std::memcpy(&h, fastmem_base_ + out_addr + 0, 4);
                    std::memcpy(&ptype, fastmem_base_ + out_addr + 4, 4);
                    auto hit = nv_nvmap_handles_.find(h);
                    if (hit != nv_nvmap_handles_.end()) {
                        switch (ptype) {
                        case 1u: rval = hit->second.orig_size; break;
                        case 2u: rval = hit->second.align; break;
                        case 3u: rval = static_cast<uint32_t>(-22); break;
                        case 4u: rval = hit->second.allocated ? 0x40000000u : 0u; break;
                        case 5u: rval = hit->second.kind; break;
                        default: rval = 0u; break;
                        }
                    } else {
                        nv_err = 0xBu; // BadValue
                    }
                    std::memcpy(fastmem_base_ + out_addr + 8, &rval, 4);
                }
            } else if (io_code == 0x0103u || io_code == 0x010Eu) { // NVMAP_IOC_FROM_ID / GET_ID
                if (out_addr != 0 && out_sz >= 8) {
                    uint32_t id_or_h = 0;
                    std::memcpy(&id_or_h, fastmem_base_ + out_addr + (io_code == 0x0103u ? 0 : 4), 4);
                    std::memcpy(fastmem_base_ + out_addr + (io_code == 0x0103u ? 4 : 0), &id_or_h, 4);
                }
            } else if (io_code == 0x001Bu && dev_kind == NvDevKind::Ctrl) { // NvOsGetConfigU32
                nv_err = 0x30006u; // ConfigVarNotFound
            } else if ((io_code == 0x001Du || io_code == 0x001Eu) && dev_kind == NvDevKind::Ctrl) { // EventWait
                if (out_addr != 0 && out_sz >= 16) {
                    uint32_t sp_id = 0, thresh = 0, timeout_us = 0;
                    std::memcpy(&sp_id, fastmem_base_ + out_addr + 0, 4);
                    std::memcpy(&thresh, fastmem_base_ + out_addr + 4, 4);
                    std::memcpy(&timeout_us, fastmem_base_ + out_addr + 8, 4);
                    if (sp_id >= kMaxSyncpoints) {
                        nv_err = 0x4u; // NvResult::BadParameter
                    } else {
                        uint32_t cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE);
                        if (thresh != 0u && static_cast<int32_t>(cur_v - thresh) < 0) {
                            if (timeout_us == 0u) {
                                // Non-blocking poll: trigger non-blocking slot fence poll (never stall on in-flight GPU work).
                                if (IsGpuSyncpt(sp_id) &&
                                    thresh <= __atomic_load_n(&submitted_gpu_syncpt_[sp_id], __ATOMIC_ACQUIRE)) {
                                    syncpt1_poll_req_.store(true, std::memory_order_release);
                                    pthread_mutex_lock(&gpu_mtx_);
                                    pthread_cond_signal(&gpu_cv_);
                                    pthread_mutex_unlock(&gpu_mtx_);
                                }
                                nv_err = 0x5u; // NvResult::Timeout
                            } else if (sp_id == kVi2ReleaseSyncpt) {
                                vi2_rel_wait_seen_.store(true, std::memory_order_release);
                                pthread_mutex_unlock(&ipc_mtx_);
                                const uint32_t issued = vi2_rel_issued_.load(std::memory_order_acquire);
                                if (thresh <= issued) {
                                    pthread_mutex_lock(&vsync_mtx_);
                                    while (!gpu_stop_ && !vsync_stop_.load(std::memory_order_acquire)) {
                                        cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE);
                                        if (static_cast<int32_t>(cur_v - thresh) >= 0) break;
                                        pthread_cond_wait(&vsync_cv_, &vsync_mtx_);
                                    }
                                    pthread_mutex_unlock(&vsync_mtx_);
                                }
                                pthread_mutex_lock(&ipc_mtx_);
                                if (static_cast<int32_t>(cur_v - thresh) < 0) nv_err = 0x5u; // NvResult::Timeout
                            } else if (IsGpuSyncpt(sp_id)) {
                                const bool submitted =
                                    thresh <= __atomic_load_n(&submitted_gpu_syncpt_[sp_id], __ATOMIC_ACQUIRE);
                                pthread_mutex_unlock(&ipc_mtx_);
                                const uint64_t t_spg0 = platform::NowNs();
                                const bool infinite = submitted && (timeout_us == 0xFFFFFFFFu);
                                const uint64_t wait_us = submitted ? static_cast<uint64_t>(timeout_us)
                                                                   : std::min<uint64_t>(timeout_us, 50000u);
                                const uint64_t deadline_ns = infinite ? 0ull : (t_spg0 + wait_us * 1000ull);
                                pthread_mutex_lock(&gpu_mtx_);
                                ++active_syncpt1_waiters_;
                                pthread_cond_signal(&gpu_cv_);
                                while (!gpu_stop_ &&
                                       static_cast<int32_t>((cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE)) - thresh) < 0) {
                                    if (infinite) {
                                        pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                                    } else {
                                        const uint64_t now = platform::NowNs();
                                        if (now >= deadline_ns) break;
                                        struct timespec ts {};
                                        clock_gettime(CLOCK_REALTIME, &ts);
                                        const uint64_t rem = std::min<uint64_t>(deadline_ns - now, 50'000'000ull);
                                        ts.tv_sec += static_cast<time_t>(rem / 1'000'000'000ull);
                                        ts.tv_nsec += static_cast<long>(rem % 1'000'000'000ull);
                                        if (ts.tv_nsec >= 1'000'000'000l) { ts.tv_sec += 1; ts.tv_nsec -= 1'000'000'000l; }
                                        pthread_cond_timedwait(&gpu_done_cv_, &gpu_mtx_, &ts);
                                    }
                                }
                                if (active_syncpt1_waiters_ > 0u) --active_syncpt1_waiters_;
                                pthread_mutex_unlock(&gpu_mtx_);
                                acc_guest_sp_wait_ns_.fetch_add(platform::NowNs() - t_spg0, std::memory_order_relaxed);
                                pthread_mutex_lock(&ipc_mtx_);
                                if (static_cast<int32_t>(cur_v - thresh) < 0) nv_err = 0x5u; // NvResult::Timeout
                            } else if (sp_id >= 30u && sp_id < 46u) {
                                pthread_mutex_unlock(&ipc_mtx_);
                                const bool infinite = (timeout_us == 0xFFFFFFFFu);
                                const uint64_t deadline_ns = infinite ? 0ull
                                    : (platform::NowNs() + static_cast<uint64_t>(timeout_us) * 1000ull);
                                pthread_mutex_lock(&host1x_sp_mtx_);
                                while (!gpu_stop_ &&
                                       static_cast<int32_t>((cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE)) - thresh) < 0) {
                                    if (infinite) {
                                        pthread_cond_wait(&host1x_sp_cv_, &host1x_sp_mtx_);
                                    } else {
                                        const uint64_t now = platform::NowNs();
                                        if (now >= deadline_ns) break;
                                        struct timespec ts {};
                                        clock_gettime(CLOCK_REALTIME, &ts);
                                        const uint64_t rem = std::min<uint64_t>(deadline_ns - now, 250'000'000ull);
                                        ts.tv_sec += static_cast<time_t>(rem / 1'000'000'000ull);
                                        ts.tv_nsec += static_cast<long>(rem % 1'000'000'000ull);
                                        if (ts.tv_nsec >= 1'000'000'000l) { ts.tv_sec += 1; ts.tv_nsec -= 1'000'000'000l; }
                                        pthread_cond_timedwait(&host1x_sp_cv_, &host1x_sp_mtx_, &ts);
                                    }
                                }
                                pthread_mutex_unlock(&host1x_sp_mtx_);
                                pthread_mutex_lock(&ipc_mtx_);
                                if (static_cast<int32_t>(cur_v - thresh) < 0) nv_err = 0x5u; // NvResult::Timeout
                            } else {
                                pthread_mutex_unlock(&ipc_mtx_);
                                const uint64_t deadline = platform::NowNs() +
                                                          std::min<uint64_t>(timeout_us, 50000u) * 1000ull;
                                while (!gpu_stop_) {
                                    cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE);
                                    if (static_cast<int32_t>(cur_v - thresh) >= 0) break;
                                    if (platform::NowNs() >= deadline) break;
                                    sched_yield();
                                }
                                pthread_mutex_lock(&ipc_mtx_);
                                if (static_cast<int32_t>(cur_v - thresh) < 0) nv_err = 0x5u; // NvResult::Timeout
                            }
                        }
                        std::memcpy(fastmem_base_ + out_addr + 12, &cur_v, 4);
                    }
                }
            } else if (dev_kind == NvDevKind::NvDec || dev_kind == NvDevKind::Vic) {
                uint32_t ch_syncpt = (dev_kind == NvDevKind::NvDec) ? 30u : 31u;
                auto spit = nv_fd_host1x_sp_.find(fd);
                if (spit != nv_fd_host1x_sp_.end()) ch_syncpt = spit->second;
                if (io_code == 0x4801u) { // SetNVMAPfd
                    // Accepted.
                } else if (io_code == 0x0002u) { // GetSyncpoint
                    if (out_addr != 0 && out_sz >= 8) {
                        std::memcpy(fastmem_base_ + out_addr + 4, &ch_syncpt, 4);
                    }
                } else if (io_code == 0x0003u) { // GetWaitbase
                    if (out_addr != 0 && out_sz >= 8) {
                        const uint32_t wb = 0u;
                        std::memcpy(fastmem_base_ + out_addr + 4, &wb, 4);
                    }
                } else if (io_code == 0x0007u) { // SetSubmitTimeout
                    // Accepted.
                } else if (io_code == 0x0023u) { // GetClkRate
                    if (out_addr != 0 && out_sz >= 8) {
                        const uint32_t clk[2] = {614400000u, 0u};
                        std::memcpy(fastmem_base_ + out_addr, clk, 8);
                    }
                } else if (io_code == 0x0009u) { // MapBuffer
                    if (out_addr != 0 && out_sz >= 12) {
                        uint32_t num_entries = 0;
                        std::memcpy(&num_entries, fastmem_base_ + out_addr, 4);
                        const uint32_t max_entries = static_cast<uint32_t>((out_sz - 12u) / 8u);
                        if (num_entries > max_entries) num_entries = max_entries;
                        for (uint32_t ei = 0; ei < num_entries; ++ei) {
                            const uint64_t eoff = out_addr + 12u + static_cast<uint64_t>(ei) * 8u;
                            uint32_t mh = 0;
                            std::memcpy(&mh, fastmem_base_ + eoff, 4);
                            uint64_t cpu_va = 0;
                            uint64_t sz = 0x1000u;
                            auto hit = nv_nvmap_handles_.find(mh);
                            if (hit != nv_nvmap_handles_.end()) {
                                cpu_va = hit->second.cpu_addr;
                                if (hit->second.size > sz) sz = hit->second.size;
                            }
                            const uint32_t pin_addr = host1x_video_.MapBuffer(mh, cpu_va, sz);
                            std::memcpy(fastmem_base_ + eoff + 4u, &pin_addr, 4);
                        }
                    }
                } else if (io_code == 0x000Au) { // UnmapBuffer
                    if (out_addr != 0 && out_sz >= 12) {
                        uint32_t num_entries = 0;
                        std::memcpy(&num_entries, fastmem_base_ + out_addr, 4);
                        const uint32_t max_entries = static_cast<uint32_t>((out_sz - 12u) / 8u);
                        if (num_entries > max_entries) num_entries = max_entries;
                        for (uint32_t ei = 0; ei < num_entries; ++ei) {
                            const uint64_t eoff = out_addr + 12u + static_cast<uint64_t>(ei) * 8u;
                            uint32_t mh = 0;
                            std::memcpy(&mh, fastmem_base_ + eoff, 4);
                            host1x_video_.UnmapBuffer(mh);
                        }
                        std::memset(fastmem_base_ + out_addr, 0, static_cast<size_t>(out_sz));
                    }
                } else if (io_code == 0x0001u) { // Submit
                    if (out_addr != 0 && out_sz >= 16) {
                        uint32_t hdr[4]{};
                        std::memcpy(hdr, fastmem_base_ + out_addr, 16);
                        const uint64_t cmd_n = hdr[0];
                        const uint64_t reloc_n = hdr[1];
                        const uint64_t syncpt_n = hdr[2];
                        const uint64_t fence_n = hdr[3];
                        const uint64_t syncpt_off = 16ull + cmd_n * 12ull + reloc_n * 16ull + reloc_n * 4ull;
                        const uint64_t fence_off = syncpt_off + syncpt_n * 20ull;
                        const auto chit = nv_fd_host1x_ch_.find(fd);
                        const bool have_ch = (chit != nv_fd_host1x_ch_.end() && chit->second != 0u);
                        bool pushed_any_cmd = false;
                        if (have_ch && cmd_n > 0ull) {
                            for (uint64_t ci = 0; ci < cmd_n; ++ci) {
                                const uint64_t coff = 16ull + ci * 12ull;
                                if (coff + 12ull > out_sz) break;
                                uint32_t cb_mem_id = 0, cb_off = 0, cb_words = 0;
                                std::memcpy(&cb_mem_id, fastmem_base_ + out_addr + coff + 0ull, 4);
                                std::memcpy(&cb_off,    fastmem_base_ + out_addr + coff + 4ull, 4);
                                std::memcpy(&cb_words,  fastmem_base_ + out_addr + coff + 8ull, 4);
                                if (cb_words == 0u || cb_words > 262144u) continue;
                                auto hit = nv_nvmap_handles_.find(cb_mem_id);
                                if (hit == nv_nvmap_handles_.end() || hit->second.cpu_addr == 0ull) continue;
                                const uint64_t need_bytes = static_cast<uint64_t>(cb_off) +
                                                            static_cast<uint64_t>(cb_words) * 4ull;
                                if (need_bytes > hit->second.size) continue;
                                host1x_video_.Submit(
                                    chit->second,
                                    reinterpret_cast<const uint32_t*>(fastmem_base_ + hit->second.cpu_addr + cb_off),
                                    static_cast<size_t>(cb_words));
                                pushed_any_cmd = true;
                            }
                        }
                        for (uint64_t si = 0; si < syncpt_n; ++si) {
                            const uint64_t soff = syncpt_off + si * 20ull;
                            if (soff + 8ull > out_sz) break;
                            uint32_t sp_id = 0, incrs = 0;
                            std::memcpy(&sp_id, fastmem_base_ + out_addr + soff, 4);
                            std::memcpy(&incrs, fastmem_base_ + out_addr + soff + 4ull, 4);
                            const uint32_t slot_sp = sp_id % kMaxSyncpoints;
                            const uint32_t thresh = __atomic_add_fetch(&host1x_submitted_syncpt_[slot_sp], incrs, __ATOMIC_RELEASE);
                            if (!pushed_any_cmd && incrs > 0u) {
                                const uint32_t new_val = __atomic_add_fetch(&syncpoints_[slot_sp], incrs, __ATOMIC_RELEASE);
                                MirrorSyncptValue(slot_sp, new_val);
                                pthread_mutex_lock(&host1x_sp_mtx_);
                                pthread_cond_broadcast(&host1x_sp_cv_);
                                pthread_mutex_unlock(&host1x_sp_mtx_);
                            }
                            if (si < fence_n && fence_off + (si + 1ull) * 4ull <= out_sz) {
                                std::memcpy(fastmem_base_ + out_addr + fence_off + si * 4ull, &thresh, 4);
                            }
                        }
                    }
                }
            }
            if (out_addr != 0 && out_sz > 0) cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_addr, static_cast<size_t>(out_sz));
            if (inl_out_addr != 0 && inl_out_sz > 0) cpu::MarkGuestDirtyPages(ActiveDirtyPages(), inl_out_addr, static_cast<size_t>(inl_out_sz));
            const uint32_t out[2] = {nv_err, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2) { // Close(fd)
            auto h1x_it = nv_fd_host1x_ch_.find(args[0]);
            if (h1x_it != nv_fd_host1x_ch_.end()) {
                host1x_video_.CloseChannel(h1x_it->second);
                nv_fd_host1x_ch_.erase(h1x_it);
            }
            nv_fd_host1x_sp_.erase(args[0]);
            nv_fd_kind_.erase(args[0]);
            nv_as_state_.erase(args[0]);
            nv_ch_user_data_.erase(args[0]);
            nv_ch_syncpt_.erase(args[0]);
            for (auto qit = nv_query_events_.begin(); qit != nv_query_events_.end(); ) {
                if ((qit->first >> 32) == args[0]) qit = nv_query_events_.erase(qit);
                else ++qit;
            }
            static uint32_t s_nv_close_logs = 0u;
            if (++s_nv_close_logs <= 32u) {
                platform::Log("nvdrv: Close(fd=%u)", args[0]);
            }
            const uint32_t out[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1) {
            const uint64_t pb_va = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
            const uint32_t words = args[2];
            if (stage1_ && pb_va != 0 && words > 0 && words <= 1024 * 1024) {
                if (!frame_open_) {
                    stage1_->BeginFrame();
                    frame_open_ = true;
                }
                stage1_->ProcessPushbuffer(reinterpret_cast<const uint32_t*>(fastmem_base_ + pb_va), words);
                ++gpfifo_submits_;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultNotFound, 0, nullptr, 0);
            return kResultSuccess;
        }
        if (cmd_id == 10) { // NvMapCreate(size: u32) -> handle
            const uint32_t sz = args[0];
            for (auto& m : nvmaps_) {
                if (m.handle == 0) {
                    m.handle = next_nvmap_handle_++;
                    m.size = sz;
                    m.guest_va = 0;
                    m.gpu_iova = 0;
                    const uint32_t out[2] = {m.handle, 0};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                    return kResultSuccess;
                }
            }
            WriteCmifResponse(tls, kResultNotFound, 0, nullptr, 0);
            return kResultSuccess;
        }
        if (cmd_id == 11) { // NvMapAlloc(handle: u32, guest_va: u64) -> gpu_iova: u64
            const uint32_t h = args[0];
            const uint64_t gva = static_cast<uint64_t>(args[1]) | (static_cast<uint64_t>(args[2]) << 32);
            for (auto& m : nvmaps_) {
                if (m.handle == h) {
                    m.guest_va = gva;
                    m.gpu_iova = next_gpu_iova_;
                    next_gpu_iova_ += (static_cast<uint64_t>(m.size) + 0xFFFFull) & ~0xFFFFull;
                    const uint32_t out[2] = {static_cast<uint32_t>(m.gpu_iova & 0xFFFFFFFFu),
                                             static_cast<uint32_t>(m.gpu_iova >> 32)};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                    return kResultSuccess;
                }
            }
            WriteCmifResponse(tls, kResultInvalidHandle, 0, nullptr, 0);
            return kResultSuccess;
        }
        if (cmd_id == 20) { // NvHostCtrl SyncptWait(id: u32, thresh: u32) -> val
            const uint32_t id = args[0] % kMaxSyncpoints;
            const uint32_t thresh = args[1];
            if (IsGpuSyncpt(id) && thresh <= __atomic_load_n(&submitted_gpu_syncpt_[id], __ATOMIC_ACQUIRE)) {
                uint32_t cur = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE);
                if (cur < thresh) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    const uint64_t t_spg0 = platform::NowNs();
                    pthread_mutex_lock(&gpu_mtx_);
                    ++active_syncpt1_waiters_;
                    pthread_cond_signal(&gpu_cv_);
                    while (!gpu_stop_ && (cur = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE)) < thresh) {
                        pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                    }
                    if (active_syncpt1_waiters_ > 0u) --active_syncpt1_waiters_;
                    pthread_mutex_unlock(&gpu_mtx_);
                    acc_guest_sp_wait_ns_.fetch_add(platform::NowNs() - t_spg0, std::memory_order_relaxed);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                const uint32_t out[2] = {cur, 0};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                return kResultSuccess;
            }
            if (IsGpuSyncpt(id)) {
                // Never advance GPU syncpoints past submitted_gpu_syncpt_[id].
                const uint32_t cur = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE);
                const uint32_t out[2] = {cur, 0};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                return kResultSuccess;
            }
            const uint32_t prev = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE);
            const uint32_t val = (prev < thresh) ? thresh : prev;
            if (prev < thresh) __atomic_store_n(&syncpoints_[id], thresh, __ATOMIC_RELEASE);
            const uint32_t out[2] = {val, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
            return kResultSuccess;
        }
        if (cmd_id == 2) {
            bool ok = false;
            if (stage1_ && recorder_ && frame_open_) {
                stage1_->EndFrame();
                frame_open_ = false;
                if (!stage1_->Passes().empty() && !stage1_->Draws().empty()) {
                    const auto t = recorder_->RenderFrameParallel(
                        stage1_->Passes(), stage1_->Draws(), 4, video_out_, /*present_wsi=*/true);
                    ok = t.ok;
                    last_gpu_rec_ms_ = t.cpu_record_ms;
                    last_gpu_busy_ms_ = t.gpu_busy_ms;
                }
            }
            WriteCmifResponse(tls, ok ? kResultSuccess : kResultNotFound, 0, nullptr, 0);
            return kResultSuccess;
        }
    } else if (svc == ServiceKind::LdrRo) {
        // Horizon ldr:ro / ro:1 (nn::ro::detail::IRoInterface):
        // cmd 0: MapManualLoadModuleMemory(pid_placeholder, nro_addr, nro_size, bss_addr, bss_size) -> out u64 load_addr
        // cmd 1: UnmapManualLoadModuleMemory(pid_placeholder, load_addr)
        // cmd 2/10: RegisterModuleInfo / RegisterProcessModuleInfo
        // cmd 3: UnregisterModuleInfo
        // cmd 4: RegisterProcessHandle
        if (cmd_id == 0) {
            const uint64_t nro_addr = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
            const uint64_t nro_size = static_cast<uint64_t>(args[4]) | (static_cast<uint64_t>(args[5]) << 32);
            const uint64_t bss_addr = static_cast<uint64_t>(args[6]) | (static_cast<uint64_t>(args[7]) << 32);
            const uint64_t bss_size = static_cast<uint64_t>(args[8]) | (static_cast<uint64_t>(args[9]) << 32);
            uint64_t load_addr = 0;
            uint64_t res = (2ull << 9) | 22ull; // RO::ResultOutOfAddressSpace
            if (ro_map_fn_ != nullptr) {
                auto map_fn = ro_map_fn_;
                void* ctx = ro_ctx_;
                pthread_mutex_unlock(&ipc_mtx_);
                res = map_fn(ctx, nro_addr, nro_size, bss_addr, bss_size, &load_addr);
                pthread_mutex_lock(&ipc_mtx_);
            }
            const uint32_t out[2] = {static_cast<uint32_t>(load_addr & 0xFFFFFFFFu),
                                     static_cast<uint32_t>(load_addr >> 32)};
            WriteCmifResponse(tls, res, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1) {
            const uint64_t load_addr = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
            uint64_t res = kResultSuccess;
            if (ro_unmap_fn_ != nullptr) {
                auto unmap_fn = ro_unmap_fn_;
                void* ctx = ro_ctx_;
                pthread_mutex_unlock(&ipc_mtx_);
                res = unmap_fn(ctx, load_addr);
                pthread_mutex_lock(&ipc_mtx_);
            }
            WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        // cmd 2/3/4/10 (RegisterProcessHandle / RegisterModuleInfo / UnregisterModuleInfo)
        WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
        return kResultSuccess;
    } else if (svc == ServiceKind::Pl) {
        EnsurePlFontsLoaded();
        const uint32_t font_sz = static_cast<uint32_t>(pl_font_bytes_.size());
        constexpr uint32_t kNumBuiltinFonts = 6u;
        auto reply_font_data_set = [&]() {
            struct FontDesc { uint32_t flags; uint32_t offset; uint32_t size; };
            uint64_t in_va = 0, in_sz = 0, out_va = 0, out_sz = 0;
            const bool have_in = GetCmifSendBuffer(tls, 0, &in_va, &in_sz);
            const bool have_out = GetCmifRecvBuffer(tls, 0, &out_va, &out_sz);
            const uint32_t cap = have_out ? static_cast<uint32_t>(out_sz / sizeof(FontDesc)) : 0u;
            uint32_t count = 0;
            if (have_in && have_out && cap > 0u && fastmem_base_ != nullptr) {
                const uint64_t n = std::min<uint64_t>(in_sz, 64ull);
                for (uint64_t i = 0; i < n && count < cap; ++i) {
                    const uint8_t ty = fastmem_base_[in_va + i];
                    if (ty < kNumBuiltinFonts) {
                        const FontDesc d{0u, 0u, font_sz};
                        std::memcpy(fastmem_base_ + out_va + count * sizeof(FontDesc), &d, sizeof(d));
                        ++count;
                    }
                }
                if (count > 0u) {
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, count * sizeof(FontDesc));
                }
            }
            const uint32_t out[2] = {count > 0u ? 1u : 0u, count};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
        };

        const bool is_nx2_font_iface =
            (is_domain && dom_kind == DomainObjKind::PlNx2Font) ||
            (!is_domain && std::strcmp(handle_name_[slot], "nx2:pl:font") == 0);
        if (is_nx2_font_iface) {
            if (cmd_id == 0) { // INx2FontService::GetFontData(u32 type) -> (found, flags, offset, size)
                const uint32_t type = args[0] & 0xFFu;
                const uint32_t found = (type < kNumBuiltinFonts) ? 1u : 0u;
                const uint32_t out[4] = {found, 0u, 0u, found ? font_sz : 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 4, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // INx2FontService::GetFontDataSet
                reply_font_data_set();
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }

        if (cmd_id == 0) { // RequestLoad(SharedFontType)
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1) { // GetLoadState(SharedFontType) -> LoadState::Loaded (1)
            const uint32_t out[1] = {1u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2) { // GetSize(SharedFontType) -> u32
            const uint32_t out[1] = {(args[0] < kNumBuiltinFonts) ? font_sz : 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 3) { // GetSharedMemoryAddressOffset(SharedFontType) -> u32
            const uint32_t out[1] = {(args[0] < kNumBuiltinFonts) ? 8u : 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 4) { // GetSharedMemoryNativeHandle -> copy handle
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, kPlSharedFontShmemHandle);
            return kResultSuccess;
        }
        if (cmd_id == 5 || cmd_id == 6) { // GetSharedFontInOrderOfPriority{,ForSystem}
            uint64_t va0 = 0, sz0 = 0, va1 = 0, sz1 = 0, va2 = 0, sz2 = 0;
            const bool h0 = GetCmifRecvBuffer(tls, 0, &va0, &sz0);
            const bool h1 = GetCmifRecvBuffer(tls, 1, &va1, &sz1);
            const bool h2 = GetCmifRecvBuffer(tls, 2, &va2, &sz2);
            uint32_t count = 0;
            if (h0 && h1 && h2 && fastmem_base_ != nullptr) {
                const uint32_t cap = std::min<uint32_t>(
                    kNumBuiltinFonts,
                    static_cast<uint32_t>(std::min({sz0, sz1, sz2}) / sizeof(uint32_t)));
                for (uint32_t i = 0; i < cap; ++i) {
                    const uint32_t off = 8u;
                    std::memcpy(fastmem_base_ + va0 + i * 4u, &i, 4);
                    std::memcpy(fastmem_base_ + va1 + i * 4u, &off, 4);
                    std::memcpy(fastmem_base_ + va2 + i * 4u, &font_sz, 4);
                }
                if (cap > 0u) {
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), va0, cap * 4u);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), va1, cap * 4u);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), va2, cap * 4u);
                }
                count = cap;
            }
            const uint32_t out[2] = {1u, count};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2000) { // Switch 2 GetBuiltInFontSharedMemory -> (u32 size, copy handle)
            const uint32_t out[1] = {pl_builtin_font_mem_size_};
            platform::Log("pl: GetBuiltInFontSharedMemory -> size=0x%x handle=0x%x",
                          pl_builtin_font_mem_size_, kPlBuiltInFontShmemHandle);
            WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain, 0, kPlBuiltInFontShmemHandle);
            return kResultSuccess;
        }
        if (cmd_id == 2010) { // Switch 2 GetBuiltInFontData(u32 args) -> (found, flags, offset, size)
            const uint32_t type = args[0] & 0xFFu;
            const uint32_t found = (type < kNumBuiltinFonts) ? 1u : 0u;
            const uint32_t out[4] = {found, 0u, 0u, found ? font_sz : 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 4, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2020) { // Switch 2 GetBuiltInFontDataSet
            reply_font_data_set();
            return kResultSuccess;
        }
        if (cmd_id == 2100) { // Switch 2 RequestLoadNxFont(flags, requested_size, copy_h=tmem) -> INx2FontService
            const uint32_t req_sz = args[1];
            const uint32_t tmem_h = GetCmifCopyHandle(tls, 0);
            uint64_t tmem_va = 0, tmem_sz = 0;
            if (tmem_h == 0u || !tmem_lookup_fn_ || !tmem_lookup_fn_(tmem_lookup_ctx_, tmem_h, &tmem_va, &tmem_sz)) {
                WriteCmifResponse(tls, kResultInvalidHandle, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (req_sz > tmem_sz || req_sz < pl_builtin_font_mem_size_) {
                WriteCmifResponse(tls, 0xCA01ull, 0, nullptr, 0, is_domain); // Kernel::ResultInvalidSize
                return kResultSuccess;
            }
            if (fastmem_base_ != nullptr) {
                std::memcpy(fastmem_base_ + tmem_va, pl_font_bytes_.data(), pl_font_bytes_.size());
                if (pl_builtin_font_mem_size_ > pl_font_bytes_.size()) {
                    std::memset(fastmem_base_ + tmem_va + pl_font_bytes_.size(), 0,
                                pl_builtin_font_mem_size_ - pl_font_bytes_.size());
                }
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), tmem_va, pl_builtin_font_mem_size_);
            }
            if (is_domain) {
                const uint32_t dom_id = alloc_dom_obj(DomainObjKind::PlNx2Font);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, dom_id);
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::Pl);
                if (sub_h != 0) {
                    handle_is_domain_[sub_h - 0x10000u] = false;
                    std::snprintf(handle_name_[sub_h - 0x10000u], 16, "nx2:pl:font");
                }
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
            return kResultSuccess;
        }
        const uint32_t zero[2] = {0u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
        return kResultSuccess;
    } else if (is_aoc) {
        // A local inventory cannot establish purchase, preparation or mount status.
        // Dispatch child objects before the root. Their command numbers overlap.
        const bool purchase_child = svc == ServiceKind::Aoc && is_domain &&
                                    dom_kind == DomainObjKind::AocPurchaseEvent;
        if (is_domain && in_dom_obj_id != 1 && !purchase_child) {
            WriteCmifResponse(tls, kResultInvalidHandle, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        if (purchase_child || svc == ServiceKind::AocPurchaseEvent) {
            constexpr uint64_t kResultNoPurchasedProductInfo = (400ull << 9) | 164ull;
            if (cmd_id == 0 || cmd_id == 1) { // SetDefaultDeliveryTarget / SetDeliveryTarget
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            } else if (cmd_id == 2) { // GetPurchasedEvent. No purchase is signaled.
                if (aoc_purchased_ev_ == 0u) aoc_purchased_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, aoc_purchased_ev_);
            } else if (cmd_id == 3 || cmd_id == 4) {
                WriteCmifResponse(tls, kResultNoPurchasedProductInfo, 0, nullptr, 0, is_domain);
            } else {
                WriteCmifResponse(tls, kResultHipcNotSupported, 0, nullptr, 0, is_domain);
            }
            return kResultSuccess;
        }
        if (cmd_id == 8 || cmd_id == 10) { // GetAddOnContentListChangedEvent{,WithProcessId}
            if (aoc_changed_ev_ == 0u) aoc_changed_ev_ = next_event_handle_++;
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, aoc_changed_ev_);
            return kResultSuccess;
        }
        if (cmd_id == 100 || cmd_id == 101) { // Create{,Permanent}EcPurchasedEventManager -> IPurchaseEventManager
            if (is_domain) {
                const uint32_t dom_id = alloc_dom_obj(DomainObjKind::AocPurchaseEvent);
                WriteCmifResponse(tls, dom_id ? kResultSuccess : kResultInvalidHandle, 0, nullptr, 0, true, dom_id);
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::AocPurchaseEvent);
                if (sub_h != 0) {
                    handle_is_domain_[sub_h - 0x10000u] = false;
                    std::snprintf(handle_name_[sub_h - 0x10000u], 16, "aoc:ev");
                }
                WriteCmifResponse(tls, sub_h ? kResultSuccess : kResultInvalidHandle, sub_h, nullptr, 0, false);
            }
            return kResultSuccess;
        }
        if (cmd_id == 50) { // CheckAddOnContentMountStatus (no inconsistent mount state).
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id != 2 && cmd_id != 3 && cmd_id != 5 && cmd_id != 7 && cmd_id != 11 && cmd_id != 12) {
            // No unimplemented contents manager or online rights service.
            WriteCmifResponse(tls, kResultHipcNotSupported, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        // Count, list, and prepare only local addon data storages bundled in the
        // active NUP container that fsp-srv OpenDataStorageByDataId can mount.
        auto get_base_tid = [](uint64_t tid) -> uint64_t { return tid & ~0x1FFFull; };
        auto get_sw1_tid = [](uint64_t tid) -> uint64_t {
            return ((tid >> 56) == 0x04ull) ? ((tid & 0x00FFFFFFFFFFFFFFull) | 0x0100000000000000ull) : tid;
        };
        const uint64_t own_base = get_base_tid(program_id_);
        const uint64_t sw1_base = get_sw1_tid(own_base);
        std::vector<uint64_t> all_addons;
        if (nup_ != nullptr && nup_->IsOpen()) {
            for (const auto& pkg : nup_->Packages()) {
                if (pkg.kind == loader::NupArchive::kPkgAddon && pkg.romfs_dir != loader::NupArchive::kNoDir) {
                    if (std::find(all_addons.begin(), all_addons.end(), pkg.title_id) == all_addons.end()) {
                        all_addons.push_back(pkg.title_id);
                    }
                }
            }
            std::sort(all_addons.begin(), all_addons.end());
        }
        auto has_base = [&](uint64_t base) {
            return std::any_of(all_addons.begin(), all_addons.end(),
                               [&](uint64_t tid) { return get_base_tid(tid) == base; });
        };
        const uint64_t match_base = (sw1_base != own_base && !has_base(own_base) && has_base(sw1_base))
                                        ? sw1_base
                                        : own_base;
        const uint64_t aoc_base_id = match_base + 0x1000ull;
        std::vector<uint32_t> aoc_indices;
        for (uint64_t tid : all_addons) {
            if (get_base_tid(tid) == match_base) {
                aoc_indices.push_back(static_cast<uint32_t>(tid & 0x7FFu));
            }
        }
        if (cmd_id == 2) { // CountAddOnContent -> u32
            const uint32_t out[1] = {static_cast<uint32_t>(aoc_indices.size())};
            if (out[0] > 0u) {
                platform::Log("aoc: CountAddOnContent -> %u (base=%016llX)",
                              out[0], static_cast<unsigned long long>(aoc_base_id));
            }
            WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 3) { // ListAddOnContent(u32 offset, u32 count) -> (u32 written, B/C u32[])
            const uint32_t offset = args[0];
            const uint32_t req_cnt = args[1];
            if (offset > aoc_indices.size()) {
                WriteCmifResponse(tls, 0x200ull | 128ull, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            uint64_t dst_va = 0, dst_sz = 0;
            const bool have_dst = GetCmifRecvBuffer(tls, 0, &dst_va, &dst_sz);
            const uint32_t avail = static_cast<uint32_t>(aoc_indices.size() - offset);
            const uint32_t cap = have_dst ? static_cast<uint32_t>(dst_sz / sizeof(uint32_t)) : 0u;
            const uint32_t take = std::min({avail, req_cnt, cap});
            if (take > 0u && fastmem_base_ != nullptr) {
                std::memcpy(fastmem_base_ + dst_va, aoc_indices.data() + offset, take * sizeof(uint32_t));
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst_va, take * sizeof(uint32_t));
            }
            if (take > 0u) {
                platform::Log("aoc: ListAddOnContent(ofs=%u, req=%u) -> %u", offset, req_cnt, take);
            }
            const uint32_t out[1] = {take};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 5) { // GetAddOnContentBaseId -> u64
            const uint32_t out[2] = {static_cast<uint32_t>(aoc_base_id & 0xFFFFFFFFu),
                                     static_cast<uint32_t>(aoc_base_id >> 32)};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 7) { // PrepareAddOnContent(s32 addon_index)
            const bool present = std::find(aoc_indices.begin(), aoc_indices.end(), args[0]) != aoc_indices.end();
            WriteCmifResponse(tls, present ? kResultSuccess : kResultHipcNotSupported, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        // cmd_id == 11 (NotifyMountAddOnContent) / cmd_id == 12 (NotifyUnmountAddOnContent)
        WriteCmifResponse(tls, !aoc_indices.empty() ? kResultSuccess : kResultHipcNotSupported,
                          0, nullptr, 0, is_domain);
        return kResultSuccess;
    } else if (svc == ServiceKind::Friend) {
        // Horizon friend:{u,a,m,v,s} (IServiceCreator -> IFriendService / INotificationService).
        // Critical: INotificationService::Pop (cmd 2) must return Account::ResultNoNotifications
        // when the queue is empty, or titles loop draining notifications indefinitely.
        constexpr uint64_t kResultNoNotifications = (15ull << 9) | 124ull; // Account::ResultNoNotifications (0x1E7C)
        auto reply_sub = [&](DomainObjKind dkind, const char* sname) {
            if (is_domain) {
                const uint32_t dom_id = alloc_dom_obj(dkind);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, dom_id);
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::Friend);
                if (sub_h != 0) {
                    handle_is_domain_[sub_h - 0x10000u] = false;
                    std::snprintf(handle_name_[sub_h - 0x10000u], 16, "%s", sname);
                }
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
        };
        const bool is_notif =
            (is_domain && dom_kind == DomainObjKind::FriendNotification) ||
            (!is_domain && std::strcmp(handle_name_[slot], "friend:ntf") == 0);
        const bool is_fsvc =
            (is_domain && dom_kind == DomainObjKind::FriendService) ||
            (!is_domain && std::strcmp(handle_name_[slot], "friend:svc") == 0);
        if (is_notif) {
            if (cmd_id == 0) { // INotificationService::GetEvent -> copy handle (unsignaled)
                if (friend_notify_ev_ == 0u) friend_notify_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, friend_notify_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // INotificationService::Clear
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2) { // INotificationService::Pop -> empty queue
                WriteCmifResponse(tls, kResultNoNotifications, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (is_fsvc) {
            if (cmd_id == 0) { // IFriendService::GetCompletionEvent
                if (friend_completion_ev_ == 0u) friend_completion_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, friend_completion_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 10120 || cmd_id == 10420) { // Check{Friend,BlockedUser}ListAvailability -> true
                const uint32_t out[1] = {1u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 10700 || cmd_id == 10701) { // GetPlayHistoryRegistrationKey
                uint64_t dst_va = 0, dst_sz = 0;
                if (GetCmifRecvBuffer(tls, 0, &dst_va, &dst_sz) && dst_sz > 0 && fastmem_base_ != nullptr) {
                    const size_t n = static_cast<size_t>(std::min<uint64_t>(dst_sz, 0x400ull));
                    std::memset(fastmem_base_ + dst_va, 0, n);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst_va, n);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            // GetFriendListIds (10100), GetFriendList (10101), GetBlockedUserListIds (10400),
            // GetProfileList (10500/10501), etc. -> count=0 / success.
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        // Root IServiceCreator:
        if (cmd_id == 0) { // CreateFriendService
            reply_sub(DomainObjKind::FriendService, "friend:svc");
            return kResultSuccess;
        }
        if (cmd_id == 1) { // CreateNotificationService
            reply_sub(DomainObjKind::FriendNotification, "friend:ntf");
            return kResultSuccess;
        }
        if (cmd_id == 2) { // CreateDaemonSuspendSessionService
            reply_sub(DomainObjKind::Generic, "friend:sus");
            return kResultSuccess;
        }
        const uint32_t zero[2] = {0u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
        return kResultSuccess;
    } else if (svc == ServiceKind::Mm) {
        // mm:u (Multimedia clock-rate manager, cmds 0..7)
        if (cmd_id == 0) { // InitializeOld(module, unk, event_clear_mode)
            MmSession s{};
            s.module = args[0];
            s.request_id = mm_next_request_id_++;
            s.auto_clear = (args[2] == 1u);
            mm_sessions_.push_back(s);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1) { // FinalizeOld(module)
            for (auto it = mm_sessions_.begin(); it != mm_sessions_.end(); ++it) {
                if (it->module == args[0]) { mm_sessions_.erase(it); break; }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2) { // SetAndWaitOld(module, min, max)
            for (auto& s : mm_sessions_) {
                if (s.module == args[0]) { s.min = args[1]; s.max = static_cast<int32_t>(args[2]); break; }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 3) { // GetOld(module) -> min
            uint32_t out_min = 0u;
            for (const auto& s : mm_sessions_) {
                if (s.module == args[0]) { out_min = s.min; break; }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, &out_min, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 4) { // Initialize(module, unk, event_clear_mode) -> request_id
            MmSession s{};
            s.module = args[0];
            s.request_id = mm_next_request_id_++;
            s.auto_clear = (args[2] == 1u);
            mm_sessions_.push_back(s);
            WriteCmifResponse(tls, kResultSuccess, 0, &s.request_id, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 5) { // Finalize(request_id)
            for (auto it = mm_sessions_.begin(); it != mm_sessions_.end(); ++it) {
                if (it->request_id == args[0]) { mm_sessions_.erase(it); break; }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 6) { // SetAndWait(request_id, min, max)
            for (auto& s : mm_sessions_) {
                if (s.request_id == args[0]) { s.min = args[1]; s.max = static_cast<int32_t>(args[2]); break; }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 7) { // Get(request_id) -> min
            uint32_t out_min = 0u;
            for (const auto& s : mm_sessions_) {
                if (s.request_id == args[0]) { out_min = s.min; break; }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, &out_min, 1, is_domain);
            return kResultSuccess;
        }
        const uint32_t zero[2] = {0u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
        return kResultSuccess;
    } else if (svc == ServiceKind::GenericStub) {
        {
            const char* gname = handle_name_[slot][0] ? handle_name_[slot] : "?";
            size_t empty_idx = kGenericStubStatsCap;
            bool found = false;
            for (size_t i = 0; i < kGenericStubStatsCap; ++i) {
                if (generic_stub_stats_[i].count == 0u) {
                    if (empty_idx == kGenericStubStatsCap) empty_idx = i;
                } else if (generic_stub_stats_[i].cmd_id == cmd_id &&
                           std::strncmp(generic_stub_stats_[i].name, gname, 16) == 0) {
                    ++generic_stub_stats_[i].count;
                    found = true;
                    break;
                }
            }
            if (!found && empty_idx < kGenericStubStatsCap) {
                const size_t glen = ::strnlen(gname, 15u);
                std::memcpy(generic_stub_stats_[empty_idx].name, gname, glen);
                generic_stub_stats_[empty_idx].name[glen] = '\0';
                generic_stub_stats_[empty_idx].cmd_id = cmd_id;
                generic_stub_stats_[empty_idx].count = 1u;
            }
        }
        if (std::strncmp(handle_name_[slot], "prepo:", 6) == 0) {
            // IPrepoService: SaveReport* / RequestImmediateTransmission / GetTransmissionStatusHandle
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        if (std::strncmp(handle_name_[slot], "nsd:", 4) == 0) {
            // nsd:u / nsd:a: cmd 11 GetEnvironmentIdentifier writes "lp1\0" to out buffer (B/C).
            if (cmd_id == 11) {
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                const uint32_t raw_words = tls[1] & 0x3FFu;
                const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
                uint64_t dst_addr = 0, dst_sz = 0;
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    dst_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    dst_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if ((dst_addr == 0 || dst_sz == 0) && num_c > 0) {
                    const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                    dst_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                    dst_sz = (w1 >> 16) & 0xFFFFu;
                }
                if (dst_addr >= 0x100000ull && dst_addr < 0x3F80000000ull && dst_sz >= 4u && fastmem_base_) {
                    std::memset(fastmem_base_ + dst_addr, 0, static_cast<size_t>(dst_sz));
                    std::memcpy(fastmem_base_ + dst_addr, "lp1", 4);
                }
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        if (std::strncmp(handle_name_[slot], "ssl:", 4) == 0) {
            constexpr uint64_t kResultSslConnectionRefused = (207ull << 9) | 123ull;
            const bool is_ctx = (std::strcmp(handle_name_[slot], "ssl:ctx") == 0) ||
                                (is_domain && dom_kind == DomainObjKind::SslContext);
            const bool is_conn = (std::strcmp(handle_name_[slot], "ssl:con") == 0) ||
                                 (is_domain && dom_kind == DomainObjKind::SslConnection);
            if (!is_ctx && !is_conn && (cmd_id == 0 || cmd_id == 100)) { // CreateContext / CreateContextForSystem -> ISslContext
                if (is_domain) {
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::SslContext));
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "ssl:ctx", 8);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            if (is_ctx && (cmd_id == 2 || cmd_id == 100)) { // CreateConnection / CreateConnectionEx -> ISslConnection
                if (is_domain) {
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::SslConnection));
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "ssl:con", 8);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            if (is_conn && (cmd_id == 8 || cmd_id == 9 || cmd_id == 10 || cmd_id == 11)) {
                // Offline: fail DoHandshake / DoHandshakeGetServerCert / Read / Write cleanly.
                WriteCmifResponse(tls, kResultSslConnectionRefused, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        if (std::strcmp(handle_name_[slot], "csrng") == 0) {
            if (cmd_id == 0) { // GenerateRandomBytes
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                const uint32_t raw_words = tls[1] & 0x3FFu;
                const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
                uint64_t dst_addr = 0, dst_sz = 0;
                if (num_b > 0 && b_start + 3u <= 64u) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    dst_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    dst_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if ((dst_addr == 0 || dst_sz == 0) && num_c > 0 && c_start + 2u <= 64u) {
                    const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                    dst_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                    dst_sz = (w1 >> 16) & 0xFFFFu;
                }
                if (fastmem_base_ != nullptr && dst_addr >= 0x100000ull && dst_addr < 0x3F80000000ull &&
                    dst_sz > 0u && dst_sz <= 0x3F80000000ull - dst_addr && dst_sz <= (16ull << 20)) {
                    FillRandomBytes(fastmem_base_ + dst_addr, static_cast<size_t>(dst_sz));
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst_addr, static_cast<size_t>(dst_sz));
                }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (std::strcmp(handle_name_[slot], "bt") == 0) {
            if (cmd_id == 9) { // IBluetoothUser::RegisterBleEvent
                if (bt_ble_event_ == 0u) bt_ble_event_ = AllocEventHandle();
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, bt_ble_event_);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (std::strcmp(handle_name_[slot], "btm:u") == 0 ||
            std::strcmp(handle_name_[slot], "btm:u:core") == 0) {
            const bool is_core = (std::strcmp(handle_name_[slot], "btm:u:core") == 0) ||
                                 (is_domain && dom_kind == DomainObjKind::BtmUserCore);
            if (!is_core && cmd_id == 0) { // IBtmUser::GetCore
                if (is_domain) {
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::BtmUserCore));
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "btm:u:core", 11);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            if (is_core && (cmd_id == 0 || cmd_id == 17 || cmd_id == 26 || cmd_id == 33)) {
                // AcquireBleScanEvent / Connection / ServiceDiscovery / MtuConfig
                if (btm_ble_event_ == 0u) btm_ble_event_ = AllocEventHandle();
                const uint32_t out_valid[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out_valid, 2, is_domain, 0, btm_ble_event_);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (std::strncmp(handle_name_[slot], "nfp:", 4) == 0) {
            // Horizon nfp:user / nfp:sys / nfp:dbg: IUserManager -> IUser
            if (is_domain && dom_kind == DomainObjKind::Root && cmd_id == 0) {
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::NfpUser));
                return kResultSuccess;
            }
            if (!is_domain && std::strcmp(handle_name_[slot], "nfp:iuser") != 0 && cmd_id == 0) {
                const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
                if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "nfp:iuser", 10);
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                return kResultSuccess;
            }
            if (cmd_id == 17 || cmd_id == 18 || cmd_id == 23) {
                // AttachActivateEvent / AttachDeactivateEvent / AttachAvailabilityChangeEvent -> copy event handle
                uint32_t& ev = (cmd_id == 17) ? nfp_activate_ev_
                             : (cmd_id == 18) ? nfp_deactivate_ev_ : nfp_avail_ev_;
                if (ev == 0u) ev = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, ev);
                return kResultSuccess;
            }
            if (cmd_id == 19) { // GetState -> Initialized (1)
                const uint32_t st[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, st, 2, is_domain);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        if (std::strncmp(handle_name_[slot], "bsd:", 4) == 0) {
            if (cmd_id == 41) { // Unknown41 -> event handle
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, next_event_handle_++);
                return kResultSuccess;
            }
            if (cmd_id == 2 || cmd_id == 3 || cmd_id == 31) { // Socket / SocketExempt / EventFd
                const int32_t fd = bsd_next_fd_;
                bsd_next_fd_ = (bsd_next_fd_ >= 120) ? 1 : (bsd_next_fd_ + 1);
                const uint32_t out[2] = {static_cast<uint32_t>(fd), 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 24) { // Write (e.g. eventfd wakeup)
                pthread_mutex_lock(&bsd_mtx_);
                ++bsd_write_epoch_;
                pthread_cond_broadcast(&bsd_cv_);
                pthread_mutex_unlock(&bsd_mtx_);
                const uint32_t out[2] = {8u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 12 || cmd_id == 15 || cmd_id == 16) { // Accept / GetPeerName / GetSockName
                const int32_t fd = (cmd_id == 12) ? bsd_next_fd_ : static_cast<int32_t>(args[0]);
                if (cmd_id == 12) {
                    bsd_next_fd_ = (bsd_next_fd_ >= 120) ? 1 : (bsd_next_fd_ + 1);
                    if (fd >= 0 && fd < 64) bsd_loopback_mask_ |= (1ull << fd);
                }
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                const uint32_t num_c = (c_flags >= 2u) ? (c_flags - 2u) : 0u;
                if ((num_b > 0 || num_c > 0) && fastmem_base_ != nullptr) {
                    uint32_t dw = 2;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    uint64_t b_addr = 0, b_sz = 0;
                    if (num_b > 0) {
                        const uint32_t bw = dw + num_x * 2u + num_a * 3u;
                        const uint32_t w0 = tls[bw], w1 = tls[bw + 1], w2 = tls[bw + 2];
                        b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                        b_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                                 (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    }
                    if ((b_addr == 0 || b_sz == 0) && num_c > 0) {
                        const uint32_t data_words = tls[1] & 0x3FFu;
                        const uint32_t cw = dw + num_x * 2u + (num_a + num_b + num_w) * 3u + data_words;
                        if (cw + 2u <= 64u) {
                            const uint32_t w0 = tls[cw], w1 = tls[cw + 1];
                            b_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                            b_sz = (w1 >> 16) & 0xFFFFu;
                        }
                    }
                    if (b_addr >= 0x100000ull && b_addr + 16ull <= 0x4000000000ull && b_sz >= 16ull) {
                        uint8_t sa[16]{};
                        const uint16_t port = static_cast<uint16_t>(49152u + (static_cast<uint32_t>(fd) & 0x3FFu));
                        sa[0] = 16u; sa[1] = 2u; // sin_len=16, AF_INET=2
                        sa[2] = static_cast<uint8_t>(port >> 8);
                        sa[3] = static_cast<uint8_t>(port & 0xFFu);
                        sa[4] = 127u; sa[5] = 0u; sa[6] = 0u; sa[7] = 1u; // 127.0.0.1
                        std::memcpy(fastmem_base_ + b_addr, sa, 16);
                    }
                }
                const uint32_t out[3] = {(cmd_id == 12) ? static_cast<uint32_t>(fd) : 0u, 0u, 16u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 3, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 13 || cmd_id == 14) { // Bind / Connect(fd, sockaddr)
                const int32_t fd = static_cast<int32_t>(args[0]);
                bool is_loopback = false;
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                if ((num_a > 0 || num_x > 0) && fastmem_base_ != nullptr) {
                    uint32_t dw = 2;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    const uint32_t dw_x = dw;
                    uint64_t a_addr = 0, a_sz = 0;
                    if (num_a > 0) {
                        const uint32_t aw = dw_x + num_x * 2u;
                        const uint32_t w0 = tls[aw], w1 = tls[aw + 1], w2 = tls[aw + 2];
                        a_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                        a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                                 (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    }
                    if ((a_addr == 0 || a_sz == 0) && num_x > 0) {
                        const uint32_t w0 = tls[dw_x], w1 = tls[dw_x + 1];
                        a_sz = (w0 >> 16) & 0xFFFFu;
                        a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                                 (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
                    }
                    if (a_addr >= 0x100000ull && a_addr + 8ull <= 0x4000000000ull && a_sz >= 8ull) {
                        uint8_t sa[8]{};
                        std::memcpy(sa, fastmem_base_ + a_addr, 8);
                        if ((sa[1] == 2u || sa[0] == 2u) &&
                            (sa[4] == 127u || (sa[4] == 0u && sa[5] == 0u && sa[6] == 0u && sa[7] == 0u))) {
                            is_loopback = true;
                        }
                    }
                }
                if (cmd_id == 13) {
                    if (is_loopback && fd >= 0 && fd < 64) bsd_loopback_mask_ |= (1ull << fd);
                    const uint32_t out[2] = {0u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                } else if (is_loopback) {
                    if (fd >= 0 && fd < 64) bsd_loopback_mask_ |= (1ull << fd);
                    const uint32_t out[2] = {0u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                } else {
                    const uint32_t out[2] = {0xFFFFFFFFu, 51u}; // -1, ENETUNREACH
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                }
                return kResultSuccess;
            }
            if (cmd_id == 8 || cmd_id == 9) { // Recv / RecvFrom
                const int32_t fd = static_cast<int32_t>(args[0]);
                const bool lb = (fd >= 0 && fd < 64 && ((bsd_loopback_mask_ >> fd) & 1ull) != 0ull);
                const uint32_t out[3] = {0xFFFFFFFFu, lb ? 35u : 57u, 0u}; // EAGAIN on loopback, ENOTCONN offline
                WriteCmifResponse(tls, kResultSuccess, 0, out, 3, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 10 || cmd_id == 11) { // Send / SendTo
                const int32_t fd = static_cast<int32_t>(args[0]);
                const bool lb = (fd >= 0 && fd < 64 && ((bsd_loopback_mask_ >> fd) & 1ull) != 0ull);
                if (lb) {
                    pthread_mutex_lock(&bsd_mtx_);
                    ++bsd_write_epoch_;
                    pthread_cond_broadcast(&bsd_cv_);
                    pthread_mutex_unlock(&bsd_mtx_);
                    const uint32_t out[2] = {1u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                } else {
                    const uint32_t out[2] = {0xFFFFFFFFu, 57u}; // -1, ENOTCONN
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                }
                return kResultSuccess;
            }
            if (cmd_id == 23 || cmd_id == 26) { // ShutdownAllSockets / Close
                if (cmd_id == 26) {
                    const int32_t fd = static_cast<int32_t>(args[0]);
                    if (fd >= 0 && fd < 64) bsd_loopback_mask_ &= ~(1ull << fd);
                } else {
                    bsd_loopback_mask_ = 0;
                }
                pthread_mutex_lock(&bsd_mtx_);
                ++bsd_close_epoch_;
                pthread_cond_broadcast(&bsd_cv_);
                pthread_mutex_unlock(&bsd_mtx_);
                const uint32_t out[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 5) { // Select(nfds, pad, timeval{sec, usec}, timeout_is_null)
                const int32_t nfds = static_cast<int32_t>(args[0]);
                const int64_t t_sec = static_cast<int64_t>(
                    static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32));
                const int64_t t_usec = static_cast<int64_t>(
                    static_cast<uint64_t>(args[4]) | (static_cast<uint64_t>(args[5]) << 32));
                const bool timeout_is_null = (args[6] & 0xFFu) != 0u;
                if (nfds < 0 || (!timeout_is_null && (t_sec < 0 || t_usec < 0 || t_usec >= 1'000'000))) {
                    const uint32_t out[2] = {0xFFFFFFFFu, 22u}; // -1, EINVAL
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                    return kResultSuccess;
                }
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                uint64_t b_addrs[3]{}, b_szs[3]{};
                if (num_b > 0) {
                    uint32_t dw = 2;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    dw += num_x * 2u + num_a * 3u;
                    const uint32_t nb = num_b < 3u ? num_b : 3u;
                    for (uint32_t bi = 0; bi < nb; ++bi) {
                        const uint32_t w0 = tls[dw + bi * 3u];
                        const uint32_t w1 = tls[dw + bi * 3u + 1u];
                        const uint32_t w2 = tls[dw + bi * 3u + 2u];
                        b_szs[bi] = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                        b_addrs[bi] = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                                      (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    }
                }
                const bool wait_forever = timeout_is_null || (t_sec > INT32_MAX);
                const bool should_sleep = wait_forever || t_sec > 0 || t_usec > 0;
                int32_t ret = 0;
                uint32_t ready_rd_fd = UINT32_MAX;
                if (should_sleep) {
                    pthread_mutex_lock(&bsd_mtx_);
                    const uint64_t start_w = bsd_write_epoch_;
                    const uint64_t start_c = bsd_close_epoch_;
                    pthread_mutex_unlock(&ipc_mtx_);
                    struct timespec ts{};
                    clock_gettime(CLOCK_REALTIME, &ts);
                    auto add_ns = [](struct timespec base, int64_t ns) {
                        base.tv_sec += ns / 1'000'000'000ll;
                        base.tv_nsec += ns % 1'000'000'000ll;
                        if (base.tv_nsec >= 1'000'000'000ll) {
                            base.tv_sec += 1;
                            base.tv_nsec -= 1'000'000'000ll;
                        }
                        return base;
                    };
                    if (!wait_forever) {
                        int64_t wait_ns = t_sec * 1'000'000'000ll + t_usec * 1'000ll;
                        if (wait_ns > 1'000'000'000ll) wait_ns = 1'000'000'000ll;
                        const struct timespec dl = add_ns(ts, wait_ns);
                        while (!bsd_shutdown_ && bsd_write_epoch_ == start_w && bsd_close_epoch_ == start_c) {
                            if (pthread_cond_timedwait(&bsd_cv_, &bsd_mtx_, &dl) != 0) break;
                        }
                    } else {
                        while (!bsd_shutdown_ && bsd_write_epoch_ == start_w && bsd_close_epoch_ == start_c) {
                            clock_gettime(CLOCK_REALTIME, &ts);
                            const struct timespec dl = add_ns(ts, 200'000'000ll);
                            pthread_cond_timedwait(&bsd_cv_, &bsd_mtx_, &dl);
                        }
                    }
                    const bool woke_write = (bsd_write_epoch_ != start_w);
                    pthread_mutex_unlock(&bsd_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                    if (woke_write && nfds > 0 && b_addrs[0] >= 0x100000ull &&
                        b_addrs[0] + b_szs[0] <= 0x4000000000ull && b_szs[0] >= 8ull) {
                        uint64_t rd_mask = 0ull;
                        std::memcpy(&rd_mask, fastmem_base_ + b_addrs[0], 8);
                        const uint64_t hit = rd_mask & bsd_loopback_mask_;
                        if (hit != 0ull) {
                            ready_rd_fd = static_cast<uint32_t>(__builtin_ctzll(hit));
                            ret = 1;
                        }
                    }
                }
                const uint64_t set_bytes = ((static_cast<uint64_t>(nfds) + 63ull) / 64ull) * 8ull;
                for (uint32_t bi = 0; bi < 3u; ++bi) {
                    if (b_addrs[bi] >= 0x100000ull && b_szs[bi] > 0ull &&
                        b_addrs[bi] + b_szs[bi] <= 0x4000000000ull) {
                        const size_t clr = static_cast<size_t>(b_szs[bi] < set_bytes ? b_szs[bi] : set_bytes);
                        if (clr > 0u) std::memset(fastmem_base_ + b_addrs[bi], 0, clr);
                    }
                }
                if (ret == 1 && ready_rd_fd < 64u && b_addrs[0] >= 0x100000ull && b_szs[0] >= 8ull &&
                    b_addrs[0] + 8ull <= 0x4000000000ull) {
                    const uint64_t out_mask = 1ull << ready_rd_fd;
                    std::memcpy(fastmem_base_ + b_addrs[0], &out_mask, 8);
                }
                const uint32_t out[2] = {static_cast<uint32_t>(ret), 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 6) { // Poll(nfds, timeout_ms)
                const int32_t nfds = static_cast<int32_t>(args[0]);
                const int32_t timeout_ms = static_cast<int32_t>(args[1]);
                uint64_t b_addr = 0, b_sz = 0;
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                if (num_b > 0) {
                    uint32_t dw = 2;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    dw += num_x * 2u + num_a * 3u;
                    const uint32_t w0 = tls[dw], w1 = tls[dw + 1], w2 = tls[dw + 2];
                    b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    b_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                int32_t ret = 0;
                uint32_t bsd_errno = 0;
                if (timeout_ms != 0) {
                    pthread_mutex_lock(&bsd_mtx_);
                    const uint64_t start_w = bsd_write_epoch_;
                    const uint64_t start_c = bsd_close_epoch_;
                    pthread_mutex_unlock(&ipc_mtx_);
                    struct timespec ts{};
                    clock_gettime(CLOCK_REALTIME, &ts);
                    auto add_ms = [](struct timespec base, int64_t ms) {
                        base.tv_sec += ms / 1000;
                        base.tv_nsec += (ms % 1000) * 1'000'000ll;
                        if (base.tv_nsec >= 1'000'000'000ll) {
                            base.tv_sec += 1;
                            base.tv_nsec -= 1'000'000'000ll;
                        }
                        return base;
                    };
                    if (timeout_ms > 0) {
                        const struct timespec dl = add_ms(ts, timeout_ms > 1000 ? 1000 : timeout_ms);
                        while (!bsd_shutdown_ && bsd_write_epoch_ == start_w && bsd_close_epoch_ == start_c) {
                            if (pthread_cond_timedwait(&bsd_cv_, &bsd_mtx_, &dl) != 0) break;
                        }
                    } else {
                        while (!bsd_shutdown_ && bsd_write_epoch_ == start_w && bsd_close_epoch_ == start_c) {
                            clock_gettime(CLOCK_REALTIME, &ts);
                            const struct timespec dl = add_ms(ts, 200);
                            pthread_cond_timedwait(&bsd_cv_, &bsd_mtx_, &dl);
                        }
                    }
                    const bool woke_write = (bsd_write_epoch_ != start_w);
                    pthread_mutex_unlock(&bsd_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                    if (woke_write && nfds > 0 && b_addr >= 0x100000ull &&
                        b_addr + 8ull <= 0x4000000000ull && b_sz >= 8ull) {
                        uint16_t revents = 1u; // POLLIN
                        std::memcpy(fastmem_base_ + b_addr + 6, &revents, 2);
                        ret = 1;
                    }
                }
                const uint32_t out[2] = {static_cast<uint32_t>(ret), bsd_errno};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0u, 0u, 0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
            return kResultSuccess;
        }
        if (std::strcmp(handle_name_[slot], "ntc") == 0 ||
            std::strcmp(handle_name_[slot], "ntc:task") == 0) {
            const bool is_task = (std::strcmp(handle_name_[slot], "ntc:task") == 0) ||
                                 (is_domain && dom_kind == DomainObjKind::NtcTask);
            if (!is_task && cmd_id == 0) { // OpenEnsureNetworkClockAvailabilityService
                if (is_domain) {
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::NtcTask));
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "ntc:task", 9);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            if (is_task) {
                if (cmd_id == 1) { // GetFinishNotificationEvent -> signaled copy event handle
                    const uint32_t ev = next_event_handle_++;
                    if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, ev);
                    return kResultSuccess;
                }
                const uint32_t zero[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
                return kResultSuccess;
            }
        }
        if (std::strncmp(handle_name_[slot], "nifm:", 5) == 0) {
            constexpr uint64_t kResultNoInternet = (300ull << 9) | 110ull;
            const bool is_gen = (std::strcmp(handle_name_[slot], "nifm:gen") == 0) ||
                                (is_domain && dom_kind == DomainObjKind::NifmGeneral);
            const bool is_req = (std::strcmp(handle_name_[slot], "nifm:req") == 0) ||
                                (is_domain && dom_kind == DomainObjKind::NifmRequest);
            if (!is_gen && !is_req && (cmd_id == 4 || cmd_id == 5)) { // CreateGeneralService*
                if (is_domain) {
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::NifmGeneral));
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "nifm:gen", 9);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            if (is_gen) {
                if (cmd_id == 1) { // GetClientId
                    const uint32_t out[2] = {1u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                    return kResultSuccess;
                }
                if (cmd_id == 4) { // CreateRequest -> IRequest
                    if (is_domain) {
                        const uint32_t req_id = alloc_dom_obj(DomainObjKind::NifmRequest);
                        nifm_requests_[req_id] = {};
                        WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, req_id);
                    } else {
                        const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
                        if (sub_h != 0) {
                            std::memcpy(handle_name_[sub_h - 0x10000u], "nifm:req", 9);
                            nifm_requests_[sub_h] = {};
                        }
                        WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                    }
                    return kResultSuccess;
                }
                if (cmd_id == 18 || cmd_id == 21) { // GetCurrentIpAddress / GetCurrentIpConfigInfo
                    WriteCmifResponse(tls, kResultNoInternet, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                const uint32_t zero[4] = {0u, 0u, 0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
                return kResultSuccess;
            }
            if (is_req) {
                constexpr uint64_t kResultPendingConnection = (111ull << 9) | 110ull;
                constexpr uint64_t kResultNetCommDisabled = (1111ull << 9) | 110ull;
                auto& req = nifm_requests_[is_domain ? in_dom_obj_id : session_handle];
                if (cmd_id == 0) { // GetRequestState: 1=NotSubmitted/Invalid, 2=OnHold, 3=Accepted
                    const uint32_t st[2] = {req.state, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, st, 2, is_domain);
                    return kResultSuccess;
                }
                if (cmd_id == 1) { // GetResult
                    uint64_t res = kResultSuccess;
                    if (req.state == 1u) { // NotSubmitted / Invalid (offline)
                        res = kResultNetCommDisabled;
                    } else if (req.state == 2u) { // OnHold -> fail offline back to Invalid(1)
                        req.state = 1u;
                        req.failed_after_submit = true;
                        if (req.ev0 != 0 && signal_event_fn_) signal_event_fn_(signal_event_ctx_, req.ev0);
                        res = kResultPendingConnection;
                    }
                    WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                if (cmd_id == 2) { // GetSystemEventReadableHandles -> 2 copy event handles
                    if (req.ev0 == 0) req.ev0 = AllocEventHandle();
                    if (req.ev1 == 0) req.ev1 = AllocEventHandle();
                    if (req.state != 1u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, req.ev0);
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, req.ev0, req.ev1);
                    return kResultSuccess;
                }
                if (cmd_id == 3) { // Cancel
                    req.state = 1u;
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                if (cmd_id == 4) { // Submit -> OnHold(2) & signal state event
                    if (req.state == 1u) {
                        req.state = 2u;
                        if (req.ev0 != 0 && signal_event_fn_) signal_event_fn_(signal_event_ctx_, req.ev0);
                    }
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                const uint32_t zero[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
                return kResultSuccess;
            }
        }
        if (is_domain && std::strcmp(handle_name_[slot], "chat:u") == 0) {
            // NX2 chat:u service: cmds 0/1 open a ChatSession; cmds 2..4 open helper interfaces;
            // cmd 11 (GetRoomInfo) fills a zeroed RoomInfo buffer without allocating a domain object;
            // session cmds 1..4 return system events (never signalled outside an active chat room).
            if (dom_kind == DomainObjKind::Root && (cmd_id == 0 || cmd_id == 1)) {
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::ChatSession));
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && (cmd_id == 2 || cmd_id == 3 || cmd_id == 4)) {
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, alloc_dom_obj(DomainObjKind::Generic));
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 11) {
                uint64_t rva = 0, rsz = 0;
                if (GetCmifRecvBuffer(tls, 0, &rva, &rsz) && fastmem_base_ != nullptr && rsz > 0u) {
                    const size_t n = std::min<size_t>(static_cast<size_t>(rsz), 4096u);
                    std::memset(fastmem_base_ + rva, 0, n);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), rva, n);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::ChatSession && cmd_id >= 1 && cmd_id <= 4) {
                uint32_t& ev = chat_session_events_[cmd_id - 1];
                if (ev == 0) ev = AllocEventHandle();
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, ev);
                return kResultSuccess;
            }
        }
        if (std::strcmp(handle_name_[slot], "lm") == 0 && cmd_id == 0) {
            const uint32_t num_x = (tls[0] >> 16) & 0xFu;
            const uint32_t num_a = (tls[0] >> 20) & 0xFu;
            uint32_t dw = 2;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[dw++];
                if (sh & 1u) dw += 2;
                dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
            }
            uint64_t p_addr = 0, p_sz = 0;
            if (num_x > 0) {
                const uint32_t w0 = tls[dw], w1 = tls[dw + 1];
                p_sz = (w0 >> 16) & 0xFFFFu;
                p_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
            } else if (num_a > 0) {
                const uint32_t w0 = tls[dw], w1 = tls[dw + 1], w2 = tls[dw + 2];
                p_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                p_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            }
            if (p_addr >= 0x8000000ull && p_addr < 0x4000000000ull && p_sz > 24 && p_sz < 4096) {
                char msg[256]{};
                size_t mlen = 0;
                const uint8_t* p = fastmem_base_ + p_addr;
                for (size_t k = 24; k < p_sz && mlen + 1 < sizeof(msg); ++k) {
                    if (p[k] >= 0x20 && p[k] < 0x7F) msg[mlen++] = static_cast<char>(p[k]);
                    else if (mlen > 0 && msg[mlen - 1] != ' ') msg[mlen++] = ' ';
                }
                if (mlen > 0) platform::Log("lm: %s", msg);
            }
            if (is_domain && in_dom_obj_id > 1u) {
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
        }
        if (std::strcmp(handle_name_[slot], "hwopus") == 0 ||
            std::strcmp(handle_name_[slot], "hwopus:dec") == 0 ||
            std::strcmp(handle_name_[slot], "hwopus:cli") == 0 ||
            std::strcmp(handle_name_[slot], "hwopus:mgr") == 0) {
            const bool is_hwacod_cli = (std::strcmp(handle_name_[slot], "hwopus:cli") == 0) ||
                                       (is_domain && dom_kind == DomainObjKind::HwacodClient);
            const bool is_hwacod_mgr = (std::strcmp(handle_name_[slot], "hwopus:mgr") == 0) ||
                                       (is_domain && dom_kind == DomainObjKind::HwacodManager);
            auto get_hw_in_buf = [&](uint64_t* out_addr, uint64_t* out_sz) -> bool {
                const uint32_t nx = (tls[0] >> 16) & 0xFu;
                const uint32_t na = (tls[0] >> 20) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t xs = dw;
                const uint32_t as = xs + nx * 2u;
                if (na > 0) {
                    const uint32_t w0 = tls[as], w1 = tls[as + 1], w2 = tls[as + 2];
                    const uint64_t sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    const uint64_t ad = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                                        (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    if (sz > 0) { *out_addr = ad; *out_sz = sz; return true; }
                }
                if (nx > 0) {
                    const uint32_t w0 = tls[xs], w1 = tls[xs + 1];
                    const uint64_t sz = (w0 >> 16) & 0xFFFFu;
                    const uint64_t ad = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                                        (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
                    *out_addr = ad; *out_sz = sz; return true;
                }
                return false;
            };
            if (is_hwacod_cli) {
                if (cmd_id == 0) { // IClientSession::GetInstanceSize
                    uint32_t bytes = 0x8000u;
                    uint64_t paddr = 0, psz = 0;
                    if (get_hw_in_buf(&paddr, &psz) && psz >= 0x20 && fastmem_base_ != nullptr &&
                        paddr >= 0x100000ull && paddr < 0x3F80000000ull) {
                        uint64_t kind = 1;
                        int32_t streams = 1;
                        std::memcpy(&kind, fastmem_base_ + paddr, 8);
                        std::memcpy(&streams, fastmem_base_ + paddr + 24, 4);
                        if (kind == 2 && streams > 1) {
                            bytes = static_cast<uint32_t>((0x4000u + 0x4000u * static_cast<uint32_t>(streams) + 63u) & ~63u);
                        }
                    }
                    WriteCmifResponse(tls, kResultSuccess, 0, &bytes, 1, is_domain);
                    return kResultSuccess;
                }
                if (cmd_id == 1) { // IClientSession::GetManagerSize
                    const uint32_t io_cnt = args[0] ? args[0] : 1u;
                    const uint32_t bytes = static_cast<uint32_t>((64ull + static_cast<uint64_t>(io_cnt) * 16ull + 63ull) & ~63ull);
                    WriteCmifResponse(tls, kResultSuccess, 0, &bytes, 1, is_domain);
                    return kResultSuccess;
                }
                if (cmd_id == 10) { // IClientSession::OpenManager
                    uint32_t io_size = 0, io_offset = 0, comp_off = 0;
                    uint32_t inst_cnt = 1, in_stride = 0x600, out_stride = 0x1000, io_cnt = 1;
                    uint64_t proc_addr = 0, proc_sz = 0;
                    if (sfci_pos + 36u <= 64u) {
                        io_size = args[8];
                        io_offset = args[9];
                        comp_off = args[11];
                        inst_cnt = args[14];
                        in_stride = args[15];
                        out_stride = args[16];
                        io_cnt = args[17];
                        proc_addr = static_cast<uint64_t>(args[26]) | (static_cast<uint64_t>(args[27]) << 32);
                        proc_sz = static_cast<uint64_t>(args[28]) | (static_cast<uint64_t>(args[29]) << 32);
                    }
                    const uint16_t tag = hwacod_next_tag_;
                    hwacod_next_tag_ = (hwacod_next_tag_ == 65535u) ? 1u : static_cast<uint16_t>(hwacod_next_tag_ + 1u);
                    const uint32_t ev = next_event_handle_++;
                    uint32_t new_dom = 0, sub_h = 0;
                    uint64_t mgr_key = 0;
                    if (is_domain) {
                        new_dom = alloc_dom_obj(DomainObjKind::HwacodManager);
                        mgr_key = (static_cast<uint64_t>(session_handle) << 32) | new_dom;
                    } else {
                        sub_h = AllocHandle(ServiceKind::GenericStub);
                        if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "hwopus:mgr", 11);
                        mgr_key = sub_h;
                    }
                    HwacodManagerState st{};
                    st.tag = tag;
                    st.event_handle = ev;
                    st.process_address = proc_addr;
                    st.process_size = proc_sz;
                    st.ring = proc_addr + comp_off;
                    st.io_offset = io_offset;
                    st.io_size = io_size;
                    st.instance_count = inst_cnt;
                    st.input_stride = in_stride;
                    st.output_stride = out_stride;
                    st.io_count = io_cnt ? io_cnt : 1u;
                    st.write_index = 0u;
                    st.instances.resize(inst_cnt <= 65536u ? inst_cnt : 65536u);
                    if (fastmem_base_ != nullptr && st.ring >= 0x100000ull && st.ring + 0x80ull < 0x3F80000000ull) {
                        std::memset(fastmem_base_ + st.ring, 0, 64);
                        const size_t comp_bytes = static_cast<size_t>(st.io_count + 1u) * 64u;
                        if (st.ring + 0x80ull + comp_bytes <= proc_addr + proc_sz) {
                            std::memset(fastmem_base_ + st.ring + 0x80ull, 0, comp_bytes);
                        }
                    }
                    hwacod_managers_[mgr_key] = std::move(st);
                    platform::Log("hwacod: OpenManager tag=%u ev=0x%x inst=%u io=%u in=%u out=%u proc=0x%llx(0x%llx) ring=0x%llx",
                                  tag, ev, inst_cnt, io_cnt, in_stride, out_stride,
                                  static_cast<unsigned long long>(proc_addr),
                                  static_cast<unsigned long long>(proc_sz),
                                  static_cast<unsigned long long>(proc_addr + comp_off));
                    const uint32_t out_tag = tag;
                    WriteCmifResponse(tls, kResultSuccess, is_domain ? 0u : sub_h, &out_tag, 1, is_domain, new_dom, ev);
                    return kResultSuccess;
                }
                const uint32_t zero[4]{};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
                return kResultSuccess;
            }
            if (is_hwacod_mgr) {
                const uint64_t mgr_key = is_domain ? ((static_cast<uint64_t>(session_handle) << 32) | in_dom_obj_id)
                                                   : static_cast<uint64_t>(session_handle);
                auto mit = hwacod_managers_.find(mgr_key);
                if (mit == hwacod_managers_.end()) {
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                auto& mgr = mit->second;
                if (cmd_id == 0) { // InitializeInstance(u32 id, X-buf 0x120)
                    const uint32_t id = args[0];
                    uint64_t paddr = 0, psz = 0;
                    if (id < mgr.instances.size() && get_hw_in_buf(&paddr, &psz) && psz >= 0x20 &&
                        fastmem_base_ != nullptr && paddr >= 0x100000ull && paddr + psz <= 0x3F80000000ull) {
                        uint64_t kind = 1;
                        int32_t rate = 48000, ch = 2, streams = 1, coupled = 0;
                        int64_t dur = 20000000;
                        std::memcpy(&kind, fastmem_base_ + paddr + 0, 8);
                        std::memcpy(&rate, fastmem_base_ + paddr + 8, 4);
                        std::memcpy(&ch, fastmem_base_ + paddr + 12, 4);
                        std::memcpy(&dur, fastmem_base_ + paddr + 16, 8);
                        std::memcpy(&streams, fastmem_base_ + paddr + 24, 4);
                        std::memcpy(&coupled, fastmem_base_ + paddr + 28, 4);
                        uint8_t mapping[256]{};
                        if (psz >= 0x120) std::memcpy(mapping, fastmem_base_ + paddr + 0x20, 256);
                        auto& inst = mgr.instances[id];
                        inst.live = true;
                        inst.kind = static_cast<uint32_t>(kind);
                        inst.rate = rate > 0 ? static_cast<uint32_t>(rate) : 48000u;
                        inst.channels = ch > 0 ? static_cast<uint32_t>(ch) : 2u;
                        inst.frame_samples = static_cast<uint32_t>((static_cast<uint64_t>(inst.rate) * static_cast<uint64_t>(dur > 0 ? dur : 20000000ll) + 999999999ull) / 1000000000ull);
                        inst.pool_key = (0x8000000000000000ull | (static_cast<uint64_t>(mgr.tag) << 32) | id);
                        pthread_mutex_unlock(&ipc_mtx_);
                        pthread_mutex_lock(&hwopus_mtx_);
                        if (kind == 2) {
                            hwopus_pool_.OpenMultiStream(inst.pool_key, inst.rate, inst.channels,
                                                         static_cast<uint32_t>(streams > 0 ? streams : 1),
                                                         static_cast<uint32_t>(coupled >= 0 ? coupled : 0),
                                                         mapping);
                        } else {
                            hwopus_pool_.OpenSingle(inst.pool_key, inst.rate, inst.channels);
                        }
                        pthread_mutex_unlock(&hwopus_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                    }
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                if (cmd_id == 1) { // FinalizeInstance(u32 id)
                    const uint32_t id = args[0];
                    if (id < mgr.instances.size() && mgr.instances[id].live) {
                        const uint64_t pkey = mgr.instances[id].pool_key;
                        mgr.instances[id].live = false;
                        pthread_mutex_unlock(&ipc_mtx_);
                        pthread_mutex_lock(&hwopus_mtx_);
                        hwopus_pool_.Close(pkey);
                        pthread_mutex_unlock(&hwopus_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                    }
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                if (cmd_id == 10) { // Execute(X/A-buf Task[16B])
                    struct HwacodTask {
                        uint16_t tag, instance, io, sequence;
                        uint32_t input_bytes;
                        uint8_t reset, notify;
                        uint16_t reserved;
                    };
                    struct HwacodCompletion {
                        uint16_t tag, instance, io, sequence;
                        int64_t duration_ns;
                        uint32_t output_bytes, result;
                        uint8_t reserved[40];
                    };
                    uint64_t taddr = 0, tsz = 0;
                    bool want_notify = false;
                    const uint32_t mgr_ev = mgr.event_handle;
                    if (get_hw_in_buf(&taddr, &tsz) && tsz >= sizeof(HwacodTask) &&
                        (tsz % sizeof(HwacodTask)) == 0 && fastmem_base_ != nullptr &&
                        taddr >= 0x100000ull && taddr + tsz <= 0x3F80000000ull) {
                        const size_t ntasks = static_cast<size_t>(tsz / sizeof(HwacodTask));
                        std::vector<HwacodTask> tasks(ntasks);
                        std::memcpy(tasks.data(), fastmem_base_ + taddr, tsz);
                        const uint64_t proc_addr = mgr.process_address;
                        const uint64_t ring = mgr.ring;
                        const uint32_t io_off = mgr.io_offset;
                        const uint32_t in_s = mgr.input_stride;
                        const uint32_t out_s = mgr.output_stride;
                        const uint32_t io_cnt = mgr.io_count;
                        uint32_t widx = mgr.write_index;
                        std::vector<HwacodInstance> inst_snap = mgr.instances;
                        pthread_mutex_unlock(&ipc_mtx_);
                        pthread_mutex_lock(&hwopus_mtx_);
                        for (const auto& t : tasks) {
                            const uint64_t t0 = platform::NowNs();
                            uint32_t out_bytes = 0u;
                            uint32_t res_code = 0u;
                            if (t.instance < inst_snap.size() && inst_snap[t.instance].live && t.io < io_cnt) {
                                const auto& inst = inst_snap[t.instance];
                                const uint64_t slot_va = proc_addr + io_off +
                                    static_cast<uint64_t>(t.io) * (static_cast<uint64_t>(in_s) + out_s);
                                const uint64_t out_va = slot_va + in_s;
                                uint32_t consumed = 0, samples = 0;
                                if (slot_va >= 0x100000ull && out_va + out_s <= 0x3F80000000ull &&
                                    t.input_bytes <= in_s &&
                                    hwopus_pool_.DecodePacket(inst.pool_key, fastmem_base_ + slot_va, t.input_bytes,
                                                              fastmem_base_ + out_va, out_s, t.reset != 0,
                                                              &consumed, &samples)) {
                                    out_bytes = samples * inst.channels * 2u;
                                } else {
                                    res_code = (153u << 9) | 1003u;
                                }
                            } else {
                                res_code = (153u << 9) | 1003u;
                            }
                            HwacodCompletion comp{};
                            comp.tag = t.tag;
                            comp.instance = t.instance;
                            comp.io = t.io;
                            comp.sequence = t.sequence;
                            comp.duration_ns = static_cast<int64_t>(platform::NowNs() - t0);
                            comp.output_bytes = out_bytes;
                            comp.result = res_code;
                            const uint64_t cva = ring + 0x80ull + static_cast<uint64_t>(widx) * sizeof(HwacodCompletion);
                            if (cva >= 0x100000ull && cva + sizeof(HwacodCompletion) <= 0x3F80000000ull) {
                                std::memcpy(fastmem_base_ + cva, &comp, sizeof(comp));
                                widx = (widx + 1u) % (io_cnt + 1u);
                                __atomic_store_n(reinterpret_cast<uint32_t*>(fastmem_base_ + ring + 4), widx, __ATOMIC_RELEASE);
                            }
                            if (t.notify) want_notify = true;
                        }
                        pthread_mutex_unlock(&hwopus_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                        auto mit2 = hwacod_managers_.find(mgr_key);
                        if (mit2 != hwacod_managers_.end()) mit2->second.write_index = widx;
                    }
                    if (want_notify && mgr_ev != 0u && signal_event_fn_) {
                        signal_event_fn_(signal_event_ctx_, mgr_ev);
                    }
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            const bool is_dec_call = (std::strcmp(handle_name_[slot], "hwopus:dec") == 0) ||
                                     (is_domain && dom_kind == DomainObjKind::HwOpusDecoder);
            if (!is_dec_call) {
                if (cmd_id == 0 || cmd_id == 2 || cmd_id == 4 || cmd_id == 6 || cmd_id == 100) {
                    const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                    const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                    uint32_t dw = 2;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    const uint32_t x_start = dw;
                    const uint32_t a_start = x_start + num_x * 2u;
                    uint64_t dec_key = 0;
                    uint32_t new_dom = 0;
                    uint32_t sub_h = 0;
                    if (is_domain) {
                        new_dom = alloc_dom_obj(cmd_id == 100 ? DomainObjKind::HwacodClient : DomainObjKind::HwOpusDecoder);
                        dec_key = (static_cast<uint64_t>(session_handle) << 32) | new_dom;
                    } else {
                        sub_h = AllocHandle(ServiceKind::GenericStub);
                        if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], cmd_id == 100 ? "hwopus:cli" : "hwopus:dec", 11);
                        dec_key = sub_h;
                    }
                    if (cmd_id == 0 || cmd_id == 4) {
                        const uint32_t sr = args[0] ? args[0] : 48000u;
                        const uint32_t ch = (args[1] >= 1u && args[1] <= 2u) ? args[1] : 2u;
                        pthread_mutex_unlock(&ipc_mtx_);
                        pthread_mutex_lock(&hwopus_mtx_);
                        hwopus_pool_.OpenSingle(dec_key, sr, ch);
                        pthread_mutex_unlock(&hwopus_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                    } else if (cmd_id == 2 || cmd_id == 6) {
                        uint64_t paddr = 0, psz = 0;
                        if (num_x > 0) {
                            const uint32_t w0 = tls[x_start], w1 = tls[x_start + 1];
                            psz = (w0 >> 16) & 0xFFFFu;
                            paddr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                                    (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
                        } else if (num_a > 0) {
                            const uint32_t w0 = tls[a_start], w1 = tls[a_start + 1], w2 = tls[a_start + 2];
                            psz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                            paddr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                                    (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                        }
                        pthread_mutex_unlock(&ipc_mtx_);
                        pthread_mutex_lock(&hwopus_mtx_);
                        if (paddr >= 0x100000ull && paddr < 0x3F80000000ull && psz >= 24u && fastmem_base_ != nullptr) {
                            const uint8_t* pp = fastmem_base_ + paddr;
                            uint32_t hdr4[4]{};
                            std::memcpy(hdr4, pp, 16);
                            const size_t map_off = (cmd_id == 6) ? 20u : 16u;
                            hwopus_pool_.OpenMultiStream(dec_key, hdr4[0], hdr4[1], hdr4[2], hdr4[3],
                                                         (psz > map_off) ? (pp + map_off) : nullptr);
                        } else {
                            hwopus_pool_.OpenSingle(dec_key, 48000u, 2u);
                        }
                        pthread_mutex_unlock(&hwopus_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                    }
                    if (is_domain) {
                        WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, new_dom);
                    } else {
                        WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                    }
                    return kResultSuccess;
                }
                if (cmd_id == 1 || cmd_id == 3 || cmd_id == 5 || cmd_id == 7 || cmd_id == 8 || cmd_id == 9) {
                    const uint32_t sz[2] = {0x10000u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, sz, 2, is_domain);
                    return kResultSuccess;
                }
                const uint32_t zero[4] = {0u, 0u, 0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
                return kResultSuccess;
            }
            // IHardwareOpusDecoder methods (cmd 0/2/4/5/6/7/8/9 DecodeInterleaved*, cmd 1/3 SetContext*)
            if (cmd_id == 1 || cmd_id == 3) {
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            const uint32_t num_x = (tls[0] >> 16) & 0xFu;
            const uint32_t num_a = (tls[0] >> 20) & 0xFu;
            const uint32_t num_b = (tls[0] >> 24) & 0xFu;
            uint32_t dw = 2;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[dw++];
                if (sh & 1u) dw += 2;
                dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
            }
            const uint32_t a_start = dw + num_x * 2u;
            const uint32_t b_start = a_start + num_a * 3u;
            uint64_t a_addr = 0, a_sz = 0, b_addr = 0, b_sz = 0;
            if (num_a > 0) {
                const uint32_t w0 = tls[a_start], w1 = tls[a_start + 1], w2 = tls[a_start + 2];
                a_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            }
            if (num_b > 0) {
                const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                b_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            }
            const uint64_t dec_key = is_domain ? ((static_cast<uint64_t>(session_handle) << 32) | in_dom_obj_id)
                                               : static_cast<uint64_t>(session_handle);
            const bool reset = (cmd_id >= 6u && (args[0] & 0xFFu) != 0);
            uint32_t consumed = 0, samples = 0;
            const uint64_t t0 = platform::NowNs();
            if (fastmem_base_ != nullptr && a_addr >= 0x100000ull && b_addr >= 0x100000ull &&
                a_addr < 0x3F80000000ull && b_addr < 0x3F80000000ull) {
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&hwopus_mtx_);
                (void)hwopus_pool_.DecodePacket(dec_key, fastmem_base_ + a_addr, static_cast<size_t>(a_sz),
                                                fastmem_base_ + b_addr, static_cast<size_t>(b_sz),
                                                reset, &consumed, &samples);
                pthread_mutex_unlock(&hwopus_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
            }
            const uint64_t dt_us = (platform::NowNs() - t0) / 1000ull;
            const uint32_t out[4] = {consumed, samples, static_cast<uint32_t>(dt_us),
                                     static_cast<uint32_t>(dt_us >> 32)};
            WriteCmifResponse(tls, kResultSuccess, 0, out, (cmd_id == 0 || cmd_id == 2) ? 2u : 4u, is_domain);
            return kResultSuccess;
        }
        if (!is_domain && std::strcmp(handle_name_[slot], "nx2:camera") == 0) {
            // nn::camera::sdk context (gsv 602):
            // cmd 3 OpenCamera(name[16]) -> u64 camera_id (0)
            // cmd 21 GetCameraEvent(u64 id) -> copy event handle (never signalled)
            // cmd 29 CheckImagePreference -> Success
            if (cmd_id == 3) {
                const uint32_t out[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, false);
                return kResultSuccess;
            }
            if (cmd_id == 21) {
                if (nx2_camera_event_ == 0u) nx2_camera_event_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false, 0, nx2_camera_event_);
                return kResultSuccess;
            }
            if (cmd_id != 12 && cmd_id != 18 && cmd_id != 19) {
                // Avoid returning sub-session handles on polled cmds (leaks handle slots at ~60 Hz).
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
                return kResultSuccess;
            }
        }
        if (is_domain) {
            const uint32_t dom_id = alloc_dom_obj(DomainObjKind::Generic);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, dom_id);
        } else {
            const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
            if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], handle_name_[slot], 16);
            WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
        }
        return kResultSuccess;
    }

    WriteCmifResponse(tls, kResultNotFound, 0, nullptr, 0, is_domain);
    return kResultSuccess;
}

void IpcHle::AddSemRegion(uint64_t start) {
    const uint64_t key = (start & ~0xFFFull) | 1ull;
    const size_t mask = kSemRegionTableSize - 1u;
    size_t slot = static_cast<size_t>(((start >> 12) * 11400714819323198485ull) >> 50) & mask;
    size_t first_tomb = kSemRegionTableSize;
    for (size_t p = 0; p < kSemRegionTableSize; ++p) {
        const size_t i = (slot + p) & mask;
        const uint64_t v = sem_region_table_[i].load(std::memory_order_relaxed);
        if (v == key) return;
        if (v == kSemRegionTombstone) {
            if (first_tomb == kSemRegionTableSize) first_tomb = i;
            continue;
        }
        if (v == 0ull) {
            const size_t dst = (first_tomb != kSemRegionTableSize) ? first_tomb : i;
            sem_region_table_[dst].store(key, std::memory_order_release);
            ++sem_region_count_;
            return;
        }
    }
    if (first_tomb != kSemRegionTableSize) {
        sem_region_table_[first_tomb].store(key, std::memory_order_release);
        ++sem_region_count_;
    }
}

void IpcHle::RemoveSemRegion(uint64_t start) {
    const uint64_t base = start & ~0xFFFull;
    const uint64_t key = base | 1ull;
    const size_t mask = kSemRegionTableSize - 1u;
    size_t slot = static_cast<size_t>(((start >> 12) * 11400714819323198485ull) >> 50) & mask;
    for (size_t p = 0; p < kSemRegionTableSize; ++p) {
        const size_t i = (slot + p) & mask;
        const uint64_t v = sem_region_table_[i].load(std::memory_order_relaxed);
        if (v == 0ull) break;
        if (v == key) {
            sem_region_table_[i].store(kSemRegionTombstone, std::memory_order_release);
            if (sem_region_count_ > 0) --sem_region_count_;
            break;
        }
    }
    // Scrub any direct-release marks belonging to this destroyed region's first page.
    for (size_t i = 0; i < kSemDirectTableSize; ++i) {
        const uint64_t w = sem_direct_words_[i].load(std::memory_order_relaxed);
        if (w != 0ull && w != kSemRegionTombstone) {
            const uint64_t addr = w & ~3ull;
            if (addr >= base && addr < base + 0x1000ull) {
                sem_direct_words_[i].store(kSemRegionTombstone, std::memory_order_release);
            }
        }
    }
}

bool IpcHle::IsSemRegionFirstPage(uint64_t cpu_va) const {
    const uint64_t base = cpu_va & ~0xFFFull;
    if (base == 0ull) return false;
    const uint64_t key = base | 1ull;
    const size_t mask = kSemRegionTableSize - 1u;
    size_t slot = static_cast<size_t>(((base >> 12) * 11400714819323198485ull) >> 50) & mask;
    for (size_t p = 0; p < kSemRegionTableSize; ++p) {
        const size_t i = (slot + p) & mask;
        const uint64_t v = sem_region_table_[i].load(std::memory_order_acquire);
        if (v == 0ull) return false;
        if (v == key) return true;
    }
    return false;
}

bool IpcHle::IsSemRegionSecondPage(uint64_t cpu_va) const {
    const uint64_t page = cpu_va & ~0xFFFull;
    if (page < 0x1000ull) return false;
    return IsSemRegionFirstPage(page - 0x1000ull);
}

void IpcHle::AddSemDirectWord(uint64_t cpu_va) {
    const uint64_t key = (cpu_va & ~3ull) | 1ull;
    const size_t mask = kSemDirectTableSize - 1u;
    const size_t slot = static_cast<size_t>(((cpu_va >> 2) * 11400714819323198485ull) >> 53) & mask;
    size_t first_tomb = kSemDirectTableSize;
    for (size_t p = 0; p < kSemDirectTableSize; ++p) {
        const size_t i = (slot + p) & mask;
        const uint64_t v = sem_direct_words_[i].load(std::memory_order_relaxed);
        if (v == key) return;
        if (v == kSemRegionTombstone) {
            if (first_tomb == kSemDirectTableSize) first_tomb = i;
            continue;
        }
        if (v == 0ull) {
            const size_t dst = (first_tomb != kSemDirectTableSize) ? first_tomb : i;
            sem_direct_words_[dst].store(key, std::memory_order_release);
            return;
        }
    }
    if (first_tomb != kSemDirectTableSize) {
        sem_direct_words_[first_tomb].store(key, std::memory_order_release);
    }
}

bool IpcHle::IsSemDirectWord(uint64_t cpu_va) const {
    const uint64_t key = (cpu_va & ~3ull) | 1ull;
    const size_t mask = kSemDirectTableSize - 1u;
    const size_t slot = static_cast<size_t>(((cpu_va >> 2) * 11400714819323198485ull) >> 53) & mask;
    for (size_t p = 0; p < kSemDirectTableSize; ++p) {
        const size_t i = (slot + p) & mask;
        const uint64_t v = sem_direct_words_[i].load(std::memory_order_acquire);
        if (v == 0ull) return false;
        if (v == key) return true;
    }
    return false;
}

void IpcHle::AddGpuReg(uint32_t handle, uint64_t cpu_va, uint64_t size) {
    if (handle == 0u) return;
    auto compact_regs = [&]() {
        size_t live = 0;
        for (size_t k = 0; k < gpu_reg_count_ && k < kMaxGpuRegs; ++k) {
            if (gpu_regs_[k].handle != 0u) {
                if (live != k) gpu_regs_[live] = gpu_regs_[k];
                ++live;
            }
        }
        for (size_t k = live; k < gpu_reg_count_ && k < kMaxGpuRegs; ++k) gpu_regs_[k] = {};
        for (size_t i = 0; i < kGpuRegHashSize; ++i) gpu_reg_hash_[i] = -1;
        for (size_t k = 0; k < live; ++k) {
            const uint32_t s = static_cast<uint32_t>((gpu_regs_[k].handle * 2654435761u) & (kGpuRegHashSize - 1u));
            for (uint32_t p = 0; p < kGpuRegHashSize; ++p) {
                const uint32_t i = (s + p) & (kGpuRegHashSize - 1u);
                if (gpu_reg_hash_[i] < 0) {
                    gpu_reg_hash_[i] = static_cast<int32_t>(k);
                    break;
                }
            }
        }
        gpu_reg_count_ = live;
    };
    if (gpu_reg_count_ >= kMaxGpuRegs) {
        compact_regs();
        if (gpu_reg_count_ >= kMaxGpuRegs) {
            static uint32_t s_reg_full_logs = 0u;
            if (s_reg_full_logs++ < 8u) {
                platform::Log("nvdrv: WARNING gpu_regs_ full (%zu/%zu live) — dropping handle=%u",
                              gpu_reg_count_, kMaxGpuRegs, handle);
            }
            return;
        }
    }
    const uint32_t slot = static_cast<uint32_t>((handle * 2654435761u) & (kGpuRegHashSize - 1u));
    uint32_t insert_i = kGpuRegHashSize;
    for (uint32_t p = 0; p < kGpuRegHashSize; ++p) {
        const uint32_t i = (slot + p) & (kGpuRegHashSize - 1u);
        const int32_t cur = gpu_reg_hash_[i];
        if (cur == -1) {
            if (insert_i == kGpuRegHashSize) insert_i = i;
            break;
        }
        if (cur == -2) {
            if (insert_i == kGpuRegHashSize) insert_i = i;
            continue;
        }
        if (gpu_regs_[cur].handle == handle) {
            gpu_regs_[cur] = {handle, cpu_va, size};
            return;
        }
    }
    if (insert_i == kGpuRegHashSize) {
        compact_regs();
        for (uint32_t p = 0; p < kGpuRegHashSize; ++p) {
            const uint32_t i = (slot + p) & (kGpuRegHashSize - 1u);
            if (gpu_reg_hash_[i] < 0) {
                insert_i = i;
                break;
            }
        }
        if (insert_i == kGpuRegHashSize || gpu_reg_count_ >= kMaxGpuRegs) return;
    }
    const uint32_t idx = static_cast<uint32_t>(gpu_reg_count_++);
    gpu_regs_[idx] = {handle, cpu_va, size};
    gpu_reg_hash_[insert_i] = static_cast<int32_t>(idx);
}

const IpcHle::GpuMemReg* IpcHle::FindGpuReg(uint32_t handle) const {
    if (handle == 0u) return nullptr;
    uint32_t slot = static_cast<uint32_t>((handle * 2654435761u) & (kGpuRegHashSize - 1u));
    for (uint32_t p = 0; p < kGpuRegHashSize; ++p) {
        const uint32_t i = (slot + p) & (kGpuRegHashSize - 1u);
        const int32_t idx = gpu_reg_hash_[i];
        if (idx == -1) return nullptr;
        if (idx >= 0 && gpu_regs_[idx].handle == handle) return &gpu_regs_[idx];
    }
    return nullptr;
}

bool IpcHle::RemoveGpuReg(uint32_t handle, GpuMemReg* out_removed) {
    if (handle == 0u) return false;
    uint32_t slot = static_cast<uint32_t>((handle * 2654435761u) & (kGpuRegHashSize - 1u));
    for (uint32_t p = 0; p < kGpuRegHashSize; ++p) {
        const uint32_t i = (slot + p) & (kGpuRegHashSize - 1u);
        const int32_t idx = gpu_reg_hash_[i];
        if (idx == -1) return false;
        if (idx >= 0 && gpu_regs_[idx].handle == handle) {
            if (out_removed) *out_removed = gpu_regs_[idx];
            gpu_regs_[idx] = {};
            // Mark hash slot as tombstone (-2) so open-addressing probe chains stay intact
            // while AddGpuReg can reuse both hash slots and reclaimed gpu_regs_ entries.
            gpu_reg_hash_[i] = -2;
            while (gpu_reg_count_ > 0 && gpu_regs_[gpu_reg_count_ - 1u].handle == 0u) {
                --gpu_reg_count_;
            }
            return true;
        }
    }
    return false;
}

size_t IpcHle::CompactGpuMaps() {
    return CompactGpuMapsImpl(nullptr);
}

size_t IpcHle::CompactGpuMapsImpl(const GpuVaMap* extra_unmap) {
    // Wait for any lock-free GPU/worker readers before rewriting gpu_maps_ and its bucket index.
    // GpuThreadLoop never acquires ipc_mtx_, so draining here preserves caller references safely.
    DrainGpuThread();
    const size_t old_mc = gpu_map_count_.load(std::memory_order_relaxed);
    if (old_mc == 0u) return 0u;

    std::map<uint64_t, GpuVaMap> live;
    auto apply_entry = [&](const GpuVaMap& m) {
        if (m.size == 0ull) return;
        const uint64_t m_lo = m.gpu_va;
        if (m_lo > UINT64_MAX - m.size) return;
        const uint64_t m_hi = m_lo + m.size;

        auto it = live.lower_bound(m_lo);
        if (it != live.begin()) {
            auto prev = std::prev(it);
            if (prev->second.gpu_va + prev->second.size > m_lo) it = prev;
        }

        std::vector<GpuVaMap> split_pieces;
        while (it != live.end() && it->second.gpu_va < m_hi) {
            const GpuVaMap cur = it->second;
            const uint64_t c_lo = cur.gpu_va;
            const uint64_t c_hi = c_lo + cur.size;
            if (c_lo < m_lo) {
                GpuVaMap left = cur;
                left.size = m_lo - c_lo;
                split_pieces.push_back(left);
            }
            if (c_hi > m_hi) {
                GpuVaMap right = cur;
                const uint64_t delta = m_hi - c_lo;
                right.gpu_va = m_hi;
                right.cpu_va = cur.cpu_va + delta;
                right.mem_offset = cur.mem_offset + delta;
                right.size = c_hi - m_hi;
                split_pieces.push_back(right);
            }
            it = live.erase(it);
        }
        for (const auto& piece : split_pieces) {
            live[piece.gpu_va] = piece;
        }
        if (m.cpu_va != 0ull) {
            live[m_lo] = m;
        }
    };
    for (size_t i = 0; i < old_mc; ++i) {
        apply_entry(gpu_maps_[i]);
    }
    if (extra_unmap != nullptr && extra_unmap->cpu_va == 0ull && extra_unmap->size != 0ull) {
        apply_entry(*extra_unmap);
    }

    std::vector<GpuVaMap> compacted;
    compacted.reserve(live.size());
    for (const auto& kv : live) {
        const GpuVaMap& cur = kv.second;
        if (!compacted.empty()) {
            GpuVaMap& prev = compacted.back();
            const uint64_t prev_end = prev.gpu_va + prev.size;
            const uint64_t cur_end = cur.gpu_va + cur.size;
            const uint64_t prev_nb = ((prev_end - 1ull) >> 21) - (prev.gpu_va >> 21) + 1ull;
            const uint64_t cur_nb = ((cur_end - 1ull) >> 21) - (cur.gpu_va >> 21) + 1ull;
            const uint64_t merged_nb = ((cur_end - 1ull) >> 21) - (prev.gpu_va >> 21) + 1ull;
            const bool bucket_ok = (merged_nb <= 128ull) || (prev_nb > 128ull && cur_nb > 128ull);
            if (bucket_ok &&
                prev_end == cur.gpu_va &&
                prev.cpu_va + prev.size == cur.cpu_va &&
                prev.handle == cur.handle &&
                prev.mem_offset + prev.size == cur.mem_offset &&
                prev.alloc_flags == cur.alloc_flags &&
                prev.map_flags == cur.map_flags &&
                prev.heap_mask == cur.heap_mask &&
                prev.nvmap_kind == cur.nvmap_kind) {
                prev.size += cur.size;
                continue;
            }
        }
        compacted.push_back(cur);
    }

    const size_t new_mc = compacted.size();
    if (new_mc > kMaxGpuMaps) {
        platform::Log("nvdrv: WARNING CompactGpuMaps produced %zu > %zu entries — keeping existing table",
                      new_mc, kMaxGpuMaps);
        gpu_map_next_compact_ = kMaxGpuMaps;
        return old_mc;
    }

    for (size_t i = 0; i < kGpuMapBuckets; ++i) {
        gpu_map_buckets_[i].store(-1, std::memory_order_relaxed);
    }
    gpu_map_node_used_ = 0u;
    gpu_big_map_count_.store(0u, std::memory_order_relaxed);
    gpu_map_index_overflow_.store(false, std::memory_order_relaxed);

    for (size_t i = 0; i < new_mc; ++i) {
        const GpuVaMap& cm = compacted[i];
        gpu_maps_[i] = cm;
        gpu_map_overlapped_[i].store(0u, std::memory_order_relaxed);
        const uint64_t b0 = cm.gpu_va >> 21;
        const uint64_t b1 = (cm.gpu_va + cm.size - 1ull) >> 21;
        const uint64_t nb = (b1 >= b0) ? (b1 - b0 + 1ull) : 1ull;
        if (nb <= 128ull && gpu_map_node_used_ + nb <= kMaxGpuMapNodes && !gpu_map_nodes_.empty()) {
            for (uint64_t b = b0; b <= b1; ++b) {
                const uint32_t bi = static_cast<uint32_t>(b & (kGpuMapBuckets - 1u));
                const uint32_t ni = gpu_map_node_used_++;
                const int32_t prev = gpu_map_buckets_[bi].load(std::memory_order_relaxed);
                gpu_map_nodes_[ni] = {static_cast<uint32_t>(i), prev};
                gpu_map_buckets_[bi].store(static_cast<int32_t>(ni), std::memory_order_relaxed);
            }
        } else {
            const size_t bc = gpu_big_map_count_.load(std::memory_order_relaxed);
            if (bc < kMaxBigGpuMaps) {
                gpu_big_maps_[bc] = static_cast<uint32_t>(i);
                gpu_big_map_count_.store(bc + 1u, std::memory_order_relaxed);
            } else {
                gpu_map_index_overflow_.store(true, std::memory_order_relaxed);
            }
        }
    }

    gpu_map_count_.store(new_mc, std::memory_order_release);
    indexed_map_count_.store(new_mc, std::memory_order_release);
    gpu_tlb_epoch_.fetch_add(1u, std::memory_order_release);

    if (new_mc + 256u < kMaxGpuMaps - 64u) {
        gpu_map_next_compact_ = kMaxGpuMaps - 64u;
    } else if (new_mc + 256u < kMaxGpuMaps) {
        gpu_map_next_compact_ = new_mc + 256u;
    } else {
        gpu_map_next_compact_ = kMaxGpuMaps;
    }

    platform::Log("nvdrv: compacted gpu_maps_ %zu -> %zu (reclaimed=%zu, nodes=%u/%zu, big=%zu/%zu)",
                  old_mc, new_mc, (old_mc > new_mc) ? (old_mc - new_mc) : 0u,
                  gpu_map_node_used_, kMaxGpuMapNodes,
                  gpu_big_map_count_.load(std::memory_order_relaxed), kMaxBigGpuMaps);
    return new_mc;
}

void IpcHle::AddGpuMap(const GpuVaMap& m, bool bump_tlb) {
    size_t mc = gpu_map_count_.load(std::memory_order_relaxed);
    if (m.size == 0) return;
    if (m.cpu_va == 0ull && (mc >= gpu_map_next_compact_ || mc >= kMaxGpuMaps)) {
        // Never silently drop unmap tombstones when gpu_maps_ is at/near capacity:
        // apply the unmap chronologically during compaction so every live entry covered
        // by [m.gpu_va, m.gpu_va + m.size) is trimmed/removed before any capacity check.
        (void)CompactGpuMapsImpl(&m);
        return;
    }
    if (mc >= gpu_map_next_compact_ || mc >= kMaxGpuMaps) {
        mc = CompactGpuMapsImpl(nullptr);
    }
    if (mc >= kMaxGpuMaps) {
        static uint32_t s_map_full_logs = 0u;
        if (s_map_full_logs++ < 16u) {
            platform::Log("nvdrv: WARNING gpu_maps_ full (%zu/%zu, nodes=%u/%zu, big=%zu/%zu) — dropping map gva=0x%llx cpu=0x%llx sz=0x%llx",
                          mc, kMaxGpuMaps, gpu_map_node_used_, kMaxGpuMapNodes,
                          gpu_big_map_count_.load(std::memory_order_relaxed), kMaxBigGpuMaps,
                          static_cast<unsigned long long>(m.gpu_va), static_cast<unsigned long long>(m.cpu_va),
                          static_cast<unsigned long long>(m.size));
        }
        return;
    }
    {
        static uint32_t s_map_warn_gen = 0u;
        static size_t s_map_warn_next = (kMaxGpuMaps * 3u) / 4u;
        const uint32_t cur_gen = g_ipc_session_gen.load(std::memory_order_relaxed);
        if (s_map_warn_gen != cur_gen) {
            s_map_warn_gen = cur_gen;
            s_map_warn_next = (kMaxGpuMaps * 3u) / 4u;
        }
        if (mc >= s_map_warn_next) {
            platform::Log("nvdrv: WARNING gpu_maps_ high water %zu/%zu (%.0f%%, nodes=%u/%zu, big=%zu/%zu)",
                          mc, kMaxGpuMaps, (100.0 * static_cast<double>(mc)) / static_cast<double>(kMaxGpuMaps),
                          gpu_map_node_used_, kMaxGpuMapNodes,
                          gpu_big_map_count_.load(std::memory_order_relaxed), kMaxBigGpuMaps);
            if (s_map_warn_next < (kMaxGpuMaps * 9u) / 10u) s_map_warn_next = (kMaxGpuMaps * 9u) / 10u;
            else if (s_map_warn_next < (kMaxGpuMaps * 19u) / 20u) s_map_warn_next = (kMaxGpuMaps * 19u) / 20u;
            else s_map_warn_next = kMaxGpuMaps;
        }
    }
    const uint64_t m_end = m.gpu_va + m.size;
    const uint64_t b0 = m.gpu_va >> 21;
    const uint64_t b1 = (m_end - 1ull) >> 21;
    const uint64_t nb = (b1 >= b0) ? (b1 - b0 + 1ull) : 1ull;

    // Mark any older maps overlapped by this new mapping so TLB entries clip around remaps,
    // and queue GPU VA ranges whose backing CPU address changed for TextureCache invalidation.
    bool overlapped_any = false;
    uint64_t remap_lo = UINT64_MAX;
    uint64_t remap_hi = 0ull;
    auto note_overlap = [&](const GpuVaMap& om) {
        const uint64_t ov_lo = (om.gpu_va > m.gpu_va) ? om.gpu_va : m.gpu_va;
        const uint64_t om_end = om.gpu_va + om.size;
        const uint64_t ov_hi = (om_end < m_end) ? om_end : m_end;
        if (ov_hi > ov_lo) {
            const uint64_t old_cpu = (om.cpu_va != 0) ? (om.cpu_va + (ov_lo - om.gpu_va)) : 0ull;
            const uint64_t new_cpu = (m.cpu_va != 0) ? (m.cpu_va + (ov_lo - m.gpu_va)) : 0ull;
            if (old_cpu != new_cpu) {
                if (ov_lo < remap_lo) remap_lo = ov_lo;
                if (ov_hi > remap_hi) remap_hi = ov_hi;
            }
        }
    };
    if (nb <= 128ull && !gpu_map_index_overflow_.load(std::memory_order_relaxed) && !gpu_map_nodes_.empty()) {
        const GpuMapNode* nodes = gpu_map_nodes_.data();
        for (uint64_t b = b0; b <= b1; ++b) {
            const uint32_t bi = static_cast<uint32_t>(b & (kGpuMapBuckets - 1u));
            int32_t ni = gpu_map_buckets_[bi].load(std::memory_order_relaxed);
            while (ni >= 0) {
                const uint32_t oidx = nodes[ni].map_idx;
                const auto& om = gpu_maps_[oidx];
                if (om.gpu_va < m_end && om.gpu_va + om.size > m.gpu_va) {
                    gpu_map_overlapped_[oidx].store(1, std::memory_order_release);
                    overlapped_any = true;
                    note_overlap(om);
                }
                ni = nodes[ni].next;
            }
        }
        const size_t bc = gpu_big_map_count_.load(std::memory_order_relaxed);
        for (size_t i = 0; i < bc; ++i) {
            const uint32_t oidx = gpu_big_maps_[i];
            const auto& om = gpu_maps_[oidx];
            if (om.gpu_va < m_end && om.gpu_va + om.size > m.gpu_va) {
                gpu_map_overlapped_[oidx].store(1, std::memory_order_release);
                overlapped_any = true;
                note_overlap(om);
            }
        }
    } else {
        for (size_t i = 0; i < mc; ++i) {
            const auto& om = gpu_maps_[i];
            if (om.gpu_va < m_end && om.gpu_va + om.size > m.gpu_va) {
                gpu_map_overlapped_[i].store(1, std::memory_order_release);
                overlapped_any = true;
                note_overlap(om);
            }
        }
    }
    if (remap_hi > remap_lo) {
        if (m.cpu_va == 0ull) {
            unmapped_gpu_bytes_since_3d_.fetch_add(remap_hi - remap_lo, std::memory_order_relaxed);
        }
        pthread_mutex_lock(&remap_inval_mtx_);
        const uint64_t rlen = remap_hi - remap_lo;
        if (!pending_remap_tex_invals_.empty()) {
            auto& back = pending_remap_tex_invals_.back();
            const uint64_t b_lo = back.first;
            const uint64_t b_hi = b_lo + back.second;
            if (remap_lo <= b_hi && remap_hi >= b_lo) {
                const uint64_t m_lo = (remap_lo < b_lo) ? remap_lo : b_lo;
                const uint64_t m_hi = (remap_hi > b_hi) ? remap_hi : b_hi;
                back = {m_lo, m_hi - m_lo};
            } else if (pending_remap_tex_invals_.size() < 32768u) {
                pending_remap_tex_invals_.push_back({remap_lo, rlen});
            }
        } else {
            pending_remap_tex_invals_.push_back({remap_lo, rlen});
        }
        pthread_mutex_unlock(&remap_inval_mtx_);
    } else if (m.size > 0ull && m.cpu_va != 0ull) {
        pthread_mutex_lock(&remap_inval_mtx_);
        if (pending_sparse_map_notifies_.size() < 8192u) {
            pending_sparse_map_notifies_.push_back({m.gpu_va, m.size});
        }
        pthread_mutex_unlock(&remap_inval_mtx_);
    }

    if (m.cpu_va == 0ull && !overlapped_any) {
        return;
    }
    gpu_maps_[mc] = m;
    gpu_map_overlapped_[mc].store(0, std::memory_order_release);
    gpu_map_count_.store(mc + 1u, std::memory_order_release);
    if (nb <= 128ull && gpu_map_node_used_ + nb <= kMaxGpuMapNodes && !gpu_map_nodes_.empty()) {
        for (uint64_t b = b0; b <= b1; ++b) {
            const uint32_t bi = static_cast<uint32_t>(b & (kGpuMapBuckets - 1u));
            const uint32_t ni = gpu_map_node_used_++;
            const int32_t prev = gpu_map_buckets_[bi].load(std::memory_order_relaxed);
            gpu_map_nodes_[ni] = {static_cast<uint32_t>(mc), prev};
            gpu_map_buckets_[bi].store(static_cast<int32_t>(ni), std::memory_order_release);
        }
    } else {
        const size_t bc = gpu_big_map_count_.load(std::memory_order_relaxed);
        if (bc < kMaxBigGpuMaps) {
            gpu_big_maps_[bc] = static_cast<uint32_t>(mc);
            gpu_big_map_count_.store(bc + 1u, std::memory_order_release);
        } else {
            gpu_map_index_overflow_.store(true, std::memory_order_release);
        }
    }
    if (bump_tlb || overlapped_any) {
        gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
    }
    indexed_map_count_.store(mc + 1u, std::memory_order_release);
}

const IpcHle::GpuVaMap* IpcHle::FindGpuMapLockFree(uint64_t gpu_va) const {
    if (gpu_map_index_overflow_.load(std::memory_order_acquire) || gpu_map_nodes_.empty()) {
        for (size_t i = gpu_map_count_.load(std::memory_order_acquire); i > 0; --i) {
            const auto& m = gpu_maps_[i - 1u];
            if (gpu_va >= m.gpu_va && gpu_va < m.gpu_va + m.size) return &m;
        }
        return nullptr;
    }
    int32_t best = -1;
    const uint32_t bi = static_cast<uint32_t>((gpu_va >> 21) & (kGpuMapBuckets - 1u));
    int32_t ni = gpu_map_buckets_[bi].load(std::memory_order_acquire);
    const GpuMapNode* nodes = gpu_map_nodes_.data();
    while (ni >= 0) {
        const auto& nd = nodes[ni];
        const auto& m = gpu_maps_[nd.map_idx];
        if (gpu_va >= m.gpu_va && gpu_va < m.gpu_va + m.size) {
            best = static_cast<int32_t>(nd.map_idx);
            break;
        }
        ni = nd.next;
    }
    const size_t bc = gpu_big_map_count_.load(std::memory_order_acquire);
    for (size_t i = bc; i > 0; --i) {
        const uint32_t idx = gpu_big_maps_[i - 1u];
        if (static_cast<int32_t>(idx) <= best) break;
        const auto& m = gpu_maps_[idx];
        if (gpu_va >= m.gpu_va && gpu_va < m.gpu_va + m.size) {
            best = static_cast<int32_t>(idx);
            break;
        }
    }
    return (best >= 0) ? &gpu_maps_[best] : nullptr;
}

IpcHle::GpuVaMap IpcHle::MakeGpuTlbEntry(const GpuVaMap* m, uint64_t gpu_va) const {
    const uint32_t idx = static_cast<uint32_t>(m - gpu_maps_);
    if (gpu_map_overlapped_[idx].load(std::memory_order_acquire) == 0u) {
        return *m;
    }
    const uint64_t b_lo = gpu_va & ~0x1FFFFFull;
    const uint64_t b_hi = b_lo + 0x200000ull;
    uint64_t lo = (m->gpu_va > b_lo) ? m->gpu_va : b_lo;
    uint64_t hi = (m->gpu_va + m->size < b_hi) ? (m->gpu_va + m->size) : b_hi;
    auto clip_newer = [&](const GpuVaMap& nm) {
        const uint64_t n_end = nm.gpu_va + nm.size;
        if (n_end <= gpu_va && n_end > lo) lo = n_end;
        else if (nm.gpu_va > gpu_va && nm.gpu_va < hi) hi = nm.gpu_va;
    };
    if (gpu_map_index_overflow_.load(std::memory_order_acquire) || gpu_map_nodes_.empty()) {
        const size_t mc = gpu_map_count_.load(std::memory_order_acquire);
        for (size_t i = idx + 1u; i < mc; ++i) clip_newer(gpu_maps_[i]);
    } else {
        const uint32_t bi = static_cast<uint32_t>((gpu_va >> 21) & (kGpuMapBuckets - 1u));
        int32_t ni = gpu_map_buckets_[bi].load(std::memory_order_acquire);
        const GpuMapNode* nodes = gpu_map_nodes_.data();
        while (ni >= 0) {
            const auto& nd = nodes[ni];
            if (nd.map_idx <= idx) break;
            clip_newer(gpu_maps_[nd.map_idx]);
            ni = nd.next;
        }
        const size_t bc = gpu_big_map_count_.load(std::memory_order_acquire);
        for (size_t i = bc; i > 0; --i) {
            const uint32_t bidx = gpu_big_maps_[i - 1u];
            if (bidx <= idx) break;
            clip_newer(gpu_maps_[bidx]);
        }
    }
    const uint64_t cva = (m->cpu_va != 0) ? (m->cpu_va + (lo - m->gpu_va)) : 0ull;
    return {lo, cva, hi - lo, m->handle, m->mem_offset};
}

void IpcHle::OnCpuMemoryUnmap(uint64_t cpu_va, uint64_t size) {
    if (cpu_va == 0 || size == 0) return;
    const uint64_t cpu_end = cpu_va + size;
    pthread_mutex_lock(&ipc_mtx_);
    const size_t mc0 = gpu_map_count_.load(std::memory_order_acquire);
    bool any_hit = false;
    for (size_t i = 0; i < mc0; ++i) {
        const auto& om = gpu_maps_[i];
        if (om.cpu_va != 0 && om.size > 0 && om.cpu_va < cpu_end && om.cpu_va + om.size > cpu_va) {
            any_hit = true;
            break;
        }
    }
    pthread_mutex_unlock(&ipc_mtx_);
    if (!any_hit) return;
    // Let queued frames finish with the memory they were built for, then tombstone every GPU VA
    // range that still translates into it.
    DrainGpuThread();
    pthread_mutex_lock(&ipc_mtx_);
    const size_t mc = gpu_map_count_.load(std::memory_order_acquire);
    std::vector<std::pair<uint64_t, uint64_t>> tombs;
    for (size_t i = 0; i < mc; ++i) {
        const auto& om = gpu_maps_[i];
        if (om.cpu_va == 0 || om.size == 0) continue;
        if (om.cpu_va >= cpu_end || om.cpu_va + om.size <= cpu_va) continue;
        const uint64_t lo = std::max(om.cpu_va, cpu_va);
        const uint64_t hi = std::min(om.cpu_va + om.size, cpu_end);
        uint64_t g = om.gpu_va + (lo - om.cpu_va);
        const uint64_t g_end = g + (hi - lo);
        // A newer map may own part of this GPU range by now: only tombstone what this entry still backs.
        while (g < g_end) {
            const GpuVaMap* cur = FindGpuMapLockFree(g);
            if (cur == nullptr) break;
            const GpuVaMap span = MakeGpuTlbEntry(cur, g);
            const uint64_t next = std::min(span.gpu_va + span.size, g_end);
            if (next <= g) break;
            if (cur == &om) {
                if (!tombs.empty() && tombs.back().first + tombs.back().second == g) {
                    tombs.back().second += next - g;
                } else {
                    tombs.push_back({g, next - g});
                }
            }
            g = next;
        }
    }
    for (const auto& t : tombs) {
        AddGpuMap({t.first, 0ull, t.second, 0u, 0ull}, false);
    }
    if (!tombs.empty()) {
        gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
    }
    pthread_mutex_unlock(&ipc_mtx_);
    // Another guest thread may have started a frame between the drain and the tombstones; it can hold
    // old translations, so wait for it before the caller releases the memory.
    if (!tombs.empty()) DrainGpuThread();
}

uint64_t IpcHle::TranslateGpuVaMapped(uint64_t gpu_va) const {
    const uint64_t ep = gpu_tlb_epoch_.load(std::memory_order_acquire);
    if (ep != gpu_tlb_seen_epoch_) {
        std::fill(std::begin(gpu_tlb_), std::end(gpu_tlb_), GpuVaMap{});
        gpu_tlb_seen_epoch_ = ep;
    }
    const size_t slot = static_cast<size_t>(((gpu_va >> 16) ^ (gpu_va >> 28)) & 4095u);
    const auto& t = gpu_tlb_[slot];
    if (t.size != 0 && gpu_va >= t.gpu_va && gpu_va < t.gpu_va + t.size) {
        return (t.cpu_va != 0) ? (t.cpu_va + (gpu_va - t.gpu_va)) : 0ull;
    }
    if (const GpuVaMap* m = FindGpuMapLockFree(gpu_va)) {
        const GpuVaMap e = MakeGpuTlbEntry(m, gpu_va);
        gpu_tlb_[slot] = e;
        return (e.cpu_va != 0) ? (e.cpu_va + (gpu_va - e.gpu_va)) : 0ull;
    }
    return 0;
}

uint64_t IpcHle::TranslateGpuVaLockFree(uint64_t gpu_va) const {
    if (const GpuVaMap* m = FindGpuMapLockFree(gpu_va)) {
        return (m->cpu_va != 0) ? (m->cpu_va + (gpu_va - m->gpu_va)) : 0ull;
    }
    return 0;
}

bool IpcHle::QueryGpuVaMapMeta(uint64_t gpu_va, gpu::GpuMapMeta* out_meta) const {
    if (out_meta == nullptr) return false;
    *out_meta = {};
    if (const GpuVaMap* m = FindGpuMapLockFree(gpu_va)) {
        out_meta->alloc_flags = m->alloc_flags;
        out_meta->map_flags = m->map_flags;
        out_meta->heap_mask = m->heap_mask;
        out_meta->nvmap_kind = m->nvmap_kind;
        out_meta->valid = (m->cpu_va != 0ull);
        if (out_meta->valid) {
            if (cpu_mem_meta_fn_ != nullptr) {
                const uint64_t cpu_va = m->cpu_va + (gpu_va - m->gpu_va);
                cpu_mem_meta_fn_(cpu_mem_meta_ctx_, cpu_va, &out_meta->cpu_perm,
                                 &out_meta->cpu_attr, &out_meta->svc80_attr);
            }
            const size_t n_go = gpu_only_region_count_.load(std::memory_order_acquire);
            for (size_t gi = 0u; gi < n_go; ++gi) {
                if (gpu_va >= gpu_only_regions_[gi].gpu_va && gpu_va < gpu_only_regions_[gi].end_va) {
                    out_meta->gpu_only_region = 1u;
                    break;
                }
            }
        }
        return out_meta->valid;
    }
    return false;
}

uint64_t IpcHle::TranslateGpuVaSpan(uint64_t gpu_va, uint64_t* out_contig) const {
    const uint64_t ep = gpu_tlb_epoch_.load(std::memory_order_acquire);
    if (ep != gpu_tlb_seen_epoch_) {
        std::fill(std::begin(gpu_tlb_), std::end(gpu_tlb_), GpuVaMap{});
        gpu_tlb_seen_epoch_ = ep;
    }
    const size_t slot = static_cast<size_t>(((gpu_va >> 16) ^ (gpu_va >> 28)) & 4095u);
    const auto& t = gpu_tlb_[slot];
    if (t.size != 0 && gpu_va >= t.gpu_va && gpu_va < t.gpu_va + t.size) {
        if (t.cpu_va == 0) {
            if (out_contig) *out_contig = 0;
            return 0;
        }
        if (out_contig) *out_contig = (t.gpu_va + t.size) - gpu_va;
        return t.cpu_va + (gpu_va - t.gpu_va);
    }
    if (const GpuVaMap* m = FindGpuMapLockFree(gpu_va)) {
        const GpuVaMap e = MakeGpuTlbEntry(m, gpu_va);
        gpu_tlb_[slot] = e;
        if (e.cpu_va == 0) {
            if (out_contig) *out_contig = 0;
            return 0;
        }
        if (out_contig) *out_contig = (e.gpu_va + e.size) - gpu_va;
        return e.cpu_va + (gpu_va - e.gpu_va);
    }
    if (out_contig) *out_contig = 0;
    return 0;
}

uint64_t IpcHle::TranslateGpuVaSpanIpc(uint64_t gpu_va, uint64_t* out_contig) const {
    const uint64_t ep = gpu_tlb_epoch_.load(std::memory_order_acquire);
    if (ep != ipc_gpu_tlb_seen_epoch_) {
        std::fill(std::begin(ipc_gpu_tlb_), std::end(ipc_gpu_tlb_), GpuVaMap{});
        ipc_gpu_tlb_seen_epoch_ = ep;
    }
    const size_t slot = static_cast<size_t>(((gpu_va >> 16) ^ (gpu_va >> 28)) & 511u);
    const auto& t = ipc_gpu_tlb_[slot];
    if (t.size != 0 && gpu_va >= t.gpu_va && gpu_va < t.gpu_va + t.size) {
        if (t.cpu_va == 0) {
            if (out_contig) *out_contig = 0;
            return 0;
        }
        if (out_contig) *out_contig = (t.gpu_va + t.size) - gpu_va;
        return t.cpu_va + (gpu_va - t.gpu_va);
    }
    if (const GpuVaMap* m = FindGpuMapLockFree(gpu_va)) {
        const GpuVaMap e = MakeGpuTlbEntry(m, gpu_va);
        ipc_gpu_tlb_[slot] = e;
        if (e.cpu_va == 0) {
            if (out_contig) *out_contig = 0;
            return 0;
        }
        if (out_contig) *out_contig = (e.gpu_va + e.size) - gpu_va;
        return e.cpu_va + (gpu_va - e.gpu_va);
    }
    if (out_contig) *out_contig = 0;
    return 0;
}

bool IpcHle::TranslateGpuVaFullSpanIpc(uint64_t gpu_va, uint64_t* out_base, uint64_t* out_end, uint64_t* out_cva) const {
    const uint64_t ep = gpu_tlb_epoch_.load(std::memory_order_acquire);
    if (ep != ipc_gpu_tlb_seen_epoch_) {
        std::fill(std::begin(ipc_gpu_tlb_), std::end(ipc_gpu_tlb_), GpuVaMap{});
        ipc_gpu_tlb_seen_epoch_ = ep;
    }
    const size_t slot = static_cast<size_t>(((gpu_va >> 16) ^ (gpu_va >> 28)) & 511u);
    const auto& t = ipc_gpu_tlb_[slot];
    if (t.size != 0 && gpu_va >= t.gpu_va && gpu_va < t.gpu_va + t.size) {
        if (t.cpu_va == 0) return false;
        *out_base = t.gpu_va;
        *out_end = t.gpu_va + t.size;
        *out_cva = t.cpu_va;
        return true;
    }
    if (const GpuVaMap* m = FindGpuMapLockFree(gpu_va)) {
        const GpuVaMap e = MakeGpuTlbEntry(m, gpu_va);
        ipc_gpu_tlb_[slot] = e;
        if (e.cpu_va == 0) return false;
        *out_base = e.gpu_va;
        *out_end = e.gpu_va + e.size;
        *out_cva = e.cpu_va;
        return true;
    }
    return false;
}

uint64_t IpcHle::TranslateGpuVaSpanTS(uint64_t gpu_va, uint64_t* out_contig, uint32_t worker_id) const {
    const uint32_t wid = worker_id == kPrefixLane ? kPrefixLane : (worker_id & 3u);
    const uint64_t ep = gpu_tlb_epoch_.load(std::memory_order_acquire);
    if (ep != worker_tlb_epoch_[wid]) {
        std::fill(std::begin(worker_tlb_[wid]), std::end(worker_tlb_[wid]), GpuVaMap{});
        worker_tlb_epoch_[wid] = ep;
    }
    const size_t slot = static_cast<size_t>(((gpu_va >> 16) ^ (gpu_va >> 28)) & 4095u);
    const auto& t = worker_tlb_[wid][slot];
    if (t.size != 0 && gpu_va >= t.gpu_va && gpu_va < t.gpu_va + t.size) {
        if (t.cpu_va == 0) {
            if (out_contig) *out_contig = 0;
            return 0;
        }
        if (out_contig) *out_contig = (t.gpu_va + t.size) - gpu_va;
        return t.cpu_va + (gpu_va - t.gpu_va);
    }
    if (const GpuVaMap* m = FindGpuMapLockFree(gpu_va)) {
        const GpuVaMap e = MakeGpuTlbEntry(m, gpu_va);
        worker_tlb_[wid][slot] = e;
        if (e.cpu_va == 0) {
            if (out_contig) *out_contig = 0;
            return 0;
        }
        if (out_contig) *out_contig = (e.gpu_va + e.size) - gpu_va;
        return e.cpu_va + (gpu_va - e.gpu_va);
    }
    if (out_contig) *out_contig = 0;
    return 0;
}

uint64_t IpcHle::TranslateGpuVa(uint64_t gpu_va) const {
    const uint64_t mapped = TranslateGpuVaMapped(gpu_va);
    return mapped != 0 ? mapped : gpu_va;
}

uint64_t IpcHle::ResolveNativeImageGpuVa(uint32_t image_id) const {
    if (image_id == 0u) return 0ull;
    uint32_t mem_id = 0;
    uint64_t img_off = 0;
    bool found_img = false;
    for (size_t i = native_imgs_.size(); i > 0; --i) {
        if (native_imgs_[i - 1u].id == image_id) {
            mem_id = native_imgs_[i - 1u].mem_id;
            img_off = native_imgs_[i - 1u].offset;
            found_img = true;
            break;
        }
    }
    if (!found_img) {
        for (size_t i = decoder_imgs_.size(); i > 0; --i) {
            if (decoder_imgs_[i - 1u].id == image_id) {
                mem_id = decoder_imgs_[i - 1u].mem_id;
                img_off = decoder_imgs_[i - 1u].offset;
                found_img = true;
                break;
            }
        }
    }
    if (!found_img) return 0ull;
    uint64_t cpu_addr = 0;
    uint32_t parent = 0;
    uint64_t parent_off = 0;
    bool found_mem = false;
    for (size_t i = native_mems_.size(); i > 0; --i) {
        if (native_mems_[i - 1u].id == mem_id) {
            cpu_addr = native_mems_[i - 1u].addr + img_off;
            parent = native_mems_[i - 1u].parent;
            parent_off = native_mems_[i - 1u].parent_offset + img_off;
            found_mem = true;
            break;
        }
    }
    if (!found_mem) return 0ull;
    const size_t mc = gpu_map_count_.load(std::memory_order_acquire);
    if (parent != 0u) {
        for (size_t i = mc; i > 0; --i) {
            const auto& m = gpu_maps_[i - 1u];
            if (m.handle == parent && parent_off >= m.mem_offset && parent_off < m.mem_offset + m.size) {
                return m.gpu_va + (parent_off - m.mem_offset);
            }
        }
    }
    if (cpu_addr >= 0x100000ull) {
        for (size_t i = mc; i > 0; --i) {
            const auto& m = gpu_maps_[i - 1u];
            if (cpu_addr >= m.cpu_va && cpu_addr < m.cpu_va + m.size) {
                return m.gpu_va + (cpu_addr - m.cpu_va);
            }
        }
    }
    return 0ull;
}

void IpcHle::MirrorSyncptValue(uint32_t id, uint32_t /*val*/) {
    // Read the latest published counter under the mirror lock. A delayed
    // notification must never overwrite a newer counter with an old value.
    PollSyncptMemory(true, static_cast<int32_t>(id));
}

void IpcHle::PollSyncptMemory(bool force_ack, int32_t changed_id) {
    const uint64_t ro_va = syncpt_ro_va_.load(std::memory_order_acquire);
    if (ro_va == 0 || fastmem_base_ == nullptr) return;
    const uint64_t rw_va = syncpt_rw_va_.load(std::memory_order_relaxed);
    const uint32_t count = syncpt_count_.load(std::memory_order_relaxed);
    if (rw_va == 0 || count == 0) return;

    uint64_t changed_bits[8]{};
    bool any_val_changed = false;
    const uint32_t mirror_n = count < kMaxSyncpoints ? count : kMaxSyncpoints;
    pthread_mutex_lock(&syncpt_mirror_mtx_);
    for (uint32_t id = 0; id < mirror_n; ++id) {
        const uint32_t v = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE);
        auto* dst = reinterpret_cast<uint64_t*>(fastmem_base_ + ro_va + 0x40ull + static_cast<uint64_t>(id) * 8ull);
        if (__atomic_load_n(dst, __ATOMIC_RELAXED) != static_cast<uint64_t>(v)) {
            __atomic_store_n(dst, static_cast<uint64_t>(v), __ATOMIC_RELEASE);
            any_val_changed = true;
        }
        if (syncpt_mirrored_vals_[id] != v) {
            syncpt_mirrored_vals_[id] = v;
            changed_bits[id / 64u] |= (1ull << (id % 64u));
            any_val_changed = true;
        }
    }
    pthread_mutex_unlock(&syncpt_mirror_mtx_);
    if (changed_id >= 0 && static_cast<uint32_t>(changed_id) < count && (changed_id / 64) < 8) {
        changed_bits[changed_id / 64] |= (1ull << (changed_id % 64));
        any_val_changed = true;
    }

    const uint32_t words = (count + 63u) / 64u;
    const uint32_t nwords = words < 8u ? words : 8u;
    auto* rw_bits = reinterpret_cast<uint64_t*>(fastmem_base_ + rw_va + 0x100ull);
    auto* ro_bits = reinterpret_cast<uint64_t*>(fastmem_base_ + ro_va + 0x1100ull);
    bool bits_differ = false;
    bool armed_changed = false;
    for (uint32_t w = 0; w < nwords; ++w) {
        const uint64_t armed = __atomic_load_n(&rw_bits[w], __ATOMIC_ACQUIRE);
        const uint64_t cur_ro = __atomic_load_n(&ro_bits[w], __ATOMIC_RELAXED);
        if (cur_ro != armed) bits_differ = true;
        if ((armed & changed_bits[w]) != 0ull) armed_changed = true;
    }
    if (!force_ack && !any_val_changed) {
        // Defer ack ONLY for newly armed tracked GPU/vdec/vi2 syncpoints. If the guest
        // is disarming watch bits (cur_ro & ~armed) or arming untracked syncpoints, ack
        // immediately so nn::syncpt cancel/wait teardown never stalls an in-flight GPU frame!
        bool need_immediate_ack = false;
        uint32_t newly_armed_gpu = 0u;
        for (uint32_t w = 0; w < nwords; ++w) {
            const uint64_t armed = __atomic_load_n(&rw_bits[w], __ATOMIC_ACQUIRE);
            const uint64_t cur_ro = __atomic_load_n(&ro_bits[w], __ATOMIC_RELAXED);
            const uint64_t newly_armed = armed & ~cur_ro;
            const uint64_t disarmed = cur_ro & ~armed;
            if (disarmed != 0ull) need_immediate_ack = true;
            uint64_t tracked = 0ull;
            if (w == 0) {
                constexpr uint64_t kGpuSpMask = ((1ull << kGpuSyncptEnd) - 1ull) & ~((1ull << kGpuSyncptBase) - 1ull);
                tracked |= kGpuSpMask;
                const uint64_t gpu_armed = armed & kGpuSpMask;
                if (gpu_armed != 0ull) {
                    for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                        if ((gpu_armed & (1ull << sp)) != 0ull &&
                            __atomic_load_n(&syncpoints_[sp], __ATOMIC_ACQUIRE) <
                                __atomic_load_n(&submitted_gpu_syncpt_[sp], __ATOMIC_ACQUIRE)) {
                            newly_armed_gpu |= (1u << sp);
                        }
                    }
                }
            }
            for (uint32_t vs = kVdecSyncptBase; vs < kVdecSyncptBase + kVdecSyncptCount; ++vs) {
                if (w == (vs / 64u)) tracked |= (1ull << (vs % 64u));
            }
            if (w == (kVi2ReleaseSyncpt / 64u)) {
                const uint64_t vbit = 1ull << (kVi2ReleaseSyncpt % 64u);
                tracked |= vbit;
                if ((newly_armed & vbit) != 0ull) {
                    vi2_rel_wait_seen_.store(true, std::memory_order_release);
                }
            }
            if ((newly_armed & ~tracked) != 0ull) need_immediate_ack = true;
        }
        if (newly_armed_gpu != 0u) {
            syncpt_mem_armed_mask_.fetch_or(newly_armed_gpu, std::memory_order_release);
            pthread_mutex_lock(&gpu_mtx_);
            if (!gpu_wait_mask_.fetch_or(newly_armed_gpu, std::memory_order_relaxed))
                gpu_wait_armed_ns_.store(platform::NowNs(), std::memory_order_relaxed);
            if (sync_trace::Active()) {
                const uint32_t first_sp = static_cast<uint32_t>(__builtin_ctz(newly_armed_gpu));
                sync_trace::Record(
                    sync_trace::Kind::WaitArmed, gpu_present_submitted_, 0ull,
                    submit_seq_counter_, 0u, newly_armed_gpu,
                    sync_trace::PackSpScope(static_cast<uint8_t>(first_sp), 2u, 0u, 0u),
                    __atomic_load_n(&submitted_gpu_syncpt_[first_sp], __ATOMIC_RELAXED),
                    __atomic_load_n(&syncpoints_[first_sp], __ATOMIC_RELAXED),
                    syncpt_notify_ev_.load(std::memory_order_relaxed), 0u);
            }
            pthread_cond_signal(&gpu_cv_);
            pthread_mutex_unlock(&gpu_mtx_);
        }
        if (!need_immediate_ack) return;
    }
    if (!bits_differ && !armed_changed) return;

    for (uint32_t w = 0; w < nwords; ++w) {
        const uint64_t armed = __atomic_load_n(&rw_bits[w], __ATOMIC_ACQUIRE);
        __atomic_store_n(&ro_bits[w], armed, __ATOMIC_RELEASE);
    }
    auto* rw_sum = reinterpret_cast<uint64_t*>(fastmem_base_ + rw_va + 0x0ull);
    auto* ro_sum = reinterpret_cast<uint64_t*>(fastmem_base_ + ro_va + 0x1040ull);
    __atomic_store_n(ro_sum, __atomic_load_n(rw_sum, __ATOMIC_ACQUIRE), __ATOMIC_RELEASE);
    const uint32_t notify_ev = syncpt_notify_ev_.load(std::memory_order_relaxed);
    if (notify_ev != 0u && signal_event_fn_) {
        signal_event_fn_(signal_event_ctx_, notify_ev);
    }
}

void IpcHle::OnSyncptRequestEvent(uint32_t event_handle) {
    const uint32_t req_ev = syncpt_req_ev_.load(std::memory_order_acquire);
    if (req_ev == 0u || event_handle != req_ev) return;
    if (clear_event_fn_) clear_event_fn_(signal_event_ctx_, req_ev);
    PollSyncptMemory(false, -1);
}

uint32_t IpcHle::GetOrAllocGpuChannelSyncpt(uint32_t fd) {
    auto it = nv_ch_syncpt_.find(fd);
    if (it != nv_ch_syncpt_.end()) return it->second;
    uint32_t used_mask = 0u;
    for (const auto& kv : nv_ch_syncpt_) {
        if (IsGpuSyncpt(kv.second)) used_mask |= (1u << (kv.second - kGpuSyncptBase));
    }
    uint32_t chosen = kGpuSyncptBase + (nv_ch_syncpt_rr_++ % kGpuSyncptCount);
    for (uint32_t i = 0; i < kGpuSyncptCount; ++i) {
        if ((used_mask & (1u << i)) == 0u) {
            chosen = kGpuSyncptBase + i;
            break;
        }
    }
    nv_ch_syncpt_[fd] = chosen;
    return chosen;
}

void IpcHle::AdvanceCompletedGpuSyncpt(uint32_t sp, uint32_t val) {
    if (!IsGpuSyncpt(sp) || val == 0u) return;
    uint32_t to_signal[32]{};
    uint32_t sig_cnt = 0;
    pthread_mutex_lock(&gpu_mtx_);
    const uint32_t prev = __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED);
    if (val > prev) {
        __atomic_store_n(&syncpoints_[sp], val, __ATOMIC_RELEASE);
    }
    const uint32_t cur = __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED);
    if (active_syncpt1_waiters_ > 0u) {
        for (uint32_t i = 0; i < 32u; ++i) {
            if (syncpt1_waiters_[i].active && syncpt1_waiters_[i].sp_id == sp && syncpt1_waiters_[i].target <= cur) {
                to_signal[sig_cnt++] = syncpt1_waiters_[i].event_handle;
                syncpt1_waiters_[i].active = false;
                if (active_syncpt1_waiters_ > 0u) --active_syncpt1_waiters_;
            }
        }
        pthread_cond_broadcast(&gpu_done_cv_);
    }
    pthread_mutex_unlock(&gpu_mtx_);
    MirrorSyncptValue(sp, cur);
    if (sync_trace::Active() && (cur > prev || sig_cnt > 0u)) {
        sync_wake_pending_.store(true, std::memory_order_relaxed);
        sync_trace::Record(
            sync_trace::Kind::ThreadWake, gpu_present_submitted_, 0ull,
            submit_seq_counter_, 0u, sig_cnt,
            sync_trace::PackSpScope(static_cast<uint8_t>(sp), 0u, 0u, 0u),
            cur, prev, sig_cnt > 0u ? to_signal[0] : syncpt_notify_ev_.load(std::memory_order_relaxed), 0u);
    }
    if (signal_event_fn_) {
        for (uint32_t i = 0; i < sig_cnt; ++i) {
            if (to_signal[i] != 0u) signal_event_fn_(signal_event_ctx_, to_signal[i]);
        }
    }
}

void IpcHle::DrainSlotReadbacks(uint32_t s, bool prof_log, double fence_ms,
                                bool drain_ssbos, bool concurrent_guest, bool priority_only,
                                bool allow_parallel) {
    cpu_trace::Span task(cpu_trace::Work::Retire, s);
    if (s >= 2u) return;
    const uint64_t seq = slot_timing_seq_[s];
    if (seq) timeline::Set(seq, timeline::GpuDrainBegin, platform::NowNs());
    if (recorder_ != nullptr) {
        recorder_->DrainCompletedSsboReadbacksForSlot(
            s, fastmem_base_,
            [](uint64_t gva, void* u) -> uint64_t {
                return static_cast<IpcHle*>(u)->TranslateGpuVaMapped(gva);
            },
            this,
            [](uint64_t gva, uint64_t* out_c, uint32_t wid, void* u) -> uint64_t {
                return static_cast<IpcHle*>(u)->TranslateGpuVaSpanTS(gva, out_c, wid);
            },
            prof_log, fence_ms, GuestNowNs(), drain_ssbos, concurrent_guest, priority_only,
            allow_parallel);
    }
    const uint32_t smode = ActiveSyncMode();
    const bool has_pending_ssbo = (recorder_ != nullptr &&
                                   (smode == 0u ? recorder_->HasPendingSsboReadbacks(s)
                                                : (smode == 1u ? recorder_->HasCpuVisibleSsboReadbacks(s) : false)));
    const bool has_pending_occ = (recorder_ != nullptr && recorder_->HasPendingOccQueries(s));
    if ((slot_has_dma_rb_[s] || has_pending_ssbo || has_pending_occ) && !drain_ssbos) {
        if (smode == 0u || slot_has_dma_rb_[s]) {
            // Hold readback fences (both GPU semaphores and channel syncpoints) until drain_ssbos==true
            // has actually landed this slot's GPU->CPU readback bytes in guest RAM.
            return;
        }
        // Per-syncpoint advancement: advance any channel syncpoint not gated on this slot's SSBO readbacks.
        uint32_t ready_sp[kGpuSyncptEnd]{};
        pthread_mutex_lock(&gpu_mtx_);
        for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
            if ((slot_rb_sp_mask_[s] & (1u << sp)) == 0u && slot_gpu_syncpt_[s][sp] > 0u) {
                ready_sp[sp] = slot_gpu_syncpt_[s][sp];
                slot_gpu_syncpt_[s][sp] = 0u;
            }
        }
        pthread_mutex_unlock(&gpu_mtx_);
        for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
            if (ready_sp[sp] > 0u) AdvanceCompletedGpuSyncpt(sp, ready_sp[sp]);
        }
        return;
    }
    const bool full_rb_ready = !priority_only || (recorder_ != nullptr && recorder_->PollSlotReadbacks(s));
    const bool occ_blocks_priority =
        (recorder_ != nullptr && recorder_->HasPendingOccQueries(s) &&
         !MidRbOccSatisfied(s, slot_has_dma_rb_[s]));
    if (priority_only &&
        ((!full_rb_ready && slot_has_dma_rb_[s]) ||
         occ_blocks_priority ||
         (recorder_ != nullptr && recorder_->HasExplicitCopyReadbacks(s)))) {
        return;
    }
    if (drain_ssbos) {
        uint64_t ts_start = 0ull;
        uint32_t ts_total_work = 0u;
        const uint64_t ts_end = AnchorSlotGpuTimestamps(s, GuestNowNs(), &ts_start, &ts_total_work);
        std::atomic_thread_fence(std::memory_order_release);
        pthread_mutex_lock(&gpu_mtx_);
        if (full_rb_ready) {
            slot_has_dma_rb_[s] = false;
        }
        slot_rb_sp_mask_[s] = 0u;
        slot_cpu_rb_woken_[s].store(true, std::memory_order_release);
        pthread_mutex_unlock(&gpu_mtx_);
        FlushSlotSemaphores(s, ts_start, ts_end, ts_total_work);
    }
    uint32_t sp_to_adv[kGpuSyncptEnd]{};
    pthread_mutex_lock(&gpu_mtx_);
    for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
        if (slot_gpu_syncpt_[s][sp] > 0u) {
            sp_to_adv[sp] = slot_gpu_syncpt_[s][sp];
            slot_gpu_syncpt_[s][sp] = 0u;
        }
    }
    pthread_mutex_unlock(&gpu_mtx_);
    uint32_t adv_mask = 0u;
    for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
        if (sp_to_adv[sp] > 0u) {
            AdvanceCompletedGpuSyncpt(sp, sp_to_adv[sp]);
            adv_mask |= (1u << sp);
        }
    }
    if (sync_trace::Active() && (adv_mask != 0u || drain_ssbos)) {
        sync_trace::Record(
            sync_trace::Kind::FenceObserved, seq, 0ull, submit_seq_counter_, s, adv_mask,
            sync_trace::PackSpScope(static_cast<uint8_t>(s),
                                    static_cast<uint8_t>((drain_ssbos ? 1u : 0u) | (priority_only ? 2u : 0u)),
                                    static_cast<uint8_t>(smode), 0u),
            adv_mask, 0u, 0u, 0u);
    }
    if (seq && (!priority_only || recorder_ == nullptr ||
                (!recorder_->HasPendingSsboReadbacks(s) && !recorder_->HasPendingOccQueries(s)))) {
        timeline::Set(seq, timeline::GpuDrainEnd, platform::NowNs());
        slot_timing_seq_[s] = 0;
    }
}

void IpcHle::PollCompletedSlotSyncpt() {
    if (recorder_ == nullptr) return;
    bool slot_has[2]{};
    bool slot_dma[2]{};
    bool can_drain_ssbo = false;
    bool parallel = false;
    bool any_slot_work = recorder_->HasPendingCopyReadbacks(0u) || recorder_->HasPendingCopyReadbacks(1u) ||
                         (syncpt_mem_armed_mask_.load(std::memory_order_relaxed) != 0u) ||
                         recorder_->HasPendingOccQueries(0u) || recorder_->HasPendingOccQueries(1u) ||
                         recorder_->HasPendingSsboReadbacks(0u) || recorder_->HasPendingSsboReadbacks(1u);
    pthread_mutex_lock(&gpu_mtx_);
    can_drain_ssbo = (frame_phase_ == FramePhase::Idle);
    parallel = can_drain_ssbo && HOT_PARAM(readback_parallel);
    slot_dma[0] = slot_has_dma_rb_[0];
    slot_dma[1] = slot_has_dma_rb_[1];
    if (active_syncpt1_waiters_ > 0u || !slot_pending_sems_[0].empty() || !slot_pending_sems_[1].empty()) {
        any_slot_work = true;
    }
    if (any_slot_work) {
        for (uint32_t s = 0u; s < 2u; ++s) {
            slot_has[s] = recorder_->HasPendingCopyReadbacks(s) || recorder_->HasPendingOccQueries(s) ||
                          recorder_->HasPendingSsboReadbacks(s) ||
                          !slot_pending_sems_[s].empty();
            for (uint32_t sp = kGpuSyncptBase; !slot_has[s] && sp < kGpuSyncptEnd; ++sp) {
                if (slot_gpu_syncpt_[s][sp] > 0u) slot_has[s] = true;
            }
        }
    }
    pthread_mutex_unlock(&gpu_mtx_);
    if (!any_slot_work) return;
    for (uint32_t s = 0u; s < 2u; ++s) {
        if (!slot_has[s]) continue;
        if (recorder_->PollSlotReadbacks(s)) {
            DrainSlotReadbacks(s, false, 0.0, /*drain_ssbos=*/can_drain_ssbo, /*concurrent_guest=*/true,
                               /*priority_only=*/false, /*allow_parallel=*/parallel);
        } else if (!slot_cpu_rb_woken_[s].load(std::memory_order_acquire) &&
                   !slot_dma[s] && !recorder_->HasExplicitCopyReadbacks(s) &&
                   recorder_->HasMidFrameCpuRb(s) && recorder_->CpuRbEventReady(s) &&
                   MidRbOccSatisfied(s, slot_dma[s])) {
            if (can_drain_ssbo) {
                recorder_->ClearCpuRbEventArmed(s);
                slot_cpu_rb_woken_[s].store(true, std::memory_order_release);
                DrainSlotReadbacks(s, false, 0.0, /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                   /*priority_only=*/true, /*allow_parallel=*/false);
            } else {
                slot_ready_pending_.store(true, std::memory_order_release);
            }
        }
    }
}

void IpcHle::AdvanceVi2ReleaseSyncpt(uint32_t val) {
    if (val == 0u) return;
    uint32_t to_signal[32]{};
    uint32_t sig_cnt = 0;
    pthread_mutex_lock(&vi2_pace_mtx_);
    const uint32_t prev = __atomic_load_n(&syncpoints_[kVi2ReleaseSyncpt], __ATOMIC_RELAXED);
    if (val > prev) {
        __atomic_store_n(&syncpoints_[kVi2ReleaseSyncpt], val, __ATOMIC_RELEASE);
    }
    const uint32_t cur = __atomic_load_n(&syncpoints_[kVi2ReleaseSyncpt], __ATOMIC_RELAXED);
    if (active_vi2_rel_waiters_ > 0u) {
        for (uint32_t i = 0; i < 32u; ++i) {
            if (vi2_rel_waiters_[i].active && vi2_rel_waiters_[i].target <= cur) {
                to_signal[sig_cnt++] = vi2_rel_waiters_[i].event_handle;
                vi2_rel_waiters_[i].active = false;
                if (active_vi2_rel_waiters_ > 0u) --active_vi2_rel_waiters_;
            }
        }
    }
    pthread_mutex_unlock(&vi2_pace_mtx_);
    if (cur > prev) {
        MirrorSyncptValue(kVi2ReleaseSyncpt, cur);
        pthread_mutex_lock(&vsync_mtx_);
        pthread_cond_broadcast(&vsync_cv_);
        pthread_mutex_unlock(&vsync_mtx_);
    }
    if (signal_event_fn_) {
        for (uint32_t i = 0; i < sig_cnt; ++i) {
            signal_event_fn_(signal_event_ctx_, to_signal[i]);
        }
    }
}

void IpcHle::WriteGpuSemaphore(uint64_t gpu_va, uint32_t payload, bool long_report,
                               gpu::ReleasePoint point, uint8_t producer_mask, int32_t channel_id) {
    // Record direct releases targeting a 2-page semaphore region's first page immediately at parse
    // time so an earlier queued second-page mirror cannot overwrite a direct CPU-polled fence word.
    const uint64_t mapped = TranslateGpuVaLockFree(gpu_va);
    const uint64_t eff_va = (mapped != 0ull) ? mapped : gpu_va;
    if (IsSemRegionFirstPage(eff_va)) {
        AddSemDirectWord(eff_va);
        if (long_report) {
            AddSemDirectWord(eff_va + 4ull);
            AddSemDirectWord(eff_va + 8ull);
            AddSemDirectWord(eff_va + 12ull);
        }
    }
    // Defer guest-RAM semaphore releases until guest-RAM snapshots (VBs/CBUFs/RO-SSBOs) complete in
    // RenderSealedFrame (or GpuThreadLoop idle fallback). Stage1 already updates its internal
    // sem_table_ immediately for cross-channel GPU-to-GPU acquires, so deferring prevents the guest
    // CPU from overwriting double-buffered UI/dynamic rings while Stage 2 is still reading Frame N.
    PendingGpuSem sem{};
    sem.gpu_va = gpu_va;
    sem.payload = payload;
    sem.long_report = long_report;
    sem.point = point;
    sem.producer_mask = producer_mask;
    const auto submission = stage1_ ? stage1_->CurrentSubmission()
                                     : gpu::Stage1FrontEnd::SubmissionStamp{submit_seq_counter_,
                                           cur_parse_pre_syncpt_, cur_parse_post_syncpt_, cur_parse_syncpt_id_};
    sem.syncpt_id = submission.syncpt;
    sem.channel_id = channel_id;
    sem.after_pass = (stage1_ != nullptr) ? static_cast<uint32_t>(stage1_->Passes().size()) : 0u;
    sem.after_compute = (stage1_ != nullptr) ? static_cast<uint32_t>(stage1_->Computes().size()) : 0u;
    pending_sems_.push_back(sem);
    if (sync_trace::Active()) {
        sync_trace::Record(
            sync_trace::Kind::SemParsed, gpu_present_submitted_ + 1ull, gpu_va,
            submission.seq, 0u, static_cast<uint32_t>(channel_id),
            sync_trace::PackSpScope(submission.syncpt,
                                    static_cast<uint8_t>((long_report ? 1u : 0u) | (static_cast<uint8_t>(point) << 1)),
                                    producer_mask, 0u),
            payload, submission.after, sem.after_pass, sem.after_compute);
    }
}

uint64_t IpcHle::GuestNowNs() const {
    return guest_clock_fn_ != nullptr ? guest_clock_fn_(guest_clock_ctx_) : platform::NowNs();
}

uint64_t IpcHle::GuestNowTicks() const {
    if (guest_tick_fn_ != nullptr) return guest_tick_fn_(guest_tick_ctx_);
    return static_cast<uint64_t>((static_cast<unsigned __int128>(GuestNowNs()) * 31'250'000ull) / 1'000'000'000ull);
}

uint64_t IpcHle::AnchorSlotGpuTimestamps(uint32_t slot, uint64_t t_end_ns,
                                          uint64_t* out_t_start, uint32_t* out_total_work) {
    if (out_t_start != nullptr) *out_t_start = 0ull;
    if (out_total_work != nullptr) *out_total_work = 0u;
    if (slot >= 2u) return 0ull;
    const uint64_t game_busy_ns = (recorder_ != nullptr) ? recorder_->SlotGameGpuBusyNs(slot) : 0ull;
    uint32_t total_work = 0u;
    uint64_t t_start = 0ull;
    uint64_t t_end = 0ull;
    pthread_mutex_lock(&gpu_mtx_);
    t_start = slot_ts_start_ns_[slot];
    t_end = slot_ts_end_ns_[slot];
    total_work = (slot_ts_total_work_[slot] > 0u)
                     ? slot_ts_total_work_[slot]
                     : (slot_total_passes_[slot] + slot_total_computes_[slot]);
    slot_ts_start_ns_[slot] = 0ull;
    slot_ts_end_ns_[slot] = 0ull;
    slot_ts_total_work_[slot] = 0u;
    slot_total_passes_[slot] = 0u;
    slot_total_computes_[slot] = 0u;
    bool has_deferred_long = false;
    for (const auto& sem : slot_pending_sems_[slot]) {
        if (sem.long_report) {
            has_deferred_long = true;
            break;
        }
    }
    if (!has_deferred_long) {
        pthread_mutex_unlock(&gpu_mtx_);
        return 0ull;
    }
    if (t_end == 0ull || t_end <= t_start) {
        uint64_t span = game_busy_ns / 4ull;
        const uint64_t min_span = std::max<uint64_t>(static_cast<uint64_t>(total_work) * 1000ull, 10'000ull);
        constexpr uint64_t kMaxSpanNs = 4'000'000ull;
        if (span < min_span) span = min_span;
        if (span > kMaxSpanNs) span = kMaxSpanNs;
        t_end = std::max<uint64_t>(t_end_ns, last_gpu_ts_end_ns_ + span + 1000ull);
        t_start = t_end - span;
        last_gpu_ts_end_ns_ = t_end;
    }
    pthread_mutex_unlock(&gpu_mtx_);
    if (out_t_start != nullptr) *out_t_start = t_start;
    if (out_total_work != nullptr) *out_total_work = total_work;
    return t_end;
}

void IpcHle::WriteGpuSemaphoreImmediate(uint64_t gpu_va, uint32_t payload, bool long_report,
                                        uint64_t override_ts_ns) {
    const uint64_t shim_base = (as_va_end_ > 0x10000000ull) ? (as_va_end_ - 0x10000000ull) : 0xBFF0000000ull;
    if (gpu_va >= shim_base && gpu_va < shim_base + static_cast<uint64_t>(kMaxSyncpoints) * 0x1000ull) {
        const uint32_t sp_id = static_cast<uint32_t>((gpu_va - shim_base) >> 12);
        if (!IsGpuSyncpt(sp_id) && sp_id != kVi2ReleaseSyncpt && sp_id < kMaxSyncpoints) {
            const uint32_t prev = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE);
            if (payload > prev) {
                __atomic_store_n(&syncpoints_[sp_id], payload, __ATOMIC_RELEASE);
                MirrorSyncptValue(sp_id, payload);
            }
        }
        return;
    }
    const uint64_t mapped_va = TranslateGpuVaLockFree(gpu_va);
    const uint64_t cpu_va = (mapped_va != 0ull) ? mapped_va : gpu_va;
    if (cpu_va < 0x8000000ull || cpu_va >= 0x4000000000ull) return;
    auto write_at = [&](uint64_t va) {
        if (long_report) {
            const uint64_t ts_ns = (override_ts_ns != 0ull) ? override_ts_ns : GuestNowNs();
            const uint64_t pay64 = static_cast<uint64_t>(payload);
            if ((va & 7ull) == 0ull) {
                std::memcpy(fastmem_base_ + va + 8ull, &ts_ns, 8);
                __atomic_store_n(reinterpret_cast<uint64_t*>(fastmem_base_ + va), pay64, __ATOMIC_RELEASE);
            } else {
                const uint64_t rep[2] = {pay64, ts_ns};
                std::memcpy(fastmem_base_ + va, rep, 16);
            }
        } else if ((va & 3ull) == 0ull) {
            __atomic_store_n(reinterpret_cast<uint32_t*>(fastmem_base_ + va), payload, __ATOMIC_RELEASE);
        } else {
            std::memcpy(fastmem_base_ + va, &payload, 4);
        }
    };
    write_at(cpu_va);
    // Switch 2 2-page semaphore mirror: GPU writes page+0x1000, GPU acquires read page+0x0000.
    // Never overwrite first-page words that receive direct releases of their own counter (e.g.
    // queue fences polled by CPU waits), or a faster second-page counter completes waits early.
    if (IsSemRegionFirstPage(cpu_va)) {
        AddSemDirectWord(cpu_va);
        if (long_report) {
            AddSemDirectWord(cpu_va + 4ull);
            AddSemDirectWord(cpu_va + 8ull);
            AddSemDirectWord(cpu_va + 12ull);
        }
    } else if (IsSemRegionSecondPage(cpu_va)) {
        const uint64_t mirror_va = cpu_va - 0x1000ull;
        if (!IsSemDirectWord(mirror_va)) {
            write_at(mirror_va);
        }
    }
    if (gpfifo_submits_ <= 10) {
        platform::Log("gpu: semaphore release gpu=0x%llx cpu=0x%llx payload=0x%x long=%d",
                      static_cast<unsigned long long>(gpu_va), static_cast<unsigned long long>(cpu_va),
                      payload, long_report ? 1 : 0);
    }
}

void IpcHle::FlushPendingSemaphores() {
    if (!pending_sems_.empty()) {
        for (const auto& s : pending_sems_) {
            WriteGpuSemaphoreImmediate(s.gpu_va, s.payload, s.long_report);
        }
        pending_sems_.clear();
    }
}

bool IpcHle::HasSlotPendingSems(uint32_t s) {
    if (s >= 2u) return false;
    pthread_mutex_lock(&gpu_mtx_);
    const bool has = !slot_pending_sems_[s].empty();
    pthread_mutex_unlock(&gpu_mtx_);
    return has;
}

void IpcHle::FlushSlotSemaphores(uint32_t s, uint64_t override_ts_start_ns,
                                 uint64_t override_ts_end_ns, uint32_t total_work) {
    if (s >= 2u) return;
    std::vector<PendingGpuSem> local;
    pthread_mutex_lock(&gpu_mtx_);
    local.swap(slot_pending_sems_[s]);
    pthread_mutex_unlock(&gpu_mtx_);
    for (const auto& sem : local) {
        uint64_t sem_ts = override_ts_end_ns;
        if (sem.long_report && sem.payload == 0u &&
            override_ts_end_ns > override_ts_start_ns && total_work > 0u) {
            double frac = static_cast<double>(sem.after_pass + sem.after_compute) /
                          static_cast<double>(total_work);
            if (frac < 0.0) frac = 0.0;
            if (frac > 1.0) frac = 1.0;
            sem_ts = override_ts_start_ns +
                     static_cast<uint64_t>(static_cast<double>(override_ts_end_ns - override_ts_start_ns) * frac);
        }
        WriteGpuSemaphoreImmediate(sem.gpu_va, sem.payload, sem.long_report, sem_ts);
    }
}

void IpcHle::ExecuteGpfifoEntry(uint64_t gpu_va, uint32_t num_words) {
    const uint64_t cpu_va = TranslateGpuVa(gpu_va);
    if (cpu_va < 0x100000ull || cpu_va >= 0x4000000000ull || num_words > 0x1FFFFFu) return;
    ExecuteGpfifoWords(reinterpret_cast<const uint32_t*>(fastmem_base_ + cpu_va), num_words, gpu_va);
}

void IpcHle::ExecuteGpfifoWords(const uint32_t* w, uint32_t num_words, uint64_t base_gpu_va, uint32_t next_hdr) {
    if (!w || num_words == 0) return;
    if (stage1_ != nullptr) {
        stage1_->ProcessPushbuffer(w, num_words, base_gpu_va, next_hdr);
        return;
    }
    uint64_t pull_sem_addr = 0;
    uint32_t pull_sem_payload = 0;
    uint64_t amp_sem_addr = 0;
    uint64_t amp_sem_payload = 0;
    bool wfi_pending = false;
    uint64_t m3d_sem_addr = 0;
    uint32_t m3d_sem_payload = 0;
    auto reduce_sem32 = [](uint32_t op, bool is_signed, uint32_t cur, uint32_t pay) -> uint32_t {
        switch (op & 7u) {
        case 0u: return cur + pay;
        case 1u: return is_signed
                            ? static_cast<uint32_t>(std::min(static_cast<int32_t>(cur), static_cast<int32_t>(pay)))
                            : std::min(cur, pay);
        case 2u: return is_signed
                            ? static_cast<uint32_t>(std::max(static_cast<int32_t>(cur), static_cast<int32_t>(pay)))
                            : std::max(cur, pay);
        case 3u: return (cur >= pay) ? 0u : (cur + 1u);
        case 4u: return (cur == 0u || cur > pay) ? pay : (cur - 1u);
        case 5u: return cur & pay;
        case 6u: return cur | pay;
        default: return cur ^ pay;
        }
    };
    auto reduce_sem64 = [](uint32_t op, bool is_signed, uint64_t cur, uint64_t pay) -> uint64_t {
        switch (op & 7u) {
        case 0u: return cur + pay;
        case 1u: return is_signed
                            ? static_cast<uint64_t>(std::min(static_cast<int64_t>(cur), static_cast<int64_t>(pay)))
                            : std::min(cur, pay);
        case 2u: return is_signed
                            ? static_cast<uint64_t>(std::max(static_cast<int64_t>(cur), static_cast<int64_t>(pay)))
                            : std::max(cur, pay);
        case 3u: return (cur >= pay) ? 0ull : (cur + 1ull);
        case 4u: return (cur == 0ull || cur > pay) ? pay : (cur - 1ull);
        case 5u: return cur & pay;
        case 6u: return cur | pay;
        default: return cur ^ pay;
        }
    };
    static constexpr uint8_t kHostRedMap[8] = {1u, 2u, 7u, 5u, 6u, 0u, 3u, 4u};
    auto read_sem_u32 = [&](uint64_t gva) -> uint32_t {
        const uint64_t mapped = TranslateGpuVaLockFree(gva);
        const uint64_t cva = (mapped != 0ull) ? mapped : gva;
        if (cva < 0x8000000ull || cva + 4ull > 0x4000000000ull) return 0u;
        uint32_t v = 0u;
        std::memcpy(&v, fastmem_base_ + cva, 4);
        return v;
    };
    auto write_sem64 = [&](uint64_t gva, uint64_t pay64, bool long_rep, gpu::ReleasePoint pt) {
        const uint32_t lo = static_cast<uint32_t>(pay64 & 0xFFFFFFFFull);
        const uint32_t hi = static_cast<uint32_t>(pay64 >> 32);
        if (long_rep) {
            WriteGpuSemaphore(gva, lo, true, pt);
            WriteGpuSemaphore(gva + 4ull, hi, false, pt);
        } else {
            WriteGpuSemaphore(gva + 4ull, hi, false, pt);
            WriteGpuSemaphore(gva, lo, false, pt);
        }
    };
    uint32_t i = 0;
    while (i < num_words) {
        const uint32_t hdr = w[i++];
        if (hdr == 0) continue;
        const uint32_t mode = (hdr >> 29) & 7u;
        const uint32_t subch = (hdr >> 13) & 7u;
        uint32_t method = hdr & 0x1FFFu;
        uint32_t count = (hdr >> 16) & 0x1FFFu;
        auto exec_method = [&](uint32_t m, uint32_t arg) {
            if (m == 0x0u && subch < 8u) { // SetObject
                subch_class_[subch] = arg & 0xFFFFu;
                return;
            }
            if (m == 0x4u) pull_sem_addr = (pull_sem_addr & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg & 0x1FFFFFFu) << 32);
            else if (m == 0x5u) pull_sem_addr = (pull_sem_addr & 0xFFFFFFFF00000000ull) | arg;
            else if (m == 0x6u) pull_sem_payload = arg;
            else if (m == 0x7u) { // Puller SemaphoreOperation
                const uint32_t op = arg & 0x1Fu;
                const auto pt = ((arg >> 20) & 1u) != 0u
                                    ? gpu::ReleasePoint::InputsConsumed
                                    : gpu::ReleasePoint::Completion;
                const bool long_rep = ((arg >> 24) & 1u) == 0u;
                if (op == 2u) { // Release (bit 24 == 0 -> 16B report, bit 24 == 1 -> 4B short release)
                    wfi_pending = false;
                    WriteGpuSemaphore(pull_sem_addr, pull_sem_payload, long_rep, pt);
                } else if (op == 0x10u) {
                    const uint32_t rop = kHostRedMap[(arg >> 27) & 7u];
                    const bool is_signed = ((arg >> 31) & 1u) == 0u;
                    wfi_pending = false;
                    WriteGpuSemaphore(pull_sem_addr,
                                      reduce_sem32(rop, is_signed, read_sem_u32(pull_sem_addr), pull_sem_payload),
                                      long_rep, pt);
                }
            } else if (m == 0x1Eu) {
                wfi_pending = true;
            } else if (m == 0x17u) {
                amp_sem_addr = (amp_sem_addr & ~0xFFFFFFFFull) | (arg & ~3u);
            } else if (m == 0x18u) {
                amp_sem_addr = (amp_sem_addr & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg & 0x1FFFFFFu) << 32);
            } else if (m == 0x19u) {
                amp_sem_payload = (amp_sem_payload & ~0xFFFFFFFFull) | arg;
            } else if (m == 0x1Au) {
                amp_sem_payload = (amp_sem_payload & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg) << 32);
            } else if (m == 0x1Bu) { // Legacy Maxwell SemaphoreRelease vs Ampere SEM_EXECUTE
                const bool is_maxwell = subch_class_[0] != 0u && (subch_class_[0] & 0xFFu) == 0x97u &&
                                        (subch_class_[0] >> 8) < 0xC5u;
                if (is_maxwell) {
                    WriteGpuSemaphore(pull_sem_addr, arg, false);
                } else {
                    const uint32_t op = arg & 7u;
                    const bool is_64b = ((arg >> 24) & 1u) != 0u;
                    const bool long_rep = ((arg >> 25) & 1u) != 0u;
                    const bool wfi_en = ((arg >> 20) & 1u) != 0u || wfi_pending;
                    const auto pt = wfi_en ? gpu::ReleasePoint::Completion : gpu::ReleasePoint::InputsConsumed;
                    if (op == 1u) {
                        wfi_pending = false;
                        if (is_64b) write_sem64(amp_sem_addr, amp_sem_payload, long_rep, pt);
                        else WriteGpuSemaphore(amp_sem_addr, static_cast<uint32_t>(amp_sem_payload), long_rep, pt);
                    } else if (op == 6u) {
                        const uint32_t rop = kHostRedMap[(arg >> 27) & 7u];
                        const bool is_signed = ((arg >> 31) & 1u) == 0u;
                        wfi_pending = false;
                        if (is_64b) {
                            const uint64_t cur64 =
                                (static_cast<uint64_t>(read_sem_u32(amp_sem_addr + 4ull)) << 32) |
                                read_sem_u32(amp_sem_addr);
                            write_sem64(amp_sem_addr, reduce_sem64(rop, is_signed, cur64, amp_sem_payload), long_rep, pt);
                        } else {
                            WriteGpuSemaphore(amp_sem_addr,
                                              reduce_sem32(rop, is_signed, read_sem_u32(amp_sem_addr),
                                                           static_cast<uint32_t>(amp_sem_payload)),
                                              long_rep, pt);
                        }
                    }
                }
            } else if (subch < 8u && ((subch_class_[subch] & 0xFFu) == 0xB5u || subch == 4u)) {
                // AMPERE_DMA_COPY_B / MAXWELL_DMA_COPY_A
                if (m == 0x90u) dma_sem_addr_ = (dma_sem_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg & 0x1FFFFFFu) << 32);
                else if (m == 0x91u) dma_sem_addr_ = (dma_sem_addr_ & 0xFFFFFFFF00000000ull) | arg;
                else if (m == 0x92u) dma_sem_payload_ = arg;
                else if (m == 0x100u) dma_src_addr_ = (dma_src_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg) << 32);
                else if (m == 0x101u) dma_src_addr_ = (dma_src_addr_ & 0xFFFFFFFF00000000ull) | arg;
                else if (m == 0x102u) dma_dst_addr_ = (dma_dst_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg) << 32);
                else if (m == 0x103u) dma_dst_addr_ = (dma_dst_addr_ & 0xFFFFFFFF00000000ull) | arg;
                else if (m == 0x104u) dma_pitch_in_ = arg;
                else if (m == 0x105u) dma_pitch_out_ = arg;
                else if (m == 0x106u) dma_line_len_ = arg;
                else if (m == 0x107u) dma_line_count_ = arg;
                else if (m == 0xC0u) { // LaunchDMA
                    const uint32_t xfer = arg & 3u;
                    const uint32_t sem_type = (arg >> 3) & 3u;
                    const bool src_pitch = ((arg >> 7) & 1u) != 0;
                    const bool dst_pitch = ((arg >> 8) & 1u) != 0;
                    const bool multi_line = ((arg >> 9) & 1u) != 0;
                    const bool remap = ((arg >> 10) & 1u) != 0;
                    if (xfer != 0u && !remap && (src_pitch || !multi_line) && (dst_pitch || !multi_line) && dma_line_len_ > 0) {
                        const uint64_t src_cpu = TranslateGpuVa(dma_src_addr_);
                        const uint64_t dst_cpu = TranslateGpuVa(dma_dst_addr_);
                        if (src_cpu >= 0x100000ull && src_cpu < 0x3F00000000ull &&
                            dst_cpu >= 0x100000ull && dst_cpu < 0x3F00000000ull) {
                            const uint32_t lines = multi_line && dma_line_count_ > 0 ? dma_line_count_ : 1u;
                            if (lines == 1u) {
                                if (dma_line_len_ <= 64u * 1024u * 1024u) {
                                    std::memcpy(fastmem_base_ + dst_cpu, fastmem_base_ + src_cpu, dma_line_len_);
                                    ++dma_copies_executed_;
                                }
                            } else if (dma_line_len_ <= 16u * 1024u * 1024u && lines <= 16384u) {
                                for (uint32_t ly = 0; ly < lines; ++ly) {
                                    const uint64_t s = src_cpu + static_cast<uint64_t>(ly) * dma_pitch_in_;
                                    const uint64_t d = dst_cpu + static_cast<uint64_t>(ly) * dma_pitch_out_;
                                    std::memcpy(fastmem_base_ + d, fastmem_base_ + s, dma_line_len_);
                                }
                                ++dma_copies_executed_;
                            }
                        }
                    }
                    if (sem_type == 1u || sem_type == 2u) {
                        uint32_t pay = dma_sem_payload_;
                        if ((arg & (1u << 19)) != 0u) {
                            const uint32_t dma_red = (arg >> 14) & 0xFu;
                            const bool is_signed = ((arg >> 18) & 1u) == 0u;
                            if (dma_red <= 7u) {
                                pay = reduce_sem32(kHostRedMap[dma_red], is_signed, read_sem_u32(dma_sem_addr_), pay);
                            }
                        }
                        wfi_pending = false;
                        WriteGpuSemaphore(dma_sem_addr_, pay, sem_type == 2u);
                    }
                }
            } else if (m == 0x60u) {
                i2m_line_len_ = arg;
            } else if (m == 0x61u) {
                i2m_line_count_ = arg;
            } else if (m == 0x62u) {
                i2m_dst_addr_ = (i2m_dst_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg) << 32);
            } else if (m == 0x63u) {
                i2m_dst_addr_ = (i2m_dst_addr_ & 0xFFFFFFFF00000000ull) | arg;
            } else if (m == 0x64u) {
                i2m_dst_pitch_ = arg;
            } else if (m == 0x6Cu) { // Upload Exec
                i2m_linear_ = (arg & 1u) != 0;
                i2m_offset_ = 0;
                i2m_active_ = i2m_linear_ && i2m_line_len_ > 0 && i2m_line_len_ <= 16u * 1024u * 1024u;
                if (i2m_active_) ++i2m_uploads_executed_;
            } else if (m == 0x6Du) { // Upload Data
                if (i2m_active_) {
                    const uint32_t lines = i2m_line_count_ > 0 ? i2m_line_count_ : 1u;
                    const uint32_t total = i2m_line_len_ * lines;
                    if (i2m_offset_ < total) {
                        const uint64_t dst_cpu = TranslateGpuVa(i2m_dst_addr_ + i2m_offset_);
                        if (dst_cpu >= 0x100000ull && dst_cpu < 0x3F00000000ull) {
                            const uint32_t rem = total - i2m_offset_;
                            const uint32_t take = rem < 4u ? rem : 4u;
                            std::memcpy(fastmem_base_ + dst_cpu, &arg, take);
                        }
                        i2m_offset_ += 4u;
                    }
                }
            } else if (m == 0x06C0u) m3d_sem_addr = (m3d_sem_addr & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg & 0x1FFFFFFu) << 32);
            else if (m == 0x06C1u) m3d_sem_addr = (m3d_sem_addr & 0xFFFFFFFF00000000ull) | arg;
            else if (m == 0x06C2u) m3d_sem_payload = arg;
            else if (m == 0x06C3u) { // Maxwell3D / Compute ReportSemaphore
                const uint32_t op = arg & 3u;
                const uint32_t rpt = (arg >> 23) & 0x1Fu;
                const uint32_t cls = (subch < 8u) ? subch_class_[subch] : 0u;
                const bool is_3d = (cls != 0u) ? ((cls & 0xFFu) == 0x97u) : (subch == 0u);
                if (op == 0u || (op == 2u && (!is_3d || rpt == 0u))) {
                    const bool long_rep = ((arg >> 28) & 1u) == 0u;
                    uint32_t pay = m3d_sem_payload;
                    if ((arg & (1u << 3)) != 0u) {
                        const uint32_t rop = (arg >> 9) & 7u;
                        const bool is_signed = ((arg >> 17) & 3u) == 1u;
                        pay = reduce_sem32(rop, is_signed, read_sem_u32(m3d_sem_addr), pay);
                    }
                    wfi_pending = false;
                    WriteGpuSemaphore(m3d_sem_addr, pay, long_rep);
                }
            }
        };
        if ((subch == 0u || subch == 1u) && method >= 0x70u) {
            if (mode != 4u) {
                const uint32_t rem = num_words - i;
                i += (count < rem) ? count : rem;
            }
            continue;
        }
        if (mode == 4u) { // Inline
            exec_method(method, count);
            continue;
        }
        for (uint32_t k = 0; k < count && i < num_words; ++k) {
            const uint32_t arg = w[i++];
            exec_method(method, arg);
            if (mode == 1u) ++method;
            else if (mode == 5u && k == 0) ++method;
        }
    }
}

void IpcHle::PumpAudSmxStreams(uint32_t stereo_frames) {
    if (!fastmem_base_) return;
    if (pthread_mutex_trylock(&audsmx_mtx_) != 0) return;
    if (audsmx_streams_.empty()) {
        pthread_mutex_unlock(&audsmx_mtx_);
        return;
    }
    constexpr uint64_t kReadOff = 0x44u;
    constexpr uint64_t kWriteOff = 0x1004u;
    constexpr uint64_t kPayloadOff = 0x1040u;
    constexpr uint32_t kMaxBlockFrames = 1024u;
    const bool audren_active = (audren_event_handle_.load(std::memory_order_acquire) != 0u);
    uint32_t want_frames = (stereo_frames > 0u) ? stereo_frames : 256u;
    if (!audren_active && audio_out_.BufferedFrames() < 512u) {
        // Maintain a ~10-16 ms (512-768 frame) ring cushion above the 256-frame PS5 grain so
        // audsmx:u never inserts 16-sample zero-gaps or drifts below 48 kHz real-time.
        want_frames = want_frames * 2u;
    }
    if (want_frames > kMaxBlockFrames) want_frames = kMaxBlockFrames;
    uint32_t sig_evs[32]{};
    uint32_t sig_cnt = 0;
    auto push_sig = [&](uint32_t ev) {
        if (ev != 0u && sig_cnt < 32u) sig_evs[sig_cnt++] = ev;
    };
    int16_t direct_stereo[kMaxBlockFrames * 2u]{};
    uint32_t direct_frames = 0;

    for (auto& kv : audsmx_streams_) {
        auto& s = *kv.second;
        if (!s.open || s.faulted || s.slots == 0u || s.buffer == 0u) continue;
        ++s.ticks;
        auto* rptr = reinterpret_cast<uint32_t*>(fastmem_base_ + s.buffer + kReadOff);
        auto* wptr = reinterpret_cast<uint32_t*>(fastmem_base_ + s.buffer + kWriteOff);
        uint32_t r = __atomic_load_n(rptr, __ATOMIC_ACQUIRE);
        uint32_t w = __atomic_load_n(wptr, __ATOMIC_ACQUIRE);
        if ((s.input_stream ? w : r) != s.consumer || r >= s.slots || w >= s.slots) {
            s.faulted = true;
            s.engaged = false;
            push_sig(s.state_event);
            continue;
        }
        uint32_t filled = static_cast<uint32_t>((static_cast<uint64_t>(w) + s.slots - r) % s.slots);
        if (!s.engaged) {
            const uint32_t avail = s.input_stream ? filled : (s.slots - 1u - filled);
            if (s.data_mode == 2u && avail >= static_cast<uint32_t>(s.threshold)) push_sig(s.data_event);
            continue;
        }
        if (s.input_stream) {
            const uint32_t avail = std::min(s.slots - 1u - filled, want_frames);
            if (avail > 0u) {
                const uint32_t first = std::min(avail, s.slots - w);
                const uint32_t second = avail - first;
                std::memset(fastmem_base_ + s.buffer + kPayloadOff + static_cast<uint64_t>(w) * s.frame_bytes,
                            0, static_cast<size_t>(first) * s.frame_bytes);
                if (second > 0u) {
                    std::memset(fastmem_base_ + s.buffer + kPayloadOff,
                                0, static_cast<size_t>(second) * s.frame_bytes);
                }
                const uint32_t next = (w + avail) % s.slots;
                if (__atomic_compare_exchange_n(wptr, &w, next, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    s.consumer = next;
                    s.copied_frames += avail;
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), s.buffer + kWriteOff, 4u);
                    filled = static_cast<uint32_t>((static_cast<uint64_t>(next) + s.slots - r) % s.slots);
                }
            }
            if (s.data_mode == 2u && filled >= static_cast<uint32_t>(s.threshold)) push_sig(s.data_event);
            continue;
        }
        // Output stream: consume exact host AudioOut grain size (plus low-water cushion) so
        // 48 kHz audsmx:u streams match PS5 256-frame grains with zero underruns.
        const uint32_t taken = std::min(filled, want_frames);
        if (taken > 0u) {
            int16_t pcm_lr[kMaxBlockFrames * 2u]{};
            const uint8_t* payload = fastmem_base_ + s.buffer + kPayloadOff;
            const float gain = s.gain;
            for (uint32_t f = 0; f < taken; ++f) {
                const uint32_t idx = (r + f) % s.slots;
                const uint8_t* src = payload + static_cast<uint64_t>(idx) * s.frame_bytes;
                float chv[6]{};
                for (uint32_t c = 0; c < s.channels && c < 6u; ++c) {
                    if (s.sample_type == 2u) {
                        int16_t v = 0;
                        std::memcpy(&v, src + c * 2u, 2u);
                        chv[c] = static_cast<float>(v) / 32768.0f;
                    } else {
                        float v = 0.0f;
                        std::memcpy(&v, src + c * 4u, 4u);
                        chv[c] = std::isfinite(v) ? v : 0.0f;
                    }
                }
                float l = chv[0];
                float rv = (s.channels > 1u) ? chv[1] : chv[0];
                if (s.channels == 6u) {
                    l += 0.70710678f * chv[2] + 0.5f * chv[4];
                    rv += 0.70710678f * chv[2] + 0.5f * chv[5];
                }
                const int32_t ls = static_cast<int32_t>(std::clamp(l * gain, -1.0f, 1.0f) * 32767.0f);
                const int32_t rs = static_cast<int32_t>(std::clamp(rv * gain, -1.0f, 1.0f) * 32767.0f);
                pcm_lr[f * 2u] = static_cast<int16_t>(std::clamp(ls, -32768, 32767));
                pcm_lr[f * 2u + 1u] = static_cast<int16_t>(std::clamp(rs, -32768, 32767));
            }
            const uint32_t next = (r + taken) % s.slots;
            if (!__atomic_compare_exchange_n(rptr, &r, next, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                s.faulted = true;
                s.engaged = false;
                push_sig(s.state_event);
                continue;
            }
            s.consumer = next;
            s.copied_frames += taken;
            cpu::MarkGuestDirtyPages(ActiveDirtyPages(), s.buffer + kReadOff, 4u);
            filled = static_cast<uint32_t>((static_cast<uint64_t>(w) + s.slots - next) % s.slots);
            if (audren_active) {
                for (uint32_t f = 0; f < taken; ++f) {
                    if (audsmx_mix_cnt_ >= kAudSmxMixFrames) {
                        audsmx_mix_r_ = (audsmx_mix_r_ + 1u) & (kAudSmxMixFrames - 1u);
                        --audsmx_mix_cnt_;
                    }
                    const size_t wp = audsmx_mix_w_;
                    audsmx_mix_ring_[wp * 2u] = pcm_lr[f * 2u];
                    audsmx_mix_ring_[wp * 2u + 1u] = pcm_lr[f * 2u + 1u];
                    audsmx_mix_w_ = (wp + 1u) & (kAudSmxMixFrames - 1u);
                    ++audsmx_mix_cnt_;
                }
            } else {
                for (uint32_t f = 0; f < taken; ++f) {
                    const int32_t l = static_cast<int32_t>(direct_stereo[f * 2u]) + static_cast<int32_t>(pcm_lr[f * 2u]);
                    const int32_t rv = static_cast<int32_t>(direct_stereo[f * 2u + 1u]) + static_cast<int32_t>(pcm_lr[f * 2u + 1u]);
                    direct_stereo[f * 2u] = static_cast<int16_t>(std::clamp(l, -32768, 32767));
                    direct_stereo[f * 2u + 1u] = static_cast<int16_t>(std::clamp(rv, -32768, 32767));
                }
                if (taken > direct_frames) direct_frames = taken;
            }
        }
        const uint32_t avail = s.slots - 1u - filled;
        if (s.data_mode == 2u && avail >= static_cast<uint32_t>(s.threshold)) push_sig(s.data_event);
    }
    pthread_mutex_unlock(&audsmx_mtx_);
    if (!audren_active && direct_frames > 0u) {
        audio_out_.PushStereoS16(direct_stereo, direct_frames);
    }
    if (signal_event_fn_) {
        for (uint32_t i = 0; i < sig_cnt; ++i) {
            signal_event_fn_(signal_event_ctx_, sig_evs[i]);
        }
    }
}

void IpcHle::TickVsync() {
    if (dbg_state_ != nullptr && dbg_state_->req_quit.exchange(false, std::memory_order_acq_rel)) {
        platform::Log("hid: orderly session exit requested via debug server");
        quit_requested_ns_ = platform::NowNs();
        quit_resignaled_ = false;
        SignalStop();
        if (on_exit_requested_) {
            on_exit_requested_(on_exit_ctx_);
        }
        return;
    }
    if (quit_requested_ns_ != 0ull) {
        const uint64_t elapsed = platform::NowNs() - quit_requested_ns_;
        if (!quit_resignaled_ && elapsed >= 250'000'000ull) {
            quit_resignaled_ = true;
            SignalStop();
            if (on_exit_requested_) {
                on_exit_requested_(on_exit_ctx_);
            }
        }
#ifndef MARIACHII_HOST_BUILD
        if (elapsed >= 1'500'000'000ull) {
            platform::Log("hid: quit watchdog: session still alive after 1.5s; forcing clean exit");
            _exit(0);
        }
#endif
    }
    const uint64_t cur_vt = vsync_ticks_.fetch_add(1, std::memory_order_acq_rel) + 1ull;
    uint32_t events[48]{};
    uint32_t count = 0;
    uint32_t due_rel = 0;
    {
        pthread_mutex_lock(&vi2_pace_mtx_);
        while (!vi2_pending_flips_.empty() && vi2_pending_flips_.front().target_vt <= cur_vt) {
            const auto f = vi2_pending_flips_.front();
            vi2_pending_flips_.pop_front();
            if (f.rel_val > due_rel) due_rel = f.rel_val;
        }
        if (due_rel != 0u) {
            const uint32_t prev = __atomic_load_n(&syncpoints_[kVi2ReleaseSyncpt], __ATOMIC_RELAXED);
            if (due_rel > prev) {
                __atomic_store_n(&syncpoints_[kVi2ReleaseSyncpt], due_rel, __ATOMIC_RELEASE);
            }
            const uint32_t cur_rel = __atomic_load_n(&syncpoints_[kVi2ReleaseSyncpt], __ATOMIC_RELAXED);
            if (active_vi2_rel_waiters_ > 0u) {
                for (uint32_t i = 0; i < 32u && count < 48u; ++i) {
                    if (vi2_rel_waiters_[i].active && vi2_rel_waiters_[i].target <= cur_rel) {
                        events[count++] = vi2_rel_waiters_[i].event_handle;
                        vi2_rel_waiters_[i].active = false;
                        if (active_vi2_rel_waiters_ > 0u) --active_vi2_rel_waiters_;
                    }
                }
            }
        }
        pthread_mutex_unlock(&vi2_pace_mtx_);
    }
    pthread_mutex_lock(&vsync_mtx_);
    pthread_cond_broadcast(&vsync_cv_);
    pthread_mutex_unlock(&vsync_mtx_);
    if (due_rel != 0u) {
        MirrorSyncptValue(kVi2ReleaseSyncpt, __atomic_load_n(&syncpoints_[kVi2ReleaseSyncpt], __ATOMIC_ACQUIRE));
    }
    // Fully lock-free read of VSync events and HID shmem VA so realtime ticker_thread
    // NEVER blocks on ipc_mtx_ during any guest IPC.
    const uint32_t mask = nx2_vi2_vsync_mask_.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < 16; ++i) {
        if ((mask & (1u << i)) != 0u && count < 48u) {
            const uint32_t ev = nx2_vi2_events_[i].load(std::memory_order_acquire);
            if (ev != 0u) events[count++] = ev;
        }
    }
    const uint32_t aev = audren_event_handle_.load(std::memory_order_acquire);
    if (aev != 0u && !audio_out_.IsRunning() && count < 48u) {
        events[count++] = aev;
    }
    if (!audio_out_.IsRunning()) {
        PumpAudSmxStreams();
    }
    {
        pthread_mutex_lock(&vdec_sessions_mtx_);
        for (const auto& kv : vdec_sessions_) {
            if (!kv.second || count >= 48u) break;
            const uint32_t vev = kv.second->event_handle.load(std::memory_order_acquire);
            if (vev != 0u && kv.second->engine.HasInputRoom()) {
                events[count++] = vev;
            }
        }
        pthread_mutex_unlock(&vdec_sessions_mtx_);
    }
    const uint32_t sv_ev = vi_vsync_ev_.load(std::memory_order_acquire);
    if (sv_ev != 0u && count < 48u) {
        events[count++] = sv_ev;
    }
    const uint64_t hid_va = hid_shmem_va_.load(std::memory_order_acquire);

    if (signal_event_fn_) {
        for (uint32_t i = 0; i < count; ++i) {
            signal_event_fn_(signal_event_ctx_, events[i]);
        }
    }
    // req_quit is serviced immediately at the top of TickVsync() before any lock acquisition.
    if (dbg_state_ != nullptr &&
        dbg_state_->req_return_to_menu.exchange(0u, std::memory_order_acq_rel) != 0u) {
        if (!exit_to_menu_requested_.exchange(true, std::memory_order_acq_rel)) {
            platform::Log("hid: return_to_menu requested via debug server");
            if (on_exit_requested_) {
                on_exit_requested_(on_exit_ctx_);
            }
        }
    }
    if (dbg_state_ != nullptr &&
        dbg_state_->req_soft_restart.exchange(false, std::memory_order_acq_rel)) {
        if (!soft_restart_requested_.exchange(true, std::memory_order_acq_rel)) {
            platform::Log("hid: hot_soft_restart requested via debug server");
            if (on_exit_requested_) {
                on_exit_requested_(on_exit_ctx_);
            }
        }
    }
    if (hid_va != 0) {
        UpdateHidSharedMemory(hid_va);
    } else {
        // Still detect quit-to-menu shortcut before the game initializes HID (e.g. early boot/loading).
        const uint32_t btns = PollDualSenseButtons();
        CheckQuitHotkey(btns);
    }
#ifndef MARIACHII_HOST_BUILD
    // Normal frames already composite the keyboard. Only wake an idle producer
    // if the applet has stopped guest presentation, including one clear on exit.
    if ((keyboard_.Visible() || keyboard_tick_active_) && pthread_mutex_trylock(&gpu_mtx_) == 0) {
        keyboard_tick_active_ = keyboard_.Visible();
        if (!gpu_stop_ && recorder_ && platform::NowNs() >= keyboard_idle_after_) {
            keyboard_redraw_ = true;
            pthread_cond_signal(&gpu_cv_);
        }
        pthread_mutex_unlock(&gpu_mtx_);
    }
#endif
    PollSyncptMemory(true, -1);
}

void IpcHle::LogServiceCounts() const {
    platform::Log("ipc: counts sm=%llu hid=%llu nv=%llu fsp=%llu am=%llu gsv=%llu gpu=%llu vi2=%llu syncpt=%llu acc=%llu aud=%llu audout=%llu gen=%llu | dma_cp=%llu i2m=%llu",
                  static_cast<unsigned long long>(svc_counts_[1]),
                  static_cast<unsigned long long>(svc_counts_[3]),
                  static_cast<unsigned long long>(svc_counts_[4]),
                  static_cast<unsigned long long>(svc_counts_[5]),
                  static_cast<unsigned long long>(svc_counts_[6]),
                  static_cast<unsigned long long>(svc_counts_[15]),
                  static_cast<unsigned long long>(svc_counts_[16]),
                  static_cast<unsigned long long>(svc_counts_[17]),
                  static_cast<unsigned long long>(svc_counts_[18]),
                  static_cast<unsigned long long>(svc_counts_[11]),
                  static_cast<unsigned long long>(svc_counts_[13]),
                  static_cast<unsigned long long>(svc_counts_[9]),
                  static_cast<unsigned long long>(svc_counts_[14]),
                  static_cast<unsigned long long>(dma_copies_executed_ + (stage1_ ? stage1_->DmaCopiesExecuted() : 0ull)),
                  static_cast<unsigned long long>(i2m_uploads_executed_ + (stage1_ ? stage1_->I2mUploadsExecuted() : 0ull)));

    // Compact non-zero line for all remaining ServiceKind counters (including audio/aoc/mm/pl/friend/ldr_ro/video).
    struct ExtraSvc {
        uint32_t idx;
        const char* label;
    };
    static constexpr ExtraSvc kExtraSvcs[] = {
        {static_cast<uint32_t>(ServiceKind::Vi), "vi"},
        {static_cast<uint32_t>(ServiceKind::Time), "time"},
        {static_cast<uint32_t>(ServiceKind::Set), "set"},
        {static_cast<uint32_t>(ServiceKind::Apm), "apm"},
        {static_cast<uint32_t>(ServiceKind::Pctl), "pctl"},
        {static_cast<uint32_t>(ServiceKind::Nx2Video), "nx2video"},
        {static_cast<uint32_t>(ServiceKind::LdrRo), "ldrro"},
        {static_cast<uint32_t>(ServiceKind::Pl), "pl"},
        {static_cast<uint32_t>(ServiceKind::Aoc), "aoc"},
        {static_cast<uint32_t>(ServiceKind::Friend), "friend"},
        {static_cast<uint32_t>(ServiceKind::AudDmg), "auddmg"},
        {static_cast<uint32_t>(ServiceKind::AudSmx), "audsmx"},
        {static_cast<uint32_t>(ServiceKind::Mm), "mm"},
        {static_cast<uint32_t>(ServiceKind::AocPurchaseEvent), "aoc_pe"},
    };
    char extra_buf[320]{};
    size_t epos = 0;
    for (const auto& s : kExtraSvcs) {
        const uint64_t v = svc_counts_[s.idx];
        if (v == 0ull) continue;
        const int n = std::snprintf(extra_buf + epos, sizeof(extra_buf) - epos,
                                    "%s%s=%llu", (epos > 0u) ? " " : "", s.label,
                                    static_cast<unsigned long long>(v));
        if (n <= 0 || static_cast<size_t>(n) >= sizeof(extra_buf) - epos) break;
        epos += static_cast<size_t>(n);
    }
    if (epos > 0u) {
        platform::Log("ipc: counts_extra %s", extra_buf);
    }

    // Emit top-12 nx2:vi2 tipc_cmd counts split into <= 300 B lines so vi2 polling loops
    // immediately reveal the spinning command ID even when GenericStub stats are empty.
    {
        size_t vi2_nonzero = 0u;
        for (size_t i = 0; i < kVi2CmdStatsCap; ++i) {
            if (vi2_cmd_counts_[i].load(std::memory_order_relaxed) > 0u) ++vi2_nonzero;
        }
        const uint64_t vi2_other = vi2_cmd_other_count_.load(std::memory_order_relaxed);
        if (vi2_other > 0u) ++vi2_nonzero;
        if (vi2_nonzero > 0u) {
            static constexpr size_t kVi2TopLimit = 12u;
            bool vused[kVi2CmdStatsCap]{};
            bool other_used = (vi2_other == 0u);
            char vbuf[320]{};
            size_t vpos = 0u;
            size_t vstart = 1u;
            size_t vemitted = 0u;
            const size_t vwant = (vi2_nonzero < kVi2TopLimit) ? vi2_nonzero : kVi2TopLimit;
            for (size_t rank = 0; rank < vwant; ++rank) {
                size_t best_i = kVi2CmdStatsCap;
                uint64_t best_c = 0u;
                bool pick_other = false;
                for (size_t i = 0; i < kVi2CmdStatsCap; ++i) {
                    const uint64_t c = vi2_cmd_counts_[i].load(std::memory_order_relaxed);
                    if (!vused[i] && c > best_c) {
                        best_c = c;
                        best_i = i;
                        pick_other = false;
                    }
                }
                if (!other_used && vi2_other > best_c) {
                    best_c = vi2_other;
                    pick_other = true;
                }
                if (best_c == 0u) break;
                char entry[64]{};
                int en = 0;
                if (pick_other) {
                    other_used = true;
                    en = std::snprintf(entry, sizeof(entry), "other=%llu",
                                       static_cast<unsigned long long>(best_c));
                } else {
                    vused[best_i] = true;
                    en = std::snprintf(entry, sizeof(entry), "cmd#%zu=%llu", best_i,
                                       static_cast<unsigned long long>(best_c));
                }
                if (en <= 0) continue;
                const size_t elen = (static_cast<size_t>(en) < sizeof(entry))
                                        ? static_cast<size_t>(en)
                                        : (sizeof(entry) - 1u);
                const size_t need = ((vpos > 0u) ? 1u : 0u) + elen;
                if (vpos > 0u && vpos + need >= sizeof(vbuf)) {
                    platform::Log("ipc: vi2_top[%zu..%zu/%zu] %s",
                                  vstart, vemitted, vi2_nonzero, vbuf);
                    vpos = 0u;
                    vstart = vemitted + 1u;
                }
                const int wr = std::snprintf(vbuf + vpos, sizeof(vbuf) - vpos,
                                             "%s%s", (vpos > 0u) ? " " : "", entry);
                if (wr > 0 && static_cast<size_t>(wr) < sizeof(vbuf) - vpos) {
                    vpos += static_cast<size_t>(wr);
                    ++vemitted;
                }
            }
            if (vpos > 0u) {
                platform::Log("ipc: vi2_top[%zu..%zu/%zu] %s",
                              vstart, vemitted, vi2_nonzero, vbuf);
            }
        }
    }

    // Emit up to top-24 GenericStub (service, cmd, count) entries split into <= 300 B lines
    // so platform::Log's 384 B ring buffer never truncates low-count stubs during triage.
    size_t nonzero_total = 0u;
    for (size_t i = 0; i < kGenericStubStatsCap; ++i) {
        if (generic_stub_stats_[i].count > 0u) ++nonzero_total;
    }
    if (nonzero_total == 0u) return;

    static constexpr size_t kTopLimit = 24u;
    bool used[kGenericStubStatsCap]{};
    char line_buf[320]{};
    size_t lpos = 0;
    size_t chunk_start = 1u;
    size_t emitted = 0u;
    const size_t want = (nonzero_total < kTopLimit) ? nonzero_total : kTopLimit;
    for (size_t rank = 0; rank < want; ++rank) {
        size_t best_i = kGenericStubStatsCap;
        uint32_t best_c = 0u;
        for (size_t i = 0; i < kGenericStubStatsCap; ++i) {
            if (!used[i] && generic_stub_stats_[i].count > best_c) {
                best_c = generic_stub_stats_[i].count;
                best_i = i;
            }
        }
        if (best_i == kGenericStubStatsCap) break;
        used[best_i] = true;
        char entry[80]{};
        const int en = std::snprintf(entry, sizeof(entry), "%s#%u=%u",
                                     generic_stub_stats_[best_i].name,
                                     generic_stub_stats_[best_i].cmd_id,
                                     best_c);
        if (en <= 0) continue;
        const size_t entry_len = (static_cast<size_t>(en) < sizeof(entry))
                                     ? static_cast<size_t>(en)
                                     : (sizeof(entry) - 1u);
        const size_t need = ((lpos > 0u) ? 1u : 0u) + entry_len;
        if (lpos > 0u && lpos + need >= sizeof(line_buf)) {
            platform::Log("ipc: gen_top[%zu..%zu/%zu] %s",
                          chunk_start, emitted, nonzero_total, line_buf);
            lpos = 0u;
            chunk_start = emitted + 1u;
        }
        const int wr = std::snprintf(line_buf + lpos, sizeof(line_buf) - lpos,
                                     "%s%s", (lpos > 0u) ? " " : "", entry);
        if (wr > 0 && static_cast<size_t>(wr) < sizeof(line_buf) - lpos) {
            lpos += static_cast<size_t>(wr);
            ++emitted;
        }
    }
    if (lpos > 0u) {
        platform::Log("ipc: gen_top[%zu..%zu/%zu] %s",
                      chunk_start, emitted, nonzero_total, line_buf);
    }
}

void IpcHle::WaitForVsyncTickCb(uint64_t target_tick, void* user) {
    if (target_tick == 0 || user == nullptr) return;
    auto* self = static_cast<IpcHle*>(user);
    if (self->headless_fast_present_) return;
    if (HOT_PARAM(pacing_headroom_us) != 0) {
        hot::GlobalHotConfig().RecordPacingAdjust();
    }
    uint64_t cur = self->vsync_ticks_.load(std::memory_order_acquire);
    if (self->last_swap_interval_.load(std::memory_order_acquire) == 1u && target_tick > cur + 1u) {
        target_tick = cur + 1u;
    }
    if (cur < target_tick) {
        pthread_mutex_lock(&self->vsync_mtx_);
        while (!self->vsync_stop_.load(std::memory_order_acquire)) {
            cur = self->vsync_ticks_.load(std::memory_order_acquire);
            if (self->last_swap_interval_.load(std::memory_order_acquire) == 1u && target_tick > cur + 1u) {
                target_tick = cur + 1u;
            }
            if (cur >= target_tick) break;
            pthread_cond_wait(&self->vsync_cv_, &self->vsync_mtx_);
        }
        pthread_mutex_unlock(&self->vsync_mtx_);
    }
}

void IpcHle::PresentDoneCb(uint64_t pres_seq, uint64_t done_ns, double present_ms, void* user) {
    if (user == nullptr) return;
    timeline::Set(pres_seq, timeline::CallbackNs, done_ns);
    timeline::Set(pres_seq, timeline::QueuePresentNs, static_cast<uint64_t>(present_ms * 1e6 + 0.5));
    auto* self = static_cast<IpcHle*>(user);
    pthread_mutex_lock(&self->pres_stat_mtx_);
    double cur_dt = 16.67;
    if (self->pres_prev_done_ns_ != 0u && done_ns >= self->pres_prev_done_ns_) {
        cur_dt = static_cast<double>(done_ns - self->pres_prev_done_ns_) / 1e6;
        if (cur_dt > self->pres_win_max_dt_) self->pres_win_max_dt_ = cur_dt;
        if (cur_dt > 18.5) ++self->pres_win_drops_;
        timeline::Set(pres_seq, timeline::ReportedDrop, cur_dt > 18.5);
        self->pres_fdt_ring_[self->pres_fdt_pos_] = static_cast<float>(cur_dt);
        self->pres_fdt_pos_ = (self->pres_fdt_pos_ + 1u) % 300u;
        if (self->pres_fdt_filled_ < 300u) ++self->pres_fdt_filled_;
        if (self->pres_win_start_ns_ == 0u) self->pres_win_start_ns_ = self->pres_prev_done_ns_;
        ++self->pres_win_cnt_;
        if (self->pres_fdt_filled_ >= 30u && ((pres_seq % 10u) == 0u || (self->pres_win_cnt_ % 10u) == 0u)) {
            float tmp[300];
            const uint32_t nf = self->pres_fdt_filled_;
            std::memcpy(tmp, self->pres_fdt_ring_, nf * sizeof(float));
            const uint32_t rank = (99u * nf + 99u) / 100u;
            std::nth_element(tmp, tmp + rank - 1, tmp + nf);
            self->pres_cur_p99_ms_ = tmp[rank - 1];
        }

    }
    self->pres_prev_done_ns_ = done_ns;
    self->pres_last_dt_ms_ = cur_dt;
    self->pres_last_qp_ms_ = present_ms;
    pthread_mutex_unlock(&self->pres_stat_mtx_);
}

void IpcHle::EnsureGpuThreadStarted() {
    if (gpu_thread_started_) return;
    pthread_mutex_lock(&gpu_mtx_);
    if (!gpu_thread_started_) {
        if (recorder_ != nullptr) {
            recorder_->SetPresentPaceHook(&IpcHle::WaitForVsyncTickCb, this);
            recorder_->SetPresentDoneHook(&IpcHle::PresentDoneCb, this);
            platform::StartFlipObserver();
        }
        pthread_attr_t attr{};
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 8u * 1024u * 1024u); // 8 MiB stack for RADV ACO shader compiles
        if (pthread_create(&gpu_thread_, &attr, GpuThreadEntry, this) == 0) {
            scePthreadSetaffinity(gpu_thread_, sched::kSoloCpuMask);
            scePthreadSetprio(gpu_thread_, sched::kPrioFrameCritical);
            if (stage1_ && recorder_ && pthread_create(&render_thread_, &attr, RenderThreadEntry, this) == 0) {
                // Keep recording pinned to CPU 11 (or HOT_PARAM(aff_render_mask)), off CPU 5 & parser CPU 12.
                const uint64_t mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_render_mask), sched::kRendererCpuMask);
                if (scePthreadSetaffinity(render_thread_, mask) == 0) renderer_mask_ = mask;
                scePthreadSetprio(render_thread_, sched::kPrioFrameCritical);
                render_started_ = true;
                stage1_->SetDrawPrefixCallback(PublishDrawPrefix, this);
            }
            if (recorder_ != nullptr && !fence_watch_started_) {
                fence_watch_stop_ = false;
                fence_watch_armed_[0] = fence_watch_armed_[1] = false;
                if (pthread_create(&fence_watch_thread_, &attr, FenceWatchThreadEntry, this) == 0) {
                    fence_watch_started_ = true;
                }
            }
            gpu_thread_started_ = true;
            platform::Log("gpu_thread: frame producer ready (dedicated renderer=%u fence_watch=%u)",
                          render_started_ ? 1u : 0u, fence_watch_started_ ? 1u : 0u);
        }
        pthread_attr_destroy(&attr);
    }
    pthread_mutex_unlock(&gpu_mtx_);
}

void IpcHle::DrainGpuThread() {
    if (!gpu_thread_started_) return;
    pthread_mutex_lock(&gpu_mtx_);
    gpu_drain_waiters_.fetch_add(1u, std::memory_order_acq_rel);
    pthread_cond_signal(&gpu_cv_);
    while (preparing_prefix_ ||
           (!gpu_stop_ &&
            (!gpu_queue_.empty() || gpu_busy_ || pending_prefix_.count || frame_phase_ != FramePhase::Idle))) {
        pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
    }
    if (gpu_drain_waiters_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
        pthread_cond_broadcast(&gpu_done_cv_);
    }
    pthread_mutex_unlock(&gpu_mtx_);
}

void* IpcHle::GpuThreadEntry(void* arg) {
    // The producer keeps channel and parser ownership on solo CPU 12.
    scePthreadSetaffinity(pthread_self(), sched::kSoloCpuMask);
    scePthreadSetprio(pthread_self(), sched::kPrioFrameCritical);
    static_cast<IpcHle*>(arg)->GpuThreadLoop();
    return nullptr;
}

void IpcHle::ParseSubmission(GpuWorkItem& item, bool can_retire) {
    cpu_trace::Span task(cpu_trace::Work::Parse, item.syncpt_id);
    const uint64_t t_parse0 = platform::NowNs();
    const uint32_t sub_seq = ++submit_seq_counter_;
    cur_parse_syncpt_id_ = static_cast<uint8_t>(item.syncpt_id);
    cur_parse_pre_syncpt_ = item.pre_syncpt1;
    cur_parse_post_syncpt_ = item.post_syncpt1;
    if (sync_trace::Active() && sync_wake_pending_.exchange(false, std::memory_order_relaxed)) {
        sync_trace::Record(
            sync_trace::Kind::FirstResumedWork, gpu_present_submitted_ + 1ull, 0ull,
            sub_seq, 0u, static_cast<uint32_t>(item.channel),
            sync_trace::PackSpScope(static_cast<uint8_t>(item.syncpt_id), 0u, 0u, 0u),
            item.post_syncpt1, static_cast<uint32_t>(item.words.size()), 0u, 0u);
    }
    if (stage1_ != nullptr) {
        stage1_->SelectChannel(item.channel);
        stage1_->SetSubmissionStamp({sub_seq, item.pre_syncpt1, item.post_syncpt1, cur_parse_syncpt_id_});
        stage1_->OnSubmitBoundary();
    }
    const size_t n_ent = item.entry_lengths.size();
    gpu::Stage1FrontEnd::Progress progress{
        slot_ready_pending_,
        [](void* user) { static_cast<IpcHle*>(user)->PollCompletedSlotSyncpt(); }, this};
    if (stage1_ != nullptr) {
        stage1_->ProcessSubmissionEntries(item.words.data(), item.words.size(),
                                          item.entry_lengths.data(),
                                          item.entry_gvas.empty() ? nullptr : item.entry_gvas.data(),
                                          item.entry_gvas.size(), n_ent,
                                          (can_retire && HOT_PARAM(readback_preempt)) ? &progress : nullptr);
    } else {
        size_t off = 0;
        for (size_t ei = 0; ei < n_ent; ++ei) {
            const uint32_t len = item.entry_lengths[ei];
            const uint64_t egva = (ei < item.entry_gvas.size()) ? item.entry_gvas[ei] : 0ull;
            const uint32_t next_hdr = (ei + 1u < n_ent && item.entry_lengths[ei + 1u] > 0u &&
                                       off + len < item.words.size())
                                          ? item.words[off + len]
                                          : 0u;
            ExecuteGpfifoWords(item.words.data() + off, len, egva, next_hdr);
            off += len;
        }
    }
    // Flush InputsConsumed queue-reclaim fences (SEMAPHORED.RELEASE_WFI_DIS / Ampere
    // SEM_EXECUTE.RELEASE_WFI_DIS) immediately after GPFIFO words are parsed whenever no prior
    // Completion/readback semaphore on the same address/mirror or channel is pending.
    {
        bool has_inputs_consumed = false;
        for (const auto& s : pending_sems_) {
            if (s.point == gpu::ReleasePoint::InputsConsumed) {
                has_inputs_consumed = true;
                break;
            }
        }
        if (has_inputs_consumed) {
            struct PendingGuard {
                uint64_t gpu_va;
                uint64_t lo_word;
                uint64_t hi_word;
                uint64_t m_lo_word;
                uint64_t m_hi_word;
                int32_t channel_id;
            };
            auto make_guard = [&](const PendingGpuSem& s) -> PendingGuard {
                const uint64_t mapped = TranslateGpuVaLockFree(s.gpu_va);
                const uint64_t cpu_va = (mapped >= 0x8000000ull && mapped < 0x4000000000ull) ? mapped : 0ull;
                uint64_t mirror_va = 0ull;
                if (cpu_va != 0ull) {
                    if (IsSemRegionSecondPage(cpu_va)) {
                        const uint64_t mva = cpu_va - 0x1000ull;
                        if (!IsSemDirectWord(mva)) mirror_va = mva;
                    } else if (IsSemRegionFirstPage(cpu_va)) {
                        mirror_va = cpu_va + 0x1000ull;
                    }
                }
                const uint64_t wc = gpu::CrossPageSemaphoreOrder::WordCount(cpu_va, s.long_report);
                const uint64_t lo = cpu_va ? (cpu_va >> 2u) : 0ull;
                const uint64_t hi = cpu_va ? (lo + wc) : 0ull;
                const uint64_t mlo = mirror_va ? (mirror_va >> 2u) : 0ull;
                const uint64_t mhi = mirror_va ? (mlo + wc) : 0ull;
                return {s.gpu_va, lo, hi, mlo, mhi, s.channel_id};
            };
            auto conflicts_with = [](const PendingGuard& prev, const PendingGuard& cand) -> bool {
                if (prev.channel_id == cand.channel_id) return true;
                if (prev.gpu_va != 0ull && prev.gpu_va == cand.gpu_va) return true;
                auto ov = [](uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
                    return a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1;
                };
                if (ov(prev.lo_word, prev.hi_word, cand.lo_word, cand.hi_word)) return true;
                if (ov(prev.m_lo_word, prev.m_hi_word, cand.lo_word, cand.hi_word)) return true;
                if (ov(prev.lo_word, prev.hi_word, cand.m_lo_word, cand.m_hi_word)) return true;
                return false;
            };
            std::vector<PendingGuard> guards;
            pthread_mutex_lock(&gpu_mtx_);
            guards.reserve(slot_pending_sems_[0].size() + slot_pending_sems_[1].size() + pending_sems_.size());
            for (uint32_t sl = 0u; sl < 2u; ++sl) {
                for (const auto& sp_sem : slot_pending_sems_[sl]) {
                    guards.push_back(make_guard(sp_sem));
                }
            }
            pthread_mutex_unlock(&gpu_mtx_);
            std::vector<PendingGpuSem> kept;
            kept.reserve(pending_sems_.size());
            bool snapped_vb_for_batch = false;
            for (const auto& s : pending_sems_) {
                const PendingGuard g = make_guard(s);
                bool can_flush_now = (s.point == gpu::ReleasePoint::InputsConsumed) &&
                                     s.gpu_va >= 0x100000ull &&
                                     !(s.long_report && s.payload == 0u);
                if (can_flush_now) {
                    for (const auto& prev : guards) {
                        if (conflicts_with(prev, g)) {
                            can_flush_now = false;
                            break;
                        }
                    }
                }
                if (can_flush_now) {
                    if (!snapped_vb_for_batch && stage1_ != nullptr) {
                        snapped_vb_for_batch = true;
                        stage1_->SnapshotUnsnapshottedVbRanges();
                    }
                    WriteGpuSemaphoreImmediate(s.gpu_va, s.payload, s.long_report);
                    if (sync_trace::Active()) {
                        sync_trace::Record(
                            sync_trace::Kind::SemPublished, gpu_present_submitted_ + 1ull, s.gpu_va,
                            sub_seq, 0u, static_cast<uint32_t>(s.channel_id),
                            sync_trace::PackSpScope(s.syncpt_id, 1u, s.producer_mask,
                                                    static_cast<uint8_t>(gpu::SyncVerdict::ReleaseInputConsumed)),
                            s.payload, 0u, 0u, 0u);
                    }
                } else {
                    guards.push_back(g);
                    kept.push_back(s);
                }
            }
            pending_sems_.swap(kept);
        }
    }
    const uint64_t end = platform::NowNs();
    const uint64_t ns = end - t_parse0 - progress.service_ns;
    if (stage1_ != nullptr) {
        stage1_->AddParseNs(ns);
        if (item.syncpt_id < kGpuSyncptEnd) {
            frame_sp_prod_mask_[item.syncpt_id] |= stage1_->ChannelProducerMask(item.channel);
        }
        if (sync_trace::Active()) {
            sync_trace::Record(
                sync_trace::Kind::SyncptSubmitted, gpu_present_submitted_ + 1ull, 0ull,
                sub_seq, 0u, static_cast<uint32_t>(item.channel),
                sync_trace::PackSpScope(static_cast<uint8_t>(item.syncpt_id),
                                        stage1_->CurrentChannelParked() ? 1u : 0u,
                                        stage1_->ChannelProducerMask(item.channel), 0u),
                item.post_syncpt1, static_cast<uint32_t>(item.words.size()),
                static_cast<uint32_t>(stage1_->Draws().size()),
                static_cast<uint32_t>(stage1_->Computes().size()));
        }
    }
    auto& p = parse_timing_;
    if (!p.count++) {
        p.first_submit = item.submit_ns;
        p.first_queued = item.queued_ns;
        p.begin = t_parse0;
    }
    if (p.end && t_parse0 > p.end && t_parse0 - p.end > p.gap_end - p.gap_start) {
        p.gap_start = p.end;
        p.gap_end = t_parse0;
    }
    p.last_begin = t_parse0;
    p.last_submit = item.submit_ns;
    // Parked channels often resume inside another submission. Attribute
    // the whole interval to the item that actually occupied the parser.
    if (ns > p.peak_end - p.peak_begin) {
        p.peak_submit = item.submit_ns;
        p.peak_queued = item.queued_ns;
        p.peak_begin = t_parse0;
        p.peak_end = end;
        p.peak_channel = static_cast<uint32_t>(item.channel);
        p.peak_words = static_cast<uint32_t>(item.words.size());
    }
    p.last_queued = item.queued_ns;
    p.end = end;
    p.ns += ns;
    if (t_parse0 >= item.queued_ns) p.max_wait = std::max(p.max_wait, t_parse0 - item.queued_ns);
    const bool parked = stage1_ && stage1_->CurrentChannelParked();
    if (stage1_ && dbg_state_ && dbg_state_->flag_profile_once.load(std::memory_order_relaxed) == 1u && p.count < 24u) {
        platform::Log("PROF_LIVE_SUBMIT: batch=%u sp=%u fence=%u parked=%u draws=%zu cs=%zu occ=%zu sem=%zu",
                      p.count, item.syncpt_id, item.post_syncpt1, static_cast<unsigned>(parked),
                      stage1_->Draws().size(), stage1_->Computes().size(), stage1_->OccQueries().size(),
                      pending_sems_.size());
    }
    p.parked += parked;
    auto* ch = std::find_if(std::begin(p.channels), std::end(p.channels),
                            [&](const auto& c) { return !c.count || c.id == item.channel; });
    if (ch == std::end(p.channels)) {
        ++p.extra;
    } else {
        ch->id = item.channel;
        if (!ch->count++) ch->first_fence = item.post_syncpt1;
        ch->last_fence = item.post_syncpt1;
        ch->ns += ns;
        ch->parked += parked;
    }
    const uint32_t sp = IsGpuSyncpt(item.syncpt_id) ? item.syncpt_id : 1u;
    if (item.post_syncpt1 > frame_max_gpu_syncpt_[sp]) {
        frame_max_gpu_syncpt_[sp] = item.post_syncpt1;
    }
    if (stage1_ == nullptr || !stage1_->HasParkedChannels()) {
        std::memset(parked_min_gpu_syncpt_, 0, sizeof(parked_min_gpu_syncpt_));
        parked_since_ns_ = 0u;
    } else if (parked_min_gpu_syncpt_[sp] == 0u && item.post_syncpt1 > 0u) {
        parked_min_gpu_syncpt_[sp] = item.post_syncpt1;
    }
}

void IpcHle::PublishParseTiming(uint64_t seq) {
    const auto& p = parse_timing_;
    timeline::Set(seq, timeline::NumGpfifo, p.count);
    timeline::Set(seq, timeline::ParseNs, p.ns);
    timeline::Set(seq, timeline::ParkedSubmissions, p.parked);
    timeline::Set(seq, timeline::ForcedResumes, p.forced);
    timeline::Set(seq, timeline::ExtraChannelSubmissions, p.extra);
    if (p.count) {
        timeline::Set(seq, timeline::FirstGpfifo, p.first_submit);
        timeline::Set(seq, timeline::LastGpfifo, p.last_submit);
        timeline::Set(seq, timeline::FirstQueued, p.first_queued);
        timeline::Set(seq, timeline::LastQueued, p.last_queued);
        timeline::Set(seq, timeline::ParseBegin, p.begin);
        timeline::Set(seq, timeline::ParseEnd, p.end);
        timeline::Set(seq, timeline::LastParseBegin, p.last_begin);
        timeline::Set(seq, timeline::PeakGapStart, p.gap_start);
        timeline::Set(seq, timeline::PeakGapEnd, p.gap_end);
        timeline::Set(seq, timeline::QueueWaitMaxNs, p.max_wait);
        if (p.peak_end) {
            timeline::Set(seq, timeline::PeakChannel, p.peak_channel);
            timeline::Set(seq, timeline::PeakSubmit, p.peak_submit);
            timeline::Set(seq, timeline::PeakQueued, p.peak_queued);
            timeline::Set(seq, timeline::PeakBegin, p.peak_begin);
            timeline::Set(seq, timeline::PeakEnd, p.peak_end);
            timeline::Set(seq, timeline::PeakWords, p.peak_words);
        }
    }
    size_t field = timeline::Ch0Id;
    for (const auto& c : p.channels) {
        if (!c.count) break;
        const uint64_t data[] = {static_cast<uint32_t>(c.id), c.count, c.ns, c.first_fence, c.last_fence, c.parked};
        static_assert(std::size(data) == timeline::Ch1Id - timeline::Ch0Id);
        for (uint64_t value : data) timeline::Set(seq, static_cast<timeline::Field>(field++), value);
    }
    parse_timing_ = {};
}

void IpcHle::SampleMemoryTiming(uint64_t seq) {
#ifndef MARIACHII_PUBLIC_BUILD
    if (jit_) {
        const auto timing = jit_->TakeColdTiming();
        timeline::Set(seq, timeline::JitColdBlocks, timing.blocks);
        timeline::Set(seq, timeline::JitColdNs, timing.compile_ns);
        timeline::Set(seq, timeline::JitQueuedNs, timing.queued_ns);
    }
    uint64_t longest_run = 0, longest_wait = 0;
    for (auto& core : guest_timing_) {
        longest_run = std::max(longest_run, core.peak_run.exchange(0, std::memory_order_relaxed));
        longest_wait = std::max(longest_wait, core.peak_wait_ns.exchange(0, std::memory_order_relaxed));
    }
    timeline::Set(seq, timeline::LongestGuestRunNs, longest_run >> 16);
    timeline::Set(seq, timeline::LongestGuestCore, (longest_run >> 12) & 7u);
    timeline::Set(seq, timeline::LongestGuestThread, longest_run & 0xfffu);
    timeline::Set(seq, timeline::LongestCoreWaitNs, longest_wait);
#endif
    uint64_t jit_ns = 0, wait_ns = 0;
    for (size_t i = 0; i < std::size(guest_timing_); ++i) {
        const auto jit = guest_timing_[i].jit_ns.load(std::memory_order_relaxed);
        const auto wait = guest_timing_[i].wait_ns.load(std::memory_order_relaxed);
        jit_ns += jit;
        wait_ns += wait;
        if (i < std::size(previous_core_jit_)) {
            timeline::Set(seq, static_cast<timeline::Field>(timeline::Core0JitNs + i), jit - previous_core_jit_[i]);
            timeline::Set(seq, static_cast<timeline::Field>(timeline::Core0WaitNs + i), wait - previous_core_wait_[i]);
            previous_core_jit_[i] = jit;
            previous_core_wait_[i] = wait;
        }
    }
    timeline::Set(seq, timeline::GuestJitNs, jit_ns - previous_jit_ns_);
    timeline::Set(seq, timeline::GuestSchedWaitNs, wait_ns - previous_wait_ns_);
    previous_jit_ns_ = jit_ns;
    previous_wait_ns_ = wait_ns;
    uint64_t available = 0, largest = 0;
    if (platform::GetCachedDmStats(&available, &largest)) {
        timeline::Set(seq, timeline::DmFreeBytes, available);
        timeline::Set(seq, timeline::DmLargestBytes, largest);
    }
    if (!guest_mem_) return;
    // Deltas are across all guest and background threads since the previous
    // CPU completion. A blocked operation contributes when its counter posts.
    const auto s = guest_mem_->GetFaultStats();
    timeline::Set(seq, timeline::PackedUnits, s.packed_units);
    timeline::Set(seq, timeline::PackedSwapUnits, s.packed_swap_units);
    timeline::Set(seq, timeline::UnpackTotal, s.unpack_faults);
    const auto& prev = previous_faults_;
    auto delta = [seq](timeline::Field field, uint64_t now, uint64_t before) {
        if (now >= before) timeline::Set(seq, field, now - before);
    };
    delta(timeline::SwapReads, s.swap_reads, prev.swap_reads);
    delta(timeline::SwapReadNs, s.swap_ns, prev.swap_ns);
    delta(timeline::SwapWrites, s.swap_writes, prev.swap_writes);
    delta(timeline::SwapWriteNs, s.writes_ns, prev.writes_ns);
    delta(timeline::LazySwapReads, s.lazy_reads, prev.lazy_reads);
    delta(timeline::LazySwapNs, s.lazy_swap_ns, prev.lazy_swap_ns);
    delta(timeline::FaultNs, s.signal_ns, prev.signal_ns);
    delta(timeline::RewarmFaults, s.rewarm_faults, prev.rewarm_faults);
    delta(timeline::BackingFaults, s.backing_faults, prev.backing_faults);
    delta(timeline::PinNs, s.pin_ns, prev.pin_ns);
    delta(timeline::LazyNs, s.lazy_ns, prev.lazy_ns);
    delta(timeline::UnitLockNs, s.lock_ns, prev.lock_ns);
    delta(timeline::MapNs, s.map_ns, prev.map_ns);
    delta(timeline::AllocNs, s.alloc_ns, prev.alloc_ns);
    delta(timeline::DecompNs, s.decomp_ns, prev.decomp_ns);
    previous_faults_ = s;
}

// Only the renderer can publish a geometry job. The producer cannot
// consume another submission until the renderer opens the recording window.
bool IpcHle::ScheduleGeometry() {
    pthread_mutex_lock(&gpu_mtx_);
    const bool ready = !gpu_stop_ && frame_phase_ == FramePhase::Resolving;
    if (ready) {
        frame_phase_ = FramePhase::Geometry;
        pthread_cond_signal(&gpu_cv_);
    }
    pthread_mutex_unlock(&gpu_mtx_);
    return ready;
}

void IpcHle::JoinGeometry(uint64_t seq) {
    preflight_->residency.stop.store(true, std::memory_order_relaxed);
    timeline::Set(seq, timeline::GeometryJoin, platform::NowNs());
    pthread_mutex_lock(&gpu_mtx_);
    while (frame_phase_ == FramePhase::Geometry) pthread_cond_wait(&render_cv_, &gpu_mtx_);
    pthread_mutex_unlock(&gpu_mtx_);
    timeline::Set(seq, timeline::GeometryReady, platform::NowNs());
}

void IpcHle::CompletePresent() {
    const bool is_flush = recording_frame_.request.is_offscreen_flush;
    const auto seq = recording_frame_.request.present_seq;
    if (preflight_) preflight_->ResetPrefix();
    if (!is_flush) {
        SampleMemoryTiming(seq);
        timeline::Set(seq, timeline::CpuDone, platform::NowNs());
    }
    pthread_mutex_lock(&gpu_mtx_);
    if (!is_flush) ++gpu_present_done_;
#ifndef MARIACHII_HOST_BUILD
    if (!is_flush) {
        keyboard_idle_after_ = platform::NowNs() + 50'000'000ull;
        keyboard_redraw_ = false;
        keyboard_standalone_ = false;
    }
#endif
    frame_phase_ = FramePhase::Idle;
    if (recorder_ != nullptr &&
        (recorder_->PollSlotReadbacks(0u) || recorder_->PollSlotReadbacks(1u) ||
         recorder_->CpuRbEventReady(0u) || recorder_->CpuRbEventReady(1u))) {
        slot_ready_pending_.store(true, std::memory_order_release);
    }
    if (render_started_ && !is_flush && !gpu_stop_ && stage1_ != nullptr &&
        (HOT_PARAM(stage1_early_prefix) != 0u || MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::Stage1Prep)) &&
        (!dbg_state_ || dbg_state_->exp[7].load(std::memory_order_relaxed) == 0)) {
        const auto pfx = stage1_->CurrentDrawPrefix();
        if (pfx.count >= gpu::Stage1FrontEnd::kBatchDraws) {
            pending_prefix_ = pfx;
            if (!preparing_prefix_) pthread_cond_signal(&render_cv_);
        }
    }
    pthread_cond_broadcast(&gpu_done_cv_);
    pthread_cond_signal(&gpu_cv_);
    pthread_mutex_unlock(&gpu_mtx_);
}

void IpcHle::PublishDrawPrefix(gpu::Stage1FrontEnd::DrawPrefix input, void* user) {
    auto& self = *static_cast<IpcHle*>(user);
    if (HOT_PARAM(stage1_early_prefix) == 0u && !MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::Stage1Prep)) return;
    if (self.dbg_state_ && self.dbg_state_->exp[7].load(std::memory_order_relaxed) != 0) return;
    if (pthread_mutex_trylock(&self.gpu_mtx_) != 0) return;
    if (!self.gpu_stop_ && self.frame_phase_ == FramePhase::Idle) {
        // Only one notification can be pending. A newer prefix contains all
        // earlier batches. The producer never waits for planning to finish.
        self.pending_prefix_ = input;
        if (!self.preparing_prefix_) pthread_cond_signal(&self.render_cv_);
    }
    pthread_mutex_unlock(&self.gpu_mtx_);
}

bool IpcHle::PrepareDrawPrefix(gpu::Stage1FrontEnd::DrawPrefix input) {
    // This preflight runs solely on the render thread using kPrefixLane.
    // While Idle, the parser owns the worker pool and TLB lanes 0..3
    // for completed frame readbacks. Only plan addresses here.
    cpu_trace::Span task(cpu_trace::Work::Preflight);
    if (!preflight_ || !geometry_ || !preflight_->pass_count ||
        (dbg_state_ && dbg_state_->req_mframe.load(std::memory_order_acquire))) return false;
    auto& plan = *preflight_;
    bool allow_prefix = (HOT_PARAM(stage1_early_prefix) != 0u);
#ifndef MARIACHII_PUBLIC_BUILD
    if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::Stage1Prep)) {
        bool hot_ok = false;
        int32_t decision = -1;
        MARIACHII_HOT_CALL_GUARDED(
            hot::HotSlot::Stage1Prep, hot::HotStage1Ops, hot::HotReaderId::RenderThread,
            should_prepare_prefix, hot_ok, decision, input.count, plan.planned);
        if (hot_ok && decision == 0) return false;
        if (hot_ok && decision > 0) allow_prefix = true;
    }
#endif
    if (!allow_prefix) return false;
    const auto begin = platform::NowNs();
    if (!plan.planned) {
        plan.constants.Begin();
        plan.index_plan.Begin();
        plan.map_count = indexed_map_count_.load(std::memory_order_acquire);
        plan.map_epoch = gpu_tlb_epoch_.load(std::memory_order_acquire);
        plan.source = input.draws;
        plan.resources = input.resources;
    }
    if (plan.source != input.draws || plan.resources != input.resources || input.count <= plan.planned) return false;
    auto& records = geometry_->records;
    // Bound the work that a seal can inherit from a coalesced notification.
    const auto requested = input.count;
    input.count = std::min(input.count, plan.planned + gpu::Stage1FrontEnd::kBatchDraws);
    if (records.size() < input.count) records.resize(input.count);
    VertexPreflight::Context ctx{this, nullptr, input, nullptr, records.data(), &plan, nullptr,
                                 recorder_->HasVk13DynState(), recorder_->HasDynVertexInput(), recorder_->Eds3DynMask(), 0};
    PrepareVertices<true>(plan.planned, input.count, 0, &ctx);
    plan.planned = input.count;
    plan.elapsed_ns += platform::NowNs() - begin;
    return input.count < requested;
}

void* IpcHle::RenderThreadEntry(void* arg) {
    auto& self = *static_cast<IpcHle*>(arg);
    uint64_t applied_render_mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_render_mask), sched::kRendererCpuMask);
    if (scePthreadSetaffinity(pthread_self(), applied_render_mask) == 0) {
        self.renderer_mask_ = applied_render_mask;
    }
    scePthreadSetprio(pthread_self(), sched::kPrioFrameCritical);
    pthread_mutex_lock(&self.gpu_mtx_);
    for (;;) {
        cpu_trace::Span wait(cpu_trace::Work::WaitPrefix);
        while (self.frame_phase_ != FramePhase::Sealed && !self.pending_prefix_.count && !self.gpu_stop_)
            pthread_cond_wait(&self.render_cv_, &self.gpu_mtx_);
        wait.Finish();
        const auto prefix = self.pending_prefix_;
        self.pending_prefix_ = {};
        if (self.frame_phase_ == FramePhase::Idle && !self.gpu_stop_ && prefix.count) {
            self.preparing_prefix_ = true;
            pthread_mutex_unlock(&self.gpu_mtx_);
            const bool more = self.PrepareDrawPrefix(prefix);
            pthread_mutex_lock(&self.gpu_mtx_);
            self.preparing_prefix_ = false;
            if (more && !self.gpu_stop_ && self.frame_phase_ == FramePhase::Idle && !self.pending_prefix_.count)
                self.pending_prefix_ = prefix;
            // A flush may already own gpu_busy_ while waiting for this prefix.
            pthread_cond_broadcast(&self.gpu_done_cv_);
            continue;
        }
        if (self.frame_phase_ != FramePhase::Sealed) break;
        self.frame_phase_ = FramePhase::Resolving;
        pthread_mutex_unlock(&self.gpu_mtx_);
        {
            const uint64_t want_mask =
                sched::SanitizeAffinityMask(HOT_PARAM(aff_render_mask), sched::kRendererCpuMask);
            if (want_mask != applied_render_mask) {
                applied_render_mask = want_mask;
                if (scePthreadSetaffinity(pthread_self(), applied_render_mask) == 0) {
                    self.renderer_mask_ = applied_render_mask;
                }
            }
        }
        self.RenderSealedFrame();
        self.CompletePresent();
        pthread_mutex_lock(&self.gpu_mtx_);
    }
    pthread_mutex_unlock(&self.gpu_mtx_);
    return nullptr;
}

// The producer never hands off a partially parsed submission. It can plan
// geometry during resolve and consume the next frame during recording. Fence
// polling, semaphore fallback and arena recycling require an idle renderer.
void IpcHle::ServiceRenderer() {
    while (frame_phase_ != FramePhase::Idle) {
        if (frame_phase_ == FramePhase::Geometry) {
            cpu_trace::Span task(cpu_trace::Work::Geometry);
            // A published job must be acknowledged even during shutdown.
            const auto seq = recording_frame_.request.present_seq;
            pthread_mutex_unlock(&gpu_mtx_);
            timeline::Set(seq, timeline::GeometryBegin, platform::NowNs());
            geometry_->Build(recording_frame_.draws);
            const auto t_probe = platform::NowNs();
            preflight_->residency.Assist(
                [&](uint64_t version, auto fn) { return recorder_->TryReadGuestVersion(version, fn); },
                [&](uint64_t cpu, uint64_t size) { return recorder_->IsDirtyPageRange(cpu, size); });
            timeline::Set(seq, timeline::GeometryProbeNs, platform::NowNs() - t_probe);
            timeline::Set(seq, timeline::GeometryEnd, platform::NowNs());
            pthread_mutex_lock(&gpu_mtx_);
            frame_phase_ = FramePhase::Resolving;
            pthread_cond_signal(&render_cv_);
        } else if (frame_phase_ == FramePhase::Recording && !gpu_stop_ &&
                   !gpu_queue_.empty() && !gpu_queue_.front().is_present) {
            auto item = std::move(gpu_queue_.front());
            gpu_queue_.pop_front();
            parse_busy_ = true;
            pthread_mutex_unlock(&gpu_mtx_);
            const uint64_t begin = platform::NowNs();
            // The renderer owns the slot tables and workers during recording.
            ParseSubmission(item, /*can_retire=*/false);
            const uint64_t end = platform::NowNs();
            pthread_mutex_lock(&gpu_mtx_);
            parallel_parse_ns_ += end - begin;
            parallel_parse_end_ns_ = end;
            parse_busy_ = false;
            if (gpu_free_pool_.size() < 24u) gpu_free_pool_.push_back(std::move(item));
            if (frame_phase_ == FramePhase::Retiring) pthread_cond_signal(&render_cv_);
        } else {
            cpu_trace::Span wait(cpu_trace::Work::WaitRenderer, static_cast<uint32_t>(frame_phase_));
            pthread_cond_wait(&gpu_cv_, &gpu_mtx_);
        }
    }
}

} // namespace mariachii::kernel
