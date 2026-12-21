#include "platform/ps5/pad_haptics.h"
#include "platform/ps5/log.h"

#include <cmath>
#include <cstring>
#include <ctime>
#include <unistd.h>

#ifndef MARIACHII_HOST_BUILD
extern "C" {
int sceAudioOutInit(void);
int sceAudioOutOpen(int user_id, int type, int index, uint32_t length, uint32_t frequency, uint32_t format);
int sceAudioOutClose(int handle);
int sceAudioOutOutput(int handle, const void* samples);
int scePadSetVibrationMode(int32_t handle, int32_t mode);
int scePadSetVibration(int32_t handle, const void* vibration);
int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
int scePthreadSetprio(pthread_t thread, int prio);
}
#endif

namespace mariachii::platform {
namespace {

#ifndef MARIACHII_HOST_BUILD
constexpr int kVibrationPortType = 10;   // the pad's vibration audio port (per user)
constexpr uint32_t kFormatS16Stereo = 1u;
constexpr uint32_t kFormatF32Stereo = 4u;
constexpr int32_t kModeAdvanced = 1;     // the actuators play the vibration port
constexpr int32_t kModeCompatible = 2;   // the actuators emulate two motors (scePadSetVibration)
constexpr uint32_t kFailuresToMotors = 40u;
constexpr uint32_t kMotorStepFrames = 480u; // 10 ms
#endif
constexpr uint32_t kMaxTries = 5u;
constexpr uint64_t kRetryNs = 5'000'000'000ull;
constexpr float kStartAmplitude = 0.001f;

const char* SideName(uint32_t side) { return side ? "right" : "left"; }

uint64_t MonotonicNs() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ull + static_cast<uint64_t>(ts.tv_nsec);
}

#ifndef MARIACHII_HOST_BUILD
struct MotorBytes {
    uint8_t large;
    uint8_t small;
};

void EnsureAudioOutInit() {
    static pthread_mutex_t s_mtx = PTHREAD_MUTEX_INITIALIZER;
    static bool s_done = false;
    pthread_mutex_lock(&s_mtx);
    if (!s_done) {
        // Already done by the game's audio output: ALREADY_INIT (0x80260009) is fine.
        (void)sceAudioOutInit();
        s_done = true;
    }
    pthread_mutex_unlock(&s_mtx);
}
#endif

} // namespace

void PadHaptics::SetPad(uint32_t player, int32_t user_id, int32_t pad_handle, int32_t port_type) {
    if (player >= kPlayers) return;
    Player& p = players_[player];
    pthread_mutex_lock(&p.mtx);
    const bool usable = pad_handle >= 0 && user_id >= 0 && port_type == kPadPortStandard;
    if (p.user_id == user_id && p.pad_handle == pad_handle && p.usable == usable) {
        pthread_mutex_unlock(&p.mtx);
        return;
    }
    const int32_t old_handle = p.pad_handle;
    p.pad_handle = -1; // no stream starts for the old pad while it stops
    p.usable = false;
    pthread_mutex_unlock(&p.mtx);

    StopPlayer(p, old_handle);

    pthread_mutex_lock(&p.mtx);
    p.user_id = user_id;
    p.pad_handle = pad_handle;
    p.usable = usable;
    p.tries = 0;
    p.next_try_ns = 0;
    pthread_mutex_unlock(&p.mtx);
}

void PadHaptics::Submit(uint32_t player, uint32_t side, const haptics::VibrationValue& value, uint64_t mode) {
    if (player >= kPlayers) return;
    side &= 1u;
    Player& p = players_[player];
    pthread_mutex_lock(&p.mtx);
    p.last[side] = value;
    p.last_mode = mode;
    ++p.values;
    const float strength = value.amp_low > value.amp_high ? value.amp_low : value.amp_high;
    if (strength > p.peak) p.peak = strength;
    if (strength > 0.01f && p.logged < 6u) {
        ++p.logged;
        Log("hid: P%u vibration #%llu (%s, mode %llu): low %.3f @ %.0f Hz, high %.3f @ %.0f Hz",
            p.index + 1u, static_cast<unsigned long long>(p.values), SideName(side),
            static_cast<unsigned long long>(mode), value.amp_low, value.freq_low, value.amp_high,
            value.freq_high);
    }
    if ((p.values & 16383u) == 0u) { // about every 40 s at 200 values a second per side
        Log("hid: P%u %llu vibration values, strongest %.3f lately (%s)", p.index + 1u,
            static_cast<unsigned long long>(p.values), p.peak,
            p.route == Route::Pcm ? "actuators" : (p.route == Route::Motors ? "motors" : "nothing plays"));
        p.peak = 0.0f;
    }
    p.box.Push(side, value, haptics::LawForMode(mode));
    if (p.route == Route::None && (value.amp_low > kStartAmplitude || value.amp_high > kStartAmplitude)) {
        (void)StartLocked(p);
    }
    pthread_mutex_unlock(&p.mtx);
}

void PadHaptics::StopAll() {
    closed_.store(true, std::memory_order_release);
    for (uint32_t i = 0; i < kPlayers; ++i) {
        Player& p = players_[i];
        pthread_mutex_lock(&p.mtx);
        const int32_t handle = p.pad_handle;
        pthread_mutex_unlock(&p.mtx);
        StopPlayer(p, handle);
        pthread_mutex_lock(&p.mtx);
        p.tries = 0;
        p.next_try_ns = 0;
        p.logged = 0;
        pthread_mutex_unlock(&p.mtx);
    }
}

haptics::VibrationValue PadHaptics::Last(uint32_t player, uint32_t side) const {
    if (player >= kPlayers) return {};
    const Player& p = players_[player];
    pthread_mutex_lock(&p.mtx);
    const haptics::VibrationValue v = p.last[side & 1u];
    pthread_mutex_unlock(&p.mtx);
    return v;
}

uint64_t PadHaptics::LastMode(uint32_t player) const {
    if (player >= kPlayers) return 0;
    const Player& p = players_[player];
    pthread_mutex_lock(&p.mtx);
    const uint64_t m = p.last_mode;
    pthread_mutex_unlock(&p.mtx);
    return m;
}

uint64_t PadHaptics::ValueCount(uint32_t player) const {
    if (player >= kPlayers) return 0;
    const Player& p = players_[player];
    pthread_mutex_lock(&p.mtx);
    const uint64_t n = p.values;
    pthread_mutex_unlock(&p.mtx);
    return n;
}

bool PadHaptics::StartLocked(Player& p) {
    if (closed_.load(std::memory_order_acquire) || !p.usable || p.pad_handle < 0 || p.thread_on) return false;
    const uint64_t now = MonotonicNs();
    if (p.tries >= kMaxTries || now < p.next_try_ns) return false;
    ++p.tries;
    p.next_try_ns = now + kRetryNs;
#ifdef MARIACHII_HOST_BUILD
    return false;
#else
    EnsureAudioOutInit();
    int32_t port = sceAudioOutOpen(p.user_id, kVibrationPortType, 0, haptics::kSlotFrames, haptics::kSampleRate,
                                   kFormatS16Stereo);
    bool f32 = false;
    if (port < 0) {
        const int32_t s16_rc = port;
        port = sceAudioOutOpen(p.user_id, kVibrationPortType, 0, haptics::kSlotFrames, haptics::kSampleRate,
                               kFormatF32Stereo);
        f32 = port >= 0;
        if (port < 0) {
            Log("hid: P%u no vibration audio port for user %d (s16 0x%08x, f32 0x%08x)", p.index + 1u,
                p.user_id, static_cast<uint32_t>(s16_rc), static_cast<uint32_t>(port));
        }
    }
    if (port >= 0) {
        const int mode_rc = scePadSetVibrationMode(p.pad_handle, kModeAdvanced);
        if (mode_rc != 0) {
            Log("hid: P%u advanced vibration mode refused (0x%08x)", p.index + 1u, static_cast<uint32_t>(mode_rc));
            (void)sceAudioOutClose(port);
            port = -1;
        }
    }
    if (port >= 0) {
        p.route = Route::Pcm;
        p.port = port;
        p.f32 = f32;
    } else {
        const int mode_rc = scePadSetVibrationMode(p.pad_handle, kModeCompatible);
        if (mode_rc != 0) {
            Log("hid: P%u compatible vibration mode refused too (0x%08x): no vibration", p.index + 1u,
                static_cast<uint32_t>(mode_rc));
            return false;
        }
        p.route = Route::Motors;
        p.port = -1;
    }
    p.stop.store(false, std::memory_order_release);
    if (pthread_create(&p.thread, nullptr, WorkerEntry, &p) != 0) {
        Log("hid: P%u vibration thread not started", p.index + 1u);
        if (p.port >= 0) {
            (void)sceAudioOutClose(p.port);
            p.port = -1;
        }
        (void)scePadSetVibrationMode(p.pad_handle, kModeCompatible);
        p.route = Route::None;
        return false;
    }
    p.thread_on = true;
    if (p.route == Route::Pcm) {
        Log("hid: P%u HD haptics on the actuators (user %d, port %d, %s)", p.index + 1u, p.user_id, p.port,
            p.f32 ? "f32" : "s16");
    } else {
        Log("hid: P%u vibration on the motors (user %d)", p.index + 1u, p.user_id);
    }
    return true;
#endif
}

void PadHaptics::StopPlayer(Player& p, int32_t pad_handle) {
    pthread_mutex_lock(&p.mtx);
    const bool joining = p.thread_on;
    p.stop.store(true, std::memory_order_release);
    pthread_mutex_unlock(&p.mtx);
    if (joining) pthread_join(p.thread, nullptr); // the worker takes p.mtx: not held here

    pthread_mutex_lock(&p.mtx);
    p.thread_on = false;
#ifndef MARIACHII_HOST_BUILD
    if (p.port >= 0) {
        (void)sceAudioOutOutput(p.port, nullptr);
        (void)sceAudioOutClose(p.port);
    }
    if (p.route != Route::None && pad_handle >= 0) {
        (void)scePadSetVibrationMode(pad_handle, kModeCompatible);
        const MotorBytes still{0, 0};
        (void)scePadSetVibration(pad_handle, &still);
    }
#else
    (void)pad_handle;
#endif
    if (p.route != Route::None) Log("hid: P%u vibration stopped", p.index + 1u);
    p.port = -1;
    p.route = Route::None;
    p.box.Clear();
    pthread_mutex_unlock(&p.mtx);
}

void* PadHaptics::WorkerEntry(void* arg) {
    Player& p = *static_cast<Player*>(arg);
#ifndef MARIACHII_HOST_BUILD
    (void)scePthreadSetaffinity(pthread_self(), 0x0022ull); // with the audio output: CPUs 1,5
    (void)scePthreadSetprio(pthread_self(), 550);           // as the audio output
#endif
    auto route = [&p]() {
        pthread_mutex_lock(&p.mtx);
        const Route r = p.route;
        pthread_mutex_unlock(&p.mtx);
        return r;
    };
    if (route() == Route::Pcm) p.owner->RunPcm(p);
    if (route() == Route::Motors) p.owner->RunMotors(p); // also after the port failed
    return nullptr;
}

void PadHaptics::RunPcm(Player& p) {
#ifndef MARIACHII_HOST_BUILD
    pthread_mutex_lock(&p.mtx);
    const int32_t port = p.port;
    const bool f32 = p.f32;
    const int32_t handle = p.pad_handle;
    pthread_mutex_unlock(&p.mtx);
    haptics::Synth synth;
    float pcm[haptics::kSlotFrames * 2u];
    int16_t pcm16[haptics::kSlotFrames * 2u];
    uint32_t failures = 0;
    uint64_t errors = 0;
    while (!p.stop.load(std::memory_order_acquire)) {
        haptics::SideTarget targets[2];
        pthread_mutex_lock(&p.mtx);
        const bool audible = p.box.TakeSlot(targets);
        pthread_mutex_unlock(&p.mtx);
        if (audible || !synth.Quiet()) {
            synth.Render(targets, pcm, haptics::kSlotFrames);
        } else {
            std::memset(pcm, 0, sizeof(pcm)); // nothing to play: no sines to compute
        }
        const void* out = pcm;
        if (!f32) {
            for (uint32_t i = 0; i < haptics::kSlotFrames * 2u; ++i) {
                pcm16[i] = static_cast<int16_t>(std::lround(pcm[i] * 32767.0f));
            }
            out = pcm16;
        }
        const int rc = sceAudioOutOutput(port, out);
        if (rc >= 0) {
            failures = 0;
            continue;
        }
        if (++errors <= 3u) Log("hid: P%u vibration port write failed (0x%08x)", p.index + 1u, static_cast<uint32_t>(rc));
        if (++failures >= kFailuresToMotors) {
            Log("hid: P%u vibration port failed %u times in a row: the motors play instead", p.index + 1u, failures);
            pthread_mutex_lock(&p.mtx);
            (void)sceAudioOutClose(port);
            p.port = -1;
            const bool motors = scePadSetVibrationMode(handle, kModeCompatible) == 0;
            p.route = motors ? Route::Motors : Route::None;
            pthread_mutex_unlock(&p.mtx);
            return; // WorkerEntry goes on with RunMotors
        }
        usleep(2000);
    }
#else
    (void)p;
#endif
}

void PadHaptics::RunMotors(Player& p) {
#ifndef MARIACHII_HOST_BUILD
    pthread_mutex_lock(&p.mtx);
    const int32_t handle = p.pad_handle;
    pthread_mutex_unlock(&p.mtx);
    haptics::MotorLevels sent{};
    bool ever = false;
    while (!p.stop.load(std::memory_order_acquire)) {
        haptics::SideTarget targets[2];
        pthread_mutex_lock(&p.mtx);
        (void)p.box.TakeSlot(targets, kMotorStepFrames);
        pthread_mutex_unlock(&p.mtx);
        const haptics::MotorLevels m = haptics::MotorsFor(targets);
        if (!ever || m.large != sent.large || m.small != sent.small) {
            const MotorBytes bytes{m.large, m.small};
            (void)scePadSetVibration(handle, &bytes);
            sent = m;
            ever = true;
        }
        usleep(10000);
    }
#else
    (void)p;
#endif
}

} // namespace mariachii::platform
