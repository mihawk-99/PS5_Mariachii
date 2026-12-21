#pragma once

#include "platform/hd_haptics.h"
#include "platform/ps5/pad_state.h"

#include <atomic>
#include <cstdint>
#include <pthread.h>

namespace mariachii::platform {

// The guest's vibration on each player's DualSense. A player's pad gets a 48 kHz stereo stream on
// the console's vibration audio port for its user (port type 10), with the pad in its advanced
// vibration mode: the left channel drives the left actuator, the right channel the right one,
// rendered by haptics::Synth from the guest's HD rumble values. When the console refuses the port
// or the mode, the pad's two motors play instead (compatible mode). The stream starts at the
// player's first vibration and stops when the pad changes or the game ends; one worker thread per
// stream, blocked in sceAudioOutOutput between 256-frame grains.
//
// The vibration port and the advanced mode are how ProsperoEden (BlackBearReloaded,
// headless/pad_haptics.cpp, GPL-3.0-or-later) drives the DualSense's haptics on PS5; see
// NOTICE.md. Host builds keep the values (Last) and open nothing.
class PadHaptics {
public:
    static constexpr uint32_t kPlayers = kMaxControllers;

    PadHaptics() {
        for (uint32_t i = 0; i < kPlayers; ++i) {
            players_[i].owner = this;
            players_[i].index = i;
        }
    }
    ~PadHaptics() { StopAll(); }
    PadHaptics(const PadHaptics&) = delete;
    PadHaptics& operator=(const PadHaptics&) = delete;

    // A player's controller: its user, its scePad handle (-1: none) and port type. A new pad
    // stops the old one's stream; the next vibration starts one for the new pad.
    void SetPad(uint32_t player, int32_t user_id, int32_t pad_handle, int32_t port_type);

    // One vibration value for a player's side (0 left, 1 right); mode is the guest's vibration
    // mode (2 for Switch 2 software).
    void Submit(uint32_t player, uint32_t side, const haptics::VibrationValue& value, uint64_t mode);

    // Leaving the game: every stream stops, the pads go back to their (still) motors.
    void StopAll();
    // Starting a game: streams may start again.
    void Reopen() { closed_.store(false, std::memory_order_release); }

    // The last value the guest sent for a player's side (neutral before any).
    haptics::VibrationValue Last(uint32_t player, uint32_t side) const;
    uint64_t LastMode(uint32_t player) const;
    uint64_t ValueCount(uint32_t player) const;

private:
    enum class Route : uint8_t { None, Pcm, Motors };

    struct Player {
        PadHaptics* owner = nullptr;
        uint32_t index = 0;
        mutable pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
        haptics::SlotMailbox box{};
        int32_t user_id = kInvalidUserId;
        int32_t pad_handle = -1;
        bool usable = false;
        Route route = Route::None;
        int32_t port = -1;
        bool f32 = false;
        pthread_t thread{};
        bool thread_on = false;
        std::atomic<bool> stop{false};
        uint32_t tries = 0;
        uint64_t next_try_ns = 0;
        haptics::VibrationValue last[2]{};
        uint64_t last_mode = 0;
        uint64_t values = 0;
        uint32_t logged = 0;
        float peak = 0.0f;
    };

    bool StartLocked(Player& p);
    void StopPlayer(Player& p, int32_t pad_handle);
    static void* WorkerEntry(void* arg);
    void RunPcm(Player& p);
    void RunMotors(Player& p);

    Player players_[kPlayers]{};
    std::atomic<bool> closed_{false};
};

} // namespace mariachii::platform
