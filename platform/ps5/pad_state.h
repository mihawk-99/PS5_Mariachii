#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

extern "C" {
int sceUserServiceInitialize(const void* params);
int sceUserServiceGetInitialUser(int32_t* user_id);
int sceUserServiceGetLoginUserIdList(void* login_user_id_list);
int scePadInit(void);
int scePadOpen(int32_t user_id, int32_t port_type, int32_t index, const void* params);
int scePadGetHandle(int32_t user_id, int32_t port_type, int32_t index);
int scePadReadState(int32_t handle, void* sample);
int scePadRead(int32_t handle, void* samples, int32_t capacity);
int scePadClose(int32_t handle);
int scePadSetMotionSensorState(int32_t handle, bool enable);
int scePadSetTiltCorrectionState(int32_t handle, bool enable);
int scePadSetAngularVelocityDeadbandState(int32_t handle, bool enable);
}

namespace mariachii::platform {

static constexpr uint32_t kMaxControllers = 8u;
static constexpr int32_t kInvalidUserId = -1;
static constexpr int32_t kPadPortStandard = 0;
static constexpr int32_t kPadPortSpecial = 2;

// Shared layout used by both menu input and the guest HID service.
struct PadSample {
    uint32_t buttons;
    uint8_t left_x, left_y, right_x, right_y, l2, r2;
    uint8_t pad0[2];
    // Motion sensors, filled while scePadSetMotionSensorState is on: acceleration in G and
    // angular velocity in rad/s, in the DualSense's own frame (the axes SDL reports on a PC).
    float orientation[4];
    float accel[3];
    float gyro[3];
    uint8_t touch[24];
    int32_t connected;
    uint8_t reserved[40];
};
static_assert(sizeof(PadSample) == 120);
static_assert(offsetof(PadSample, accel) == 0x1C);
static_assert(offsetof(PadSample, gyro) == 0x28);
static_assert(offsetof(PadSample, connected) == 0x4C);

inline PadSample NeutralPadSample() {
    PadSample s{};
    s.left_x = 128;
    s.left_y = 128;
    s.right_x = 128;
    s.right_y = 128;
    return s;
}

struct PadSlot {
    int32_t user_id = kInvalidUserId;
    int32_t port_type = kPadPortStandard;
    int32_t index = 0;
    int32_t handle = -1;
    bool owned = false;
    bool connected = false;
    bool motion = false;     // motion sensors turned on for this handle
    int32_t motion_rc = 0;   // scePadSetMotionSensorState's result when they were asked for
};

// Manages up to 8 PS5 DualSense / special controllers with deterministic player
// slot assignment (initial user pinned to Player 1) and live hot-plug refresh.
class MultiPadSet {
public:
    static constexpr uint64_t kRefreshIntervalNs = 500'000'000ull;

    void Init() {
        if (!services_inited_) {
            (void)sceUserServiceInitialize(nullptr);
            (void)scePadInit();
            services_inited_ = true;
        }
        Refresh(0ull, true);
    }

    void Shutdown() {
        for (uint32_t i = 0u; i < kMaxControllers; ++i) {
            CloseSlot(i);
        }
        last_refresh_ns_ = 0ull;
    }

    // Turns the motion sensors on (or off) for every open controller and for those opened later.
    void SetMotionSensors(bool on) {
        motion_wanted_ = on;
        for (uint32_t i = 0u; i < kMaxControllers; ++i) ApplyMotion(i);
    }

    // Discovers newly logged-in PS5 users (and connected special pads) and closes
    // handles for logged-out users while preserving existing player slot assignments.
    // Returns true if any slot handle opened or closed.
    bool Refresh(uint64_t now_ns = 0ull, bool force = false) {
        if (!force && last_refresh_ns_ != 0ull && now_ns != 0ull &&
            now_ns < last_refresh_ns_ + kRefreshIntervalNs) {
            return false;
        }
        last_refresh_ns_ = now_ns;
        if (!services_inited_) {
            (void)sceUserServiceInitialize(nullptr);
            (void)scePadInit();
            services_inited_ = true;
        }

        int32_t active_uids[kMaxControllers];
        uint32_t active_uid_count = 0u;
        auto add_uid = [&](int32_t uid) {
            if (uid < 0 || active_uid_count >= kMaxControllers) return;
            for (uint32_t k = 0u; k < active_uid_count; ++k) {
                if (active_uids[k] == uid) return;
            }
            active_uids[active_uid_count++] = uid;
        };

        int32_t init_uid = kInvalidUserId;
        if (sceUserServiceGetInitialUser(&init_uid) == 0 && init_uid >= 0) {
            add_uid(init_uid);
        }

        // PS5 SceUserServiceLoginUserIdList holds 4 int32_t user IDs; oversize
        // and pre-fill with -1 so future or extended lists remain memory-safe.
        int32_t login_buf[16];
        for (int32_t& id : login_buf) id = kInvalidUserId;
        if (sceUserServiceGetLoginUserIdList(login_buf) == 0) {
            for (uint32_t i = 0u; i < kMaxControllers; ++i) {
                if (login_buf[i] >= 0) add_uid(login_buf[i]);
            }
        }

        bool changed = false;

        // Release slots whose PS5 user is no longer logged in.
        if (active_uid_count > 0u) {
            for (uint32_t s = 0u; s < kMaxControllers; ++s) {
                if (slots_[s].handle < 0) continue;
                bool still_logged_in = false;
                for (uint32_t k = 0u; k < active_uid_count; ++k) {
                    if (active_uids[k] == slots_[s].user_id) {
                        still_logged_in = true;
                        break;
                    }
                }
                if (!still_logged_in) {
                    CloseSlot(s);
                    changed = true;
                }
            }
        }

        auto has_slot = [&](int32_t uid, int32_t port_type, int32_t idx) -> int32_t {
            for (uint32_t s = 0u; s < kMaxControllers; ++s) {
                if (slots_[s].handle >= 0 && slots_[s].user_id == uid &&
                    slots_[s].port_type == port_type && slots_[s].index == idx) {
                    return static_cast<int32_t>(s);
                }
            }
            return -1;
        };
        auto has_handle = [&](int32_t h) -> bool {
            for (uint32_t s = 0u; s < kMaxControllers; ++s) {
                if (slots_[s].handle == h) return true;
            }
            return false;
        };
        auto alloc_free_slot = [&](uint32_t preferred_start) -> int32_t {
            for (uint32_t s = preferred_start; s < kMaxControllers; ++s) {
                if (slots_[s].handle < 0) return static_cast<int32_t>(s);
            }
            for (uint32_t s = 0u; s < preferred_start && s < kMaxControllers; ++s) {
                if (slots_[s].handle < 0) return static_cast<int32_t>(s);
            }
            return -1;
        };

        // 1) Open standard DualSense controller (port_type=0, index=0) for each logged-in user.
        //    Keep initial user pinned to slot 0 (Player 1).
        for (uint32_t k = 0u; k < active_uid_count; ++k) {
            const int32_t uid = active_uids[k];
            if (has_slot(uid, kPadPortStandard, 0) >= 0) continue;
            const uint32_t pref = (uid == init_uid) ? 0u : ((init_uid >= 0) ? 1u : 0u);
            const int32_t dst = alloc_free_slot(pref);
            if (dst < 0) break;
            int32_t h = scePadOpen(uid, kPadPortStandard, 0, nullptr);
            bool owned = (h >= 0);
            if (h < 0) {
                h = scePadGetHandle(uid, kPadPortStandard, 0);
                owned = false;
            }
            if (h >= 0 && !has_handle(h)) {
                slots_[dst] = PadSlot{uid, kPadPortStandard, 0, h, owned, false};
                ApplyMotion(static_cast<uint32_t>(dst));
                changed = true;
            } else if (h >= 0 && owned) {
                scePadClose(h);
            }
        }

        // 2) Probe special/auxiliary port controllers (port_type=2) when free slots remain,
        //    keeping them only when distinct and actively reporting connected != 0.
        for (uint32_t k = 0u; k < active_uid_count; ++k) {
            const int32_t uid = active_uids[k];
            if (has_slot(uid, kPadPortSpecial, 0) >= 0) continue;
            const int32_t dst = alloc_free_slot(1u);
            if (dst < 0) break;
            int32_t h = scePadOpen(uid, kPadPortSpecial, 0, nullptr);
            if (h < 0) continue;
            if (has_handle(h)) {
                scePadClose(h);
                continue;
            }
            PadSample probe{};
            if (scePadReadState(h, &probe) == 0 && probe.connected != 0) {
                slots_[dst] = PadSlot{uid, kPadPortSpecial, 0, h, true, true};
                ApplyMotion(static_cast<uint32_t>(dst));
                changed = true;
            } else {
                scePadClose(h);
            }
        }

        return changed;
    }

    // Polls all open controller slots. Sets `out_connected[i]` true whenever slot `i`
    // is physically connected; masks inputs to neutral if intercepted by PS system UI
    // (bit i of `out_system_mask`). Returns bitmask of connected slots (bit i = slot i connected).
    uint32_t ReadAll(PadSample out_samples[kMaxControllers], bool out_connected[kMaxControllers],
                     uint32_t* out_changed_mask = nullptr, uint32_t* out_system_mask = nullptr) {
        uint32_t conn_mask = 0u;
        uint32_t chg_mask = 0u;
        uint32_t sys_mask = 0u;
        for (uint32_t i = 0u; i < kMaxControllers; ++i) {
            out_samples[i] = NeutralPadSample();
            out_connected[i] = false;
            if (slots_[i].handle < 0) {
                if (slots_[i].connected) {
                    slots_[i].connected = false;
                    chg_mask |= (1u << i);
                }
                continue;
            }
            PadSample cur{};
            const int rc = scePadReadState(slots_[i].handle, &cur);
            if (rc != 0) {
                // Handle invalidated (e.g. session closed or user signed out); reopen on next refresh.
                const bool was_conn = slots_[i].connected;
                CloseSlot(i);
                if (was_conn) chg_mask |= (1u << i);
                continue;
            }
            const bool is_conn = (cur.connected != 0);
            if (is_conn) {
                out_connected[i] = true;
                conn_mask |= (1u << i);
                if ((cur.buttons & 0x80000000u) == 0u) {
                    out_samples[i] = cur;
                } else {
                    out_samples[i].connected = cur.connected;
                    sys_mask |= (1u << i);
                }
            }
            if (is_conn != slots_[i].connected) {
                slots_[i].connected = is_conn;
                chg_mask |= (1u << i);
            }
        }
        if (out_changed_mask) *out_changed_mask = chg_mask;
        if (out_system_mask) *out_system_mask = sys_mask;
        return conn_mask;
    }

    uint32_t OpenCount() const {
        uint32_t n = 0u;
        for (uint32_t i = 0u; i < kMaxControllers; ++i) {
            if (slots_[i].handle >= 0) ++n;
        }
        return n;
    }
    uint32_t ConnectedCount() const {
        uint32_t n = 0u;
        for (uint32_t i = 0u; i < kMaxControllers; ++i) {
            if (slots_[i].handle >= 0 && slots_[i].connected) ++n;
        }
        return n;
    }
    bool AnyOpen() const { return OpenCount() > 0u; }
    const PadSlot& Slot(uint32_t i) const { return slots_[i]; }

private:
    void ApplyMotion(uint32_t i) {
        PadSlot& s = slots_[i];
        if (s.handle < 0 || s.motion == motion_wanted_) return;
        if (motion_wanted_) {
            s.motion_rc = scePadSetMotionSensorState(s.handle, true);
            s.motion = (s.motion_rc == 0);
            // The six-axis filter fuses both sensors and learns the gyroscope's resting rate
            // itself, so the pad's own tilt correction and angular-velocity deadband stay off.
            if (s.motion) {
                (void)scePadSetTiltCorrectionState(s.handle, false);
                (void)scePadSetAngularVelocityDeadbandState(s.handle, false);
            }
        } else {
            (void)scePadSetMotionSensorState(s.handle, false);
            s.motion = false;
        }
    }

    void CloseSlot(uint32_t i) {
        if (slots_[i].handle >= 0 && slots_[i].owned) {
            scePadClose(slots_[i].handle);
        } else if (slots_[i].handle >= 0 && slots_[i].motion) {
            // A handle another owner opened keeps working after this set lets it go.
            (void)scePadSetMotionSensorState(slots_[i].handle, false);
        }
        slots_[i] = PadSlot{};
    }

    PadSlot slots_[kMaxControllers]{};
    uint64_t last_refresh_ns_ = 0ull;
    bool services_inited_ = false;
    bool motion_wanted_ = false;
};

} // namespace mariachii::platform
