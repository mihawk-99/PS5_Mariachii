#pragma once
// HD rumble on the DualSense's voice coils: the guest's vibration values, a low and a high band
// per side, each with its own amplitude and frequency, rendered as the 48 kHz signal the pad's
// two actuators play. Pure (no PS5 calls, no locks): platform/ps5/pad_haptics.cpp feeds it and
// the host tests compile it.
//
// The rendering follows RenHDrum's DualSense synthesizer (https://github.com/trzz1214/RenHDrum,
// v0.7.1, src/dualsense/haptics.rs and src/nx2.rs, Copyright (c) 2026 Three-Dola, MIT OR
// Apache-2.0; see NOTICE.md): each side is the sum of two sines at the game's own frequencies,
// amplitudes and frequencies glide with a 4 ms one-pole filter so steps do not click, the output
// stays under 0.8 of full scale for the actuators, and the guest's values are taken once per
// 256-frame slot (5.33 ms). Switch 2 software sends a value every 5 ms with mode 2: within a slot
// the strongest value wins, so a one-packet menu tick followed by a zero is not lost. Amplitude
// laws: mode 2 (Switch 2) min(1, 3.5 a^0.75) with a floor at 0.001, other modes sqrt(a). A side
// that gets no value for a second goes silent (games often stop by no longer sending).

#include <cmath>
#include <cstdint>

namespace mariachii::platform::haptics {

// nn::hid::VibrationValue
struct VibrationValue {
    float amp_low = 0.0f;
    float freq_low = 160.0f;
    float amp_high = 0.0f;
    float freq_high = 320.0f;
};
static_assert(sizeof(VibrationValue) == 16);

static constexpr uint32_t kSampleRate = 48000u;
static constexpr uint32_t kSlotFrames = 256u;           // one guest value per slot: 5.33 ms
static constexpr uint32_t kSilenceAfterFrames = 48000u; // 1 s without a value: silence
static constexpr float kOutputCeiling = 0.8f;           // of full scale, for the actuators
static constexpr float kMinHz = 20.0f;
static constexpr float kMaxHz = 1000.0f;
static constexpr float kDefaultLowHz = 160.0f;
static constexpr float kDefaultHighHz = 320.0f;
static constexpr double kGlideMs = 4.0;

enum class Law : uint8_t { Switch1, Switch2 };
inline Law LawForMode(uint64_t mode) { return mode == 2u ? Law::Switch2 : Law::Switch1; }

// A band's amplitude as the actuator is to play it, 0..1.
inline float ShapeAmplitude(float a, Law law) {
    if (!(a > 0.0f)) return 0.0f; // also NaN
    if (a > 1.0f) a = 1.0f;
    if (law == Law::Switch2) {
        if (a <= 0.001f) return 0.0f;
        const float v = 3.5f * std::pow(a, 0.75f);
        return v > 1.0f ? 1.0f : v;
    }
    return std::sqrt(a);
}

inline float ClampHz(float hz, float fallback) {
    if (!(hz > 0.0f) || !std::isfinite(hz)) return fallback;
    return hz < kMinHz ? kMinHz : (hz > kMaxHz ? kMaxHz : hz);
}

// One side's target: both bands shaped, their sum kept at most 1.
struct SideTarget {
    float amp_low = 0.0f;
    float freq_low = kDefaultLowHz;
    float amp_high = 0.0f;
    float freq_high = kDefaultHighHz;
};

inline SideTarget MakeSide(const VibrationValue& v, Law law) {
    SideTarget s;
    s.amp_low = ShapeAmplitude(v.amp_low, law);
    s.amp_high = ShapeAmplitude(v.amp_high, law);
    s.freq_low = ClampHz(v.freq_low, kDefaultLowHz);
    s.freq_high = ClampHz(v.freq_high, kDefaultHighHz);
    const float sum = s.amp_low + s.amp_high;
    if (sum > 1.0f) {
        s.amp_low /= sum;
        s.amp_high /= sum;
    }
    return s;
}

inline float RawStrength(const VibrationValue& v) {
    auto band = [](float a) { return (a > 0.0f) ? (a > 1.0f ? 1.0f : a) : 0.0f; };
    return band(v.amp_low) + band(v.amp_high);
}

inline bool Audible(const SideTarget& s) { return s.amp_low > 0.0f || s.amp_high > 0.0f; }

// What the guest asked for since the last slot, per side (0 left, 1 right). Not thread-safe:
// the owner locks around Push and TakeSlot.
class SlotMailbox {
public:
    void Push(uint32_t side, const VibrationValue& v, Law law) {
        Side& s = sides_[side & 1u];
        const SideTarget shaped = MakeSide(v, law);
        const float strength = RawStrength(v);
        s.latest = shaped;
        s.latest_strength = strength;
        if (!s.dirty || law != Law::Switch2 || strength >= s.slot_strength) {
            s.slot = shaped;
            s.slot_strength = strength;
        }
        s.dirty = true;
        frames_since_push_ = 0u;
    }

    // The targets for the next `frames` of output; false when both sides are silent.
    bool TakeSlot(SideTarget out[2], uint32_t frames = kSlotFrames) {
        if (frames_since_push_ < kSilenceAfterFrames) frames_since_push_ += frames;
        if (frames_since_push_ >= kSilenceAfterFrames) {
            for (Side& s : sides_) s = Side{};
        }
        bool audible = false;
        for (uint32_t i = 0; i < 2u; ++i) {
            Side& s = sides_[i];
            out[i] = s.slot;
            audible = audible || Audible(s.slot);
            s.slot = s.latest;
            s.slot_strength = s.latest_strength;
            s.dirty = false;
        }
        return audible;
    }

    void Clear() {
        for (Side& s : sides_) s = Side{};
        frames_since_push_ = kSilenceAfterFrames;
    }

private:
    struct Side {
        SideTarget slot{};
        float slot_strength = 0.0f;
        SideTarget latest{};
        float latest_strength = 0.0f;
        bool dirty = false;
    };
    Side sides_[2]{};
    uint32_t frames_since_push_ = kSilenceAfterFrames;
};

// Two voices, one per actuator; renders interleaved stereo (left, right).
class Synth {
public:
    explicit Synth(float gain = 1.0f) { SetGain(gain); }

    void SetGain(float gain) {
        if (!(gain > 0.0f)) gain = 0.0f;
        if (gain > 1.0f) gain = 1.0f;
        gain_ = kOutputCeiling * gain;
    }

    void Render(const SideTarget targets[2], float* stereo, uint32_t frames) {
        for (uint32_t f = 0; f < frames; ++f) {
            stereo[2u * f] = Next(voices_[0], targets[0]);
            stereo[2u * f + 1u] = Next(voices_[1], targets[1]);
        }
    }

    // True once both voices have faded out (nothing left to play).
    bool Quiet() const {
        for (const Voice& v : voices_) {
            if (v.amp_low > 1e-4f || v.amp_high > 1e-4f) return false;
        }
        return true;
    }

private:
    struct Voice {
        double phase_low = 0.0;
        double phase_high = 0.0;
        float amp_low = 0.0f;
        float amp_high = 0.0f;
        float freq_low = kDefaultLowHz;
        float freq_high = kDefaultHighHz;
    };

    float Next(Voice& v, const SideTarget& t) const {
        v.amp_low += (t.amp_low - v.amp_low) * kGlide;
        v.amp_high += (t.amp_high - v.amp_high) * kGlide;
        v.freq_low += (t.freq_low - v.freq_low) * kGlide;
        v.freq_high += (t.freq_high - v.freq_high) * kGlide;
        v.phase_low += static_cast<double>(v.freq_low) / kSampleRate;
        v.phase_high += static_cast<double>(v.freq_high) / kSampleRate;
        if (v.phase_low >= 1.0) v.phase_low -= 1.0;
        if (v.phase_high >= 1.0) v.phase_high -= 1.0;
        constexpr double kTwoPi = 6.283185307179586;
        double s = v.amp_low * std::sin(kTwoPi * v.phase_low) + v.amp_high * std::sin(kTwoPi * v.phase_high);
        s = s > 1.0 ? 1.0 : (s < -1.0 ? -1.0 : s);
        return static_cast<float>(s * gain_);
    }

    // One-pole coefficient for kGlideMs at 48 kHz: 1 - exp(-1000 / (48000 * 4)).
    static constexpr float kGlide = 0.00519477f;
    Voice voices_[2]{};
    float gain_ = kOutputCeiling;
};

// The pad's two motors (compatible mode) when its actuators cannot be driven: the low bands on
// the heavy motor, the high bands on the light one, the stronger side of each. 0..255.
struct MotorLevels {
    uint8_t large = 0;
    uint8_t small = 0;
};

inline MotorLevels MotorsFor(const SideTarget targets[2]) {
    float large = 0.0f, small = 0.0f;
    for (uint32_t i = 0; i < 2u; ++i) {
        large = targets[i].amp_low > large ? targets[i].amp_low : large;
        small = targets[i].amp_high > small ? targets[i].amp_high : small;
    }
    MotorLevels m;
    m.large = static_cast<uint8_t>(std::lround((large > 1.0f ? 1.0f : large) * 255.0f));
    m.small = static_cast<uint8_t>(std::lround((small > 1.0f ? 1.0f : small) * 255.0f));
    return m;
}

// nn::hid::VibrationDeviceHandle {u8 style index, u8 npad id, u8 device index, u8 reserved}:
// the player (0..7; handheld is player 1's pad) and the side (0 left, 1 right). False when the
// handle names no player.
inline bool PlayerAndSide(uint32_t handle, uint32_t* player, uint32_t* side) {
    const uint32_t npad_id = (handle >> 8) & 0xFFu;
    const uint32_t device = (handle >> 16) & 0xFFu;
    if (npad_id < 8u) {
        *player = npad_id;
    } else if (npad_id == 0x20u) {
        *player = 0u;
    } else {
        return false;
    }
    *side = device & 1u;
    return true;
}

} // namespace mariachii::platform::haptics
