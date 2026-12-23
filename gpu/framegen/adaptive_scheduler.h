// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <array>
#include <cstdint>

namespace mariachii::gpu {

// Pure Adaptive Frame Generation Scheduler (target-FPS driven, no fixed x2/x3 multipliers).
// Given consecutive source frames at arbitrary variable intervals [ts_prev, ts_curr] and a
// user-selected target FPS (e.g., 60, 75, 90, 120, 144), computes the exact fractional
// interpolation factors t in (0, 1) and monotonic output present timestamps required to
// achieve steady output at min(target_fps, display_refresh_hz).
class AdaptiveFrameGenScheduler {
public:
    static constexpr uint32_t kMaxPlanSlots = 8u;
    static constexpr uint32_t kDefaultMaxGenerated = 6u;
    static constexpr float kDefaultEdgeSnapEps = 0.02f;
    static constexpr uint64_t kDefaultDiscontinuityNs = 200'000'000ull; // 200 ms

    struct Config {
        bool enabled = false;
        uint32_t target_fps = 120u;
        uint32_t display_refresh_mhz = 119880u; // Connected display's max refresh in milliHz
        bool cap_to_display = true;             // Gracefully cap target to connected display refresh
        uint32_t max_generated_per_pair = kDefaultMaxGenerated;
        float edge_snap_eps = kDefaultEdgeSnapEps;
        uint64_t discontinuity_ns = kDefaultDiscontinuityNs;
        bool lock_integer_ratio = false; // same slots for every pair of a steady 1/2, 1/3 or 1/4 rate source
    };

    enum class SlotKind : uint8_t {
        PassthroughPrev = 0, // t <= eps: show previous real frame without synthesis
        Generated = 1,       // eps < t < 1 - eps: synthesize interpolated frame at t
        PassthroughCurr = 2, // t >= 1 - eps: show current real frame without synthesis
    };

    struct PresentSlot {
        float t = 1.0f;                 // Normalized position within [ts_prev, ts_curr]
        SlotKind kind = SlotKind::PassthroughCurr;
        uint64_t target_present_ns = 0; // Paced presentation timestamp for this output frame
    };

    struct SchedulePlan {
        bool passthrough_only = true; // True when disabled, no history, discontinuity, or src >= target
        uint32_t slot_count = 0;      // Number of output presents to emit (1..kMaxPlanSlots)
        uint32_t generated_count = 0; // Count of SlotKind::Generated entries in slots[]
        uint64_t source_dt_ns = 0;    // Interval since previous real frame
        uint64_t target_period_ns = 0;
        std::array<PresentSlot, kMaxPlanSlots> slots{};
    };

    struct Telemetry {
        float source_fps = 0.0f;
        float output_fps = 0.0f;
        float effective_target_fps = 0.0f;
        uint64_t total_real_frames = 0;
        uint64_t total_generated_frames = 0;
        uint64_t total_output_frames = 0;
        uint64_t discontinuities = 0;
    };

    AdaptiveFrameGenScheduler() = default;

    void Configure(const Config& cfg);
    const Config& GetConfig() const { return cfg_; }

    // Clears temporal history (call on resize, pause, menu transition, or mode change).
    void Reset();

    // Effective output target rate in milliHz after applying display refresh cap.
    uint32_t EffectiveTargetMilliHz() const;

    // Effective output frame period in nanoseconds (0 if disabled/invalid).
    uint64_t TargetPeriodNs() const;

    // Whether the display should run in high-refresh (>60 Hz) output cadence.
    bool WantsHighRefreshOutput() const;

    // Plans the exact sequence of interpolated + real output presents for the source
    // interval ending at `now_ns`. Optional `max_gen_override` dynamically caps generated
    // frames for this pair based on live GPU headroom (UINT32_MAX = use configured cap).
    // When GPU headroom caps generated frames below the target ratio, spaces generated + real
    // slots evenly across the interval so frame pacing stays smooth without bursts or judder.
    SchedulePlan OnRealFrame(uint64_t now_ns, uint32_t max_gen_override = UINT32_MAX);

    // Smoothed source frame interval in milliseconds (0.0 until history is established).
    double SmoothedSourceDtMs() const { return ema_source_dt_ns_ * 1e-6; }

    // Records follow-up slots that were cancelled because a newer real frame arrived early,
    // keeping output_fps telemetry accurate to actually-presented frames.
    void NotifyDroppedSlots(uint32_t dropped_slots);

    Telemetry GetTelemetry() const;

private:
    Config cfg_{};
    bool has_prev_ = false;
    uint64_t prev_real_ns_ = 0;
    uint64_t next_output_ns_ = 0;

    // Smoothed telemetry state
    double ema_source_dt_ns_ = 0.0;
    double ema_slots_per_real_ = 1.0;
    uint64_t total_real_frames_ = 0;
    uint64_t total_generated_frames_ = 0;
    uint64_t total_output_frames_ = 0;
    uint64_t discontinuities_ = 0;
};

} // namespace mariachii::gpu
