// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/framegen/adaptive_scheduler.h"

#include <algorithm>
#include <cmath>

namespace mariachii::gpu {

void AdaptiveFrameGenScheduler::Configure(const Config& cfg) {
    const bool mode_changed = (cfg_.enabled != cfg.enabled);
    cfg_ = cfg;
    if (cfg_.target_fps < 30u) cfg_.target_fps = 30u;
    if (cfg_.target_fps > 360u) cfg_.target_fps = 360u;
    if (cfg_.display_refresh_mhz == 0u) cfg_.display_refresh_mhz = 60000u;
    if (cfg_.max_generated_per_pair == 0u) cfg_.max_generated_per_pair = 1u;
    if (cfg_.max_generated_per_pair >= kMaxPlanSlots) {
        cfg_.max_generated_per_pair = kMaxPlanSlots - 1u;
    }
    cfg_.edge_snap_eps = std::clamp(cfg_.edge_snap_eps, 0.001f, 0.15f);
    if (cfg_.discontinuity_ns < 50'000'000ull) {
        cfg_.discontinuity_ns = 50'000'000ull;
    }
    if (mode_changed) {
        Reset();
    }
}

void AdaptiveFrameGenScheduler::Reset() {
    has_prev_ = false;
    prev_real_ns_ = 0;
    next_output_ns_ = 0;
    ema_source_dt_ns_ = 0.0;
    ema_slots_per_real_ = 1.0;
}

uint32_t AdaptiveFrameGenScheduler::EffectiveTargetMilliHz() const {
    uint32_t target_mhz = cfg_.target_fps * 1000u;
    if (cfg_.cap_to_display && cfg_.display_refresh_mhz > 0u) {
        // Match standard NTSC broadcast rates (59.94 Hz for 60, 119.88 Hz for 120) cleanly
        // when the connected display is within 0.5% of the requested target, and cap whenever
        // the display cannot refresh as fast as target_fps.
        if (cfg_.display_refresh_mhz < target_mhz) {
            target_mhz = cfg_.display_refresh_mhz;
        }
    }
    return target_mhz;
}

uint64_t AdaptiveFrameGenScheduler::TargetPeriodNs() const {
    const uint32_t eff_mhz = EffectiveTargetMilliHz();
    if (eff_mhz == 0u) return 16'666'667ull;
    return 1'000'000'000'000ull / static_cast<uint64_t>(eff_mhz);
}

bool AdaptiveFrameGenScheduler::WantsHighRefreshOutput() const {
    return cfg_.enabled && cfg_.target_fps > 60u && cfg_.display_refresh_mhz > 61000u;
}

AdaptiveFrameGenScheduler::SchedulePlan AdaptiveFrameGenScheduler::OnRealFrame(
    uint64_t now_ns, uint32_t max_gen_override) {
    SchedulePlan plan{};
    const uint64_t period_ns = TargetPeriodNs();
    plan.target_period_ns = period_ns;
    ++total_real_frames_;

    auto emit_passthrough_curr = [&]() {
        plan.passthrough_only = true;
        plan.slot_count = 1u;
        plan.generated_count = 0u;
        plan.slots[0] = PresentSlot{1.0f, SlotKind::PassthroughCurr, now_ns};
        ++total_output_frames_;
    };

    if (!cfg_.enabled) {
        prev_real_ns_ = now_ns;
        has_prev_ = false;
        next_output_ns_ = now_ns + period_ns;
        emit_passthrough_curr();
        return plan;
    }

    if (!has_prev_ || now_ns <= prev_real_ns_) {
        has_prev_ = true;
        prev_real_ns_ = now_ns;
        next_output_ns_ = now_ns + period_ns;
        emit_passthrough_curr();
        return plan;
    }

    const uint64_t dt_ns = now_ns - prev_real_ns_;
    plan.source_dt_ns = dt_ns;

    // Discontinuity / loading screen / pause: never interpolate across a huge gap.
    if (dt_ns > cfg_.discontinuity_ns) {
        ++discontinuities_;
        prev_real_ns_ = now_ns;
        next_output_ns_ = now_ns + period_ns;
        ema_source_dt_ns_ = 0.0;
        ema_slots_per_real_ = 1.0;
        emit_passthrough_curr();
        return plan;
    }

    // Single-frame hitch/compile spike guard: if a healthy game suddenly stalls >2x its
    // smoothed cadence AND >4.5 output periods (e.g. a 45 ms shader compile hitch at 60 FPS),
    // present the real frame cleanly without flooding the FIFO with smeared frames.
    if (ema_source_dt_ns_ > 1.0 &&
        static_cast<double>(dt_ns) > ema_source_dt_ns_ * 2.0 &&
        dt_ns > (period_ns * 9ull) / 2ull) {
        prev_real_ns_ = now_ns;
        next_output_ns_ = now_ns + period_ns;
        ema_source_dt_ns_ = ema_source_dt_ns_ * 0.90 + static_cast<double>(dt_ns) * 0.10;
        ema_slots_per_real_ = ema_slots_per_real_ * 0.85 + 0.15;
        emit_passthrough_curr();
        return plan;
    }

    // Update smoothed source frame interval.
    if (ema_source_dt_ns_ <= 0.0) {
        ema_source_dt_ns_ = static_cast<double>(dt_ns);
    } else {
        ema_source_dt_ns_ = ema_source_dt_ns_ * 0.85 + static_cast<double>(dt_ns) * 0.15;
    }

    const uint32_t eff_max_gen =
        (max_gen_override == UINT32_MAX)
            ? cfg_.max_generated_per_pair
            : std::min(cfg_.max_generated_per_pair, max_gen_override);

    // A steady source at 1/2, 1/3 or 1/4 of the target needs the same slots for every pair. The phase
    // accumulator below would turn frame time jitter into pairs with one slot too many or few. Frames are
    // timed when recorded, but shown on an even vblank cadence, so judge the smoothed interval alone.
    if (cfg_.lock_integer_ratio) {
        const double ratio = ema_source_dt_ns_ / static_cast<double>(period_ns);
        const uint32_t n = static_cast<uint32_t>(std::lround(ratio));
        if (n >= 2u && n <= kMaxPlanSlots && n - 1u <= eff_max_gen && std::abs(ratio - n) < 0.3) {
            for (uint32_t i = 0u; i < n; ++i) {
                const bool last = (i + 1u == n);
                plan.slots[i] = PresentSlot{last ? 1.0f : static_cast<float>(i + 1u) / static_cast<float>(n),
                                            last ? SlotKind::PassthroughCurr : SlotKind::Generated,
                                            now_ns + static_cast<uint64_t>(i) * period_ns};
            }
            plan.slot_count = n;
            plan.generated_count = n - 1u;
            plan.passthrough_only = false;
            prev_real_ns_ = now_ns;
            next_output_ns_ = now_ns + period_ns;
            total_generated_frames_ += n - 1u;
            total_output_frames_ += n;
            ema_slots_per_real_ = ema_slots_per_real_ * 0.85 + static_cast<double>(n) * 0.15;
            return plan;
        }
    }

    // If source frame rate already meets or exceeds effective target FPS (within 2% tolerance),
    // or GPU headroom budget temporarily allows 0 generated frames, bypass synthesis cleanly.
    if (eff_max_gen == 0u || dt_ns <= period_ns + period_ns / 50ull) {
        prev_real_ns_ = now_ns;
        next_output_ns_ = now_ns + period_ns;
        ema_slots_per_real_ = ema_slots_per_real_ * 0.85 + 0.15;
        emit_passthrough_curr();
        return plan;
    }

    // When GPU headroom dynamically caps generated frames below what the source interval demands
    // (e.g. 30 FPS heavy scene capped to 1 generated frame instead of 3), distribute the capped
    // generated + real slots evenly across `dt_ns` (e.g. t=0.50 @ +0ms, t=1.00 @ +dt/2) so output
    // pacing stays smooth rather than bunching early at t=0.25 followed by a long gap.
    if (max_gen_override != UINT32_MAX && eff_max_gen < cfg_.max_generated_per_pair &&
        dt_ns > period_ns * static_cast<uint64_t>(eff_max_gen + 1u) + period_ns / 4u) {
        const uint32_t total_slots = std::min<uint32_t>(eff_max_gen + 1u, kMaxPlanSlots);
        const uint64_t paced_period_ns = std::max<uint64_t>(period_ns, dt_ns / static_cast<uint64_t>(total_slots));
        plan.target_period_ns = paced_period_ns;
        for (uint32_t i = 0u; i < total_slots; ++i) {
            const bool is_last = (i + 1u == total_slots);
            PresentSlot slot{};
            slot.t = is_last ? 1.0f : (static_cast<float>(i + 1u) / static_cast<float>(total_slots));
            slot.kind = is_last ? SlotKind::PassthroughCurr : SlotKind::Generated;
            slot.target_present_ns = now_ns + static_cast<uint64_t>(i) * paced_period_ns;
            plan.slots[i] = slot;
        }
        plan.slot_count = total_slots;
        plan.generated_count = total_slots - 1u;
        plan.passthrough_only = (plan.generated_count == 0u);
        prev_real_ns_ = now_ns;
        next_output_ns_ = now_ns + paced_period_ns;
        total_generated_frames_ += plan.generated_count;
        total_output_frames_ += plan.slot_count;
        ema_slots_per_real_ = ema_slots_per_real_ * 0.85 + static_cast<double>(plan.slot_count) * 0.15;
        return plan;
    }

    // Re-anchor output clock if it drifted behind prev_real_ns_ (e.g. after a stall).
    if (next_output_ns_ <= prev_real_ns_) {
        next_output_ns_ = prev_real_ns_ + period_ns;
    }

    // Schedule every adaptive presentation instant falling within (prev_real_ns_, now_ns]
    // using a continuous phase accumulator (pure adaptive target pacing, supporting arbitrary
    // fractional ratios like 48 -> 120 FPS = 2.5x without fixed multipliers).
    const double inv_dt = 1.0 / static_cast<double>(dt_ns);
    const float eps = cfg_.edge_snap_eps;
    const uint64_t edge_tol_ns = static_cast<uint64_t>(std::llround(static_cast<double>(dt_ns) * eps));

    uint32_t out_n = 0u;
    uint32_t gen_n = 0u;
    while (next_output_ns_ <= now_ns + edge_tol_ns && out_n < kMaxPlanSlots) {
        const double raw_t = (next_output_ns_ >= prev_real_ns_)
                                 ? static_cast<double>(next_output_ns_ - prev_real_ns_) * inv_dt
                                 : 0.0;
        const float t = static_cast<float>(std::clamp(raw_t, 0.0, 1.0));
        PresentSlot slot{};
        slot.t = t;
        // Anchor presentation timing FORWARD from `now_ns` so follow-up slots pace smoothly
        // across upcoming VBlanks instead of bursting in the past and overflowing FIFO queues.
        slot.target_present_ns = now_ns + static_cast<uint64_t>(out_n) * period_ns;
        if (t <= eps) {
            slot.t = 0.0f;
            slot.kind = SlotKind::PassthroughPrev;
        } else if (t >= 1.0f - eps) {
            slot.t = 1.0f;
            slot.kind = SlotKind::PassthroughCurr;
        } else {
            if (gen_n >= eff_max_gen) {
                // Respect per-pair GPU budget cap; advance clock to real frame cleanly.
                next_output_ns_ = now_ns + period_ns;
                slot.t = 1.0f;
                slot.kind = SlotKind::PassthroughCurr;
                slot.target_present_ns = now_ns + static_cast<uint64_t>(out_n) * period_ns;
                plan.slots[out_n++] = slot;
                break;
            }
            slot.kind = SlotKind::Generated;
            ++gen_n;
        }
        plan.slots[out_n++] = slot;
        next_output_ns_ += period_ns;
        // If we snapped to PassthroughCurr right at/past now_ns, stop this source pair.
        if (slot.kind == SlotKind::PassthroughCurr) {
            break;
        }
    }

    // If next_output_ns_ jumped beyond now_ns + edge_tol_ns without emitting any slot
    // (can happen briefly when source FPS temporarily spikes), still present nothing or
    // ensure we never stall: if out_n == 0 and next_output_ns_ > now_ns + period_ns, clamp.
    if (out_n == 0u) {
        // Carry phase smoothly into the next source pair; caller displays previous frame
        // until next_output_ns_ lands inside the next interval, OR if phase is close, passthrough.
        if (next_output_ns_ > now_ns + period_ns) {
            next_output_ns_ = now_ns + period_ns;
            emit_passthrough_curr();
        } else {
            plan.passthrough_only = true;
            plan.slot_count = 0u;
            plan.generated_count = 0u;
        }
        prev_real_ns_ = now_ns;
        return plan;
    }

    plan.slot_count = out_n;
    plan.generated_count = gen_n;
    plan.passthrough_only = (gen_n == 0u);
    prev_real_ns_ = now_ns;

    total_generated_frames_ += gen_n;
    total_output_frames_ += out_n;
    ema_slots_per_real_ = ema_slots_per_real_ * 0.85 + static_cast<double>(out_n) * 0.15;
    return plan;
}

void AdaptiveFrameGenScheduler::NotifyDroppedSlots(uint32_t dropped_slots) {
    if (dropped_slots == 0u) return;
    if (total_output_frames_ > dropped_slots) total_output_frames_ -= dropped_slots;
    ema_slots_per_real_ = std::max(1.0, ema_slots_per_real_ - static_cast<double>(dropped_slots) * 0.15);
}

AdaptiveFrameGenScheduler::Telemetry AdaptiveFrameGenScheduler::GetTelemetry() const {
    Telemetry t{};
    t.effective_target_fps = static_cast<float>(EffectiveTargetMilliHz()) * 0.001f;
    if (ema_source_dt_ns_ > 1.0) {
        t.source_fps = static_cast<float>(1'000'000'000.0 / ema_source_dt_ns_);
        t.output_fps = t.source_fps * static_cast<float>(ema_slots_per_real_);
    }
    t.total_real_frames = total_real_frames_;
    t.total_generated_frames = total_generated_frames_;
    t.total_output_frames = total_output_frames_;
    t.discontinuities = discontinuities_;
    return t;
}

} // namespace mariachii::gpu
