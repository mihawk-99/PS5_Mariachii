// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/ps5/audio_out.h"
#include "kernel/deadline_sched.h"
#include "platform/hot_config.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
extern "C" {
int sceAudioOutInit(void);
int sceAudioOutOpen(int user_id, int type, int index, uint32_t length, uint32_t frequency, uint32_t format);
int sceAudioOutClose(int handle);
int sceAudioOutOutput(int handle, const void* samples);
int sceAudioOutSetVolume(int handle, int flags, const int* volumes);
int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
int scePthreadSetprio(pthread_t thread, int prio);
}
#endif

namespace mariachii::platform {

bool Ps5AudioOut::Init(ConsumedCallback on_consumed, void* user) {
    if (running_.load(std::memory_order_acquire)) {
        return true;
    }
    on_consumed_ = on_consumed;
    on_consumed_user_ = user;
    pthread_mutex_lock(&ring_mtx_);
    main_ring_.Reset();
    aux_ring_.Reset();
    pthread_mutex_unlock(&ring_mtx_);
    frames_pushed_.store(0, std::memory_order_relaxed);
    frames_output_.store(0, std::memory_order_relaxed);
    underrun_grains_.store(0, std::memory_order_relaxed);
    stop_.store(false, std::memory_order_release);

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
    // sceAudioOutInit() is process-global on PS5 and returns SCE_AUDIO_OUT_ERROR_ALREADY_INIT
    // (0x80260009) on subsequent calls (e.g. launching a title after Home UI MenuAudio ran).
    // Initialize once per process and treat ALREADY_INIT as success.
    static pthread_mutex_t s_init_mtx = PTHREAD_MUTEX_INITIALIZER;
    static bool s_audio_out_inited = false;
    pthread_mutex_lock(&s_init_mtx);
    if (!s_audio_out_inited) {
        const int init_rc = sceAudioOutInit();
        const uint32_t urc = static_cast<uint32_t>(init_rc);
        if (init_rc < 0 && urc != 0x80260009u && urc != 0x80260001u) {
            pthread_mutex_unlock(&s_init_mtx);
            Log("audio_out: sceAudioOutInit failed: 0x%08x", urc);
            return false;
        }
        s_audio_out_inited = true;
    }
    pthread_mutex_unlock(&s_init_mtx);
    // user_id=0xff (system default), type=0 (MAIN), index=0, grain=256, rate=48000, format=1 (S16_STEREO)
    port_handle_ = sceAudioOutOpen(0xff, 0, 0, kGrainFrames, kSampleRate, 1u);
    if (port_handle_ < 0) {
        Log("audio_out: sceAudioOutOpen failed: 0x%08x", static_cast<uint32_t>(port_handle_));
        port_handle_ = -1;
        return false;
    }
    int vols[8]{};
    for (int i = 0; i < 8; ++i) vols[i] = 0x8000;
    (void)sceAudioOutSetVolume(port_handle_, 3, vols);

    if (pthread_create(&thread_, nullptr, ThreadEntry, this) != 0) {
        (void)sceAudioOutClose(port_handle_);
        port_handle_ = -1;
        Log("audio_out: pthread_create failed");
        return false;
    }
    thread_started_ = true;
    running_.store(true, std::memory_order_release);
    Log("audio_out: PS5 libSceAudioOut ready (handle=%d, 48000 Hz stereo S16, grain=%u)",
        port_handle_, kGrainFrames);
    return true;
#else
    running_.store(true, std::memory_order_release);
    return true;
#endif
}

void Ps5AudioOut::Shutdown() {
    if (!running_.exchange(false, std::memory_order_acq_rel) && !thread_started_ && port_handle_ < 0) {
        return;
    }
    stop_.store(true, std::memory_order_release);
#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
    if (thread_started_) {
        pthread_join(thread_, nullptr);
        thread_started_ = false;
    }
    if (port_handle_ >= 0) {
        (void)sceAudioOutOutput(port_handle_, nullptr);
        (void)sceAudioOutClose(port_handle_);
        port_handle_ = -1;
    }
#endif
}

void Ps5AudioOut::SetMasterVolume(float vol) {
    if (vol < 0.0f) vol = 0.0f;
    if (vol > 1.0f) vol = 1.0f;
    master_vol_.store(vol, std::memory_order_relaxed);
}

size_t Ps5AudioOut::BufferedFrames() const {
    pthread_mutex_lock(&ring_mtx_);
    const size_t b = main_ring_.buffered;
    pthread_mutex_unlock(&ring_mtx_);
    return b;
}

size_t Ps5AudioOut::AuxBufferedFrames() const {
    pthread_mutex_lock(&ring_mtx_);
    const size_t b = aux_ring_.buffered;
    pthread_mutex_unlock(&ring_mtx_);
    return b;
}

void Ps5AudioOut::ClearAux() {
    pthread_mutex_lock(&ring_mtx_);
    aux_ring_.Reset();
    pthread_mutex_unlock(&ring_mtx_);
}

void Ps5AudioOut::RingChannel::Push(const int16_t* interleaved_lr, size_t stereo_frames,
                                    size_t max_latency_frames) {
    // Cap ring lag (default ~80 ms) so audio never drifts behind gameplay after a pause or load spike.
    if (buffered + stereo_frames > max_latency_frames) {
        const size_t target = max_latency_frames > stereo_frames ? (max_latency_frames - stereo_frames) : 0u;
        if (buffered > target) {
            const size_t drop = buffered - target;
            read_pos = (read_pos + drop) & (kRingFrames - 1u);
            buffered -= drop;
        }
    }
    const size_t take = (stereo_frames <= kRingFrames - buffered) ? stereo_frames : (kRingFrames - buffered);
    const size_t wp = write_pos;
    const size_t first = std::min(take, kRingFrames - wp);
    std::memcpy(samples + wp * kChannels, interleaved_lr, first * kChannels * sizeof(int16_t));
    if (take > first) {
        std::memcpy(samples, interleaved_lr + first * kChannels, (take - first) * kChannels * sizeof(int16_t));
    }
    write_pos = (wp + take) & (kRingFrames - 1u);
    buffered += take;
}

size_t Ps5AudioOut::RingChannel::Pop(int16_t* out, size_t max_frames) {
    const size_t got = (buffered >= max_frames) ? max_frames : buffered;
    if (got > 0u) {
        const size_t rp = read_pos;
        const size_t first = std::min(got, kRingFrames - rp);
        std::memcpy(out, samples + rp * kChannels, first * kChannels * sizeof(int16_t));
        if (got > first) {
            std::memcpy(out + first * kChannels, samples, (got - first) * kChannels * sizeof(int16_t));
        }
        read_pos = (rp + got) & (kRingFrames - 1u);
        buffered -= got;
    }
    return got;
}

void Ps5AudioOut::PushChannel(RingChannel& ch, const int16_t* interleaved_lr, size_t stereo_frames) {
    if (!interleaved_lr || stereo_frames == 0) return;
    frames_pushed_.fetch_add(stereo_frames, std::memory_order_relaxed);
    if (!running_.load(std::memory_order_acquire)) return;

    const size_t lat_ms = HOT_PARAM(hle_audio_latency_ms);
    const size_t max_latency_frames =
        std::clamp<size_t>(lat_ms * (kSampleRate / 1000u), kGrainFrames, kRingFrames - kGrainFrames);
    pthread_mutex_lock(&ring_mtx_);
    ch.Push(interleaved_lr, stereo_frames, max_latency_frames);
    pthread_mutex_unlock(&ring_mtx_);
}

void Ps5AudioOut::PushStereoS16(const int16_t* interleaved_lr, size_t stereo_frames) {
    PushChannel(main_ring_, interleaved_lr, stereo_frames);
}

void Ps5AudioOut::PushAuxStereoS16(const int16_t* interleaved_lr, size_t stereo_frames) {
    PushChannel(aux_ring_, interleaved_lr, stereo_frames);
}

size_t Ps5AudioOut::PopMixedGrain(int16_t* out_grain, size_t max_frames) {
    if (!out_grain || max_frames == 0u) return 0u;
    pthread_mutex_lock(&ring_mtx_);
    const size_t main_n = main_ring_.buffered;
    const size_t aux_n = aux_ring_.buffered;
    size_t got = 0u;
    if (aux_n == 0u) {
        got = main_ring_.Pop(out_grain, max_frames);
    } else if (main_n == 0u) {
        got = aux_ring_.Pop(out_grain, max_frames);
    } else {
        const size_t got_main = main_ring_.Pop(out_grain, max_frames);
        int16_t aux_tmp[kGrainFrames * kChannels];
        size_t aux_done = 0u;
        const size_t aux_want = std::min(aux_n, max_frames);
        if (aux_want > got_main) {
            std::memset(out_grain + got_main * kChannels, 0,
                        (aux_want - got_main) * kChannels * sizeof(int16_t));
        }
        while (aux_done < aux_want) {
            const size_t chunk = std::min<size_t>(kGrainFrames, aux_want - aux_done);
            const size_t got_aux = aux_ring_.Pop(aux_tmp, chunk);
            if (got_aux == 0u) break;
            for (size_t i = 0; i < got_aux * kChannels; ++i) {
                const size_t dst = aux_done * kChannels + i;
                const int32_t sum = static_cast<int32_t>(out_grain[dst]) + static_cast<int32_t>(aux_tmp[i]);
                out_grain[dst] = static_cast<int16_t>(std::clamp(sum, -32768, 32767));
            }
            aux_done += got_aux;
        }
        got = std::max(got_main, aux_done);
    }
    pthread_mutex_unlock(&ring_mtx_);
    return got;
}

void* Ps5AudioOut::ThreadEntry(void* arg) {
    static_cast<Ps5AudioOut*>(arg)->ThreadLoop();
    return nullptr;
}

void Ps5AudioOut::ThreadLoop() {
#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
    uint64_t audio_mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_audio_mask), sched::kAudioCpuMask);
    (void)scePthreadSetaffinity(pthread_self(), audio_mask); // Dedicated off CPU 5 and off solo CPU 12
    (void)scePthreadSetprio(pthread_self(), sched::kPrioAudio); // Above guest (600) so audio never starves; below GPU (384)
    int16_t grain[kGrainFrames * kChannels]{};
    while (!stop_.load(std::memory_order_acquire)) {
        const uint64_t want_mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_audio_mask), sched::kAudioCpuMask);
        if (want_mask != audio_mask) {
            audio_mask = want_mask;
            (void)scePthreadSetaffinity(pthread_self(), audio_mask);
        }
        const size_t got = PopMixedGrain(grain, kGrainFrames);

        if (got < kGrainFrames) {
            std::memset(grain + got * kChannels, 0, (kGrainFrames - got) * kChannels * sizeof(int16_t));
            if (frames_pushed_.load(std::memory_order_relaxed) > 0) {
                underrun_grains_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        const float vol = master_vol_.load(std::memory_order_relaxed);
        if (vol < 0.999f && got > 0) {
            for (size_t i = 0; i < got * kChannels; ++i) {
                grain[i] = static_cast<int16_t>(static_cast<float>(grain[i]) * vol);
            }
        }
        if (sceAudioOutOutput(port_handle_, grain) < 0) {
            running_.store(false, std::memory_order_release);
            break;
        }
        frames_output_.fetch_add(kGrainFrames, std::memory_order_relaxed);
        if (on_consumed_ != nullptr) {
            on_consumed_(kGrainFrames, on_consumed_user_);
        }
    }
#endif
}

} // namespace mariachii::platform
