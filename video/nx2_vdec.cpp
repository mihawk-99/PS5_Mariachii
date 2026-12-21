#include "video/nx2_vdec.h"
#include "gpu/tegra_swizzle.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>
#include <set>
#include <time.h>
#include <unistd.h>

#ifndef MARIACHII_HOST_BUILD
extern "C" {
__attribute__((visibility("hidden"))) int isatty(int) { return 0; } // PS5 libc.prx omits isatty (FFmpeg av_log ANSI check)
int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
int scePthreadSetprio(pthread_t thread, int prio);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#include <libavcodec/avcodec.h>
#include <libavutil/frame.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
#pragma GCC diagnostic pop
}
#endif

namespace mariachii::video {

namespace {

inline int64_t NowUs() {
    return static_cast<int64_t>(platform::NowNs() / 1000ull);
}

bool LooksLikeH264(const std::vector<uint8_t>& d) {
    if (d.size() >= 4u && d[0] == 0 && d[1] == 0 && d[2] == 1) {
        const uint8_t t = d[3] & 0x1Fu;
        if ((d[3] & 0x80u) == 0 && t >= 1u && t <= 23u) return true;
    }
    if (d.size() >= 5u && d[0] == 0 && d[1] == 0 && d[2] == 0 && d[3] == 1) {
        const uint8_t t = d[4] & 0x1Fu;
        if ((d[4] & 0x80u) == 0 && t >= 1u && t <= 23u) return true;
    }
    if (d.size() >= 7u && d[0] == 1 && (d[4] & 0xFCu) == 0xFCu && (d[5] & 0xE0u) == 0xE0u && (d[5] & 0x1Fu) > 0) {
        return true;
    }
    return false;
}

#ifndef MARIACHII_HOST_BUILD
// Converts MP4/avcC config record or 4-byte length-prefixed NALUs to Annex-B if needed.
void MaybeConvertH264ToAnnexB(const std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
    out.clear();
    if (in.empty()) return;
    // Already Annex-B?
    if ((in.size() >= 4u && in[0] == 0 && in[1] == 0 && in[2] == 1) ||
        (in.size() >= 5u && in[0] == 0 && in[1] == 0 && in[2] == 0 && in[3] == 1)) {
        out.assign(in.begin(), in.end());
        return;
    }
    // avcC configuration record?
    if (in.size() >= 7u && in[0] == 1 && (in[4] & 0xFCu) == 0xFCu && (in[5] & 0xE0u) == 0xE0u) {
        size_t pos = 6u;
        const uint32_t num_sps = in[5] & 0x1Fu;
        for (uint32_t i = 0; i < num_sps && pos + 2u <= in.size(); ++i) {
            const uint32_t len = (static_cast<uint32_t>(in[pos]) << 8) | in[pos + 1u];
            pos += 2u;
            if (pos + len > in.size()) break;
            const uint8_t sc[4] = {0, 0, 0, 1};
            out.insert(out.end(), sc, sc + 4);
            out.insert(out.end(), in.begin() + pos, in.begin() + pos + len);
            pos += len;
        }
        if (pos < in.size()) {
            const uint32_t num_pps = in[pos++];
            for (uint32_t i = 0; i < num_pps && pos + 2u <= in.size(); ++i) {
                const uint32_t len = (static_cast<uint32_t>(in[pos]) << 8) | in[pos + 1u];
                pos += 2u;
                if (pos + len > in.size()) break;
                const uint8_t sc[4] = {0, 0, 0, 1};
                out.insert(out.end(), sc, sc + 4);
                out.insert(out.end(), in.begin() + pos, in.begin() + pos + len);
                pos += len;
            }
        }
        if (!out.empty()) return;
    }
    // Try 4-byte BE length-prefixed NALUs
    size_t pos = 0;
    bool valid_avcc_stream = (in.size() >= 5u);
    while (pos + 4u <= in.size()) {
        const uint32_t len = (static_cast<uint32_t>(in[pos]) << 24) |
                             (static_cast<uint32_t>(in[pos + 1u]) << 16) |
                             (static_cast<uint32_t>(in[pos + 2u]) << 8) |
                             in[pos + 3u];
        if (len == 0u || pos + 4u + len > in.size()) {
            valid_avcc_stream = false;
            break;
        }
        pos += 4u + len;
    }
    if (valid_avcc_stream && pos == in.size()) {
        out.reserve(in.size());
        pos = 0;
        while (pos + 4u <= in.size()) {
            const uint32_t len = (static_cast<uint32_t>(in[pos]) << 24) |
                                 (static_cast<uint32_t>(in[pos + 1u]) << 16) |
                                 (static_cast<uint32_t>(in[pos + 2u]) << 8) |
                                 in[pos + 3u];
            pos += 4u;
            const uint8_t sc[4] = {0, 0, 0, 1};
            out.insert(out.end(), sc, sc + 4);
            out.insert(out.end(), in.begin() + pos, in.begin() + pos + len);
            pos += len;
        }
        return;
    }
    out.assign(in.begin(), in.end());
}

const AVCodec* FindDecoderForMime(const std::string& mime) {
    if (mime.find("av01") != std::string::npos || mime.find("av1") != std::string::npos) {
        if (const AVCodec* c = avcodec_find_decoder_by_name("libdav1d")) return c;
        return avcodec_find_decoder(AV_CODEC_ID_AV1);
    }
    if (mime.find("vp9") != std::string::npos) {
        if (const AVCodec* c = avcodec_find_decoder_by_name("vp9")) return c;
        return avcodec_find_decoder(AV_CODEC_ID_VP9);
    }
    if (mime.find("vp8") != std::string::npos) {
        if (const AVCodec* c = avcodec_find_decoder_by_name("vp8")) return c;
        return avcodec_find_decoder(AV_CODEC_ID_VP8);
    }
    if (mime.find("avc") != std::string::npos || mime.find("264") != std::string::npos) {
        if (const AVCodec* c = avcodec_find_decoder_by_name("h264")) return c;
        return avcodec_find_decoder(AV_CODEC_ID_H264);
    }
    if (mime.find("hevc") != std::string::npos || mime.find("265") != std::string::npos) {
        if (const AVCodec* c = avcodec_find_decoder_by_name("hevc")) return c;
        return avcodec_find_decoder(AV_CODEC_ID_HEVC);
    }
    return nullptr;
}
#endif

} // namespace

void Nx2VideoEngine::Init(ResolveImageFn resolve_fn, WriteGuestFn write_fn,
                          OnProgressFn progress_fn, void* user) {
    resolve_fn_ = resolve_fn;
    write_fn_ = write_fn;
    progress_fn_ = progress_fn;
    user_ = user;
}

void Nx2VideoEngine::FreePic(DecodedPic& p) {
#ifndef MARIACHII_HOST_BUILD
    if (p.av_frame != nullptr) {
        AVFrame* f = static_cast<AVFrame*>(p.av_frame);
        av_frame_free(&f);
        p.av_frame = nullptr;
    }
#else
    p.av_frame = nullptr;
#endif
}

void Nx2VideoEngine::Shutdown() {
    pthread_mutex_lock(&mtx_);
    quit_ = true;
    running_ = false;
    inputs_.clear();
    for (auto& p : decoded_) FreePic(p);
    decoded_.clear();
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mtx_);
    if (worker_started_) {
        pthread_join(worker_, nullptr);
        worker_started_ = false;
    }
    if (decoder_started_) {
        pthread_join(decoder_, nullptr);
        decoder_started_ = false;
    }
    pthread_mutex_lock(&mtx_);
    for (auto& p : decoded_) FreePic(p);
    decoded_.clear();
    free_imgs_.clear();
    outputs_.clear();
    pending_tex_invals_.clear();
    quit_ = false;
    pthread_mutex_unlock(&mtx_);
}

void Nx2VideoEngine::ResetSession(uint32_t base_syncpt_val) {
    pthread_mutex_lock(&mtx_);
    ++flush_gen_;
    running_ = false;
    flush_req_ = true;
    inputs_.clear();
    for (auto& p : decoded_) FreePic(p);
    decoded_.clear();
    registered_imgs_.clear();
    release_fences_.clear();
    free_imgs_.clear();
    outputs_.clear();
    config_data_.clear();
    config_sent_ = false;
    stream_ended_ = false;
    end_queued_ = false;
    has_post_eos_waiter_ = false;
    eos_reached_us_ = 0;
    has_clock_ = false;
    has_last_decoded_pts_ = false;
    last_decoded_pts_us_ = 0;
    has_acquired_img_ = false;
    acquired_img_ = 0;
    last_acquire_interval_us_ = 0;
    last_pts_us_ = 0;
    frames_out_ = 0;
    frames_dropped_ = 0;
    pthread_cond_broadcast(&cv_);
    while (BusyLocked()) {
        pthread_cond_wait(&cv_, &mtx_);
    }
    inputs_.clear();
    for (auto& p : decoded_) FreePic(p);
    decoded_.clear();
    free_imgs_.clear();
    outputs_.clear();
    handed_.store(base_syncpt_val, std::memory_order_release);
    syncpt_cur_.store(base_syncpt_val, std::memory_order_release);
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mtx_);
}

void Nx2VideoEngine::Configure(const char* codec_mime, uint32_t width, uint32_t height,
                               uint32_t base_syncpt_val, const uint8_t* config_data, size_t config_size) {
    pthread_mutex_lock(&mtx_);
    if (width > 0 && width <= 4096u) width_ = width;
    if (height > 0 && height <= 4096u) height_ = height;
    codec_mime_ = (codec_mime != nullptr) ? codec_mime : "";
    config_data_.clear();
    if (config_data != nullptr && config_size > 0u) {
        config_data_.assign(config_data, config_data + config_size);
    }
    config_sent_ = false;
    running_ = false;
    inputs_.clear();
    for (auto& p : decoded_) FreePic(p);
    decoded_.clear();
    registered_imgs_.clear();
    release_fences_.clear();
    free_imgs_.clear();
    outputs_.clear();
    ++flush_gen_; // a frame written or decoded for the old configuration is dropped, as in Flush()
    flush_req_ = true;
    stream_ended_ = false;
    end_queued_ = false;
    has_post_eos_waiter_ = false;
    eos_reached_us_ = 0;
    has_clock_ = false;
    has_last_decoded_pts_ = false;
    last_decoded_pts_us_ = 0;
    has_acquired_img_ = false;
    acquired_img_ = 0;
    last_acquire_interval_us_ = 0;
    last_pts_us_ = 0;
    frames_out_ = 0;
    frames_dropped_ = 0;
    handed_.store(base_syncpt_val, std::memory_order_release);
    syncpt_cur_.store(base_syncpt_val, std::memory_order_release);

    if (!worker_started_ || !decoder_started_) quit_ = false;
    if (!worker_started_ && pthread_create(&worker_, nullptr, WorkerEntry, this) == 0) {
        worker_started_ = true;
    }
    if (!decoder_started_ && pthread_create(&decoder_, nullptr, DecoderEntry, this) == 0) {
        decoder_started_ = true;
    }
    if (!worker_started_ || !decoder_started_) {
        platform::Log("nx2:vdec: thread start failed (worker=%u decoder=%u)",
                      worker_started_ ? 1u : 0u, decoder_started_ ? 1u : 0u);
    }
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mtx_);
    platform::Log("nx2:vdec: Configure codec=\"%s\" %ux%u (syncpt base=%u)",
                  codec_mime_.c_str(), width_, height_, base_syncpt_val);
}

void Nx2VideoEngine::Start() {
    pthread_mutex_lock(&mtx_);
    running_ = true;
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mtx_);
    NotifyProgress(true);
}

void Nx2VideoEngine::NotifyProgress(bool signal_input_ready) {
    // The worker, the decoder thread and guest calls all report progress. Each report reads the
    // value under progress_mtx_ and stores it in the guest syncpoint, so a report that was
    // preempted can never store an older value over a newer one.
    if (!progress_fn_) return;
    pthread_mutex_lock(&progress_mtx_);
    progress_fn_(syncpt_cur_.load(std::memory_order_acquire), signal_input_ready, user_);
    pthread_mutex_unlock(&progress_mtx_);
}

void Nx2VideoEngine::CompleteHandedLocked() {
    const uint32_t target = handed_.load(std::memory_order_acquire);
    const uint32_t cur = syncpt_cur_.load(std::memory_order_acquire);
    if (cur < target) {
        syncpt_cur_.store(target, std::memory_order_release);
    }
}

void Nx2VideoEngine::Flush() {
    // Flush (cmd 8): drop queued input and not-yet-output decoded frames synchronously without
    // clearing outputs_ or completing handed fences (images already written/handed out keep their
    // place so completed syncpt values stay in step with the client's GetOutputInfo ring).
    pthread_mutex_lock(&mtx_);
    ++flush_gen_;
    inputs_.clear();
    for (auto& p : decoded_) FreePic(p);
    decoded_.clear();
    flush_req_ = true;
    config_sent_ = false;
    stream_ended_ = false;
    end_queued_ = false;
    has_post_eos_waiter_ = false;
    eos_reached_us_ = 0;
    has_clock_ = false;
    has_last_decoded_pts_ = false;
    has_acquired_img_ = false;
    last_acquire_interval_us_ = 0;
    pthread_cond_broadcast(&cv_);
    while (BusyLocked()) {
        pthread_cond_wait(&cv_, &mtx_);
    }
    const bool sig_ready = running_;
    pthread_mutex_unlock(&mtx_);
    NotifyProgress(sig_ready);
}

void Nx2VideoEngine::Stop() {
    pthread_mutex_lock(&mtx_);
    ++flush_gen_;
    running_ = false;
    inputs_.clear();
    for (auto& p : decoded_) FreePic(p);
    decoded_.clear();
    outputs_.clear();
    flush_req_ = true;
    config_sent_ = false;
    stream_ended_ = false;
    end_queued_ = false;
    has_post_eos_waiter_ = false;
    eos_reached_us_ = 0;
    has_clock_ = false;
    has_last_decoded_pts_ = false;
    has_acquired_img_ = false;
    last_acquire_interval_us_ = 0;
    pthread_cond_broadcast(&cv_);
    while (BusyLocked()) {
        pthread_cond_wait(&cv_, &mtx_);
    }
    outputs_.clear();
    CompleteHandedLocked();
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mtx_);
    NotifyProgress(false);
}

void Nx2VideoEngine::Finalize() {
    pthread_mutex_lock(&mtx_);
    ++flush_gen_;
    running_ = false;
    flush_req_ = true;
    pthread_cond_broadcast(&cv_);
    while (BusyLocked()) {
        pthread_cond_wait(&cv_, &mtx_);
    }
    outputs_.clear();
    CompleteHandedLocked();
    has_clock_ = false;
    has_last_decoded_pts_ = false;
    has_acquired_img_ = false;
    last_acquire_interval_us_ = 0;
    config_sent_ = false;
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mtx_);
    NotifyProgress(false);
}

uint32_t Nx2VideoEngine::RegisterOrReleaseBuffer(uint32_t image_id, bool is_release, uint64_t present_count,
                                                 bool has_release_fence, uint32_t rel_syncpt, uint32_t rel_val) {
    pthread_mutex_lock(&mtx_);
    if (!is_release) {
        if (std::find(registered_imgs_.begin(), registered_imgs_.end(), image_id) == registered_imgs_.end()) {
            registered_imgs_.push_back(image_id);
        }
    } else if (has_release_fence) {
        release_fences_[image_id] = {rel_syncpt, rel_val};
    }
    if (!is_release) {
    } else if (has_acquired_img_ && has_clock_) {
        const bool is_reg =
            std::find(registered_imgs_.begin(), registered_imgs_.end(), acquired_img_) != registered_imgs_.end();
        const bool in_free =
            std::find(free_imgs_.begin(), free_imgs_.end(), acquired_img_) != free_imgs_.end();
        bool in_outputs = false;
        for (const auto& o : outputs_) {
            if (o.image == acquired_img_) { in_outputs = true; break; }
        }
        if (is_reg && !in_free && !in_outputs) {
            const bool own_image = (acquired_img_ == image_id);
            const uint64_t held = (present_count >= last_acquire_presents_)
                                      ? (present_count - last_acquire_presents_) : 0u;
            const int64_t now_us = NowUs();
            const int64_t elapsed = now_us - last_acquire_host_us_;
            const bool should_follow =
                own_image
                    ? (held > kPacedPresents && last_acquire_interval_us_ > 0u &&
                       elapsed > 0 && elapsed * 2 >= static_cast<int64_t>(last_acquire_interval_us_) * 3)
                    : (held >= kPacedPresents);
            if (should_follow) {
                clock_host0_us_ = now_us;
                clock_pts0_us_ = last_acquire_pts_us_;
            }
        }
    }
    free_imgs_.push_back(image_id);
    const uint32_t val = handed_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mtx_);
    return val;
}

void Nx2VideoEngine::NotifySyncptWaiter() {
    pthread_mutex_lock(&mtx_);
    if (stream_ended_ && inputs_.empty() && decoded_.empty() && !free_imgs_.empty()) {
        has_post_eos_waiter_ = true;
        pthread_cond_broadcast(&cv_);
    }
    pthread_mutex_unlock(&mtx_);
}

void Nx2VideoEngine::UnregisterBuffer(uint32_t image_id) {
    pthread_mutex_lock(&mtx_);
    for (auto it = registered_imgs_.begin(); it != registered_imgs_.end();) {
        if (*it == image_id) it = registered_imgs_.erase(it);
        else ++it;
    }
    if (has_acquired_img_ && acquired_img_ == image_id) {
        has_acquired_img_ = false;
    }
    for (auto it = free_imgs_.begin(); it != free_imgs_.end();) {
        if (*it == image_id) it = free_imgs_.erase(it);
        else ++it;
    }
    release_fences_.erase(image_id);
    pthread_mutex_unlock(&mtx_);
}

bool Nx2VideoEngine::HasInputRoom() const {
    pthread_mutex_lock(&mtx_);
    const bool ok = running_ && !end_queued_ && !stream_ended_ && inputs_.size() < kMaxQueuedInputs;
    pthread_mutex_unlock(&mtx_);
    return ok;
}

bool Nx2VideoEngine::SubmitInput(const uint8_t* data, size_t size, uint64_t pts_us, bool eos,
                                 uint64_t* out_sub_id) {
    pthread_mutex_lock(&mtx_);
    if (!eos && inputs_.size() >= kMaxQueuedInputs) {
        pthread_mutex_unlock(&mtx_);
        return false; // Caller replies 0x1c266f (ResultDecoderBusy)
    }
    InputPacket pkt{};
    if (data != nullptr && size > 0) {
        pkt.data.assign(data, data + size);
    }
    pkt.pts_us = pts_us;
    pkt.eos = eos;
    inputs_.push_back(std::move(pkt));
    stream_ended_ = false;
    if (eos) end_queued_ = true;
    const bool has_room = running_ && !end_queued_ && inputs_.size() < kMaxQueuedInputs;
    const uint64_t sid = submitted_count_.fetch_add(1u, std::memory_order_relaxed) + 1u;
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mtx_);

    if (out_sub_id) *out_sub_id = sid;
    if (has_room) NotifyProgress(true);
    return true;
}

bool Nx2VideoEngine::GetOutputInfo(VdecOutputInfo* out, uint64_t present_count) {
    if (!out) return false;
    pthread_mutex_lock(&mtx_);
    if (outputs_.empty()) {
        pthread_mutex_unlock(&mtx_);
        return false;
    }
    *out = outputs_.front();
    outputs_.pop_front();
    if (!out->end && out->pts_us < 0x1000000000000ull) {
        const int64_t now_us = NowUs();
        const int64_t acq_off = now_us - static_cast<int64_t>(out->pts_us);
        const int64_t cur_off = clock_host0_us_ - static_cast<int64_t>(clock_pts0_us_);
        if (!has_clock_ || (has_acquired_img_ && now_us - last_acquire_host_us_ > kPauseGapUs) ||
            (has_acquired_img_ && out->pts_us < last_acquire_pts_us_) ||
            (acq_off - cur_off > kMaxCatchUpUs)) {
            has_clock_ = true;
            clock_host0_us_ = now_us;
            clock_pts0_us_ = out->pts_us;
        }
        has_acquired_img_ = true;
        acquired_img_ = out->image;
        last_acquire_host_us_ = now_us;
        last_acquire_pts_us_ = out->pts_us;
        last_acquire_presents_ = present_count;
        last_acquire_interval_us_ = out->frame_interval_us;
    }
    pthread_mutex_unlock(&mtx_);
    return true;
}

void Nx2VideoEngine::DrainTextureInvalidations(std::vector<std::pair<uint64_t, uint64_t>>& out) {
    pthread_mutex_lock(&mtx_);
    if (!pending_tex_invals_.empty()) {
        out.insert(out.end(), pending_tex_invals_.begin(), pending_tex_invals_.end());
        pending_tex_invals_.clear();
    }
    pthread_mutex_unlock(&mtx_);
}

void Nx2VideoEngine::WriteDecodedFrame(const DecodedPic& pic, uint32_t image_id,
                                       uint32_t* out_w, uint32_t* out_h,
                                       void** io_sws, std::vector<uint8_t>& scratch,
                                       std::vector<uint8_t>& tiled) {
    *out_w = pic.width ? pic.width : width_;
    *out_h = pic.height ? pic.height : height_;
    if (!resolve_fn_ || !write_fn_) return;

    VdecImageTarget tgt{};
    if (!resolve_fn_(image_id, &tgt, user_) || tgt.addr == 0 || tgt.size == 0) {
        return;
    }
    const uint32_t w = std::min(*out_w, tgt.width > 0 ? tgt.width : *out_w);
    const uint32_t h = std::min(*out_h, tgt.height > 0 ? tgt.height : *out_h);
    *out_w = w;
    *out_h = h;

#ifndef MARIACHII_HOST_BUILD
    const AVFrame* f = static_cast<const AVFrame*>(pic.av_frame);
    if (f == nullptr || w == 0 || h == 0 || tgt.pitch == 0) return;

    const bool block_linear = tgt.gpu_read && !tgt.is_nv12;
    const AVPixelFormat dst_fmt = tgt.is_nv12
                                      ? AV_PIX_FMT_NV12
                                      : ((tgt.is_bgra && !block_linear) ? AV_PIX_FMT_BGRA : AV_PIX_FMT_RGBA);
    const uint64_t needed = tgt.is_nv12
                                ? (tgt.chroma_offset + tgt.pitch * ((static_cast<uint64_t>(h) + 1u) / 2u))
                                : (tgt.pitch * static_cast<uint64_t>(h));
    if (tgt.size < needed) return;
    scratch.resize(static_cast<size_t>(tgt.size));

    bool fast_done = false;
    if (dst_fmt == AV_PIX_FMT_NV12 && f->format == AV_PIX_FMT_YUV420P &&
        f->color_range != AVCOL_RANGE_JPEG &&
        static_cast<uint32_t>(f->width) == w && static_cast<uint32_t>(f->height) == h) {
        // Fast direct YUV420P -> NV12 plane copy + chroma interleave (zero swscale cost!)
        for (uint32_t y = 0; y < h; ++y) {
            std::memcpy(scratch.data() + static_cast<size_t>(y) * tgt.pitch,
                        f->data[0] + static_cast<size_t>(y) * f->linesize[0], w);
        }
        const uint32_t cw = (w + 1u) / 2u;
        const uint32_t ch = (h + 1u) / 2u;
        for (uint32_t y = 0; y < ch; ++y) {
            const uint8_t* u = f->data[1] + static_cast<size_t>(y) * f->linesize[1];
            const uint8_t* v = f->data[2] + static_cast<size_t>(y) * f->linesize[2];
            uint8_t* dst = scratch.data() + tgt.chroma_offset + static_cast<size_t>(y) * tgt.pitch;
            for (uint32_t x = 0; x < cw; ++x) {
                dst[x * 2u + 0u] = u[x];
                dst[x * 2u + 1u] = v[x];
            }
        }
        fast_done = true;
    } else if (dst_fmt == AV_PIX_FMT_NV12 && f->format == AV_PIX_FMT_NV12 &&
               static_cast<uint32_t>(f->width) == w && static_cast<uint32_t>(f->height) == h) {
        const uint32_t uv_bytes = ((w + 1u) / 2u) * 2u;
        for (uint32_t y = 0; y < h; ++y) {
            std::memcpy(scratch.data() + static_cast<size_t>(y) * tgt.pitch,
                        f->data[0] + static_cast<size_t>(y) * f->linesize[0], w);
        }
        for (uint32_t y = 0; y < (h + 1u) / 2u; ++y) {
            std::memcpy(scratch.data() + tgt.chroma_offset + static_cast<size_t>(y) * tgt.pitch,
                        f->data[1] + static_cast<size_t>(y) * f->linesize[1], uv_bytes);
        }
        fast_done = true;
    }

    if (!fast_done) {
        SwsContext* sws = static_cast<SwsContext*>(*io_sws);
        sws = sws_getCachedContext(sws, f->width, f->height, static_cast<AVPixelFormat>(f->format),
                                   static_cast<int>(w), static_cast<int>(h), dst_fmt,
                                   SWS_BILINEAR, nullptr, nullptr, nullptr);
        *io_sws = sws;
        if (!sws) return;
        int space = SWS_CS_ITU601;
        if (f->colorspace == AVCOL_SPC_BT709 ||
            (f->colorspace == AVCOL_SPC_UNSPECIFIED && f->height >= 720)) {
            space = SWS_CS_ITU709;
        } else if (f->colorspace == AVCOL_SPC_BT2020_NCL || f->colorspace == AVCOL_SPC_BT2020_CL) {
            space = SWS_CS_BT2020;
        }
        const int src_full = (f->color_range == AVCOL_RANGE_JPEG ||
                              f->format == AV_PIX_FMT_YUVJ420P ||
                              f->format == AV_PIX_FMT_YUVJ422P ||
                              f->format == AV_PIX_FMT_YUVJ444P) ? 1 : 0;
        const int* coeffs = sws_getCoefficients(space);
        sws_setColorspaceDetails(sws, coeffs, src_full, coeffs, tgt.is_nv12 ? 0 : 1, 0, 1 << 16, 1 << 16);
        uint8_t* planes[4]{scratch.data(), nullptr, nullptr, nullptr};
        int strides[4]{static_cast<int>(tgt.pitch), 0, 0, 0};
        if (tgt.is_nv12) {
            planes[1] = scratch.data() + tgt.chroma_offset;
            strides[1] = static_cast<int>(tgt.pitch);
        }
        sws_scale(sws, f->data, f->linesize, 0, f->height, planes, strides);
    }

    if (block_linear) {
        tiled.assign(static_cast<size_t>(tgt.size), 0);
        gpu::SwizzleBlockLinear(tiled.data(), scratch.data(),
                                static_cast<uint32_t>(tgt.pitch / 4u), tgt.height, 4u, 16u);
        write_fn_(tgt.addr, tgt.is_gpu_va, tiled.data(), tiled.size(), user_);
        if (pitch_frame_fn_) pitch_frame_fn_(image_id, false, user_);
    } else if (tgt.is_nv12) {
        write_fn_(tgt.addr, tgt.is_gpu_va, scratch.data(), static_cast<size_t>(tgt.pitch * h), user_);
        write_fn_(tgt.addr + tgt.chroma_offset, tgt.is_gpu_va, scratch.data() + tgt.chroma_offset,
                  static_cast<size_t>(tgt.pitch * ((h + 1u) / 2u)), user_);
        if (pitch_frame_fn_) pitch_frame_fn_(image_id, false, user_);
    } else {
        write_fn_(tgt.addr, tgt.is_gpu_va, scratch.data(), static_cast<size_t>(tgt.pitch * h), user_);
        if (pitch_frame_fn_) pitch_frame_fn_(image_id, true, user_);
    }

    if (tgt.gpu_inval_va != 0) {
        pthread_mutex_lock(&mtx_);
        pending_tex_invals_.emplace_back(tgt.gpu_inval_va, tgt.size);
        pthread_mutex_unlock(&mtx_);
    }
#else
    (void)io_sws;
    (void)scratch;
    (void)tiled;
#endif
}

void* Nx2VideoEngine::WorkerEntry(void* arg) {
    static_cast<Nx2VideoEngine*>(arg)->WorkerLoop();
    return nullptr;
}

void Nx2VideoEngine::WorkerLoop() {
#ifndef MARIACHII_HOST_BUILD
    // Background CCX-0 SMT CPUs 1,5, below guest (600) & GPU (384). One step above the decoder
    // thread and the codec threads it starts (690, FIFO): a frame due now is written at once.
    (void)scePthreadSetaffinity(pthread_self(), 0x0022ull);
    (void)scePthreadSetprio(pthread_self(), 680);
    SwsContext* sws = nullptr;
#else
    void* sws = nullptr;
#endif
    std::vector<uint8_t> scratch;
    std::vector<uint8_t> tiled;

    // Writes decoded frames into free output images at their time. Decoding runs on the decoder
    // thread, so a slow packet never holds back a frame that is already decoded.
    pthread_mutex_lock(&mtx_);
    for (;;) {
        int64_t img_wait_t0 = 0; // since when a decoded frame waits for the player to release an image
        while (!quit_ && !(running_ && !decoded_.empty() && !free_imgs_.empty())) {
            if (img_wait_t0 == 0 && running_ && !decoded_.empty() && free_imgs_.empty()) {
                img_wait_t0 = NowUs();
            }
            if (running_ && stream_ended_ && has_post_eos_waiter_ &&
                inputs_.empty() && decoded_.empty() && !free_imgs_.empty()) {
                const int64_t elapsed_us = NowUs() - eos_reached_us_;
                if (elapsed_us >= 250'000ll) {
                    while (!free_imgs_.empty()) {
                        const uint32_t fimg = free_imgs_.front();
                        free_imgs_.pop_front();
                        outputs_.push_back({fimg, width_, height_, last_pts_us_, 0u, true});
                        syncpt_cur_.fetch_add(1u, std::memory_order_acq_rel);
                    }
                    has_post_eos_waiter_ = false;
                    pthread_mutex_unlock(&mtx_);
                    NotifyProgress(false);
                    pthread_mutex_lock(&mtx_);
                    continue;
                }
                const int64_t rem_us = 250'000ll - elapsed_us;
                struct timespec ts {};
                clock_gettime(CLOCK_REALTIME, &ts);
                const int64_t wait_ns = std::min<int64_t>(rem_us, 20'000ll) * 1000ll;
                ts.tv_nsec += static_cast<long>(wait_ns);
                if (ts.tv_nsec >= 1'000'000'000l) {
                    ts.tv_sec += 1;
                    ts.tv_nsec -= 1'000'000'000l;
                }
                pthread_cond_timedwait(&cv_, &mtx_, &ts);
                continue;
            }
            if (running_ && !end_queued_ && !stream_ended_ && inputs_.size() < kMaxQueuedInputs &&
                progress_fn_ != nullptr) {
                // Re-signal the auto-clearing submission-ready event every 4 ms while the input
                // queue has room so a concurrent guest ClearEvent can never deadlock submission.
                struct timespec ts {};
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += 4'000'000l;
                if (ts.tv_nsec >= 1'000'000'000l) {
                    ts.tv_sec += 1;
                    ts.tv_nsec -= 1'000'000'000l;
                }
                if (pthread_cond_timedwait(&cv_, &mtx_, &ts) != 0) {
                    const bool still_ready = running_ && !quit_ && !flush_req_ &&
                                             !end_queued_ && !stream_ended_ &&
                                             inputs_.size() < kMaxQueuedInputs;
                    if (still_ready) {
                        pthread_mutex_unlock(&mtx_);
                        NotifyProgress(true);
                        pthread_mutex_lock(&mtx_);
                    }
                }
            } else {
                pthread_cond_wait(&cv_, &mtx_);
            }
        }
        if (quit_) break;

        // 1. Deliver ready decoded frames into free output images (with real-time PTS pacing!)
        if (running_ && !decoded_.empty() && !free_imgs_.empty()) {
            // Time the player kept both images past the head frame's due time is its own stall:
            // the clock moves on by it. Lateness the frame already had when the wait began is the
            // decoder's, and is still caught up below by skipping frames.
            const DecodedPic& head = decoded_.front();
            if (img_wait_t0 != 0 && has_clock_ && !head.end && head.pts_us > clock_pts0_us_ &&
                head.pts_us < 0x1000000000000ull) {
                const int64_t due_us = clock_host0_us_ + static_cast<int64_t>(head.pts_us - clock_pts0_us_);
                const int64_t held_us = NowUs() - std::max(due_us, img_wait_t0);
                if (held_us > kPlayerStallUs) clock_host0_us_ += held_us;
            }
            // Drop overtaken intermediate frames if video falls > 34 ms behind real-time clock
            if (has_clock_ && decoded_.size() >= 2u) {
                const int64_t now_us = NowUs();
                const int64_t elapsed = now_us - clock_host0_us_;
                while (decoded_.size() >= 2u && !decoded_[0].end && !decoded_[1].end) {
                    const uint64_t next_pts = decoded_[1].pts_us;
                    if (next_pts > clock_pts0_us_ && next_pts < 0x1000000000000ull &&
                        static_cast<int64_t>(next_pts - clock_pts0_us_) + 34000ll < elapsed) {
                        FreePic(decoded_.front());
                        decoded_.pop_front();
                        ++frames_dropped_;
                        pthread_cond_broadcast(&cv_); // room for the decoder
                    } else {
                        break;
                    }
                }
            }

            DecodedPic pic = decoded_.front();
            // Real-time PTS pacing before releasing frame to guest (prevents fast-forward & floods)
            if (has_clock_ && !pic.end && pic.pts_us > clock_pts0_us_ && pic.pts_us < 0x1000000000000ull) {
                const int64_t due_us = clock_host0_us_ + static_cast<int64_t>(pic.pts_us - clock_pts0_us_);
                const int64_t wait_us = due_us - NowUs();
                if (wait_us > 2000 && wait_us < 500000) {
                    pthread_mutex_unlock(&mtx_);
                    usleep(static_cast<useconds_t>(std::min<int64_t>(wait_us, 4000)));
                    pthread_mutex_lock(&mtx_);
                    continue; // re-check flush/quit/clock
                }
            }

            decoded_.pop_front();
            const uint32_t img_id = free_imgs_.front();
            free_imgs_.pop_front();
            bool has_rel_fence = false;
            uint32_t rel_sp = 0u, rel_val = 0u;
            if (auto rf_it = release_fences_.find(img_id); rf_it != release_fences_.end()) {
                has_rel_fence = true;
                rel_sp = rf_it->second.first;
                rel_val = rf_it->second.second;
                release_fences_.erase(rf_it);
            }
            const uint64_t gen = flush_gen_;
            worker_busy_ = true;
            pthread_cond_broadcast(&cv_); // room for the decoder
            pthread_mutex_unlock(&mtx_);

            if (has_rel_fence && wait_fence_fn_ != nullptr) {
                wait_fence_fn_(rel_sp, rel_val, user_);
            }
            uint32_t out_w = width_;
            uint32_t out_h = height_;
            void* sws_ptr = static_cast<void*>(sws);
            WriteDecodedFrame(pic, img_id, &out_w, &out_h, &sws_ptr, scratch, tiled);
#ifndef MARIACHII_HOST_BUILD
            sws = static_cast<SwsContext*>(sws_ptr);
#else
            sws = sws_ptr;
#endif
            FreePic(pic);

            pthread_mutex_lock(&mtx_);
            worker_busy_ = false;
            pthread_cond_broadcast(&cv_);
            if (gen != flush_gen_ || flush_req_ || quit_ || !running_) {
                if (running_ && !quit_) {
                    free_imgs_.push_front(img_id);
                }
                continue;
            }
            if (!has_clock_ && !pic.end && pic.pts_us < 0x1000000000000ull) {
                has_clock_ = true;
                clock_host0_us_ = NowUs();
                clock_pts0_us_ = pic.pts_us;
            }
            outputs_.push_back({img_id, out_w, out_h, pic.pts_us, pic.frame_interval_us, pic.end});
            if (pic.end) {
                stream_ended_ = true;
                end_queued_ = false;
                has_clock_ = false;
                eos_reached_us_ = NowUs();
                has_post_eos_waiter_ = false;
            }
            uint32_t new_sp = syncpt_cur_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
            ++frames_out_;
            if (frames_out_ == 1u || (frames_out_ % 300u) == 0u || pic.end) {
                platform::Log("nx2:vdec: frame #%llu (%ux%u pts=%llu us%s) img=%u dropped=%llu syncpt=%u/%u",
                              static_cast<unsigned long long>(frames_out_), out_w, out_h,
                              static_cast<unsigned long long>(pic.pts_us),
                              pic.end ? " EOS" : "", img_id,
                              static_cast<unsigned long long>(frames_dropped_),
                              new_sp, handed_.load(std::memory_order_relaxed));
            }
            const bool sig_ready = running_ && !stream_ended_ && !end_queued_ && inputs_.size() < kMaxQueuedInputs;
            pthread_mutex_unlock(&mtx_);
            NotifyProgress(sig_ready);
            pthread_mutex_lock(&mtx_);
            continue;
        }
    }
    pthread_mutex_unlock(&mtx_);
#ifndef MARIACHII_HOST_BUILD
    if (sws) sws_freeContext(sws);
#endif
}

void* Nx2VideoEngine::DecoderEntry(void* arg) {
    static_cast<Nx2VideoEngine*>(arg)->DecodeLoop();
    return nullptr;
}

void Nx2VideoEngine::DecodeLoop() {
#ifndef MARIACHII_HOST_BUILD
    // CPUs 1,5 and the first thread of cores 2-5 (4,6,8,10). The codec threads inherit both the
    // CPUs and the priority, which keeps them below every guest and GPU thread: they decode in the
    // time those leave free.
    const int aff_rc = scePthreadSetaffinity(pthread_self(), kDecoderCpuMask);
    (void)scePthreadSetprio(pthread_self(), 690);
    platform::Log("nx2:vdec: decoder thread cpus=0x%llx rc=0x%x", static_cast<unsigned long long>(kDecoderCpuMask),
                  static_cast<unsigned>(aff_rc));
    AVCodecContext* av_ctx = nullptr;
    AVPacket* av_pkt = av_packet_alloc();
    std::string open_mime;
    std::string failed_mime;
    std::vector<uint8_t> pkt_buf;
    std::vector<uint8_t> h264_tmp;
    std::multiset<uint64_t> pending_pts;
#endif

    auto close_codec = [&]() {
#ifndef MARIACHII_HOST_BUILD
        if (av_ctx) {
            avcodec_free_context(&av_ctx);
            av_ctx = nullptr;
        }
        open_mime.clear();
        pending_pts.clear();
#endif
    };

    // Decodes queued packets ahead of the worker, up to kMaxDecodedAhead pictures.
    pthread_mutex_lock(&mtx_);
    for (;;) {
        while (!quit_ && !flush_req_ && !(!inputs_.empty() && decoded_.size() < kMaxDecodedAhead)) {
            pthread_cond_wait(&cv_, &mtx_);
        }
        if (quit_) break;

        if (flush_req_) {
            flush_req_ = false;
            for (auto& p : decoded_) FreePic(p);
            decoded_.clear();
            decoder_busy_ = true;
            pthread_mutex_unlock(&mtx_);
#ifndef MARIACHII_HOST_BUILD
            if (av_ctx) avcodec_flush_buffers(av_ctx);
            pending_pts.clear();
#endif
            pthread_mutex_lock(&mtx_);
            decoder_busy_ = false;
            pthread_cond_broadcast(&cv_);
            continue;
        }

        // 2. Pop next compressed input packet and decode via FFmpeg/dav1d
        if (!inputs_.empty() && decoded_.size() < kMaxDecodedAhead) {
            InputPacket pkt = std::move(inputs_.front());
            inputs_.pop_front();
            std::string mime = codec_mime_;
            if (mime.empty() && LooksLikeH264(pkt.data)) {
                mime = "video/avc";
                codec_mime_ = mime;
            }
            std::vector<uint8_t> config_prefix;
            if (!config_sent_ && !config_data_.empty() && !pkt.data.empty()) {
                config_prefix = config_data_;
                config_sent_ = true;
            }
            if (pkt.eos) {
                config_sent_ = false;
            }
            const bool sig_ready = running_ && !stream_ended_ && !end_queued_ && inputs_.size() < kMaxQueuedInputs;
            const uint64_t dec_gen = flush_gen_;
            decoder_busy_ = true;
            pthread_mutex_unlock(&mtx_);

            if (sig_ready) NotifyProgress(true);

            std::vector<DecodedPic> batch;
#ifndef MARIACHII_HOST_BUILD
            if (!mime.empty() && (!av_ctx || open_mime != mime) && failed_mime != mime) {
                close_codec();
                const AVCodec* dec = FindDecoderForMime(mime);
                if (dec != nullptr) {
                    av_ctx = avcodec_alloc_context3(dec);
                    if (av_ctx) {
                        av_ctx->thread_count = kCodecThreads; // on the decoder thread's CPUs (prio 690)
                        av_ctx->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
                        if (avcodec_open2(av_ctx, dec, nullptr) == 0) {
                            open_mime = mime;
                            failed_mime.clear();
                            platform::Log("nx2:vdec: opened software decoder \"%s\" (%s, %d threads)",
                                          mime.c_str(), dec->name, av_ctx->thread_count);
                        } else {
                            platform::Log("nx2:vdec: avcodec_open2 failed for \"%s\"", mime.c_str());
                            avcodec_free_context(&av_ctx);
                            failed_mime = mime;
                        }
                    }
                } else {
                    platform::Log("nx2:vdec: no FFmpeg decoder for codec \"%s\"", mime.c_str());
                    failed_mime = mime;
                }
            }

            if (av_ctx && av_pkt) {
                auto drain_frames = [&]() {
                    for (;;) {
                        AVFrame* fr = av_frame_alloc();
                        if (!fr) break;
                        const int r = avcodec_receive_frame(av_ctx, fr);
                        if (r == 0) {
                            // Prefer fr->pts before best_effort_timestamp (libdav1d may leave best_effort_timestamp at 0)
                            int64_t stamp = (fr->pts != AV_NOPTS_VALUE) ? fr->pts : fr->best_effort_timestamp;
                            uint64_t fpts = pkt.pts_us;
                            if (stamp != AV_NOPTS_VALUE && (stamp != 0 || pending_pts.empty() || *pending_pts.begin() == 0)) {
                                fpts = static_cast<uint64_t>(stamp);
                                if (auto it = pending_pts.find(fpts); it != pending_pts.end()) {
                                    pending_pts.erase(it);
                                }
                            } else if (!pending_pts.empty()) {
                                fpts = *pending_pts.begin();
                                pending_pts.erase(pending_pts.begin());
                            }
                            batch.push_back({fr, static_cast<uint32_t>(fr->width),
                                             static_cast<uint32_t>(fr->height), fpts, false});
                        } else {
                            av_frame_free(&fr);
                            break;
                        }
                    }
                };
                if (!pkt.data.empty()) {
                    const std::vector<uint8_t>* use_data = &pkt.data;
                    if (open_mime.find("avc") != std::string::npos || open_mime.find("264") != std::string::npos) {
                        MaybeConvertH264ToAnnexB(pkt.data, h264_tmp);
                        use_data = &h264_tmp;
                    }
                    const size_t total_sz = config_prefix.size() + use_data->size();
                    pkt_buf.assign(total_sz + AV_INPUT_BUFFER_PADDING_SIZE, 0);
                    if (!config_prefix.empty()) {
                        std::memcpy(pkt_buf.data(), config_prefix.data(), config_prefix.size());
                    }
                    if (!use_data->empty()) {
                        std::memcpy(pkt_buf.data() + config_prefix.size(), use_data->data(), use_data->size());
                    }
                    av_packet_unref(av_pkt);
                    av_pkt->data = pkt_buf.data();
                    av_pkt->size = static_cast<int>(total_sz);
                    av_pkt->pts = static_cast<int64_t>(pkt.pts_us);
                    av_pkt->dts = av_pkt->pts;
                    if (pending_pts.size() >= 64u) pending_pts.erase(pending_pts.begin());
                    pending_pts.insert(pkt.pts_us);
                    if (avcodec_send_packet(av_ctx, av_pkt) >= 0) {
                        drain_frames();
                    }
                }
                if (pkt.eos) {
                    avcodec_send_packet(av_ctx, nullptr);
                    drain_frames();
                    avcodec_flush_buffers(av_ctx);
                    pending_pts.clear();
                }
            } else {
                // Fallback when codec string unrecognized: emit paced blank frame so game never hangs
                if (!pkt.eos) {
                    batch.push_back({nullptr, width_, height_, pkt.pts_us, false});
                }
            }
#else
            if (!pkt.eos) {
                batch.push_back({nullptr, width_, height_, pkt.pts_us, false});
            }
#endif

            pthread_mutex_lock(&mtx_);
            decoder_busy_ = false;
            pthread_cond_broadcast(&cv_);
            if (dec_gen != flush_gen_ || flush_req_ || quit_) {
                for (auto& p : batch) FreePic(p);
                continue;
            }
            frames_decoded_.fetch_add(batch.size(), std::memory_order_relaxed);
            for (auto& p : batch) {
                if (has_last_decoded_pts_ && p.pts_us > last_decoded_pts_us_ &&
                    p.pts_us - last_decoded_pts_us_ <= 1000000ull) {
                    const uint64_t dt = p.pts_us - last_decoded_pts_us_;
                    if (!decoded_.empty() && decoded_.back().pts_us == last_decoded_pts_us_ &&
                        decoded_.back().frame_interval_us == 0u) {
                        decoded_.back().frame_interval_us = dt;
                    }
                    if (!outputs_.empty() && outputs_.back().pts_us == last_decoded_pts_us_ &&
                        outputs_.back().frame_interval_us == 0u) {
                        outputs_.back().frame_interval_us = dt;
                    }
                    if (has_clock_ && has_acquired_img_ && last_acquire_interval_us_ == 0u &&
                        last_acquire_pts_us_ == last_decoded_pts_us_) {
                        last_acquire_interval_us_ = dt;
                    }
                    p.frame_interval_us = dt;
                }
                has_last_decoded_pts_ = true;
                last_decoded_pts_us_ = p.pts_us;
                last_pts_us_ = p.pts_us;
                decoded_.push_back(p);
            }
            if (pkt.eos) {
                if (decoded_.empty()) {
                    decoded_.push_back({nullptr, width_, height_, pkt.pts_us, 0u, true});
                } else {
                    decoded_.back().end = true;
                }
            }
            pthread_cond_broadcast(&cv_); // new pictures for the worker
        }
    }
    pthread_mutex_unlock(&mtx_);

    close_codec();
#ifndef MARIACHII_HOST_BUILD
    if (av_pkt) av_packet_free(&av_pkt);
#endif
}

} // namespace mariachii::video
