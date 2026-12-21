#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <pthread.h>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mariachii::video {

struct VdecImageTarget {
    uint32_t image_id = 0;
    uint64_t addr = 0;          // guest address (CPU VA from 114/423, or GPU VA if > fastmem)
    uint64_t gpu_inval_va = 0;  // GPU VA to invalidate in TextureCache (if known)
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t pitch = 0;
    uint64_t chroma_offset = 0;
    uint64_t size = 0;
    bool is_nv12 = true;
    bool is_bgra = false;
    bool gpu_read = false;
    bool is_gpu_va = false;
};

struct VdecOutputInfo {
    uint32_t image = 0;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    uint64_t pts_us = 0;
    uint64_t frame_interval_us = 0;
    bool end = false;
};

// Real Switch 2 nx2:vdec software video decoder (FFmpeg libavcodec + libdav1d + libswscale).
// Supports AV1 (dav1d), VP9, VP8, and H.264/AVC with bounded input backpressure (ResultDecoderBusy),
// PTS pacing, overtaken-frame dropping, and Tegra NV12/RGBA/block-linear output. Two low-priority
// threads: the decoder thread (CPUs 1,4,5,6,8,10, prio 690) decodes up to kMaxDecodedAhead pictures
// ahead, and the worker thread (CPUs 1,5, prio 680) writes each one into a free output image at
// its time.
class Nx2VideoEngine {
public:
    static constexpr size_t kMaxQueuedInputs = 8u;
    // Decoded pictures held ahead of their time, so a slow packet does not make later frames late.
    static constexpr size_t kMaxDecodedAhead = 8u;

    using ResolveImageFn = bool (*)(uint32_t image_id, VdecImageTarget* out, void* user);
    using WriteGuestFn = void (*)(uint64_t guest_addr, bool is_gpu_va, const uint8_t* src, size_t len, void* user);
    using OnProgressFn = void (*)(uint32_t completed_count, bool signal_input_ready, void* user);
    using WaitFenceFn = void (*)(uint32_t syncpt, uint32_t val, void* user);
    using PitchFrameFn = void (*)(uint32_t image_id, bool wrote_pitch, void* user);

    Nx2VideoEngine() = default;
    ~Nx2VideoEngine() { Shutdown(); }

    Nx2VideoEngine(const Nx2VideoEngine&) = delete;
    Nx2VideoEngine& operator=(const Nx2VideoEngine&) = delete;

    void Init(ResolveImageFn resolve_fn, WriteGuestFn write_fn, OnProgressFn progress_fn, void* user);
    void SetWaitFenceFn(WaitFenceFn fn) { wait_fence_fn_ = fn; }
    void SetPitchFrameFn(PitchFrameFn fn) { pitch_frame_fn_ = fn; }
    void Shutdown();

    void ResetSession(uint32_t base_syncpt_val);
    void Configure(const char* codec_mime, uint32_t width, uint32_t height, uint32_t base_syncpt_val,
                   const uint8_t* config_data = nullptr, size_t config_size = 0);
    void Start();
    void Flush();
    void Stop();
    void Finalize();

    // Returns the syncpoint threshold assigned to this output buffer.
    uint32_t RegisterOrReleaseBuffer(uint32_t image_id, bool is_release, uint64_t present_count = 0,
                                     bool has_release_fence = false, uint32_t rel_syncpt = 0,
                                     uint32_t rel_val = 0);
    void UnregisterBuffer(uint32_t image_id);
    // Signals that a guest thread is actively waiting on this decoder's syncpoint.
    // Used with a 250 ms post-EOS grace window so looping movies (Flush+Start) never get
    // spurious synthetic EOS outputs, while teardown clients that wait on post-EOS released
    // buffers before calling Stop() still unblock cleanly.
    void NotifySyncptWaiter();

    // Returns false when the input queue is full (!eos && queued >= kMaxQueuedInputs) so caller
    // can reply ResultDecoderBusy (0x1c266f). Always accepts EOS packets.
    bool SubmitInput(const uint8_t* data, size_t size, uint64_t pts_us, bool eos, uint64_t* out_sub_id);

    // Returns false when no decoded frame is ready (caller replies 0x1c286f).
    bool GetOutputInfo(VdecOutputInfo* out, uint64_t present_count = 0);

    // Drains GPU VA ranges written by the decoder thread for main-GPU-thread TextureCache invalidation.
    void DrainTextureInvalidations(std::vector<std::pair<uint64_t, uint64_t>>& out);

    bool HasInputRoom() const;
    uint32_t CompletedSyncpt() const { return syncpt_cur_.load(std::memory_order_acquire); }
    uint32_t HandedSyncpt() const { return handed_.load(std::memory_order_acquire); }
    uint64_t DecodedFrames() const { return frames_decoded_.load(std::memory_order_relaxed); }

private:
    struct InputPacket {
        std::vector<uint8_t> data;
        uint64_t pts_us = 0;
        bool eos = false;
    };

    struct DecodedPic {
        void* av_frame = nullptr; // AVFrame* on PS5 build, nullptr for synthetic EOS / host stub
        uint32_t width = 0;
        uint32_t height = 0;
        uint64_t pts_us = 0;
        uint64_t frame_interval_us = 0;
        bool end = false;
    };

    static void* WorkerEntry(void* arg);
    void WorkerLoop();
    static void* DecoderEntry(void* arg);
    void DecodeLoop();
    void NotifyProgress(bool signal_input_ready);
    bool BusyLocked() const {
        return (worker_started_ && worker_busy_) || (decoder_started_ && decoder_busy_);
    }
    void FreePic(DecodedPic& p);
    void CompleteHandedLocked();
    void WriteDecodedFrame(const DecodedPic& pic, uint32_t image_id,
                           uint32_t* out_w, uint32_t* out_h,
                           void** io_sws, std::vector<uint8_t>& scratch,
                           std::vector<uint8_t>& tiled);

    ResolveImageFn resolve_fn_ = nullptr;
    WriteGuestFn write_fn_ = nullptr;
    OnProgressFn progress_fn_ = nullptr;
    WaitFenceFn wait_fence_fn_ = nullptr;
    PitchFrameFn pitch_frame_fn_ = nullptr;
    void* user_ = nullptr;

    pthread_t worker_{};
    bool worker_started_ = false;
    pthread_t decoder_{};
    bool decoder_started_ = false;
    bool decoder_busy_ = false;
    mutable pthread_mutex_t mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t progress_mtx_ = PTHREAD_MUTEX_INITIALIZER; // orders progress reports
    pthread_cond_t cv_ = PTHREAD_COND_INITIALIZER;

    bool quit_ = false;
    bool running_ = false;
    bool flush_req_ = false;
    bool worker_busy_ = false;
    uint64_t flush_gen_ = 0;
    bool stream_ended_ = false;
    bool end_queued_ = false;
    bool has_post_eos_waiter_ = false;
    int64_t eos_reached_us_ = 0;
    std::string codec_mime_;
    std::vector<uint8_t> config_data_;
    bool config_sent_ = false;
    uint32_t width_ = 1280u;
    uint32_t height_ = 720u;

    std::atomic<uint32_t> handed_{0};
    std::atomic<uint32_t> syncpt_cur_{0};
    std::atomic<uint64_t> submitted_count_{0};
    std::atomic<uint64_t> frames_decoded_{0};
    uint64_t frames_out_ = 0;
    uint64_t frames_dropped_ = 0;
    static constexpr uint64_t kPacedPresents = 2u;
    static constexpr int64_t kPauseGapUs = 500000ll;
    static constexpr int64_t kMaxCatchUpUs = 500000ll;
    // The player releases an image at each present. When it keeps both for longer than this
    // while a frame is due (a slow frame of its own), the clock moves on by that time instead of
    // skipping the frames that came due meanwhile.
    static constexpr int64_t kPlayerStallUs = 66000ll;
    static constexpr uint64_t kDecoderCpuMask = 0x0572ull; // CPUs 1,4,5,6,8,10
    static constexpr int kCodecThreads = 6; // one per CPU of kDecoderCpuMask

    bool has_clock_ = false;
    int64_t clock_host0_us_ = 0;
    uint64_t clock_pts0_us_ = 0;
    uint64_t last_pts_us_ = 0;
    bool has_last_decoded_pts_ = false;
    uint64_t last_decoded_pts_us_ = 0;
    bool has_acquired_img_ = false;
    uint32_t acquired_img_ = 0;
    int64_t last_acquire_host_us_ = 0;
    uint64_t last_acquire_pts_us_ = 0;
    uint64_t last_acquire_presents_ = 0;
    uint64_t last_acquire_interval_us_ = 0;

    std::deque<InputPacket> inputs_;
    std::deque<DecodedPic> decoded_;
    std::vector<uint32_t> registered_imgs_;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> release_fences_;
    std::deque<uint32_t> free_imgs_;
    std::deque<VdecOutputInfo> outputs_;
    std::vector<std::pair<uint64_t, uint64_t>> pending_tex_invals_;
};

} // namespace mariachii::video
