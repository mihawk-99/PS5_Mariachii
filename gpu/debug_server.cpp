// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/frame_timeline.h"
#include "kernel/cpu_trace.h"
#if !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
#include "kernel/guest_trace.h"
#endif
#include "kernel/sync_trace.h"
#include "kernel/deadline_sched.h"
#include "gpu/debug_server.h"
#include "platform/ps5/log.h"

#include <arpa/inet.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>

#include <cstdlib>
#include <cstring>
#include <unistd.h>

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
#endif

namespace mariachii::gpu {

bool DebugServer::Start(uint16_t port) {
    if (started_) return true;
    port_ = port;
    in_addr_t interface = INADDR_ANY;
#ifdef MARIACHII_LINUX_TITLE
    // The server has no password. MARIACHII_DEBUG=1 opens it to this computer, =lan to the network.
    const char* debug = std::getenv("MARIACHII_DEBUG");
    if (!debug || !*debug || std::strcmp(debug, "0") == 0) return false;
    if (std::strcmp(debug, "lan") != 0) interface = INADDR_LOOPBACK;
#endif
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        platform::Log("dbg_srv: socket() failed errno=%d", errno);
        return false;
    }
    int one = 1;
    (void)::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(interface);
    addr.sin_port = htons(port_);
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        platform::Log("dbg_srv: bind(:%u) failed errno=%d", static_cast<unsigned>(port_), errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    if (::listen(listen_fd_, 4) != 0) {
        platform::Log("dbg_srv: listen(:%u) failed errno=%d", static_cast<unsigned>(port_), errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    stop_.store(false, std::memory_order_release);
    if (pthread_create(&thread_, nullptr, &DebugServer::ThreadEntry, this) != 0) {
        platform::Log("dbg_srv: pthread_create failed");
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    started_ = true;
    platform::Log("dbg_srv: listening on TCP port %u", static_cast<unsigned>(port_));
    return true;
}

void DebugServer::Stop() {
    if (!started_) return;
    stop_.store(true, std::memory_order_release);
    pthread_mutex_lock(&client_fd_mtx_);
    if (client_fd_ >= 0) ::shutdown(client_fd_, SHUT_RDWR);
    pthread_mutex_unlock(&client_fd_mtx_);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    pthread_mutex_lock(&state_.mtx);
    pthread_cond_broadcast(&state_.cv);
    pthread_mutex_unlock(&state_.mtx);
    pthread_join(thread_, nullptr);
    started_ = false;
}

void* DebugServer::ThreadEntry(void* arg) {
#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
    scePthreadSetaffinity(pthread_self(), mariachii::sched::kBackgroundCpuMask);
    scePthreadSetprio(pthread_self(), mariachii::sched::kPrioDebugServer);
#endif
    static_cast<DebugServer*>(arg)->RunLoop();
    return nullptr;
}

void DebugServer::RunLoop() {
    while (!stop_.load(std::memory_order_acquire)) {
        pollfd pfd{};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        const int rc = ::poll(&pfd, 1, 200);
        if (rc <= 0) continue;
        if ((pfd.revents & POLLIN) == 0) continue;
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        const int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) continue;
#ifdef SO_NOSIGPIPE
        int one = 1;
        (void)::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        timeval snd_to{};
        snd_to.tv_sec = 15;
        (void)::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &snd_to, sizeof(snd_to));
        pthread_mutex_lock(&client_fd_mtx_);
        client_fd_ = cfd;
        pthread_mutex_unlock(&client_fd_mtx_);
        HandleClient(cfd);
        pthread_mutex_lock(&client_fd_mtx_);
        client_fd_ = -1;
        ::close(cfd);
        pthread_mutex_unlock(&client_fd_mtx_);
    }
}

bool DebugServer::SendAll(int fd, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    constexpr uint64_t kStallTimeoutNs = 15'000'000'000ull;
    uint64_t deadline = platform::NowNs() + kStallTimeoutNs;
    size_t sent = 0;
    while (sent < len) {
        if (platform::NowNs() >= deadline) return false;
#ifdef MSG_NOSIGNAL
        const ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
#else
        const ssize_t n = ::send(fd, p + sent, len - sent, 0);
#endif
        if (n <= 0) {
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
                pollfd pfd{fd, POLLOUT, 0};
                (void)::poll(&pfd, 1, 250);
                continue;
            }
            return false;
        }
        sent += static_cast<size_t>(n);
        deadline = platform::NowNs() + kStallTimeoutNs;
    }
    return true;
}

bool DebugServer::RecvExact(int fd, uint8_t* dst, size_t len, const std::atomic<bool>& stop) {
    constexpr uint64_t kStallTimeoutNs = 15'000'000'000ull;
    uint64_t deadline = platform::NowNs() + kStallTimeoutNs;
    size_t got = 0;
    while (got < len && !stop.load(std::memory_order_acquire)) {
        if (platform::NowNs() >= deadline) return false;
        pollfd pfd{fd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, 250);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        const ssize_t n = ::recv(fd, dst + got, len - got, 0);
        if (n <= 0) {
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            return false;
        }
        got += static_cast<size_t>(n);
        deadline = platform::NowNs() + kStallTimeoutNs;
    }
    return got == len;
}

bool DebugControlState::SendCaptureChunk(void* ctx, uint32_t request, const uint8_t* data, size_t n) {
    auto& state = *static_cast<DebugControlState*>(ctx);
    char hdr[64];
    const int hn = std::snprintf(hdr, sizeof(hdr), "BIN %zu\n", n);
    // Serialize against timeout, client close and request replacement.
    pthread_mutex_lock(&state.mtx);
    const bool ok = state.req_mframe.load(std::memory_order_acquire) == request && state.capture_fd >= 0 &&
                    hn > 0 && DebugServer::SendAll(state.capture_fd, hdr, static_cast<size_t>(hn)) &&
                    DebugServer::SendAll(state.capture_fd, data, n);
    pthread_mutex_unlock(&state.mtx);
    return ok;
}

void DebugServer::SendText(int fd, const std::string& text) {
    char hdr[64];
    const int hn = std::snprintf(hdr, sizeof(hdr), "OK %zu\n", text.size());
    if (hn > 0 && SendAll(fd, hdr, static_cast<size_t>(hn))) {
        if (!text.empty()) (void)SendAll(fd, text.data(), text.size());
    }
}

void DebugServer::SendBin(int fd, const void* data, size_t len) {
    char hdr[64];
    const int hn = std::snprintf(hdr, sizeof(hdr), "BIN %zu\n", len);
    if (hn > 0 && SendAll(fd, hdr, static_cast<size_t>(hn))) {
        if (len > 0) (void)SendAll(fd, data, len);
    }
}

void DebugServer::SendErr(int fd, const char* msg) {
    char buf[256];
    const int n = std::snprintf(buf, sizeof(buf), "ERR %s\n", msg ? msg : "unknown");
    if (n > 0) (void)SendAll(fd, buf, static_cast<size_t>(n));
}

void DebugServer::HandleClient(int fd) {
    std::string line;
    char ch = 0;
    while (!stop_.load(std::memory_order_acquire)) {
        pollfd pfd{fd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, 5000);
        if (pr <= 0) break;
        const ssize_t n = ::recv(fd, &ch, 1, 0);
        if (n <= 0) break;
        if (ch == '\r') continue;
        if (ch == '\n') {
            if (!line.empty()) {
                HandleCommand(fd, line);
                line.clear();
            }
            continue;
        }
        if (line.size() < 2048) line.push_back(ch);
    }
}

static bool WaitCondTimeout(pthread_cond_t* cv, pthread_mutex_t* mtx, const bool* done_flag,
                            const std::atomic<bool>& stop, int timeout_sec) {
    struct timespec ts {};
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += timeout_sec;
    while (!*done_flag && !stop.load(std::memory_order_acquire)) {
        const int rc = pthread_cond_timedwait(cv, mtx, &ts);
        if (rc == ETIMEDOUT) break;
    }
    return *done_flag;
}

void DebugServer::HandleCommand(int fd, const std::string& line) {
    char cmd[64]{};
    char arg1[128]{};
    char arg2[128]{};
    const int nargs = std::sscanf(line.c_str(), "%63s %127s %127s", cmd, arg1, arg2);
    if (nargs < 1) return;

#if !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
    if (std::strcmp(cmd, "guest_trace") == 0) {
        const int ms = nargs >= 2 ? std::atoi(arg1) : 500;
        if (ms < 50 || ms > 2000) {
            SendErr(fd, "guest_trace expects 50..2000 ms");
            return;
        }
        std::unique_ptr<guest_trace::Buffer> buf(new (std::nothrow) guest_trace::Buffer{});
        if (!buf) {
            SendErr(fd, "no memory for guest trace");
            return;
        }
        auto& sampler = guest_trace::Instance();
        buf->start = platform::NowNs();
        sampler.Begin(*buf);
        const timespec interval{0, 153000};
        while (platform::NowNs() - buf->start < static_cast<uint64_t>(ms) * 1000000u) {
            nanosleep(&interval, nullptr);
            sampler.Tick();
        }
        sampler.End();
        buf->stop = platform::NowNs();
        SendBin(fd, buf.get(), offsetof(guest_trace::Buffer, samples) + buf->count * sizeof(guest_trace::Sample));
        return;
    }
    if (std::strcmp(cmd, "cpu_trace") == 0) {
        // Commands are serviced by one debug thread. Publish the buffer for
        // this interval only. Closing the epoch prevents late spans from
        // writing into this buffer or into a subsequent capture.
        const int ms = nargs >= 2 ? std::atoi(arg1) : 500;
        if (ms < 50 || ms > 2000) {
            SendErr(fd, "cpu_trace expects 50..2000 ms");
            return;
        }
        struct Buffer {
            cpu_trace::Header header;
            cpu_trace::Sample data[cpu_trace::kLimit];
        };
        std::unique_ptr<Buffer> buf(new (std::nothrow) Buffer{});
        if (!buf) {
            SendErr(fd, "no memory for CPU trace");
            return;
        }
        auto& h = buf->header;
        cpu_trace::samples = buf->data;
        cpu_trace::index.store(0);
        h.start = platform::NowNs();
        cpu_trace::session.store(h.start);
        const timespec ts{ms / 1000, (ms % 1000) * 1000000L};
        nanosleep(&ts, nullptr);
        cpu_trace::session.store(0);
        h.stop = platform::NowNs();
        while (cpu_trace::writers.load()) {
            const timespec yield{0, 50000};
            nanosleep(&yield, nullptr);
        }
        cpu_trace::samples = nullptr;
        h.count = cpu_trace::index.load();
        if (h.count > cpu_trace::kLimit) {
            h.lost = h.count - cpu_trace::kLimit;
            h.count = cpu_trace::kLimit;
        }
        for (uint32_t i = 0; i < 16; ++i) h.apic[i] = static_cast<uint8_t>(cpu_trace::apic[i].load() - 1u);
        SendBin(fd, buf.get(), sizeof(h) + h.count * sizeof(cpu_trace::Sample));
        return;
    }
#endif
#if !defined(MARIACHII_PUBLIC_BUILD)
    if (std::strcmp(cmd, "sync_trace") == 0) {
        const int ms = nargs >= 2 ? std::atoi(arg1) : 400;
        if (ms < 50 || ms > 2000) {
            SendErr(fd, "sync_trace expects 50..2000 ms");
            return;
        }
        struct Buffer {
            sync_trace::Header header;
            sync_trace::Event data[sync_trace::kLimit];
        };
        std::unique_ptr<Buffer> buf(new (std::nothrow) Buffer{});
        if (!buf) {
            SendErr(fd, "no memory for sync trace");
            return;
        }
        auto& h = buf->header;
        h.magic = sync_trace::kMagic;
        h.version = sync_trace::kVersion;
        sync_trace::events = buf->data;
        sync_trace::index.store(0u, std::memory_order_release);
        h.start_ns = platform::NowNs();
        sync_trace::session.store(h.start_ns ? h.start_ns : 1ull, std::memory_order_release);
        const timespec ts{ms / 1000, (ms % 1000) * 1000000L};
        nanosleep(&ts, nullptr);
        sync_trace::session.store(0ull, std::memory_order_release);
        h.stop_ns = platform::NowNs();
        while (sync_trace::writers.load(std::memory_order_acquire) != 0u) {
            const timespec yield{0, 50000};
            nanosleep(&yield, nullptr);
        }
        sync_trace::events = nullptr;
        h.count = sync_trace::index.load(std::memory_order_acquire);
        if (h.count > sync_trace::kLimit) {
            h.lost = h.count - sync_trace::kLimit;
            h.count = sync_trace::kLimit;
        }
        SendBin(fd, buf.get(), sizeof(h) + h.count * sizeof(sync_trace::Event));
        return;
    }
#endif
    if (std::strcmp(cmd, "timeline") == 0) {
        const auto bytes = timeline::Export();
        if (bytes.empty()) SendErr(fd, "no consistent timeline available");
        else SendBin(fd, bytes.data(), bytes.size());
        return;
    }
    if (std::strcmp(cmd, "frame_stats") == 0) {
        if (nargs >= 2 && std::strcmp(arg1, "reset") == 0) {
            state_.ResetFrameStats();
            SendText(fd, "ok\n");
            return;
        }
        if (nargs == 1 || std::strcmp(arg1, "dump") == 0) {
            SendText(fd, state_.DumpFrameStatsJson());
            return;
        }
        SendErr(fd, "usage: frame_stats <reset|dump>");
        return;
    }
    if (std::strcmp(cmd, "ping") == 0) {
        SendText(fd, "pong\n");
        return;
    }

    if (std::strcmp(cmd, "status") == 0) {
        pthread_mutex_lock(&state_.mtx);
        const DebugStatusSnapshot s = state_.last_status;
        const uint32_t rc = state_.reject_count.load(std::memory_order_relaxed);
        pthread_mutex_unlock(&state_.mtx);
        char buf[512];
        std::snprintf(
            buf, sizeof(buf),
            "{\"present\":%llu,\"passes\":%u,\"draws\":%u,\"macros\":%u,\"clears\":%u,\"shaders\":%u,"
            "\"parse_ms\":%.2f,\"vb_ms\":%.2f,\"tex_ms\":%.2f,\"rec_ms\":%.2f,\"wait_ms\":%.2f,"
            "\"gpu_ms\":%.2f,\"dt_ms\":%.2f,\"p99_ms\":%.2f,\"vram_mib\":%u,\"dm_free_mib\":%u,"
            "\"rejected\":%u,\"vtx_static\":%u,\"hle_dp_skip\":%u,\"sync_mode\":%u}\n",
            static_cast<unsigned long long>(s.present_num), s.passes, s.draws, s.macros, s.clears, s.shaders,
            s.parse_ms, s.vb_ms, s.tex_ms, s.rec_ms, s.wait_ms, s.gpu_ms, s.dt_ms, s.p99_ms, s.vram_mib, s.dm_free_mib,
            rc, state_.flag_vtx_static.load(std::memory_order_relaxed),
            state_.flag_hle_dp_skip.load(std::memory_order_relaxed),
            state_.flag_sync_mode.load(std::memory_order_relaxed));
        SendText(fd, buf);
        return;
    }

    if (std::strcmp(cmd, "log_tail") == 0) {
        size_t max_lines = 120;
        if (nargs >= 2) {
            const long v = std::strtol(arg1, nullptr, 10);
            if (v > 0 && v <= 1024) max_lines = static_cast<size_t>(v);
        }
        const char* filt = (nargs >= 3) ? arg2 : nullptr;
        std::string out;
        platform::CopyLogTail(0, &out, nullptr, max_lines, filt);
        SendText(fd, out);
        return;
    }

    if (std::strcmp(cmd, "reject_shader") == 0 && nargs >= 2) {
        const uint64_t va = std::strtoull(arg1, nullptr, 0);
        if (va == 0) {
            SendErr(fd, "invalid va");
            return;
        }
        pthread_mutex_lock(&state_.mtx);
        uint32_t n = state_.reject_count.load(std::memory_order_relaxed);
        bool exists = false;
        for (uint32_t i = 0; i < n; ++i) {
            if (state_.reject_vas[i] == va) { exists = true; break; }
        }
        if (!exists && n < DebugControlState::kMaxRejectedShaders) {
            state_.reject_vas[n] = va;
            state_.reject_count.store(n + 1u, std::memory_order_release);
            ++n;
        }
        pthread_mutex_unlock(&state_.mtx);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "rejected 0x%llx (total=%u)\n", static_cast<unsigned long long>(va), n);
        SendText(fd, buf);
        return;
    }

    if (std::strcmp(cmd, "unreject_shader") == 0 && nargs >= 2) {
        const uint64_t va = std::strtoull(arg1, nullptr, 0);
        pthread_mutex_lock(&state_.mtx);
        uint32_t n = state_.reject_count.load(std::memory_order_relaxed);
        for (uint32_t i = 0; i < n; ++i) {
            if (state_.reject_vas[i] == va) {
                state_.reject_vas[i] = state_.reject_vas[n - 1u];
                state_.reject_vas[n - 1u] = 0;
                --n;
                state_.reject_count.store(n, std::memory_order_release);
                break;
            }
        }
        pthread_mutex_unlock(&state_.mtx);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "unrejected 0x%llx (total=%u)\n", static_cast<unsigned long long>(va), n);
        SendText(fd, buf);
        return;
    }

    if (std::strcmp(cmd, "clear_rejected") == 0) {
        pthread_mutex_lock(&state_.mtx);
        state_.reject_count.store(0u, std::memory_order_release);
        std::memset(state_.reject_vas, 0, sizeof(state_.reject_vas));
        pthread_mutex_unlock(&state_.mtx);
        SendText(fd, "cleared\n");
        return;
    }

    if (std::strcmp(cmd, "return_to_menu") == 0) {
        state_.req_return_to_menu.store(1u, std::memory_order_release);
        SendText(fd, "returning to menu\n");
        return;
    }

    if (std::strcmp(cmd, "pads") == 0) {
        std::string out;
        pthread_mutex_lock(&state_.mtx);
        char hdr[128];
        uint32_t conn_cnt = 0u;
        for (uint32_t i = 0u; i < DebugControlState::kMaxRemotePads; ++i) {
            if (state_.live_pads[i].connected) ++conn_cnt;
        }
        std::snprintf(hdr, sizeof(hdr), "pads connected=%u supported_ids=0x%x supported_styles=0x%x\n",
                      conn_cnt, state_.live_pad_supported_ids, state_.live_pad_supported_styles);
        out.append(hdr);
        for (uint32_t i = 0u; i < DebugControlState::kMaxRemotePads; ++i) {
            const auto& p = state_.live_pads[i];
            char row[200];
            std::snprintf(row, sizeof(row),
                          "  P%u: conn=%u user=%d port=%d handle=%d style=0x%x raw=0x%08x nx=0x%llx ls=(%d,%d) rs=(%d,%d)\n",
                          i + 1u, p.connected ? 1u : 0u, p.user_id, p.port_type, p.handle, p.npad_style,
                          p.raw_buttons, static_cast<unsigned long long>(p.nx_buttons), p.lx, p.ly, p.rx, p.ry);
            out.append(row);
        }
        pthread_mutex_unlock(&state_.mtx);
        SendText(fd, out);
        return;
    }

    if (std::strcmp(cmd, "pad") == 0 && nargs >= 2) {
        uint32_t player_idx = 0u;
        char toks[5][128]{};
        const int ntok = std::sscanf(line.c_str(), "%*63s %127s %127s %127s %127s %127s",
                                     toks[0], toks[1], toks[2], toks[3], toks[4]);
        int base_tok = 0;
        if (ntok >= 2 && (toks[0][0] == 'p' || toks[0][0] == 'P') &&
            toks[0][1] >= '1' && toks[0][1] <= '8' && toks[0][2] == '\0') {
            player_idx = static_cast<uint32_t>(toks[0][1] - '1');
            base_tok = 1;
        }
        const char* btn_arg = (base_tok < ntok) ? toks[base_tok] : "NONE";
        const char* ms_arg = (base_tok + 1 < ntok) ? toks[base_tok + 1] : "";
        const char* ls_arg = (base_tok + 2 < ntok) ? toks[base_tok + 2] : "";
        const char* rs_arg = (base_tok + 3 < ntok) ? toks[base_tok + 3] : "";
        auto parse_btn_tok = [](const std::string& raw) -> uint64_t {
            std::string nm = raw;
            for (char& c : nm) {
                if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
            }
            if (nm == "NONE" || nm == "CLEAR" || nm == "0") return 0ull;
            if (nm.size() > 2 && nm[0] == '0' && nm[1] == 'X') {
                return std::strtoull(nm.c_str(), nullptr, 16);
            }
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
            if (nm == "PLUS" || nm == "START") return 1ull << 10;
            if (nm == "MINUS" || nm == "SELECT") return 1ull << 11;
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
        const std::string btns_str(btn_arg);
        uint64_t btn_mask = 0ull;
        size_t pos = 0;
        while (pos < btns_str.size()) {
            const size_t plus = btns_str.find('+', pos);
            const std::string part =
                (plus == std::string::npos) ? btns_str.substr(pos) : btns_str.substr(pos, plus - pos);
            btn_mask |= parse_btn_tok(part);
            if (plus == std::string::npos) break;
            pos = plus + 1;
        }
        long dur_ms = (ms_arg[0] != '\0') ? std::strtol(ms_arg, nullptr, 10) : 140;
        if (dur_ms < 0) dur_ms = 0;
        if (dur_ms > 30000) dur_ms = 30000;
        int32_t lx = 0, ly = 0, rx = 0, ry = 0;
        if (ls_arg[0] != '\0') {
            float fx = 0.0f, fy = 0.0f;
            if (std::sscanf(ls_arg, "%f,%f", &fx, &fy) == 2) {
                lx = clamp_stick(fx);
                ly = clamp_stick(fy);
            }
        }
        if (rs_arg[0] != '\0') {
            float fx = 0.0f, fy = 0.0f;
            if (std::sscanf(rs_arg, "%f,%f", &fx, &fy) == 2) {
                rx = clamp_stick(fx);
                ry = clamp_stick(fy);
            }
        }
        auto& rp = state_.remote_pads[player_idx];
        const bool is_clear = (dur_ms == 0 || (btn_mask == 0ull && lx == 0 && ly == 0 && rx == 0 && ry == 0));
        const uint64_t now_ns = platform::NowNs();
        uint64_t until_ns = 0ull;
        if (is_clear) {
            rp.btns.store(0ull, std::memory_order_relaxed);
            rp.lx.store(0, std::memory_order_relaxed);
            rp.ly.store(0, std::memory_order_relaxed);
            rp.rx.store(0, std::memory_order_relaxed);
            rp.ry.store(0, std::memory_order_relaxed);
        } else {
            rp.btns.store(btn_mask, std::memory_order_relaxed);
            rp.lx.store(lx, std::memory_order_relaxed);
            rp.ly.store(ly, std::memory_order_relaxed);
            rp.rx.store(rx, std::memory_order_relaxed);
            rp.ry.store(ry, std::memory_order_relaxed);
            until_ns = now_ns + static_cast<uint64_t>(dur_ms) * 1'000'000ull;
            // Ensure back-to-back presses always publish a distinct release token so IpcHle's
            // low-FPS latch (min 2 guest Presents, max 2.5 s) recognizes every new press.
            const uint64_t prev_until = rp.until_ns.load(std::memory_order_relaxed);
            if (until_ns == 0ull || until_ns == prev_until) ++until_ns;
        }
        rp.until_ns.store(until_ns, std::memory_order_release);
        char buf[192];
        std::snprintf(buf, sizeof(buf), "pad p%u btn=0x%llx ms=%ld ls=(%d,%d) rs=(%d,%d) ns=%llu\n",
                      player_idx + 1u, static_cast<unsigned long long>(btn_mask), dur_ms, lx, ly, rx, ry,
                      static_cast<unsigned long long>(now_ns));
        SendText(fd, buf);
        return;
    }

    if (std::strcmp(cmd, "list_rejected") == 0) {
        std::string out;
        pthread_mutex_lock(&state_.mtx);
        const uint32_t n = state_.reject_count.load(std::memory_order_relaxed);
        for (uint32_t i = 0; i < n; ++i) {
            char b[32];
            std::snprintf(b, sizeof(b), "0x%llx\n", static_cast<unsigned long long>(state_.reject_vas[i]));
            out.append(b);
        }
        pthread_mutex_unlock(&state_.mtx);
        if (out.empty()) out = "(none)\n";
        SendText(fd, out);
        return;
    }

    if ((std::strcmp(cmd, "set_flag") == 0 || std::strcmp(cmd, "flag") == 0) && nargs >= 3) {
        const uint32_t val = static_cast<uint32_t>(std::strtoul(arg2, nullptr, 0));
        bool mirror_hot = false;
        if (std::strcmp(arg1, "vtx_static") == 0) {
            state_.flag_vtx_static.store(val, std::memory_order_release);
            mirror_hot = true;
        } else if (std::strcmp(arg1, "hle_dp_skip") == 0) {
            state_.flag_hle_dp_skip.store(val, std::memory_order_release);
            mirror_hot = true;
        } else if (std::strcmp(arg1, "async_present") == 0) {
            state_.flag_async_present.store(val, std::memory_order_release);
            mirror_hot = true;
        } else if (std::strcmp(arg1, "profile_once") == 0) {
            state_.flag_profile_once.store(val, std::memory_order_release);
        } else if (std::strcmp(arg1, "sync_mode") == 0 && val <= 2u) {
            state_.flag_sync_mode.store(val, std::memory_order_release);
            mirror_hot = true;
        } else {
            SendErr(fd, "unknown flag (vtx_static, hle_dp_skip, async_present, profile_once, sync_mode[0..2])");
            return;
        }
#ifndef MARIACHII_PUBLIC_BUILD
        if (mirror_hot) {
            char vbuf[32];
            std::snprintf(vbuf, sizeof(vbuf), "%u", val);
            std::vector<std::pair<std::string, std::string>> kvs{{arg1, vbuf}};
            (void)hot::GlobalHotConfig().StageTransaction(kvs, nullptr);
        }
#else
        (void)mirror_hot;
#endif
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%s=%u\n", arg1, val);
        SendText(fd, buf);
        return;
    }

#ifndef MARIACHII_PUBLIC_BUILD
    auto wait_hot_gen = [&](uint64_t prev_gen, int max_ms = 500) -> bool {
        const int iters = (max_ms + 4) / 5;
        for (int i = 0; i < iters && !stop_.load(std::memory_order_acquire); ++i) {
            if (hot::GlobalHotConfig().Generation() > prev_gen) return true;
            const timespec ts{0, 5'000'000L};
            nanosleep(&ts, nullptr);
        }
        return hot::GlobalHotConfig().Generation() > prev_gen;
    };
    auto wait_slot_commit = [&](const char* slot_name, bool check_gen, uint32_t want_gen,
                                DebugControlState::HotSlotState* out_st, int max_ms = 500) -> bool {
        DebugControlState::HotSlotState st{};
        if (state_.hot_slot_state_fn == nullptr) {
            if (out_st) *out_st = st;
            return false;
        }
        const int iters = (max_ms + 4) / 5;
        for (int i = 0; i < iters && !stop_.load(std::memory_order_acquire); ++i) {
            if (state_.hot_slot_state_fn(state_.hot_user, slot_name, &st) &&
                !st.has_pending && (!check_gen || st.active_gen == want_gen)) {
                if (out_st) *out_st = st;
                return true;
            }
            const timespec ts{0, 5'000'000L};
            nanosleep(&ts, nullptr);
        }
        (void)state_.hot_slot_state_fn(state_.hot_user, slot_name, &st);
        if (out_st) *out_st = st;
        return !st.has_pending && (!check_gen || st.active_gen == want_gen);
    };
    auto mirror_hot_flags = [&]() {
        const auto c = hot::GlobalHotConfig().ActiveSnapshot();
        state_.flag_sync_mode.store(c.sync_mode, std::memory_order_release);
        state_.flag_vtx_static.store(c.vtx_static, std::memory_order_release);
        state_.flag_hle_dp_skip.store(c.hle_dp_skip, std::memory_order_release);
        state_.flag_async_present.store(c.async_present, std::memory_order_release);
    };

    if (std::strcmp(cmd, "hot_status") == 0) {
        const std::string cfg_json = hot::GlobalHotConfig().FormatJson();
        std::string mods_json = "[]";
        if (state_.hot_status_fn != nullptr) {
            std::string m = state_.hot_status_fn(state_.hot_user);
            if (!m.empty()) mods_json = std::move(m);
        }
        std::string out = "{\"config\":";
        out.append(cfg_json);
        out.append(",\"modules\":");
        out.append(mods_json);
        out.append("}\n");
        SendText(fd, out);
        return;
    }

    if (std::strcmp(cmd, "hot_set") == 0) {
        std::vector<std::pair<std::string, std::string>> kvs;
        size_t pos = line.find_first_of(" \t");
        while (pos != std::string::npos) {
            pos = line.find_first_not_of(" \t", pos);
            if (pos == std::string::npos) break;
            size_t end = line.find_first_of(" \t", pos);
            const std::string tok = (end == std::string::npos) ? line.substr(pos) : line.substr(pos, end - pos);
            const size_t eq = tok.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 >= tok.size()) {
                SendErr(fd, "hot_set expects k=v tokens");
                return;
            }
            kvs.emplace_back(tok.substr(0, eq), tok.substr(eq + 1));
            pos = end;
        }
        const uint64_t prev_gen = hot::GlobalHotConfig().Generation();
        std::string err;
        if (!hot::GlobalHotConfig().StageTransaction(kvs, &err)) {
            SendErr(fd, err.c_str());
            return;
        }
        // Mirror core live flags immediately so pre-HotConfig readers see changes right away too.
        for (const auto& kv : kvs) {
            const uint32_t v = static_cast<uint32_t>(std::strtoul(kv.second.c_str(), nullptr, 0));
            if (kv.first == "sync_mode") state_.flag_sync_mode.store(v, std::memory_order_release);
            else if (kv.first == "vtx_static") state_.flag_vtx_static.store(v, std::memory_order_release);
            else if (kv.first == "hle_dp_skip") state_.flag_hle_dp_skip.store(v, std::memory_order_release);
            else if (kv.first == "async_present") state_.flag_async_present.store(v, std::memory_order_release);
        }
        const bool committed = wait_hot_gen(prev_gen);
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "{\"ok\":true,\"committed\":%s,\"gen\":%llu,\"applied_frame\":%llu}\n",
                      committed ? "true" : "false",
                      static_cast<unsigned long long>(hot::GlobalHotConfig().Generation()),
                      static_cast<unsigned long long>(hot::GlobalHotConfig().AppliedFrame()));
        SendText(fd, buf);
        return;
    }

    if (std::strcmp(cmd, "hot_reset") == 0) {
        const uint64_t prev_gen = hot::GlobalHotConfig().Generation();
        hot::GlobalHotConfig().StageReset();
        const bool committed = wait_hot_gen(prev_gen);
        mirror_hot_flags();
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "{\"ok\":true,\"committed\":%s,\"gen\":%llu,\"applied_frame\":%llu}\n",
                      committed ? "true" : "false",
                      static_cast<unsigned long long>(hot::GlobalHotConfig().Generation()),
                      static_cast<unsigned long long>(hot::GlobalHotConfig().AppliedFrame()));
        SendText(fd, buf);
        return;
    }

    if (std::strcmp(cmd, "hot_unload") == 0 && nargs >= 2) {
        if (state_.hot_unload_fn == nullptr) {
            SendErr(fd, "hot module loader not registered");
            return;
        }
        std::string resp_json;
        if (!state_.hot_unload_fn(state_.hot_user, arg1, &resp_json)) {
            SendErr(fd, resp_json.empty() ? "hot_unload failed" : resp_json.c_str());
            return;
        }
        DebugControlState::HotSlotState st{};
        const bool committed = wait_slot_commit(arg1, /*check_gen=*/true, 0u, &st, 500);
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "{\"ok\":true,\"committed\":%s,\"slot\":\"%s\",\"active_gen\":%u,"
                      "\"applied_frame\":%llu,\"faulted\":%s}\n",
                      committed ? "true" : "false", arg1, st.active_gen,
                      static_cast<unsigned long long>(st.applied_frame),
                      st.faulted ? "true" : "false");
        SendText(fd, buf);
        return;
    }

    if (std::strcmp(cmd, "hot_restore_baseline") == 0) {
        const uint64_t prev_gen = hot::GlobalHotConfig().Generation();
        hot::GlobalHotConfig().StageRestoreBaseline();
        bool mod_staged = true;
        if (state_.hot_restore_baseline_fn != nullptr) {
            std::string mod_resp;
            mod_staged = state_.hot_restore_baseline_fn(state_.hot_user, &mod_resp);
        }
        state_.reject_count.store(0u, std::memory_order_release);
        for (uint32_t pi = 0u; pi < DebugControlState::kMaxRemotePads; ++pi) {
            state_.remote_pads[pi].btns.store(0ull, std::memory_order_relaxed);
            state_.remote_pads[pi].lx.store(0, std::memory_order_relaxed);
            state_.remote_pads[pi].ly.store(0, std::memory_order_relaxed);
            state_.remote_pads[pi].rx.store(0, std::memory_order_relaxed);
            state_.remote_pads[pi].ry.store(0, std::memory_order_relaxed);
            state_.remote_pads[pi].until_ns.store(0ull, std::memory_order_release);
        }
        const bool cfg_committed = wait_hot_gen(prev_gen, 500);
        DebugControlState::HotSlotState st{};
        const bool mod_committed = (state_.hot_slot_state_fn != nullptr)
                                       ? wait_slot_commit("all", /*check_gen=*/true, 0u, &st, 500)
                                       : true;
        mirror_hot_flags();
        const bool committed = cfg_committed && mod_committed;
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "{\"ok\":%s,\"committed\":%s,\"config_committed\":%s,\"modules_committed\":%s,"
                      "\"gen\":%llu,\"applied_frame\":%llu,\"active_gen\":%u}\n",
                      mod_staged ? "true" : "false",
                      committed ? "true" : "false",
                      cfg_committed ? "true" : "false",
                      mod_committed ? "true" : "false",
                      static_cast<unsigned long long>(hot::GlobalHotConfig().Generation()),
                      static_cast<unsigned long long>(hot::GlobalHotConfig().AppliedFrame()),
                      st.active_gen);
        SendText(fd, buf);
        return;
    }

    if (std::strcmp(cmd, "hot_rollback") == 0) {
        const char* target = (nargs >= 2) ? arg1 : "config";
        const bool do_cfg = (std::strcmp(target, "config") == 0 || std::strcmp(target, "all") == 0);
        const bool do_mod = (std::strcmp(target, "config") != 0);
        bool cfg_ok = true;
        bool cfg_committed = true;
        std::string cfg_err;
        uint64_t prev_gen = hot::GlobalHotConfig().Generation();
        if (do_cfg) {
            cfg_ok = hot::GlobalHotConfig().StageRollback(&cfg_err);
            cfg_committed = false;
        }
        bool mod_ok = true;
        bool mod_committed = true;
        std::string mod_json = "null";
        if (do_mod) {
            if (state_.hot_rollback_fn != nullptr) {
                mod_ok = state_.hot_rollback_fn(state_.hot_user, target, &mod_json);
                if (mod_json.empty()) mod_json = "null";
                mod_committed = false;
            } else if (std::strcmp(target, "all") != 0) {
                SendErr(fd, "hot module loader not registered");
                return;
            }
        }
        if (!cfg_ok && std::strcmp(target, "config") == 0) {
            SendErr(fd, cfg_err.c_str());
            return;
        }
        if (do_cfg && cfg_ok) {
            cfg_committed = wait_hot_gen(prev_gen, 500);
            mirror_hot_flags();
        }
        DebugControlState::HotSlotState st{};
        if (do_mod && mod_ok && state_.hot_slot_state_fn != nullptr) {
            mod_committed = wait_slot_commit(target, /*check_gen=*/false, 0u, &st, 500);
        }
        const bool committed = cfg_committed && mod_committed;
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "{\"ok\":%s,\"target\":\"%s\",\"config_ok\":%s,\"committed\":%s,"
                      "\"config_committed\":%s,\"modules_committed\":%s,"
                      "\"gen\":%llu,\"applied_frame\":%llu,\"active_gen\":%u,\"module\":",
                      (cfg_ok && mod_ok) ? "true" : "false", target,
                      cfg_ok ? "true" : "false", committed ? "true" : "false",
                      cfg_committed ? "true" : "false", mod_committed ? "true" : "false",
                      static_cast<unsigned long long>(hot::GlobalHotConfig().Generation()),
                      static_cast<unsigned long long>(hot::GlobalHotConfig().AppliedFrame()),
                      st.active_gen);
        std::string out(buf);
        out.append(mod_json);
        out.append("}\n");
        SendText(fd, out);
        return;
    }

    if (std::strcmp(cmd, "hot_soft_restart") == 0) {
        state_.req_soft_restart.store(true, std::memory_order_release);
        SendText(fd, "ok soft_restart\n");
        return;
    }

    if (std::strcmp(cmd, "hot_jit_invalidate") == 0) {
        const bool is_tier2 = (nargs >= 2 && std::strcmp(arg1, "tier2") == 0);
        const uint32_t scope = is_tier2 ? 1u : 2u;
        const uint64_t prev_cnt = hot::GlobalHotConfig().TelemetrySnapshot().jit_invalidate_count;
        state_.req_jit_invalidate.store(scope, std::memory_order_release);
        bool executed = false;
        for (int i = 0; i < 120 && !stop_.load(std::memory_order_acquire); ++i) {
            if (hot::GlobalHotConfig().TelemetrySnapshot().jit_invalidate_count > prev_cnt) {
                executed = true;
                break;
            }
            const timespec ts{0, 5'000'000L};
            nanosleep(&ts, nullptr);
        }
        const auto tel = hot::GlobalHotConfig().TelemetrySnapshot();
        if (!executed) executed = (tel.jit_invalidate_count > prev_cnt);
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "{\"ok\":true,\"executed\":%s,\"scope\":\"%s\",\"count\":%llu,"
                      "\"jit_epoch\":%llu,\"freed_bytes\":%llu}\n",
                      executed ? "true" : "false", is_tier2 ? "tier2" : "all",
                      static_cast<unsigned long long>(tel.jit_invalidate_count),
                      static_cast<unsigned long long>(tel.jit_invalidate_last_epoch),
                      static_cast<unsigned long long>(tel.jit_invalidate_last_freed_bytes));
        SendText(fd, buf);
        return;
    }

    if (std::strcmp(cmd, "hot_shader_invalidate") == 0 && nargs >= 2) {
        const uint64_t va = (std::strcmp(arg1, "all") == 0)
                                ? UINT64_MAX
                                : std::strtoull(arg1, nullptr, 16);
        if (va == 0ull) {
            SendErr(fd, "invalid shader va");
            return;
        }
        const uint64_t prev_cnt = hot::GlobalHotConfig().TelemetrySnapshot().shader_invalidate_count;
        state_.req_shader_invalidate_va.store(va, std::memory_order_release);
        bool executed = false;
        for (int i = 0; i < 120 && !stop_.load(std::memory_order_acquire); ++i) {
            if (hot::GlobalHotConfig().TelemetrySnapshot().shader_invalidate_count > prev_cnt) {
                executed = true;
                break;
            }
            const timespec ts{0, 5'000'000L};
            nanosleep(&ts, nullptr);
        }
        const auto tel = hot::GlobalHotConfig().TelemetrySnapshot();
        if (!executed) executed = (tel.shader_invalidate_count > prev_cnt);
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "{\"ok\":true,\"executed\":%s,\"va\":\"0x%llx\",\"evicted\":%u,\"count\":%llu}\n",
                      executed ? "true" : "false",
                      static_cast<unsigned long long>(va),
                      tel.shader_invalidate_last_evicted,
                      static_cast<unsigned long long>(tel.shader_invalidate_count));
        SendText(fd, buf);
        return;
    }

    if (std::strcmp(cmd, "hot_load") == 0 && nargs >= 3) {
        constexpr size_t kMaxHotElfBytes = 4u * 1024u * 1024u;
        char* end = nullptr;
        const unsigned long byte_len = std::strtoul(arg2, &end, 10);
        if (end == arg2 || *end != '\0' || byte_len == 0ul || byte_len > kMaxHotElfBytes) {
            SendErr(fd, "hot_load expects 1..4194304 bytes");
            return;
        }
        std::vector<uint8_t> elf_bytes(static_cast<size_t>(byte_len));
        if (!RecvExact(fd, elf_bytes.data(), elf_bytes.size(), stop_)) {
            SendErr(fd, "hot_load truncated payload");
            return;
        }
        if (state_.hot_load_fn == nullptr) {
            SendErr(fd, "hot module loader not registered");
            return;
        }
        std::string resp_json;
        const bool ok = state_.hot_load_fn(state_.hot_user, arg1, elf_bytes.data(), elf_bytes.size(), &resp_json);
        if (!ok) {
            SendErr(fd, resp_json.empty() ? "hot_load failed" : resp_json.c_str());
            return;
        }
        uint32_t loaded_gen = 0u;
        const size_t gpos = resp_json.find("\"gen\":");
        if (gpos != std::string::npos) {
            loaded_gen = static_cast<uint32_t>(std::strtoul(resp_json.c_str() + gpos + 6, nullptr, 10));
        }
        DebugControlState::HotSlotState st{};
        const bool committed = wait_slot_commit(arg1, /*check_gen=*/(loaded_gen != 0u), loaded_gen, &st, 500);
        while (!resp_json.empty() && (resp_json.back() == '\n' || resp_json.back() == '\r' || resp_json.back() == ' ')) {
            resp_json.pop_back();
        }
        if (resp_json.empty()) resp_json = "{\"ok\":true}";
        char extra[256];
        std::snprintf(extra, sizeof(extra),
                      ",\"committed\":%s,\"active_gen\":%u,\"applied_frame\":%llu,"
                      "\"invocations\":%llu,\"faulted\":%s}\n",
                      committed ? "true" : "false",
                      st.active_gen,
                      static_cast<unsigned long long>(st.applied_frame),
                      static_cast<unsigned long long>(st.invocations),
                      st.faulted ? "true" : "false");
        if (resp_json.back() == '}') {
            resp_json.pop_back();
            resp_json.append(extra);
        } else {
            resp_json.push_back('\n');
        }
        SendText(fd, resp_json);
        return;
    }
#endif

    if (std::strcmp(cmd, "profile") == 0) {
        const uint64_t seq0 = platform::CurrentLogSeq();
        state_.flag_profile_once.store(1u, std::memory_order_release);
        for (int i = 0; i < 60 && !stop_.load(std::memory_order_acquire); ++i) {
            if (state_.flag_profile_once.load(std::memory_order_acquire) == 0u) break;
            usleep(50000);
        }
        std::string out;
        platform::CopyLogTail(seq0, &out, nullptr, 64, "PROF_LIVE");
        if (out.empty()) out = "(no PROF_LIVE line yet)\n";
        SendText(fd, out);
        return;
    }

    if (std::strcmp(cmd, "native_burst") == 0) {
        char* end = nullptr;
        const auto count = std::strtoul(arg1, &end, 10);
        if (nargs != 2 || *end || count < 1 || count > 16) {
            SendErr(fd, "native_burst requires 1..16 frames");
            return;
        }
        pthread_mutex_lock(&state_.mtx);
        state_.native_done = false;
        state_.native_result.reset();
        const uint32_t request = (++state_.screenshot_generation << 5) | static_cast<uint32_t>(count);
        state_.native_request.store(request, std::memory_order_release);
        const bool ready = WaitCondTimeout(&state_.cv, &state_.mtx, &state_.native_done, stop_, 15);
        auto data = std::move(state_.native_result);
        pthread_mutex_unlock(&state_.mtx);
        if (ready && data) {
            // Never hold the debug/status mutex across socket I/O.
            std::lock_guard<std::mutex> guard(data->lock);
            if (data->pixels) {
                uint64_t desc[20] = {data->width, data->height, data->bgra, data->count};
                std::memcpy(desc + 4, data->ids, sizeof(data->ids));
                const size_t n = data->width * data->height * 4u * data->count;
                char header[64];
                const int hn = std::snprintf(header, sizeof(header), "BIN %zu\n", n + sizeof(desc));
                if (hn > 0 && SendAll(fd, header, static_cast<size_t>(hn)) && SendAll(fd, desc, sizeof(desc))) {
                    (void)SendAll(fd, data->pixels, n);
                }
            } else {
                SendErr(fd, "capture retired during shutdown");
            }
        } else {
            SendErr(fd, ready ? "native burst unavailable (check display mode and free memory)" : "native burst timeout");
        }
        pthread_mutex_lock(&state_.mtx);
        state_.native_request.store(0u, std::memory_order_release);
        state_.native_result.reset();
        pthread_mutex_unlock(&state_.mtx);
        return;
    }

    const bool burst = std::strcmp(cmd, "burst") == 0;
    if (burst || std::strcmp(cmd, "screenshot") == 0) {
        uint32_t scale = 2u;
        unsigned long count = 0;
        if (burst) {
            char* end = nullptr;
            count = std::strtoul(arg1, &end, 10);
            if (nargs != 2 || *end || count < 1 || count > 16) {
                SendErr(fd, "burst requires 1..16 frames");
                return;
            }
            scale = 3u;
        } else if (nargs >= 2) {
            const unsigned long s = std::strtoul(arg1, nullptr, 10);
            if (s >= 1u && s <= 3u) scale = static_cast<uint32_t>(s);
        }
        pthread_mutex_lock(&state_.mtx);
        state_.screenshot_done = false;
        state_.screenshot_ppm.clear();
        state_.burst_remaining = static_cast<uint32_t>(count);
        if (burst) state_.screenshot_ppm.reserve(count * (640u * 360u * 3u + 64u));
        const uint32_t request = (++state_.screenshot_generation << 2) | scale;
        state_.screenshot_request.store(request, std::memory_order_release);
        const bool ok = WaitCondTimeout(&state_.cv, &state_.mtx, &state_.screenshot_done, stop_, burst ? 20 : 5);
        state_.screenshot_request.store(0u, std::memory_order_release);
        std::vector<uint8_t> ppm = std::move(state_.screenshot_ppm);
        pthread_mutex_unlock(&state_.mtx);
        if (!ok || ppm.empty()) {
            SendErr(fd, "screenshot timeout");
            return;
        }
        SendBin(fd, ppm.data(), ppm.size());
        return;
    }

    if (std::strcmp(cmd, "quit") == 0) {
        SendText(fd, "bye\n");
        state_.req_quit.store(true, std::memory_order_release);
        pthread_mutex_lock(&state_.mtx);
        pthread_cond_broadcast(&state_.cv);
        pthread_mutex_unlock(&state_.mtx);
        return;
    }

    if (std::strcmp(cmd, "exp") == 0 && nargs >= 3) {
        const unsigned long idx = std::strtoul(arg1, nullptr, 0);
        if (idx >= 8u) {
            SendErr(fd, "exp index is 0..7");
            return;
        }
        state_.exp[idx].store(std::strtoll(arg2, nullptr, 0), std::memory_order_release);
        SendText(fd, "ok\n");
        return;
    }

    if (std::strcmp(cmd, "poke") == 0 && nargs >= 3 && state_.mem_poke != nullptr) {
        const uint64_t va = std::strtoull(arg1, nullptr, 16);
        std::vector<uint32_t> words;
        const char* p = std::strstr(line.c_str(), arg1) + std::strlen(arg1);
        char* end = nullptr;
        for (unsigned long w = std::strtoul(p, &end, 16); end != p && words.size() < 1024u; w = std::strtoul(p, &end, 16)) {
            words.push_back(static_cast<uint32_t>(w));
            p = end;
        }
        const size_t done = state_.mem_poke(state_.mem_user, va, reinterpret_cast<const uint8_t*>(words.data()), words.size() * 4u);
        SendText(fd, done == words.size() * 4u ? "ok\n" : "not resident\n");
        return;
    }

    if (std::strcmp(cmd, "peek") == 0 && nargs >= 2 && state_.mem_peek != nullptr) {
        const uint64_t va = std::strtoull(arg1, nullptr, 16);
        size_t len = (nargs >= 3) ? std::strtoul(arg2, nullptr, 0) : 64u;
        if (len > 65536u) len = 65536u;
        std::vector<uint8_t> buf(len);
        const size_t got = state_.mem_peek(state_.mem_user, va, buf.data(), len);
        std::string out;
        char line[64];
        for (size_t i = 0; i + 4 <= got; i += 4) {
            if ((i & 31u) == 0u) {
                std::snprintf(line, sizeof(line), "%s%llx:", i ? "\n" : "", static_cast<unsigned long long>(va + i));
                out.append(line);
            }
            uint32_t w;
            std::memcpy(&w, buf.data() + i, 4);
            std::snprintf(line, sizeof(line), " %08x", w);
            out.append(line);
        }
        out.append(got ? "\n" : "not resident\n");
        SendText(fd, out);
        return;
    }

    if (std::strcmp(cmd, "scan_f32") == 0 && nargs >= 3 && state_.mem_scan_f32 != nullptr) {
        uint64_t vas[256];
        float r1 = 0.0f, r2 = 0.0f;
        (void)std::sscanf(line.c_str(), "%*s %*s %*s %f %f", &r1, &r2);
        const size_t n = state_.mem_scan_f32(state_.mem_user, std::strtof(arg1, nullptr), std::strtof(arg2, nullptr), r1, r2, vas, 256);
        std::string out;
        char hit[40];
        for (size_t i = 0; i < n; ++i) {
            std::snprintf(hit, sizeof(hit), "%llx\n", static_cast<unsigned long long>(vas[i]));
            out.append(hit);
        }
        if (n == 0) out = "no match\n";
        SendText(fd, out);
        return;
    }

    if (std::strcmp(cmd, "pass_image") == 0 && nargs >= 2) {
        const uint64_t va = std::strtoull(arg1, nullptr, 16);
        unsigned flags = 0;
        std::sscanf(line.c_str(), "%*s %*s %*s %u", &flags);
        pthread_mutex_lock(&state_.mtx);
        state_.pass_image_done = false;
        state_.pass_image.clear();
        state_.req_pass_image_flags.store(flags, std::memory_order_relaxed);
        state_.req_pass_image_nth.store(nargs >= 3 ? static_cast<int32_t>(std::strtol(arg2, nullptr, 10)) : -1,
                                        std::memory_order_release);
        state_.req_pass_image_va.store(va, std::memory_order_release);
        const bool ok = WaitCondTimeout(&state_.cv, &state_.mtx, &state_.pass_image_done, stop_, 3);
        std::vector<uint8_t> img;
        if (ok) img = std::move(state_.pass_image);
        else state_.req_pass_image_va.store(0ull, std::memory_order_release);
        pthread_mutex_unlock(&state_.mtx);
        if (!ok || img.empty()) {
            SendErr(fd, "pass_image: no pass rendered to that address (or image too large)");
            return;
        }
        SendBin(fd, img.data(), img.size());
        return;
    }

    if (std::strcmp(cmd, "dump_threads") == 0) {
        if (state_.dump_threads == nullptr) {
            SendErr(fd, "dump_threads unavailable");
            return;
        }
        const uint64_t seq0 = platform::CurrentLogSeq();
        state_.dump_threads(state_.dump_threads_user);
        std::string out;
        platform::CopyLogTail(seq0, &out, nullptr, 512, nullptr);
        SendText(fd, out);
        return;
    }

    if (std::strcmp(cmd, "pass_dump") == 0) {
        const uint64_t seq0 = platform::CurrentLogSeq();
        pthread_mutex_lock(&state_.mtx);
        state_.pass_dump_done = false;
        state_.req_pass_dump.store(1u, std::memory_order_release);
        const bool ok = WaitCondTimeout(&state_.cv, &state_.mtx, &state_.pass_dump_done, stop_, 10);
        if (!ok) state_.req_pass_dump.store(0u, std::memory_order_release);
        pthread_mutex_unlock(&state_.mtx);
        if (!ok) {
            SendErr(fd, "pass_dump timeout");
            return;
        }
        std::string out;
        platform::CopyLogTail(seq0, &out, nullptr, 1024, "gpu_scan:");
        SendText(fd, out);
        return;
    }

    if (std::strcmp(cmd, "pass_draws") == 0 && nargs >= 2) {
        const int32_t pidx = static_cast<int32_t>(std::strtol(arg1, nullptr, 10));
        if (pidx < 0 || pidx >= 1024) {
            SendErr(fd, "invalid pass index");
            return;
        }
        pthread_mutex_lock(&state_.mtx);
        state_.pass_draws_done = false;
        state_.pass_draws_text.clear();
        state_.req_pass_draws_idx.store(pidx, std::memory_order_release);
        const bool ok = WaitCondTimeout(&state_.cv, &state_.mtx, &state_.pass_draws_done, stop_, 5);
        std::string out;
        if (ok) out = std::move(state_.pass_draws_text);
        else state_.req_pass_draws_idx.store(-1, std::memory_order_release);
        pthread_mutex_unlock(&state_.mtx);
        if (!ok) {
            SendErr(fd, "pass_draws timeout");
            return;
        }
        SendText(fd, out);
        return;
    }

    if (std::strcmp(cmd, "cs_info") == 0 && nargs >= 2) {
        pthread_mutex_lock(&state_.mtx);
        state_.pass_draws_done = false;
        state_.pass_draws_text.clear();
        state_.req_cs_info_va.store(std::strtoull(arg1, nullptr, 16), std::memory_order_release);
        const bool ok = WaitCondTimeout(&state_.cv, &state_.mtx, &state_.pass_draws_done, stop_, 5);
        std::string out;
        if (ok) out = std::move(state_.pass_draws_text);
        state_.req_cs_info_va.store(0ull, std::memory_order_release);
        pthread_mutex_unlock(&state_.mtx);
        if (!ok) {
            SendErr(fd, "cs_info timeout");
            return;
        }
        SendText(fd, out);
        return;
    }

    if (std::strcmp(cmd, "capture_mframe") == 0) {
        unsigned width = 0, height = 0;
        char extra;
        if (nargs > 1 && (nargs != 3 || std::sscanf(line.c_str(), "%*63s %5u %5u %c", &width, &height, &extra) != 2 ||
                          width > 16384 || height > 16384 || (!width && !height))) {
            SendErr(fd, "invalid capture target dimensions");
            return;
        }
        if (!SendAll(fd, "STREAM\n", 7)) return;
        pthread_mutex_lock(&state_.mtx);
        state_.mframe_done = false;
        state_.capture_started = false;
        state_.capture_width = width;
        state_.capture_height = height;
        state_.capture_seq_frames = 1u;
        state_.capture_seq_index = 0u;
        state_.capture_trigger_pass_delta = false;
        state_.capture_prev_passes = 0u;
        state_.capture_prev_passes_valid = false;
        state_.capture_stage1_wait = 0u;
        state_.capture_fd = fd;
        if (++state_.capture_sequence == 0) ++state_.capture_sequence;
        state_.req_mframe.store(state_.capture_sequence, std::memory_order_release);
        const bool matched = (!width && !height) ||
            WaitCondTimeout(&state_.cv, &state_.mtx, &state_.capture_started, stop_, 8);
        const bool ok = matched && WaitCondTimeout(&state_.cv, &state_.mtx, &state_.mframe_done, stop_, 360) &&
                        state_.mframe_ok;
        state_.capture_fd = -1;
        state_.capture_seq_frames = 1u;
        state_.capture_trigger_pass_delta = false;
        state_.req_mframe.store(0u, std::memory_order_release);
        pthread_mutex_unlock(&state_.mtx);
        if (ok) SendAll(fd, "END\n", 4);
        else if (!matched) SendErr(fd, "no matching render target within 8 seconds");
        else SendErr(fd, "capture_mframe timed out or incomplete");
        return;
    }

    if (std::strcmp(cmd, "capture_mseq") == 0) {
        unsigned frames = 4u;
        unsigned trigger_delta = 0u;
        char extra;
        if (nargs >= 2) {
            const int parsed = std::sscanf(line.c_str(), "%*63s %3u %2u %c", &frames, &trigger_delta, &extra);
            if ((nargs == 2 && parsed != 1) || (nargs == 3 && parsed != 2) || nargs > 3 ||
                frames < 2u || frames > 8u || trigger_delta > 1u) {
                SendErr(fd, "invalid capture_mseq args (expected: capture_mseq [frames=2..8] [trigger_pass_delta=0|1])");
                return;
            }
        }
        if (!SendAll(fd, "STREAM\n", 7)) return;
        pthread_mutex_lock(&state_.mtx);
        state_.mframe_done = false;
        state_.capture_started = false;
        state_.capture_width = 0u;
        state_.capture_height = 0u;
        state_.capture_seq_frames = frames;
        state_.capture_seq_index = 0u;
        state_.capture_trigger_pass_delta = (trigger_delta != 0u);
        state_.capture_prev_passes = 0u;
        state_.capture_prev_passes_valid = false;
        state_.capture_stage1_wait = 0u;
        state_.capture_fd = fd;
        if (++state_.capture_sequence == 0) ++state_.capture_sequence;
        state_.req_mframe.store(state_.capture_sequence, std::memory_order_release);
        const bool matched = (trigger_delta == 0u) ||
            WaitCondTimeout(&state_.cv, &state_.mtx, &state_.capture_started, stop_, 12);
        const bool ok = matched && WaitCondTimeout(&state_.cv, &state_.mtx, &state_.mframe_done, stop_, 480) &&
                        state_.mframe_ok;
        state_.capture_fd = -1;
        state_.capture_seq_frames = 1u;
        state_.capture_trigger_pass_delta = false;
        state_.req_mframe.store(0u, std::memory_order_release);
        pthread_mutex_unlock(&state_.mtx);
        if (ok) SendAll(fd, "END\n", 4);
        else if (!matched) SendErr(fd, "no pass count transition within 12 seconds");
        else SendErr(fd, "capture_mseq timed out or incomplete");
        return;
    }

    SendErr(fd, "unknown command");
}

} // namespace mariachii::gpu
