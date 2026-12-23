// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/artwork.h"
#include "ui/events.h"
#include "platform/ps5/log.h"

#include <curl/curl.h>

#ifndef MARIACHII_HOST_BUILD
extern "C" {
int sceNetInit();
int sceNetPoolCreate(const char*, int, int);
int sceNetPoolDestroy(int);
int sceNetResolverCreate(const char*, int, int);
int sceNetResolverStartNtoa(int, const char*, uint32_t*, int, int, int);
int sceNetResolverDestroy(int);
}
#endif

namespace mariachii::ui {

const char* ArtworkTransport::AllowedHost(std::string_view url) {
    constexpr std::string_view scheme = "https://";
    if (!url.starts_with(scheme)) return nullptr;
    url.remove_prefix(scheme.size());
    const auto slash = url.find('/');
    if (slash == url.npos) return nullptr;
    const auto authority = url.substr(0, slash);
    for (const char* host : {"switchbrew.org", "gamesdb.launchbox-app.com", "images.launchbox-app.com"}) {
        if (authority == host) return host;
    }
    return nullptr;
}

namespace {

struct Transfer {
    FILE* file;
    size_t left;
    const std::atomic<bool>& stop;

    ArtworkMeter* meter;
    ArtStage stage;
    static int Progress(void* arg, curl_off_t size, curl_off_t bytes, curl_off_t, curl_off_t) {
        auto& t = *static_cast<Transfer*>(arg);
        if (t.meter && size > 0 && bytes >= 0)
            t.meter->store(ArtworkProgress::Bytes(t.stage, bytes, size), std::memory_order_relaxed);
        return t.stop.load(std::memory_order_relaxed) ? 1 : 0;
    }

    static size_t Write(char* data, size_t size, size_t count, void* arg) {
        auto& t = *static_cast<Transfer*>(arg);
        if (!size || t.stop.load(std::memory_order_relaxed) || count > t.left / size) return 0;
        const auto bytes = size * count;
        t.left -= bytes;
        return std::fwrite(data, 1, bytes, t.file);
    }
};

class Https final : public ArtworkTransport {
public:
    explicit Https(bool events = false) : events_(events) {
        static const auto init = curl_global_init(CURL_GLOBAL_DEFAULT);
        if (init != CURLE_OK) {
            platform::Log("ui_art: HTTPS init failed (%d)", int(init));
            return;
        }
        curl_ = curl_easy_init();
        pool_ = curl_multi_init();
        if (!curl_ || !pool_)
            platform::Log("ui_art: HTTPS init failed easy=%d multi=%d", curl_ != nullptr, pool_ != nullptr);
#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
        for (const char* path : {"/app0/ui/ca-bundle.crt", "/data/homebrew/PPSA99021/ui/ca-bundle.crt"}) {
            if (FILE* file = std::fopen(path, "rb")) {
                std::fclose(file);
                certs_ = path;
                break;
            }
        }
#endif
    }
    ~Https() override {
        if (curl_) curl_easy_cleanup(curl_);
        if (pool_) curl_multi_cleanup(pool_);
#ifndef MARIACHII_HOST_BUILD
        curl_slist_free_all(route_);
#endif
    }

    bool Fetch(const std::string& url, FILE* out, size_t limit, const std::atomic<bool>& stop,
               ArtworkMeter* meter) override {
        if (!curl_ || !pool_ || stop.load()) return false;
        const auto* host = events_ ? EventService::AllowedHost(url) : AllowedHost(url);
        if (!host) return false;
        const bool titles = meter && meter->load(std::memory_order_relaxed).stage == ArtStage::Titles;
        Transfer transfer{out, limit, stop, meter, titles ? ArtStage::Titles : ArtStage::Catalog};
        curl_easy_reset(curl_);
#ifndef MARIACHII_HOST_BUILD
        if (!Resolve(host, stop) || curl_easy_setopt(curl_, CURLOPT_RESOLVE, route_) != CURLE_OK) {
            if (!stop.load()) platform::Log("ui_art: unable to use console DNS");
            return false;
        }
#endif
#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
        if (!certs_ || curl_easy_setopt(curl_, CURLOPT_CAINFO, certs_) != CURLE_OK) {
            platform::Log("ui_art: certificate bundle unavailable");
            return false;
        }
#endif
        char error[CURL_ERROR_SIZE]{};
        curl_easy_setopt(curl_, CURLOPT_ERRORBUFFER, error);
        if (curl_easy_setopt(curl_, CURLOPT_URL, url.c_str()) != CURLE_OK ||
            curl_easy_setopt(curl_, CURLOPT_PROTOCOLS_STR, "https") != CURLE_OK ||
            curl_easy_setopt(curl_, CURLOPT_SSL_VERIFYPEER, 1L) != CURLE_OK ||
            curl_easy_setopt(curl_, CURLOPT_SSL_VERIFYHOST, 2L) != CURLE_OK ||
            curl_easy_setopt(curl_, CURLOPT_WRITEFUNCTION, Transfer::Write) != CURLE_OK ||
            curl_easy_setopt(curl_, CURLOPT_WRITEDATA, &transfer) != CURLE_OK) {
            platform::Log("ui_art: HTTPS setup failed %s", error);
            return false;
        }
        curl_easy_setopt(curl_, CURLOPT_XFERINFOFUNCTION, Transfer::Progress);
        curl_easy_setopt(curl_, CURLOPT_XFERINFODATA, &transfer);
        curl_easy_setopt(curl_, CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(curl_, CURLOPT_USERAGENT, events_ ? "Mariachii/1.0 (Events)" : "Mariachii/1.0 (Home artwork)");
        curl_easy_setopt(curl_, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(curl_, CURLOPT_CONNECTTIMEOUT, 8L);
        curl_easy_setopt(curl_, CURLOPT_TIMEOUT, limit > (16u << 20) ? 240L : 30L);
        curl_easy_setopt(curl_, CURLOPT_LOW_SPEED_LIMIT, 512L);
        curl_easy_setopt(curl_, CURLOPT_LOW_SPEED_TIME, 10L);
        curl_easy_setopt(curl_, CURLOPT_MAXFILESIZE_LARGE, static_cast<curl_off_t>(limit));
        curl_easy_setopt(curl_, CURLOPT_FAILONERROR, 1L);

        // Reuse the connection across images. A launch can interrupt even
        // a stalled download without waiting for the normal network timeout.
        if (curl_multi_add_handle(pool_, curl_) != CURLM_OK) {
            platform::Log("ui_art: could not start transfer");
            return false;
        }
        int active = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            if (curl_multi_perform(pool_, &active) != CURLM_OK || !active) break;
            if (curl_multi_poll(pool_, nullptr, 0, 50, nullptr) != CURLM_OK) break;
        }
        int left = 0;
        auto code = CURLE_ABORTED_BY_CALLBACK;
        while (auto* msg = curl_multi_info_read(pool_, &left))
            if (msg->msg == CURLMSG_DONE) code = msg->data.result;
        long status = 0;
        curl_easy_getinfo(curl_, CURLINFO_RESPONSE_CODE, &status);
        curl_multi_remove_handle(pool_, curl_);
        if (stop.load()) return false;
        if (code != CURLE_OK || status != 200 || transfer.left == limit) {
            platform::Log("ui_art: transfer failed http=%ld curl=%d (%s)", status, static_cast<int>(code),
                          *error ? error : curl_easy_strerror(code));
            return false;
        }
        return true;
    }

private:
    bool events_;
    CURL* curl_ = nullptr;
    CURLM* pool_ = nullptr;
#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
    const char* certs_ = nullptr;
#endif
#ifndef MARIACHII_HOST_BUILD
    // The title environment's libc resolver cannot look up host names. Use
    // the console's configured DNS, retaining the original TLS name and SNI.
    bool Resolve(const char* host, const std::atomic<bool>& stop) {
        if (route_ && host == host_) return true;
        (void)sceNetInit();
        const int pool = sceNetPoolCreate("", 0x4000, 0);
        if (pool < 0) {
            platform::Log("ui_art: DNS pool unavailable (%x)", unsigned(pool));
            return false;
        }
        const int resolver = sceNetResolverCreate("", pool, 0);
        uint32_t addr = 0;
        int result = resolver;
        if (resolver >= 0) {
            // Use the Payload SDK resolver's defaults for timeout and retries.
            if (!stop.load()) result = sceNetResolverStartNtoa(resolver, host, &addr, 0, 0, 0);
            sceNetResolverDestroy(resolver);
        } else {
            platform::Log("ui_art: DNS resolver creation failed (%x)", unsigned(resolver));
        }
        sceNetPoolDestroy(pool);
        if (stop.load()) return false;
        if (result < 0 || !addr) {
            platform::Log("ui_art: DNS unavailable (%x)", unsigned(result));
            return false;
        }
        const auto* b = reinterpret_cast<const unsigned char*>(&addr);
        char mapping[96];
        std::snprintf(mapping, sizeof(mapping), "%s:443:%u.%u.%u.%u", host, b[0], b[1], b[2], b[3]);
        curl_slist_free_all(route_);
        route_ = curl_slist_append(nullptr, mapping);
        host_ = host;
        return route_ != nullptr;
    }
    std::string host_;
    curl_slist* route_ = nullptr;
#endif
};
} // namespace

std::unique_ptr<ArtworkTransport> CreateArtworkTransport() {
    return std::make_unique<Https>();
}
std::unique_ptr<ArtworkTransport> CreateEventTransport() {
    return std::make_unique<Https>(true);
}
} // namespace mariachii::ui
