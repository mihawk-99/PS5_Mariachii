// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/events.h"
#include "ui/artwork.h"
#include "ui/home_images.h"
#include "platform/file_status.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <png.h>
#include <span>
#include <utility>

#if defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_LINUX_TITLE)
#include <openssl/evp.h>
#include <openssl/pem.h>
#else
#include <mbedtls/pk.h>
#include <mbedtls/sha256.h>
#endif

namespace mariachii::ui {
namespace {
using Bytes = std::vector<uint8_t>;
using Digest = std::array<uint8_t, 32>;
constexpr size_t kManifestLimit = 512 + 128 * kFriendsList.size(), kImageLimit = 5u << 20;
constexpr int kDay = 86400;
constexpr char kPublicKey[] =
    "-----BEGIN PUBLIC KEY-----\n"
    "MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEvs7kQcoZTXPYCwv1QHS9pNt39IqW\n"
    "ucB9L5ZGCLrQ84N6pR9OMUQzN9VQWCrWABhiDQwR1DvTmQRHFhf5zJjYpw==\n"
    "-----END PUBLIC KEY-----\n";

bool Hash(std::span<const uint8_t> data, Digest& digest) {
#if defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_LINUX_TITLE)
    return EVP_Digest(data.data(), data.size(), digest.data(), nullptr, EVP_sha256(), nullptr) == 1;
#else
    return mbedtls_sha256(data.data(), data.size(), digest.data(), 0) == 0;
#endif
}

bool Verify(std::span<const uint8_t> payload, const Bytes& signature) {
#if defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_LINUX_TITLE)
    BIO* bio = BIO_new_mem_buf(kPublicKey, -1);
    EVP_PKEY* key = bio ? PEM_read_bio_PUBKEY(bio, nullptr, nullptr, nullptr) : nullptr;
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    const bool ok = key && ctx && EVP_DigestVerifyInit(ctx, nullptr, EVP_sha256(), nullptr, key) == 1 &&
                    EVP_DigestVerify(ctx, signature.data(), signature.size(), payload.data(), payload.size()) == 1;
    EVP_MD_CTX_free(ctx);
    EVP_PKEY_free(key);
    BIO_free(bio);
#else
    Digest digest;
    mbedtls_pk_context key;
    mbedtls_pk_init(&key);
    const bool ok = Hash(payload, digest) &&
        !mbedtls_pk_parse_public_key(&key, reinterpret_cast<const unsigned char*>(kPublicKey), sizeof(kPublicKey)) &&
        !mbedtls_pk_verify(&key, MBEDTLS_MD_SHA256, digest.data(), digest.size(), signature.data(), signature.size());
    mbedtls_pk_free(&key);
#endif
    return ok;
}

bool Hex(std::string_view text, std::span<uint8_t> out) {
    if (text.size() != out.size() * 2 || text.find_first_not_of("0123456789abcdef") != text.npos) return false;
    for (auto& byte : out) {
        if (std::from_chars(text.data(), text.data() + 2, byte, 16).ec != std::errc{}) return false;
        text.remove_prefix(2);
    }
    return true;
}

struct Manifest {
    unsigned revision = 0;
    EventCalendar calendar{};
    std::array<std::string, kFriendsList.size()> portraits{};
    std::string sheet;

    bool Parse(const Bytes& data) {
        if (data.empty() || data.size() > kManifestLimit) return false;
        std::string_view rest(reinterpret_cast<const char*>(data.data()), data.size());
        auto line = [&](std::string_view label) {
            const auto end = rest.find('\n');
            if (end == rest.npos || !rest.starts_with(label)) return std::string_view{};
            const auto value = rest.substr(label.size(), end - label.size());
            rest.remove_prefix(end + 1);
            return value;
        };
        if (line("Mariachii-Events/") != "1") return false;
        const auto version = line("revision=");
        const auto dates = line("christmas=");
        auto number = [](std::string_view s, unsigned& value) {
            if (s.empty()) return false;
            const auto result = std::from_chars(s.data(), s.data() + s.size(), value);
            return result.ec == std::errc{} && result.ptr == s.data() + s.size() && value > 0;
        };
        auto day = [&](std::string_view s, unsigned& value) {
            return number(s, value) && DiaryDate{2001, int(value / 100), int(value % 100)}.Valid();
        };
        if (!number(version, revision) || revision > 0x7fffffffu || dates.size() != 9 || dates[4] != '-' ||
            !day(dates.substr(0, 4), calendar.start) || !day(dates.substr(5), calendar.end)) return false;
        // Older signed packs remain usable offline as new tributes are added.
        Digest scratch;
        for (size_t i = 0; i < portraits.size(); ++i) {
            if (revision < kFriendsList[i].first_revision) continue;
            portraits[i] = line(std::string(kFriendsList[i].file) + "=");
            if (!Hex(portraits[i], scratch)) return false;
        }
        sheet = line("christmas.png=");
        const auto signed_size = data.size() - rest.size();
        const auto sig = line("signature=");
        if (!rest.empty() || sig.size() < 16 || sig.size() > 144) return false;
        Bytes signature(sig.size() / 2);
        return Hex(sheet, scratch) && Hex(sig, signature) &&
               Verify(std::span(data).first(signed_size), signature);
    }
};

bool Read(const std::string& path, size_t limit, Bytes& bytes, std::time_t* modified = nullptr) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW);
    if (fd < 0) return false;
    struct stat st{};
    bool ok = !::fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0 && size_t(st.st_size) <= limit;
    if (ok) {
        bytes.resize(size_t(st.st_size));
        for (size_t pos = 0; pos < bytes.size();) {
            const auto n = ::read(fd, bytes.data() + pos, bytes.size() - pos);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { ok = false; break; }
            pos += size_t(n);
        }
        if (ok && modified) *modified = st.st_mtime;
    }
    ::close(fd);
    return ok;
}

bool Directory(const std::string& dir) {
    struct stat st{};
    return !platform::StatNoFollow(dir.c_str(), &st) && S_ISDIR(st.st_mode);
}

bool Decode(const Bytes& bytes, const std::string& hash, bool sheet, UiBitmap& result) {
    Digest expected, actual;
    if (!Hex(hash, expected) || !Hash(bytes, actual) || actual != expected) return false;
    png_image png{};
    png.version = PNG_IMAGE_VERSION;
    bool ok = png_image_begin_read_from_memory(&png, bytes.data(), bytes.size()) &&
              (sheet ? png.width == 1536 && png.height == 1024 :
                       png.width == png.height && png.width >= 128 && png.width <= 1536);
    if (ok) {
        png.format = PNG_FORMAT_RGBA;
        result.rgba.resize(PNG_IMAGE_SIZE(png));
        ok = png_image_finish_read(&png, nullptr, result.rgba.data(), 0, nullptr) != 0;
        if (ok) {
            result.w = png.width;
            result.h = png.height;
        }
    }
    png_image_free(&png);
    // The largest profile circle is 155 logical pixels. Keep enough detail at 2x.
    if (ok && !sheet && result.w > 320) {
        result = FitArtwork(result.rgba, result.w, result.h, 320, 320);
        ok = result.w != 0;
    }
    return ok;
}

std::string ImagePath(const std::string& dir, const std::string& hash) {
    return dir + "/" + hash + ".png";
}
} // namespace

const char* EventService::AllowedHost(std::string_view url) {
    if (!url.starts_with(kBase)) return nullptr;
    url.remove_prefix(kBase.size());
    const bool portrait = std::any_of(kFriendsList.begin(), kFriendsList.end(),
                                      [&](const auto& item) { return url == item.file; });
    return url == "manifest.txt" || url == "christmas.png" || portrait ? "mihawk-99.github.io" : nullptr;
}

std::optional<EventPack> EventService::Load(const std::string& root) {
    Stop();
    dir_ = root + "/events";
    valid_ = false;
    retry_at_ = 0;
    Bytes bytes;
    Manifest index;
    std::time_t modified = 0;
    if (!Directory(dir_) || !Read(dir_ + "/manifest.txt", kManifestLimit, bytes, &modified) ||
        !index.Parse(bytes)) return {};
    EventPack pack;
    pack.calendar = index.calendar;
    const auto image = [&](const std::string& hash, bool sheet, UiBitmap& bitmap) {
        return Read(ImagePath(dir_, hash), kImageLimit, bytes) && Decode(bytes, hash, sheet, bitmap);
    };
    size_t loaded = 0;
    for (size_t i = 0; i < index.portraits.size(); ++i)
        if (!index.portraits[i].empty() && image(index.portraits[i], false, pack.portraits[i])) ++loaded;
    const bool sheet = image(index.sheet, true, pack.christmas);
    if (!loaded && !sheet) return {};
    valid_ = loaded == index.portraits.size() && sheet;
    const double age = std::difftime(std::time(nullptr), modified);
    if (valid_ && age >= 0 && age < kDay) retry_at_ = float(kDay - age);
    return pack;
}

void EventService::Stop() {
    if (!started_) return;
    cancel_.store(true);
    pthread_join(worker_, nullptr);
    started_ = false;
    incoming_.reset();
}

std::optional<EventPack> EventService::Update(const MariachiiConfig& cfg, float now) {
    if (cfg.offline || !cfg.download_events || !cfg.profile_ready || dir_.empty()) {
        Stop();
        return {};
    }
    if (started_) {
        if (!done_.load(std::memory_order_acquire)) return {};
        pthread_join(worker_, nullptr);
        started_ = false;
        retry_at_ = now + (success_ ? kDay : 300);
        if (success_) valid_ = true;
        return std::exchange(incoming_, std::nullopt);
    }
    if (now < retry_at_) return {};
    cancel_.store(false);
    done_.store(false);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 2u << 20);
    started_ = !pthread_create(&worker_, &attr, [](void* arg) -> void* {
        auto& self = *static_cast<EventService*>(arg);
        self.success_ = self.Refresh();
        self.done_.store(true, std::memory_order_release);
        return nullptr;
    }, this);
    pthread_attr_destroy(&attr);
    if (!started_) retry_at_ = now + 300;
    return {};
}

bool EventService::Refresh() {
    if ((::mkdir(dir_.c_str(), 0755) && errno != EEXIST) || !Directory(dir_)) return false;
    auto owned = source_ ? nullptr : CreateEventTransport();
    auto* http = source_ ? source_ : owned.get();
    const auto manifest = dir_ + "/manifest.txt";
    const auto fetch = [&](const char* name, const std::string& path, size_t limit, Bytes& data) {
        if (!http || cancel_.load()) return false;
        ::unlink(path.c_str());
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (fd < 0) return false;
        auto* file = ::fdopen(fd, "wb");
        if (!file) { ::close(fd); return false; }
        const bool ok = http->Fetch(std::string(kBase) + name, file, limit, cancel_, nullptr) &&
                        !cancel_.load() && !std::fflush(file) && !::fsync(fd);
        return !std::fclose(file) && ok && Read(path, limit, data);
    };
    struct Staged {
        std::string path;
        ~Staged() { ::unlink(path.c_str()); }
    } catalog{manifest + ".part"}, asset{dir_ + "/image.part"};
    Bytes prior, bytes;
    Manifest old, next;
    const bool known = Read(manifest, kManifestLimit, prior) && old.Parse(prior);
    if (!fetch("manifest.txt", catalog.path, kManifestLimit, bytes) || !next.Parse(bytes)) return false;
    if (known && (next.revision < old.revision || (next.revision == old.revision && prior != bytes))) return false;
    if (known && prior == bytes && valid_)
        return !cancel_.load() && !::rename(catalog.path.c_str(), manifest.c_str());

    EventPack pack;
    pack.calendar = next.calendar;
    // Keep the active manifest until every image has been verified and decoded.
    auto prepare = [&](const char* file, const std::string& hash, bool sheet, UiBitmap& bitmap) {
        if (cancel_.load()) return false;
        const auto path = ImagePath(dir_, hash);
        if (Read(path, kImageLimit, bytes) && Decode(bytes, hash, sheet, bitmap)) return true;
        return fetch(file, asset.path, kImageLimit, bytes) &&
               Decode(bytes, hash, sheet, bitmap) && !cancel_.load() && !::rename(asset.path.c_str(), path.c_str());
    };
    for (size_t i = 0; i < next.portraits.size(); ++i)
        if (!next.portraits[i].empty() && !prepare(kFriendsList[i].file, next.portraits[i], false, pack.portraits[i]))
            return false;
    if (!prepare("christmas.png", next.sheet, true, pack.christmas) ||
        cancel_.load() || ::rename(catalog.path.c_str(), manifest.c_str())) return false;
    if (known) {
        const auto discard = [&](const std::string& hash) {
            if (!hash.empty() && hash != next.sheet &&
                std::find(next.portraits.begin(), next.portraits.end(), hash) == next.portraits.end())
                ::unlink(ImagePath(dir_, hash).c_str());
        };
        for (const auto& hash : old.portraits) discard(hash);
        discard(old.sheet);
    }
    incoming_ = std::move(pack);
    return true;
}
} // namespace mariachii::ui
