// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "loader/nup_archive.h"

#include "loader/control_titles.h"
#include "loader/display_images.h"
#include "loader/npdm.h"
#include "loader/zstd_seek.h"
#include "memory/guest_memory.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/log.h"

#include <zstd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <map>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <unordered_set>

namespace mariachii::loader {

namespace {

constexpr uint32_t kTocMagic = 0x01434F54u; // "TOC\x01"
constexpr size_t kSuperblockSize = 0x80;
constexpr size_t kTocHeaderSize = 0x30;
constexpr size_t kPkgRecordSize = 0x40;
constexpr size_t kDirRecordSize = 0x18;
constexpr size_t kFileRecordSize = 0x50;

#pragma pack(push, 1)
struct NupSuperblock {
    uint8_t magic[4];
    uint16_t header_size;
    uint16_t header_version;
    uint64_t toc_offset;
    uint64_t toc_size;
    uint8_t toc_sha256[32];
    uint64_t blob_offset;
    uint64_t file_size;
    uint32_t package_count;
    uint32_t flags;
    uint8_t uuid[16];
    uint8_t reserved[32];
};
static_assert(sizeof(NupSuperblock) == kSuperblockSize);

struct NupTocHeader {
    uint32_t magic;
    uint32_t package_count;
    uint64_t dir_count;
    uint64_t file_count;
    uint64_t pool_offset;
    uint64_t pool_size;
    uint64_t reserved;
};
static_assert(sizeof(NupTocHeader) == kTocHeaderSize);

struct NupPackageRecord {
    uint64_t title_id;
    uint32_t root_dir;
    uint32_t exefs_dir;
    uint32_t romfs_dir;
    uint32_t version;
    uint8_t kind;
    uint8_t flags;
    uint16_t reserved;
    uint32_t reserved2;
    uint64_t meta_offset;
    uint32_t meta_size;
    uint8_t reserved3[20];
};
static_assert(sizeof(NupPackageRecord) == kPkgRecordSize);

struct NupDirRecord {
    uint32_t name_offset;
    uint32_t name_length;
    uint32_t first_child;
    uint32_t child_count;
    uint64_t reserved;
};
static_assert(sizeof(NupDirRecord) == kDirRecordSize);

struct NupFileRecord {
    uint32_t name_offset;
    uint32_t name_length;
    uint64_t size;
    uint64_t extent_offset;
    uint64_t extent_size;
    uint8_t sha256[32];
    uint8_t codec;
    uint8_t codec_flags;
    uint16_t reserved2;
    uint8_t reserved3[12];
};
static_assert(sizeof(NupFileRecord) == kFileRecordSize);
#pragma pack(pop)

// Read just the directory entries that can describe launcher images. Opening
// the full archive here would parse the entire game's file tree during a scan.
template <typename Read>
void ProbeDisplayImages(const NupSuperblock& sb, const NupTocHeader& th,
                        const std::vector<NupPackageRecord>& packages, uint64_t file_size,
                        Read read, DisplayImages& images) {
    if (th.package_count != sb.package_count || th.dir_count > UINT32_MAX || th.file_count > UINT32_MAX ||
        sb.blob_offset > file_size || sb.blob_offset < sb.toc_offset ||
        sb.toc_size > sb.blob_offset - sb.toc_offset) return;
    const uint64_t dirs = kTocHeaderSize + uint64_t(th.package_count) * kPkgRecordSize;
    const uint64_t files = dirs + th.dir_count * kDirRecordSize;
    const uint64_t children = files + th.file_count * kFileRecordSize;
    if (children > th.pool_offset || th.pool_offset > sb.toc_size || th.pool_size > sb.toc_size - th.pool_offset)
        return;
    const uint64_t child_count = (th.pool_offset - children) / sizeof(uint32_t);

    // Nearby file records and names normally share a page. Limit the work even
    // when a package has an unusually large or sparse root directory.
    struct Window {
        uint64_t start = 0;
        size_t size = 0;
        uint8_t data[4096];
    };
    Window records{}, names{};
    unsigned remaining = 48;
    auto fetch = [&](Window& cache, uint64_t at, void* dst, size_t bytes) {
        if (at > sb.toc_size || bytes > sb.toc_size - at || bytes > sizeof(cache.data)) return false;
        if (at < cache.start || at + bytes > cache.start + cache.size) {
            if (!remaining) return false;
            --remaining;
            cache.start = at;
            cache.size = std::min<uint64_t>(sb.toc_size - at, sizeof(cache.data));
            if (!read(sb.toc_offset + at, cache.data, cache.size)) {
                cache.size = 0;
                return false;
            }
        }
        std::memcpy(dst, cache.data + (at - cache.start), bytes);
        return true;
    };
    auto name = [&](const auto& item) -> std::string {
        char buf[40];
        if (!item.name_length || item.name_length > sizeof(buf) ||
            uint64_t(item.name_offset) + item.name_length > th.pool_size ||
            !fetch(names, th.pool_offset + item.name_offset, buf, item.name_length)) return {};
        return DisplayImages::Lowercase({buf, item.name_length});
    };
    auto visit = [&](uint32_t dir, auto& self, bool nested) -> void {
        NupDirRecord d{};
        if (dir >= th.dir_count || !fetch(records, dirs + dir * kDirRecordSize, &d, sizeof(d)) ||
            uint64_t(d.first_child) + d.child_count > child_count) return;
        uint32_t ids[128];
        const size_t n = std::min<size_t>(d.child_count, 128);
        if (!n || !remaining) return;
        --remaining;
        if (!read(sb.toc_offset + children + uint64_t(d.first_child) * sizeof(uint32_t),
                  reinterpret_cast<uint8_t*>(ids), n * sizeof(uint32_t))) return;
        for (size_t i = 0; i < n && remaining && !images.Complete(); ++i) {
            if (ids[i] < th.dir_count) {
                if (nested) continue;
                NupDirRecord child{};
                if (!fetch(records, dirs + ids[i] * kDirRecordSize, &child, sizeof(child))) continue;
                const auto folder = name(child);
                if (folder == "artwork" || folder == "control" || folder == "menu")
                    self(ids[i], self, true);
                continue;
            }
            const uint64_t idx = ids[i] - th.dir_count;
            NupFileRecord f{};
            if (idx >= th.file_count || !fetch(records, files + idx * kFileRecordSize, &f, sizeof(f)) ||
                f.codec > NupArchive::kCodecZstd || f.codec_flags || f.extent_offset < sb.blob_offset ||
                (f.extent_offset % 16u) || f.extent_offset > file_size ||
                f.extent_size > file_size - f.extent_offset) continue;
            images.Offer(name(f), f.extent_offset, f.extent_size, f.size, f.codec == NupArchive::kCodecZstd);
        }
    };
    const NupPackageRecord *base = nullptr, *update = nullptr;
    for (const auto& pkg : packages) {
        if (pkg.kind == NupArchive::kPkgBase && !base) base = &pkg;
        if (pkg.kind == NupArchive::kPkgUpdate && (!update || pkg.version > update->version)) update = &pkg;
    }
    for (const auto* pkg : {update, base}) {
        if (!pkg || images.Complete()) continue;
        visit(pkg->root_dir, visit, false);
        if (!images.Complete()) visit(pkg->romfs_dir, visit, false);
        if (pkg->flags & NupArchive::kFlagStandaloneUpdate) break;
    }
}

void InitPiMutex(pthread_mutex_t* mtx) {
    pthread_mutexattr_t attr{};
    pthread_mutexattr_init(&attr);
#ifdef PTHREAD_PRIO_INHERIT
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
#endif
    pthread_mutex_init(mtx, &attr);
    pthread_mutexattr_destroy(&attr);
}

} // namespace

NupArchive::NupArchive() {
    InitPiMutex(&cache_mtx_);
    pthread_cond_init(&cache_cv_, nullptr);
    InitPiMutex(&dctx_mtx_);
    InitPiMutex(&spill_mtx_);
    pthread_cond_init(&spill_cv_, nullptr);
}

NupArchive::~NupArchive() {
    Close();
    pthread_cond_destroy(&spill_cv_);
    pthread_mutex_destroy(&spill_mtx_);
    pthread_mutex_destroy(&dctx_mtx_);
    pthread_cond_destroy(&cache_cv_);
    pthread_mutex_destroy(&cache_mtx_);
}

void* NupArchive::AcquireDctx() const {
    ZSTD_DCtx* dctx = nullptr;
    pthread_mutex_lock(&dctx_mtx_);
    if (!dctx_pool_.empty()) {
        dctx = static_cast<ZSTD_DCtx*>(dctx_pool_.back());
        dctx_pool_.pop_back();
    }
    pthread_mutex_unlock(&dctx_mtx_);
    if (dctx) {
        ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only);
    } else {
        dctx = ZSTD_createDCtx();
    }
    if (dctx) {
        ZSTD_DCtx_setParameter(dctx, ZSTD_d_windowLogMax, 30);
    }
    return dctx;
}

void NupArchive::ReleaseDctx(void* p) const {
    if (!p) return;
    bool keep = false;
    pthread_mutex_lock(&dctx_mtx_);
    if (dctx_pool_.size() < kDctxPoolCap) {
        dctx_pool_.push_back(p);
        keep = true;
    }
    pthread_mutex_unlock(&dctx_mtx_);
    if (!keep) {
        ZSTD_freeDCtx(static_cast<ZSTD_DCtx*>(p));
    }
}

void NupArchive::ClearDctxPool() const {
    std::vector<void*> to_free;
    pthread_mutex_lock(&dctx_mtx_);
    to_free.swap(dctx_pool_);
    pthread_mutex_unlock(&dctx_mtx_);
    for (void* p : to_free) {
        ZSTD_freeDCtx(static_cast<ZSTD_DCtx*>(p));
    }
}

bool NupArchive::IsNupPath(const char* path) {
    if (!path) return false;
    const size_t n = std::strlen(path);
    if (n < 4) return false;
    return std::tolower(static_cast<unsigned char>(path[n - 4])) == '.' &&
           std::tolower(static_cast<unsigned char>(path[n - 3])) == 'n' &&
           std::tolower(static_cast<unsigned char>(path[n - 2])) == 'u' &&
           std::tolower(static_cast<unsigned char>(path[n - 1])) == 'p';
}

bool NupArchive::ProbeQuick(const char* path, uint64_t* out_program_id) {
    if (out_program_id) *out_program_id = 0;
    if (!path) return false;
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;
    NupSuperblock sb{};
    const ssize_t r = ::pread(fd, &sb, sizeof(sb), 0);
    if (r != static_cast<ssize_t>(sizeof(sb)) ||
        std::memcmp(sb.magic, "NUP\x01", 4) != 0 ||
        sb.header_size < kSuperblockSize || sb.package_count == 0) {
        ::close(fd);
        return false;
    }
    if (out_program_id && sb.toc_size >= kTocHeaderSize + kPkgRecordSize) {
        uint8_t head[kTocHeaderSize + kPkgRecordSize]{};
        if (::pread(fd, head, sizeof(head), static_cast<off_t>(sb.toc_offset)) ==
            static_cast<ssize_t>(sizeof(head))) {
            NupTocHeader th{};
            NupPackageRecord pr{};
            std::memcpy(&th, head, sizeof(th));
            std::memcpy(&pr, head + kTocHeaderSize, sizeof(pr));
            if (th.magic == kTocMagic && pr.title_id != 0) {
                *out_program_id = pr.title_id;
            }
        }
    }
    ::close(fd);
    return true;
}

bool NupArchive::ProbeMetadata(const char* path, NupMetadata& out, DisplayImages* images) {
    if (images) *images = {};
    out = {};
    if (!path || path[0] == '\0') return false;
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;

    auto pread_all = [fd](uint64_t off, uint8_t* dst, size_t sz) -> bool {
        size_t got = 0;
        while (got < sz) {
            const ssize_t r = ::pread(fd, dst + got, sz - got, static_cast<off_t>(off + got));
            if (r > 0) got += static_cast<size_t>(r);
            else if (r < 0 && errno == EINTR) continue;
            else return false;
        }
        return true;
    };

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kSuperblockSize)) {
        ::close(fd);
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);

    NupSuperblock sb{};
    if (!pread_all(0, reinterpret_cast<uint8_t*>(&sb), sizeof(sb)) ||
        std::memcmp(sb.magic, "NUP\x01", 4) != 0 ||
        sb.header_size < kSuperblockSize || sb.package_count == 0 ||
        sb.toc_offset < kSuperblockSize || sb.toc_offset >= fsz ||
        sb.toc_size < kTocHeaderSize + kPkgRecordSize ||
        sb.toc_size > fsz - sb.toc_offset) {
        ::close(fd);
        return false;
    }

    // Read the compact table, including editions with more than sixteen add-ons.
    if (sb.package_count > 4096u) { ::close(fd); return false; }
    const uint32_t max_pkgs = sb.package_count;
    const size_t head_bytes = kTocHeaderSize + static_cast<size_t>(max_pkgs) * kPkgRecordSize;
    if (head_bytes > sb.toc_size) {
        ::close(fd);
        return false;
    }
    std::vector<uint8_t> head(head_bytes);
    if (!pread_all(sb.toc_offset, head.data(), head.size())) {
        ::close(fd);
        return false;
    }
    NupTocHeader th{};
    std::memcpy(&th, head.data(), sizeof(th));
    if (th.magic != kTocMagic) {
        ::close(fd);
        return false;
    }

    std::vector<NupPackageRecord> pkgs(max_pkgs);
    for (uint32_t i = 0; i < max_pkgs; ++i) {
        std::memcpy(&pkgs[i], head.data() + kTocHeaderSize + static_cast<size_t>(i) * kPkgRecordSize,
                    kPkgRecordSize);
    }

    out.valid_table = !sb.flags && sb.file_size == fsz && sb.toc_size <= (256ull << 20) &&
        sb.blob_offset % 16 == 0 && th.package_count == sb.package_count && th.dir_count && th.dir_count <= UINT32_MAX &&
        th.file_count <= UINT32_MAX && sb.blob_offset <= fsz && sb.blob_offset >= sb.toc_offset + sb.toc_size &&
        th.pool_offset <= sb.toc_size && th.pool_size <= sb.toc_size - th.pool_offset &&
        head_bytes + th.dir_count * kDirRecordSize + th.file_count * kFileRecordSize <= th.pool_offset;
    for (const auto& pkg : pkgs) {
        if (pkg.kind > kPkgAddon || pkg.root_dir >= th.dir_count ||
            (pkg.exefs_dir != kNoDir && pkg.exefs_dir >= th.dir_count) ||
            (pkg.romfs_dir != kNoDir && pkg.romfs_dir >= th.dir_count)) out.valid_table = false;
        if (pkg.kind != kPkgAddon && pkg.exefs_dir < th.dir_count) out.boot_candidate = true;
    }
    if (images) ProbeDisplayImages(sb, th, pkgs, fsz, pread_all, *images);

    uint64_t base = 0;
    for (const auto& pkg : pkgs) {
        if (pkg.kind == kPkgBase) {
            base = pkg.title_id;
            out.has_base = true;
            out.package_version = pkg.version;
            break;
        }
    }
    unsigned metadata_blocks = 0;
    uint32_t display_revision = 0;
    for (const auto& pkg : pkgs) {
        if (pkg.kind == kPkgUpdate && (!base || !pkg.title_id || pkg.title_id == base || pkg.title_id == base + 0x800)) {
            ++out.updates;
            out.standalone |= (pkg.flags & kFlagStandaloneUpdate) != 0;
            out.package_version = std::max(out.package_version, pkg.version);
        }
        if (pkg.kind == kPkgAddon && (!base || !pkg.title_id || (base >> 13) == (pkg.title_id >> 13))) ++out.addons;
    }

    // Check Base packages first, then Update packages, then Addons so base icon/title wins
    // while standalone update NUPs (kind == kPkgUpdate) also resolve cleanly.
    const uint8_t kind_order[3] = {kPkgBase, kPkgUpdate, kPkgAddon};
    constexpr uint16_t kMetaNpdm = 0x0001u;
    constexpr uint16_t kMetaNacp = 0x0002u;
    constexpr uint16_t kMetaIcon = 0x0003u;
    constexpr uint16_t kMetaTitleName = 0x0005u;
    constexpr uint16_t kMetaPublisher = 0x0006u;
    constexpr uint16_t kMetaLocalizedTitles = 0x0009u;
    constexpr uint16_t kMetaLocalizedIcons = 0x000Au;
    constexpr uint32_t kMaxMetaBytes = 4u * 1024u * 1024u;

    for (uint8_t want_kind : kind_order) {
        for (const auto& pr : pkgs) {
            if (pr.kind != want_kind) continue;
            if (out.program_id && pr.title_id && pr.title_id != out.program_id &&
                (want_kind != kPkgUpdate || (out.program_id & 0xfff) || pr.title_id != out.program_id + 0x800))
                continue;
            if (out.program_id == 0 && pr.title_id != 0) {
                out.program_id = pr.title_id;
            }
            if (pr.meta_size == 0 || pr.meta_size > kMaxMetaBytes ||
                pr.meta_offset == 0 || pr.meta_offset >= fsz ||
                pr.meta_size > fsz - pr.meta_offset) {
                continue;
            }
            if (++metadata_blocks > 16) continue;
            std::vector<uint8_t> meta(pr.meta_size);
            if (!pread_all(pr.meta_offset, meta.data(), meta.size())) continue;

            std::vector<uint8_t> fallback_icon;
            ControlTitles localized;
            size_t pos = 0;
            while (pos + 8u <= meta.size()) {
                uint16_t tlv_type = 0;
                uint32_t tlv_sz = 0;
                std::memcpy(&tlv_type, meta.data() + pos, 2);
                std::memcpy(&tlv_sz, meta.data() + pos + 4, 4);
                pos += 8u;
                if (tlv_sz > meta.size() - pos) break;
                const uint8_t* payload = meta.data() + pos;
                pos += tlv_sz;

                if (tlv_type == kMetaNpdm && !out.program_id) {
                    out.program_id = ParseNpdmBuffer(payload, tlv_sz).program_id;
                } else if (tlv_type == kMetaNacp) {
                    localized.Read(payload, tlv_sz);
                    if (want_kind != kPkgAddon && pr.version >= display_revision) {
                        auto version = ControlTitles::DisplayVersion(payload, tlv_sz);
                        if (!version.empty()) {
                            out.display_version = std::move(version);
                            display_revision = pr.version;
                        }
                    }
                } else if (tlv_type == kMetaIcon && out.icon_bytes.empty() && tlv_sz > 0) {
                    out.icon_bytes.assign(payload, payload + tlv_sz);
                } else if (tlv_type == kMetaTitleName && out.title.empty() && tlv_sz > 0 && tlv_sz <= 512) {
                    out.title.assign(reinterpret_cast<const char*>(payload), tlv_sz);
                    while (!out.title.empty() && out.title.back() == '\0') out.title.pop_back();
                } else if (tlv_type == kMetaPublisher && out.publisher.empty() && tlv_sz > 0 && tlv_sz <= 256) {
                    out.publisher.assign(reinterpret_cast<const char*>(payload), tlv_sz);
                    while (!out.publisher.empty() && out.publisher.back() == '\0') out.publisher.pop_back();
                } else if (tlv_type == kMetaLocalizedIcons && out.icon_bytes.empty() && tlv_sz > 0) {
                    size_t rpos = 0;
                    while (rpos < tlv_sz) {
                        const uint8_t lang_len = payload[rpos++];
                        if (rpos + lang_len + 4u > tlv_sz) break;
                        const std::string lang(reinterpret_cast<const char*>(payload) + rpos, lang_len);
                        rpos += lang_len;
                        uint32_t dlen = 0;
                        std::memcpy(&dlen, payload + rpos, 4);
                        rpos += 4u;
                        if (dlen > tlv_sz - rpos) break;
                        if (dlen > 0) {
                            if (lang == "AmericanEnglish" || lang == "BritishEnglish") {
                                out.icon_bytes.assign(payload + rpos, payload + rpos + dlen);
                                break;
                            }
                            if (fallback_icon.empty()) {
                                fallback_icon.assign(payload + rpos, payload + rpos + dlen);
                            }
                        }
                        rpos += dlen;
                    }
                } else if (tlv_type == kMetaLocalizedTitles && tlv_sz > 0) {
                    size_t rpos = 0;
                    while (rpos < tlv_sz) {
                        const uint8_t lang_len = payload[rpos++];
                        if (rpos + lang_len + 4u > tlv_sz) break;
                        const std::string lang(reinterpret_cast<const char*>(payload) + rpos, lang_len);
                        rpos += lang_len;
                        uint32_t dlen = 0;
                        std::memcpy(&dlen, payload + rpos, 4);
                        rpos += 4u;
                        if (dlen > tlv_sz - rpos) break;
                        const unsigned language = ControlLanguage(lang);
                        localized.Add({reinterpret_cast<const char*>(payload) + rpos, dlen}, {}, language);
                        rpos += dlen;
                    }
                }
            }
            if (out.icon_bytes.empty() && !fallback_icon.empty()) {
                out.icon_bytes = std::move(fallback_icon);
            }
            // An update can fill missing language slots without replacing the
            // base application's names. Do not mix add-on or unrelated labels.
            if (!localized.title.empty() && want_kind != kPkgAddon) {
                for (auto& label : localized.localized) {
                    if (!NameIn(out.localized_titles, label.language))
                        out.localized_titles.push_back(std::move(label));
                }
                if (want_kind == kPkgUpdate && out.title.size() >= 4) continue;
                localized.Add(out.title, out.publisher, kUnknownLanguage);
                out.title = std::move(localized.title);
                out.alternate_titles = std::move(localized.aliases);
                if (!localized.publisher.empty()) out.publisher = std::move(localized.publisher);
            }
        }
    }

    ::close(fd);
    return true;
}

void NupArchive::Close() {
    backing_generation_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    pthread_mutex_lock(&spill_mtx_);
    for (auto& kv : spills_) {
        for (int fd : kv.second.fds) {
            if (fd >= 0) ::close(fd);
        }
    }
    spills_.clear();
    pthread_mutex_unlock(&spill_mtx_);
    archive_path_.clear();

    pthread_mutex_lock(&cache_mtx_);
    inflight_full_.clear();
    inflight_prefix_.clear();
    pthread_cond_broadcast(&cache_cv_);
    lru_.clear();
    lru_map_.clear();
    lru_bytes_ = 0;
    prefix_lru_.clear();
    prefix_map_.clear();
    prefix_bytes_ = 0;
    lz4b_tables_.clear();
    pthread_mutex_unlock(&cache_mtx_);
    singleflight_waits_.store(0u, std::memory_order_relaxed);
    ClearDctxPool();

    packages_.clear();
    dirs_.clear();
    files_.clear();
    children_.clear();
    std::string().swap(name_pool_);
    selected_ = {};
    file_size_ = 0;
    blob_offset_ = 0;
}

size_t NupArchive::PreadExact(int fd, uint64_t offset, uint8_t* dst, size_t size) const {
    size_t got = 0;
    while (got < size) {
        const ssize_t r = ::pread(fd, dst + got, size - got, static_cast<off_t>(offset + got));
        if (r > 0) {
            got += static_cast<size_t>(r);
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    return got;
}

bool NupArchive::Open(const char* path, const char* spill_dir) {
    Close();
    if (!path || path[0] == '\0') return false;

#if defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_LINUX_TITLE)
    spill_dir_ = (spill_dir && spill_dir[0]) ? spill_dir : "/tmp/mariachii_nup_cache";
#else
    spill_dir_ = (spill_dir && spill_dir[0]) ? spill_dir : "/data/mariachii/nup_cache";
#endif

    const uint64_t t0 = platform::NowNs();
    archive_path_ = path;
    fd_ = ::open(path, O_RDONLY);
    if (fd_ < 0) {
        platform::Log("nup: FAIL | open(%s) errno=%d", path, errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(kSuperblockSize)) {
        platform::Log("nup: FAIL | fstat(%s)", path);
        Close();
        return false;
    }
    static std::atomic<uint64_t> next_generation{1};
    backing_generation_ = next_generation.fetch_add(1, std::memory_order_relaxed);
    file_size_ = static_cast<uint64_t>(st.st_size);

    NupSuperblock sb{};
    if (PreadExact(fd_, 0, reinterpret_cast<uint8_t*>(&sb), sizeof(sb)) != sizeof(sb)) {
        Close();
        return false;
    }
    if (std::memcmp(sb.magic, "NUP\x01", 4) != 0 || sb.header_size < kSuperblockSize ||
        sb.flags != 0 || sb.file_size != file_size_ || sb.toc_offset < kSuperblockSize ||
        sb.blob_offset > file_size_ || sb.toc_offset > sb.blob_offset ||
        sb.toc_size > sb.blob_offset - sb.toc_offset || (sb.blob_offset % 16u) != 0 ||
        sb.toc_size < kTocHeaderSize || sb.toc_size > (256ull << 20)) {
        platform::Log("nup: FAIL | bad superblock in %s", path);
        Close();
        return false;
    }
    blob_offset_ = sb.blob_offset;

    std::vector<uint8_t> toc(static_cast<size_t>(sb.toc_size));
    if (PreadExact(fd_, sb.toc_offset, toc.data(), toc.size()) != toc.size()) {
        platform::Log("nup: FAIL | short TOC read (%zu B)", toc.size());
        Close();
        return false;
    }

    NupTocHeader th{};
    std::memcpy(&th, toc.data(), sizeof(th));
    if (th.magic != kTocMagic || th.package_count == 0 || th.package_count != sb.package_count) {
        platform::Log("nup: FAIL | bad TOC header magic=0x%08x pkgs=%u", th.magic, th.package_count);
        Close();
        return false;
    }
    if (th.dir_count > toc.size() / kDirRecordSize ||
        th.file_count > toc.size() / kFileRecordSize) {
        Close();
        return false;
    }
    const uint64_t needed = kTocHeaderSize +
                            static_cast<uint64_t>(th.package_count) * kPkgRecordSize +
                            th.dir_count * kDirRecordSize +
                            th.file_count * kFileRecordSize;
    if (needed > toc.size() || th.pool_offset < needed || th.pool_offset > toc.size() ||
        th.pool_size > toc.size() - th.pool_offset || ((th.pool_offset - needed) % sizeof(uint32_t)) != 0) {
        Close();
        return false;
    }

    const uint64_t children_offset = needed;
    const uint64_t children_bytes = th.pool_offset - needed;
    const uint8_t* base = toc.data();
    const char* pool = reinterpret_cast<const char*>(base + th.pool_offset);

    size_t pos = kTocHeaderSize;
    packages_.reserve(th.package_count);
    for (uint32_t i = 0; i < th.package_count; ++i) {
        NupPackageRecord r{};
        std::memcpy(&r, base + pos, sizeof(r));
        pos += kPkgRecordSize;
        if (r.kind > kPkgAddon || r.root_dir >= th.dir_count ||
            (r.exefs_dir != kNoDir && r.exefs_dir >= th.dir_count) ||
            (r.romfs_dir != kNoDir && r.romfs_dir >= th.dir_count)) {
            Close();
            return false;
        }
        PackageInfo p{};
        p.title_id = r.title_id;
        p.version = r.version;
        p.kind = r.kind;
        p.standalone_update = (r.flags & kFlagStandaloneUpdate) != 0;
        p.root_dir = r.root_dir;
        p.exefs_dir = r.exefs_dir;
        p.romfs_dir = r.romfs_dir;
        if (r.meta_size > 0 && r.meta_offset != 0 && r.meta_offset <= file_size_ &&
            r.meta_size <= file_size_ - r.meta_offset) {
            p.meta_offset = r.meta_offset;
            p.meta_size = r.meta_size;
        }
        packages_.push_back(p);
    }

    auto is_safe_entry_name = [](std::string_view s, bool allow_empty) -> bool {
        if (s.size() > 768u) return false;
        if (s.empty()) return allow_empty;
        if (s == "." || s == "..") return false;
        return s.find('/') == std::string_view::npos && s.find('\0') == std::string_view::npos;
    };

    name_pool_.assign(pool, static_cast<size_t>(th.pool_size));
    dirs_.resize(static_cast<size_t>(th.dir_count));
    for (uint64_t i = 0; i < th.dir_count; ++i) {
        NupDirRecord r{};
        std::memcpy(&r, base + pos, sizeof(r));
        pos += kDirRecordSize;
        if (static_cast<uint64_t>(r.first_child) + r.child_count > children_bytes / sizeof(uint32_t) ||
            static_cast<uint64_t>(r.name_offset) + r.name_length > th.pool_size) {
            Close();
            return false;
        }
        dirs_[i].name_offset = r.name_offset;
        dirs_[i].name_length = r.name_length;
        if (!is_safe_entry_name(DirName(dirs_[i]), /*allow_empty=*/true)) {
            Close();
            return false;
        }
        dirs_[i].first_child = r.first_child;
        dirs_[i].child_count = r.child_count;
    }

    files_.resize(static_cast<size_t>(th.file_count));
    size_t raw_cnt = 0, zstd_cnt = 0, lz4b_cnt = 0;
    for (uint64_t i = 0; i < th.file_count; ++i) {
        NupFileRecord r{};
        std::memcpy(&r, base + pos, sizeof(r));
        pos += kFileRecordSize;
        if (r.codec > kCodecLz4Block || r.codec_flags != 0 ||
            (r.size == 0 && (r.extent_offset != 0 || r.extent_size != 0)) ||
            (r.size != 0 && (r.extent_size == 0 || r.extent_offset < blob_offset_ ||
                             (r.extent_offset % 16u) != 0 || r.extent_offset > file_size_ ||
                             r.extent_size > file_size_ - r.extent_offset)) ||
            static_cast<uint64_t>(r.name_offset) + r.name_length > th.pool_size) {
            Close();
            return false;
        }
        files_[i].name_offset = r.name_offset;
        files_[i].name_length = r.name_length;
        if (!is_safe_entry_name(FileName(files_[i]), /*allow_empty=*/false)) {
            Close();
            return false;
        }
        files_[i].size = r.size;
        files_[i].extent_offset = r.extent_offset;
        files_[i].extent_size = r.extent_size;
        files_[i].codec = r.codec;
        if (r.size > 0) {
            if (r.codec == kCodecRaw) ++raw_cnt;
            else if (r.codec == kCodecZstd) ++zstd_cnt;
            else ++lz4b_cnt;
        }
    }

    children_.resize(static_cast<size_t>(children_bytes / sizeof(uint32_t)));
    if (!children_.empty()) {
        std::memcpy(children_.data(), base + children_offset, children_bytes);
        const uint64_t limit = th.dir_count + th.file_count;
        for (uint32_t c : children_) {
            if (c >= limit) {
                Close();
                return false;
            }
        }
    }

    if (!SelectBestProgram()) {
        platform::Log("nup: FAIL | no launchable ExeFS found in %s", path);
        Close();
        return false;
    }

    const double ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
    platform::Log("nup: opened %s in %.1f ms | program=%016llX pkgs=%zu dirs=%zu files=%zu (raw=%zu zstd=%zu lz4b=%zu) standalone=%d",
                  path, ms, static_cast<unsigned long long>(selected_.program_id),
                  packages_.size(), dirs_.size(), files_.size(), raw_cnt, zstd_cnt, lz4b_cnt,
                  selected_.standalone_update ? 1 : 0);
    return true;
}

namespace {
constexpr uint64_t GetBaseTitleId(uint64_t tid) { return tid & ~0x1FFFull; }
constexpr uint64_t GetBaseTitleIdWithProgramIndex(uint64_t tid, uint64_t idx) {
    return GetBaseTitleId(tid) + idx;
}
constexpr uint64_t GetSwitch1AppId(uint64_t tid) {
    return ((tid >> 56) == 0x04ull) ? ((tid & 0x00FFFFFFFFFFFFFFull) | 0x0100000000000000ull) : tid;
}
constexpr uint64_t GetEditionProgramId(uint64_t tid) {
    const uint64_t plat = tid >> 56;
    if (plat != 0x01ull && plat != 0x04ull) return 0ull;
    return 0x0400000000000000ull | (GetBaseTitleIdWithProgramIndex(tid, 1ull) & 0x00FFFFFFFFFFFFFFull);
}
bool AsciiEqIgnoreCase(std::string_view a, const char* b, size_t blen) {
    if (a.size() != blen) return false;
    for (size_t i = 0; i < blen; ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + 32u) : ca;
        const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + 32u) : cb;
        if (la != lb) return false;
    }
    return true;
}
} // namespace

uint32_t NupArchive::FindPackageSubdirectory(size_t pkg_idx, const char* path) const {
    if (pkg_idx >= packages_.size() || !path || !path[0]) return kNoDir;
    uint32_t cur = packages_[pkg_idx].root_dir;
    if (cur == kNoDir || cur >= dirs_.size()) return kNoDir;
    const uint32_t dir_cnt = static_cast<uint32_t>(dirs_.size());
    const char* p = path;
    while (*p != '\0') {
        while (*p == '/') ++p;
        if (*p == '\0') break;
        const char* slash = std::strchr(p, '/');
        const size_t seg_len = slash ? static_cast<size_t>(slash - p) : std::strlen(p);
        const DirNode& dn = dirs_[cur];
        uint32_t found = kNoDir;
        for (uint32_t i = 0; i < dn.child_count; ++i) {
            const uint32_t c = children_[dn.first_child + i];
            if (c < dir_cnt) {
                const auto cname = DirName(dirs_[c]);
                if (cname.size() == seg_len && std::memcmp(cname.data(), p, seg_len) == 0) {
                    found = c;
                    break;
                }
            }
        }
        if (found == kNoDir) {
            for (uint32_t i = 0; i < dn.child_count; ++i) {
                const uint32_t c = children_[dn.first_child + i];
                if (c < dir_cnt && AsciiEqIgnoreCase(DirName(dirs_[c]), p, seg_len)) {
                    found = c;
                    break;
                }
            }
        }
        if (found == kNoDir) return kNoDir;
        cur = found;
        if (!slash) break;
        p = slash + 1;
    }
    return cur;
}

std::vector<uint32_t> NupArchive::FindProgramRomFsLayers(uint8_t program_index) const {
    std::vector<uint32_t> layers;
    if (!selected_.ok) return layers;
    const uint64_t app_base = GetBaseTitleId(selected_.program_id);
    const uint64_t sw1_base = GetSwitch1AppId(app_base);
    const uint64_t target_tid = GetBaseTitleIdWithProgramIndex(selected_.program_id, program_index);
    if (target_tid == selected_.program_id) {
        return selected_.romfs_layers;
    }
    size_t sib_base = SIZE_MAX;
    for (size_t i = 0; i < packages_.size(); ++i) {
        if (i == selected_.boot_program_package || i == selected_.boot_base_package) continue;
        if (packages_[i].kind != kPkgBase) continue;
        const uint64_t pbase = GetBaseTitleId(packages_[i].title_id);
        if (pbase != app_base && pbase != sw1_base) continue;
        if (packages_[i].title_id - pbase == program_index) {
            sib_base = i;
            break;
        }
    }
    if (sib_base == SIZE_MAX) return layers;
    if (packages_[sib_base].romfs_dir != kNoDir) {
        layers.push_back(packages_[sib_base].romfs_dir);
    }
    size_t sib_upd = SIZE_MAX;
    for (size_t u = 0; u < packages_.size(); ++u) {
        if (u == selected_.boot_program_package || packages_[u].kind != kPkgUpdate) continue;
        if (packages_[u].title_id != packages_[sib_base].title_id && packages_[u].title_id != target_tid) continue;
        if (sib_upd == SIZE_MAX || packages_[u].version > packages_[sib_upd].version) sib_upd = u;
    }
    if (sib_upd != SIZE_MAX && packages_[sib_upd].romfs_dir != kNoDir) {
        layers.push_back(packages_[sib_upd].romfs_dir);
    }
    return layers;
}

bool NupArchive::SelectBestProgram() {
    static constexpr const char* kEditionPaths[3] = {"program1", "program/1", "program/program1"};
    auto dir_is_exefs = [&](uint32_t dir_idx) -> bool {
        return dir_idx != kNoDir && FindChildFile(dir_idx, "main") != UINT32_MAX;
    };
    auto read_npdm = [&](uint32_t exefs_dir) -> NpdmInfo {
        if (exefs_dir == kNoDir) return {};
        const uint32_t npdm_idx = FindChildFile(exefs_dir, "main.npdm");
        if (npdm_idx == UINT32_MAX) return {};
        std::vector<uint8_t> bytes;
        if (!ReadFileAll(npdm_idx, bytes)) return {};
        return ParseNpdmBuffer(bytes.data(), bytes.size());
    };
    auto dir_has_file_substr = [&](auto&& self, uint32_t dir_idx, const char* needle) -> bool {
        if (dir_idx == kNoDir || dir_idx >= dirs_.size()) return false;
        const DirNode& dn = dirs_[dir_idx];
        const uint32_t dir_cnt = static_cast<uint32_t>(dirs_.size());
        for (uint32_t i = 0; i < dn.child_count; ++i) {
            const uint32_t c = children_[dn.first_child + i];
            if (c >= dir_cnt) {
                if (FileName(files_[c - dir_cnt]).find(needle) != std::string_view::npos) return true;
            } else if (self(self, c, needle)) {
                return true;
            }
        }
        return false;
    };

    size_t base_idx = SIZE_MAX;
    size_t best_upd_idx = SIZE_MAX;
    for (size_t i = 0; i < packages_.size(); ++i) {
        if (packages_[i].kind == kPkgBase && base_idx == SIZE_MAX) {
            base_idx = i;
        } else if (packages_[i].kind == kPkgUpdate) {
            if (best_upd_idx == SIZE_MAX || packages_[i].version > packages_[best_upd_idx].version) {
                best_upd_idx = i;
            }
        }
    }

    // Prefer a Switch 2 Edition Update package when multiple Update packages exist in one .nup.
    if (best_upd_idx != SIZE_MAX) {
        const NpdmInfo umeta = dir_is_exefs(packages_[best_upd_idx].exefs_dir)
                                   ? read_npdm(packages_[best_upd_idx].exefs_dir)
                                   : NpdmInfo{};
        if (!umeta.is_switch2) {
            const uint64_t seed_id = (packages_[best_upd_idx].title_id != 0ull)
                                         ? packages_[best_upd_idx].title_id
                                         : (base_idx != SIZE_MAX ? packages_[base_idx].title_id : 0ull);
            const uint64_t expected_id = GetEditionProgramId(seed_id);
            if (expected_id != 0ull) {
                size_t best_sw2_upd = SIZE_MAX;
                for (size_t i = 0; i < packages_.size(); ++i) {
                    if (i == best_upd_idx || packages_[i].kind != kPkgUpdate) continue;
                    if (!dir_is_exefs(packages_[i].exefs_dir)) continue;
                    const NpdmInfo cand = read_npdm(packages_[i].exefs_dir);
                    if (cand.ok && cand.is_switch2 && cand.program_id == expected_id) {
                        if (best_sw2_upd == SIZE_MAX || packages_[i].version > packages_[best_sw2_upd].version) {
                            best_sw2_upd = i;
                        }
                    }
                }
                if (best_sw2_upd != SIZE_MAX) {
                    best_upd_idx = best_sw2_upd;
                }
            }
        }
    }

    // Prefer a Switch 2 Edition Base package when multiple Base packages exist in one .nup.
    if (base_idx != SIZE_MAX) {
        const NpdmInfo bmeta = dir_is_exefs(packages_[base_idx].exefs_dir)
                                   ? read_npdm(packages_[base_idx].exefs_dir)
                                   : NpdmInfo{};
        if (!bmeta.is_switch2) {
            const uint64_t expected_id = GetEditionProgramId(packages_[base_idx].title_id);
            if (expected_id != 0ull) {
                for (size_t i = 0; i < packages_.size(); ++i) {
                    if (i == base_idx || packages_[i].kind != kPkgBase) continue;
                    if (!dir_is_exefs(packages_[i].exefs_dir)) continue;
                    const NpdmInfo cand = read_npdm(packages_[i].exefs_dir);
                    if (cand.ok && cand.is_switch2 && cand.program_id == expected_id) {
                        base_idx = i;
                        break;
                    }
                }
            }
        }
    }

    const uint32_t base_exefs = (base_idx != SIZE_MAX && dir_is_exefs(packages_[base_idx].exefs_dir))
                                    ? packages_[base_idx].exefs_dir : kNoDir;
    const uint32_t upd_exefs = (best_upd_idx != SIZE_MAX && dir_is_exefs(packages_[best_upd_idx].exefs_dir))
                                   ? packages_[best_upd_idx].exefs_dir : kNoDir;
    const NpdmInfo base_meta = read_npdm(base_exefs);
    const NpdmInfo upd_meta = read_npdm(upd_exefs);
    const uint64_t base_id = base_meta.ok ? base_meta.program_id
                                          : (base_idx != SIZE_MAX ? packages_[base_idx].title_id : 0ull);

    size_t prog_idx = SIZE_MAX;
    uint32_t chosen_exefs = kNoDir;
    uint64_t chosen_pid = 0ull;
    bool chosen_sw2 = false;
    std::string embedded_path;

    // Check embedded Switch 2 Edition program inside update or base package (program1 / program/1 / program/program1).
    auto try_embedded_edition = [&](size_t pkg_idx, uint64_t seed_id, bool check_upd_meta) {
        if (pkg_idx == SIZE_MAX) return;
        const uint64_t expected_id = GetEditionProgramId(seed_id);
        if (expected_id == 0ull) return;
        const uint64_t legacy_id = GetBaseTitleId(GetSwitch1AppId(expected_id));
        const bool compat_base = (base_exefs == kNoDir && base_id == 0ull) ||
                                 base_id == expected_id ||
                                 (base_id == legacy_id && (!base_meta.ok || !base_meta.is_switch2));
        const bool compat_upd = !check_upd_meta || !upd_meta.ok || upd_meta.program_id == legacy_id;
        if (!compat_base || !compat_upd) return;
        for (const char* ep : kEditionPaths) {
            char sub[64]{};
            std::snprintf(sub, sizeof(sub), "%s/exefs", ep);
            const uint32_t emb = FindPackageSubdirectory(pkg_idx, sub);
            if (dir_is_exefs(emb)) {
                const NpdmInfo em = read_npdm(emb);
                if (em.ok && em.is_switch2 && em.program_id == expected_id) {
                    prog_idx = pkg_idx;
                    chosen_exefs = emb;
                    chosen_pid = expected_id;
                    chosen_sw2 = true;
                    embedded_path = ep;
                    break;
                }
            }
        }
    };
    if (best_upd_idx != SIZE_MAX && (!upd_meta.ok || !upd_meta.is_switch2)) {
        const uint64_t seed_id = (packages_[best_upd_idx].title_id != 0ull)
                                     ? packages_[best_upd_idx].title_id
                                     : base_id;
        try_embedded_edition(best_upd_idx, seed_id, true);
    }
    if (prog_idx == SIZE_MAX && base_idx != SIZE_MAX && (!base_meta.ok || !base_meta.is_switch2) &&
        (best_upd_idx == SIZE_MAX || (!upd_meta.ok || !upd_meta.is_switch2))) {
        try_embedded_edition(base_idx, base_id, false);
    }

    if (prog_idx == SIZE_MAX && upd_exefs != kNoDir) {
        // Protect a Switch 2 base against a Switch 1 update override.
        const bool sw1_upd_over_sw2_base =
            base_exefs != kNoDir && base_meta.ok && base_meta.is_switch2 &&
            upd_meta.ok && !upd_meta.is_switch2 &&
            (upd_meta.program_id >> 56) == 0x01ull &&
            upd_meta.program_id == GetBaseTitleId(upd_meta.program_id) &&
            GetSwitch1AppId(base_id) == upd_meta.program_id + 1ull;
        if (sw1_upd_over_sw2_base) {
            prog_idx = base_idx;
            chosen_exefs = base_exefs;
            chosen_pid = base_id;
            chosen_sw2 = true;
        } else {
            prog_idx = best_upd_idx;
            chosen_exefs = upd_exefs;
            chosen_pid = upd_meta.ok ? upd_meta.program_id
                                     : (base_exefs != kNoDir ? packages_[base_idx].title_id : packages_[best_upd_idx].title_id);
            chosen_sw2 = upd_meta.ok ? upd_meta.is_switch2 : false;
            // Detect embedded_path when update exefs_dir already points to {path}/exefs with no root romfs_dir.
            if (packages_[best_upd_idx].romfs_dir == kNoDir) {
                for (const char* ep : kEditionPaths) {
                    char sub[64]{};
                    std::snprintf(sub, sizeof(sub), "%s/exefs", ep);
                    if (FindPackageSubdirectory(best_upd_idx, sub) == upd_exefs) {
                        embedded_path = ep;
                        break;
                    }
                }
            }
        }
    }

    if (prog_idx == SIZE_MAX && base_exefs != kNoDir) {
        prog_idx = base_idx;
        chosen_exefs = base_exefs;
        chosen_pid = base_id;
        chosen_sw2 = base_meta.ok ? base_meta.is_switch2 : false;
    }
    if (prog_idx == SIZE_MAX) {
        for (size_t i = 0; i < packages_.size(); ++i) {
            if (dir_is_exefs(packages_[i].exefs_dir)) {
                prog_idx = i;
                chosen_exefs = packages_[i].exefs_dir;
                const NpdmInfo m = read_npdm(chosen_exefs);
                chosen_pid = m.ok ? m.program_id : packages_[i].title_id;
                chosen_sw2 = m.ok ? m.is_switch2 : false;
                break;
            }
        }
    }
    if (prog_idx == SIZE_MAX || chosen_exefs == kNoDir) return false;

    size_t boot_base_pkg = base_idx;
    if (packages_[prog_idx].kind == kPkgBase) {
        boot_base_pkg = prog_idx;
    } else {
        for (size_t i = 0; i < packages_.size(); ++i) {
            if (packages_[i].kind == kPkgBase && packages_[i].title_id == chosen_pid) {
                boot_base_pkg = i;
                break;
            }
        }
    }

    selected_.ok = true;
    selected_.is_switch2 = chosen_sw2;
    selected_.exefs_dir = chosen_exefs;
    selected_.program_id = chosen_pid;
    selected_.standalone_update = packages_[prog_idx].standalone_update;
    selected_.embedded_program_path = embedded_path;
    selected_.boot_program_package = prog_idx;
    selected_.boot_base_package = boot_base_pkg;
    selected_.romfs_layers.clear();

    // Avoid overlaying an unrelated sibling program's update RomFS onto boot_base_pkg.
    size_t romfs_upd_idx = best_upd_idx;
    if (romfs_upd_idx != SIZE_MAX && boot_base_pkg != SIZE_MAX && romfs_upd_idx != prog_idx) {
        const uint64_t utid = packages_[romfs_upd_idx].title_id;
        if (utid != chosen_pid) {
            for (size_t i = 0; i < packages_.size(); ++i) {
                if (i != boot_base_pkg && packages_[i].kind == kPkgBase && packages_[i].title_id == utid) {
                    romfs_upd_idx = SIZE_MAX;
                    break;
                }
            }
        }
    }

    if (romfs_upd_idx != SIZE_MAX && packages_[romfs_upd_idx].standalone_update) {
        if (packages_[romfs_upd_idx].romfs_dir != kNoDir) {
            selected_.romfs_layers.push_back(packages_[romfs_upd_idx].romfs_dir);
        }
    } else {
        if (boot_base_pkg != SIZE_MAX && packages_[boot_base_pkg].romfs_dir != kNoDir) {
            selected_.romfs_layers.push_back(packages_[boot_base_pkg].romfs_dir);
        }
        if (romfs_upd_idx != SIZE_MAX && packages_[romfs_upd_idx].romfs_dir != kNoDir) {
            selected_.romfs_layers.push_back(packages_[romfs_upd_idx].romfs_dir);
        }
    }

    // Layer Switch 2 Edition upgrade pack (kPkgAddon) if present.
    const uint64_t own_base = GetBaseTitleId(chosen_pid);
    const uint64_t sw1_base = GetSwitch1AppId(own_base);
    if (chosen_sw2 && sw1_base != own_base) {
        const uint64_t aoc_base = sw1_base + 0x1000ull;
        size_t best_pack = SIZE_MAX;
        for (size_t i = 0; i < packages_.size(); ++i) {
            const auto& pkg = packages_[i];
            if (pkg.kind != kPkgAddon || pkg.romfs_dir == kNoDir ||
                pkg.title_id < aoc_base || pkg.title_id > aoc_base + 0xFFFull ||
                (best_pack != SIZE_MAX && pkg.version <= packages_[best_pack].version)) {
                continue;
            }
            const uint32_t sys_dir = FindPackageSubdirectory(i, "romfs/System");
            const bool has_ver = (sys_dir != kNoDir && FindChildFile(sys_dir, "AoCUpgradeVersion.txt") != UINT32_MAX);
            if (has_ver || dir_has_file_substr(dir_has_file_substr, pkg.romfs_dir, ".Nin_Ounce")) {
                best_pack = i;
            }
        }
        if (best_pack != SIZE_MAX) {
            selected_.romfs_layers.push_back(packages_[best_pack].romfs_dir);
        }
    }

    // Layer embedded Switch 2 Edition RomFS ({embedded_path}/romfs) last so it overrides base/update/pack.
    if (!embedded_path.empty()) {
        char sub[64]{};
        std::snprintf(sub, sizeof(sub), "%s/romfs", embedded_path.c_str());
        const uint32_t emb_romfs = FindPackageSubdirectory(prog_idx, sub);
        if (emb_romfs != kNoDir) {
            selected_.romfs_layers.push_back(emb_romfs);
        }
    }

    // Extract NACP display_version (e.g. "3.0.0") and supported_languages mask for AM HLE.
    selected_.display_version.clear();
    selected_.supported_languages = 0u;
    auto apply_nacp = [&](const uint8_t* data, size_t sz) -> bool {
        bool got = false;
        if (selected_.display_version.empty()) {
            auto v = ControlTitles::DisplayVersion(data, sz);
            if (!v.empty()) {
                selected_.display_version = std::move(v);
                got = true;
            }
        }
        if (selected_.supported_languages == 0u) {
            const uint32_t sl = ControlTitles::SupportedLanguages(data, sz);
            if (sl != 0u) {
                selected_.supported_languages = sl;
                got = true;
            }
        }
        return got;
    };
    auto try_nacp_dir = [&](size_t pidx, const char* subdir) -> bool {
        if (pidx == SIZE_MAX || pidx >= packages_.size()) return false;
        const uint32_t cdir = FindPackageSubdirectory(pidx, subdir);
        if (cdir == kNoDir) return false;
        const uint32_t fi = FindChildFile(cdir, "control.nacp");
        if (fi == UINT32_MAX) return false;
        std::vector<uint8_t> nacp;
        if (!ReadFileAll(fi, nacp)) return false;
        return apply_nacp(nacp.data(), nacp.size());
    };
    auto try_meta_nacp = [&](size_t pidx) -> bool {
        if (pidx == SIZE_MAX || pidx >= packages_.size()) return false;
        const auto& pr = packages_[pidx];
        if (pr.meta_size == 0u || pr.meta_size > 2u * 1024u * 1024u ||
            pr.meta_offset == 0ull || pr.meta_offset >= file_size_ ||
            pr.meta_size > file_size_ - pr.meta_offset) return false;
        std::vector<uint8_t> meta(pr.meta_size);
        if (PreadExact(fd_, pr.meta_offset, meta.data(), meta.size()) != meta.size()) return false;
        size_t pos = 0;
        while (pos + 8u <= meta.size()) {
            uint16_t tlv_type = 0;
            uint32_t tlv_sz = 0;
            std::memcpy(&tlv_type, meta.data() + pos, 2);
            std::memcpy(&tlv_sz, meta.data() + pos + 4, 4);
            pos += 8u;
            if (tlv_sz > meta.size() - pos) break;
            if (tlv_type == 0x0002u) { // kMetaNacp
                if (apply_nacp(meta.data() + pos, tlv_sz) &&
                    !selected_.display_version.empty() && selected_.supported_languages != 0u) {
                    return true;
                }
            }
            pos += tlv_sz;
        }
        return !selected_.display_version.empty() && selected_.supported_languages != 0u;
    };
    if (!embedded_path.empty()) {
        char csub[64]{};
        std::snprintf(csub, sizeof(csub), "%s/control", embedded_path.c_str());
        (void)try_nacp_dir(prog_idx, csub);
    }
    if (selected_.display_version.empty() || selected_.supported_languages == 0u) (void)try_nacp_dir(prog_idx, "control");
    if (selected_.display_version.empty() || selected_.supported_languages == 0u) (void)try_meta_nacp(prog_idx);
    if ((selected_.display_version.empty() || selected_.supported_languages == 0u) && boot_base_pkg != prog_idx) {
        (void)try_nacp_dir(boot_base_pkg, "control");
        if (selected_.display_version.empty() || selected_.supported_languages == 0u) (void)try_meta_nacp(boot_base_pkg);
    }

    selected_.base_romfs_dir = selected_.romfs_layers.empty() ? kNoDir : selected_.romfs_layers.front();
    selected_.overlay_romfs_dir = (selected_.romfs_layers.size() >= 2u) ? selected_.romfs_layers.back() : kNoDir;
    return true;
}

uint32_t NupArchive::FindChildFile(uint32_t dir_idx, const char* name) const {
    if (dir_idx >= dirs_.size() || !name) return UINT32_MAX;
    const DirNode& d = dirs_[dir_idx];
    const uint32_t dir_cnt = static_cast<uint32_t>(dirs_.size());
    for (uint32_t i = 0; i < d.child_count; ++i) {
        const uint32_t c = children_[d.first_child + i];
        if (c >= dir_cnt) {
            const uint32_t fidx = c - dir_cnt;
            if (FileName(files_[fidx]) == name) return fidx;
        }
    }
    return UINT32_MAX;
}

bool NupArchive::DecompressZstdToVector(const FileNode& fn, std::vector<uint8_t>& out) const {
    out.resize(static_cast<size_t>(fn.size));
    if (fn.size == 0) return true;

    ZSTD_DCtx* dctx = static_cast<ZSTD_DCtx*>(AcquireDctx());
    if (!dctx) return false;

    constexpr size_t kChunk = 256u * 1024u;
    std::vector<uint8_t> in_buf(std::min<size_t>(kChunk, static_cast<size_t>(fn.extent_size)));
    uint64_t in_done = 0;
    size_t out_pos = 0;
    size_t last_res = 1;
    bool ok = true;

    while (in_done < fn.extent_size) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(in_buf.size(), fn.extent_size - in_done));
        if (PreadExact(fd_, fn.extent_offset + in_done, in_buf.data(), take) != take) {
            ok = false;
            break;
        }
        in_done += take;
        ZSTD_inBuffer zin{in_buf.data(), take, 0};
        while (zin.pos < zin.size) {
            ZSTD_outBuffer zout{out.data(), out.size(), out_pos};
            const size_t before_in = zin.pos;
            const size_t before_out = zout.pos;
            last_res = ZSTD_decompressStream(dctx, &zout, &zin);
            if (ZSTD_isError(last_res)) {
                const std::string fn_name(FileName(fn));
                platform::Log("nup: zstd err on %s: %s", fn_name.c_str(), ZSTD_getErrorName(last_res));
                ok = false;
                break;
            }
            out_pos = zout.pos;
            if (zin.pos == before_in && zout.pos == before_out) {
                ok = false;
                break;
            }
        }
        if (!ok) break;
    }
    ReleaseDctx(dctx);
    if (!ok || out_pos != fn.size || last_res != 0) {
        out.clear();
        return false;
    }
    return true;
}

namespace {

bool DecompressLz4BlockSafe(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len) {
    size_t ip = 0;
    size_t op = 0;
    while (ip < src_len) {
        const uint8_t tok = src[ip++];
        size_t lit_len = static_cast<size_t>(tok >> 4);
        if (lit_len == 15u) {
            uint8_t b = 0;
            do {
                if (ip >= src_len) return false;
                b = src[ip++];
                if (lit_len > dst_len - op) return false;
                lit_len += b;
            } while (b == 255u);
        }
        if (lit_len > src_len - ip || lit_len > dst_len - op) return false;
        if (lit_len > 0u) {
            std::memcpy(dst + op, src + ip, lit_len);
            ip += lit_len;
            op += lit_len;
        }
        if (ip == src_len) break;
        if (src_len - ip < 2u) return false;
        const size_t offset = static_cast<size_t>(src[ip]) | (static_cast<size_t>(src[ip + 1u]) << 8);
        ip += 2u;
        if (offset == 0u || offset > op) return false;
        size_t match_len = static_cast<size_t>(tok & 0x0Fu) + 4u;
        if ((tok & 0x0Fu) == 15u) {
            uint8_t b = 0;
            do {
                if (ip >= src_len) return false;
                b = src[ip++];
                if (match_len > dst_len - op) return false;
                match_len += b;
            } while (b == 255u);
        }
        if (match_len > dst_len - op) return false;
        size_t ref = op - offset;
        if (offset >= match_len) {
            std::memcpy(dst + op, dst + ref, match_len);
            op += match_len;
        } else {
            for (size_t k = 0; k < match_len; ++k) {
                dst[op++] = dst[ref++];
            }
        }
    }
    return op == dst_len;
}

} // namespace

std::shared_ptr<const NupArchive::Lz4BlockTable> NupArchive::LoadLz4BlockTable(
    uint32_t file_idx, const FileNode& fn) const {
    pthread_mutex_lock(&cache_mtx_);
    auto it = lz4b_tables_.find(file_idx);
    if (it != lz4b_tables_.end()) {
        auto tbl = it->second;
        pthread_mutex_unlock(&cache_mtx_);
        return tbl;
    }
    pthread_mutex_unlock(&cache_mtx_);

    if (fn.size == 0u || fn.extent_size < 24u) return nullptr;
    uint8_t hdr[16]{};
    if (PreadExact(fd_, fn.extent_offset, hdr, sizeof(hdr)) != sizeof(hdr)) return nullptr;
    if (std::memcmp(hdr, "LZ4B", 4) != 0) return nullptr;
    uint32_t block_shift = 0, block_count = 0, reserved = 0;
    std::memcpy(&block_shift, hdr + 4, 4);
    std::memcpy(&block_count, hdr + 8, 4);
    std::memcpy(&reserved, hdr + 12, 4);
    if (block_shift < 12u || block_shift > 24u || block_count == 0u || reserved != 0u) return nullptr;
    const uint64_t block_size = 1ull << block_shift;
    const uint64_t expected_blocks = (fn.size + block_size - 1ull) >> block_shift;
    if (expected_blocks != block_count) return nullptr;
    const uint64_t table_bytes = static_cast<uint64_t>(block_count + 1u) * sizeof(uint64_t);
    if (16ull + table_bytes > fn.extent_size) return nullptr;

    auto tbl = std::make_shared<Lz4BlockTable>();
    tbl->block_shift = block_shift;
    tbl->block_size = static_cast<uint32_t>(block_size);
    tbl->offsets.resize(static_cast<size_t>(block_count) + 1u);
    if (PreadExact(fd_, fn.extent_offset + 16ull, reinterpret_cast<uint8_t*>(tbl->offsets.data()),
                   static_cast<size_t>(table_bytes)) != static_cast<size_t>(table_bytes)) {
        return nullptr;
    }
    if (tbl->offsets[0] != 16ull + table_bytes || tbl->offsets[block_count] > fn.extent_size) {
        return nullptr;
    }
    for (uint32_t bi = 0; bi < block_count; ++bi) {
        const uint64_t o0 = tbl->offsets[bi];
        const uint64_t o1 = tbl->offsets[bi + 1u];
        const uint64_t raw_len =
            (bi + 1u < block_count) ? block_size : (fn.size - static_cast<uint64_t>(bi) * block_size);
        if (o1 < o0 || o1 - o0 > raw_len) return nullptr;
    }

    pthread_mutex_lock(&cache_mtx_);
    auto& slot = lz4b_tables_[file_idx];
    if (!slot) slot = tbl;
    auto res = slot;
    pthread_mutex_unlock(&cache_mtx_);
    return res;
}

size_t NupArchive::ReadLz4BlockRange(uint32_t file_idx, const FileNode& fn, uint64_t offset,
                                     uint8_t* dst, size_t size) const {
    if (size == 0u || offset >= fn.size) return 0u;
    const size_t take = static_cast<size_t>(std::min<uint64_t>(size, fn.size - offset));
    auto tbl = LoadLz4BlockTable(file_idx, fn);
    if (!tbl) return 0u;

    const uint32_t shift = tbl->block_shift;
    const uint64_t bsize = tbl->block_size;
    const uint32_t bcnt = static_cast<uint32_t>(tbl->offsets.size() - 1u);
    const uint32_t first_b = static_cast<uint32_t>(offset >> shift);
    const uint32_t last_b = static_cast<uint32_t>((offset + take - 1ull) >> shift);
    if (last_b >= bcnt) return 0u;

    std::vector<uint8_t> comp_buf;
    std::vector<uint8_t> dec_scratch;
    size_t done = 0u;
    uint32_t bi = first_b;
    while (bi <= last_b) {
        // Batch contiguous compressed blocks up to 4 MiB per pread for high throughput + bounded RAM.
        constexpr uint64_t kMaxBatchComp = 4ull * 1024ull * 1024ull;
        const uint64_t batch_start = tbl->offsets[bi];
        uint32_t batch_end = bi;
        while (batch_end < last_b && (tbl->offsets[batch_end + 2u] - batch_start) <= kMaxBatchComp) {
            ++batch_end;
        }
        const uint64_t batch_bytes = tbl->offsets[batch_end + 1u] - batch_start;
        comp_buf.resize(static_cast<size_t>(batch_bytes));
        if (batch_bytes > 0u &&
            PreadExact(fd_, fn.extent_offset + batch_start, comp_buf.data(), comp_buf.size()) != comp_buf.size()) {
            return 0u;
        }
        for (uint32_t b = bi; b <= batch_end; ++b) {
            const uint64_t blk_file_off = static_cast<uint64_t>(b) << shift;
            const size_t raw_len = static_cast<size_t>(
                (b + 1u < bcnt) ? bsize : (fn.size - blk_file_off));
            const size_t comp_off = static_cast<size_t>(tbl->offsets[b] - batch_start);
            const size_t comp_len = static_cast<size_t>(tbl->offsets[b + 1u] - tbl->offsets[b]);
            const size_t sub_off = (b == first_b) ? static_cast<size_t>(offset - blk_file_off) : 0u;
            const size_t sub_len = std::min<size_t>(raw_len - sub_off, take - done);

            if (comp_len == raw_len) {
                std::memcpy(dst + done, comp_buf.data() + comp_off + sub_off, sub_len);
            } else if (sub_off == 0u && sub_len == raw_len) {
                if (!DecompressLz4BlockSafe(comp_buf.data() + comp_off, comp_len, dst + done, raw_len)) {
                    return 0u;
                }
            } else {
                dec_scratch.resize(raw_len);
                if (!DecompressLz4BlockSafe(comp_buf.data() + comp_off, comp_len, dec_scratch.data(), raw_len)) {
                    return 0u;
                }
                std::memcpy(dst + done, dec_scratch.data() + sub_off, sub_len);
            }
            done += sub_len;
        }
        bi = batch_end + 1u;
    }
    return done;
}

bool NupArchive::ReadFileAll(uint32_t file_idx, std::vector<uint8_t>& out) const {
    out.clear();
    if (fd_ < 0 || file_idx >= files_.size()) return false;
    const FileNode& fn = files_[file_idx];
    if (fn.size == 0) return true;
    if (fn.codec == kCodecRaw) {
        out.resize(static_cast<size_t>(fn.size));
        if (PreadExact(fd_, fn.extent_offset, out.data(), out.size()) != out.size()) {
            out.clear();
            return false;
        }
        return true;
    }
    if (fn.codec == kCodecLz4Block) {
        out.resize(static_cast<size_t>(fn.size));
        if (ReadLz4BlockRange(file_idx, fn, 0ull, out.data(), out.size()) != out.size()) {
            out.clear();
            return false;
        }
        return true;
    }
    return DecompressZstdToVector(fn, out);
}

size_t NupArchive::ReadFromSpill(const SpillEntry& entry, uint64_t offset, uint8_t* dst, size_t size) const {
    if (entry.zidx) {
        return entry.zidx->ReadRange(offset, dst, size);
    }
    if (entry.fds.empty() || entry.shard_size == 0 || offset >= entry.size) return 0;
    const size_t want = static_cast<size_t>(std::min<uint64_t>(size, entry.size - offset));
    size_t got = 0;
    while (got < want) {
        const uint64_t pos = offset + got;
        const size_t sidx = static_cast<size_t>(pos / entry.shard_size);
        if (sidx >= entry.fds.size() || entry.fds[sidx] < 0) break;
        const uint64_t soff = pos - static_cast<uint64_t>(sidx) * entry.shard_size;
        const size_t chunk = static_cast<size_t>(
            std::min<uint64_t>(want - got, entry.shard_size - soff));
        const size_t n = PreadExact(entry.fds[sidx], soff, dst + got, chunk);
        got += n;
        if (n < chunk) break;
    }
    return got;
}

namespace {

struct SpillInRing {
    static constexpr size_t kSlots = 4u;
    static constexpr size_t kChunk = 4u * 1024u * 1024u;

    std::vector<uint8_t> slab;
    size_t lens[kSlots]{};
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t not_empty = PTHREAD_COND_INITIALIZER;
    pthread_cond_t not_full = PTHREAD_COND_INITIALIZER;
    size_t head = 0;
    size_t tail = 0;
    size_t count = 0;
    bool eof = false;
    bool aborted = false;

    SpillInRing() : slab(kSlots * kChunk) {
        InitPiMutex(&mtx);
        pthread_cond_init(&not_empty, nullptr);
        pthread_cond_init(&not_full, nullptr);
    }
    ~SpillInRing() {
        pthread_cond_destroy(&not_full);
        pthread_cond_destroy(&not_empty);
        pthread_mutex_destroy(&mtx);
    }
    uint8_t* SlotPtr(size_t idx) { return slab.data() + idx * kChunk; }

    bool AcquireWrite(size_t& out_slot) {
        pthread_mutex_lock(&mtx);
        while (count == kSlots && !aborted) {
            pthread_cond_wait(&not_full, &mtx);
        }
        if (aborted) {
            pthread_mutex_unlock(&mtx);
            return false;
        }
        out_slot = tail;
        pthread_mutex_unlock(&mtx);
        return true;
    }
    void CommitWrite(size_t len) {
        pthread_mutex_lock(&mtx);
        lens[tail] = len;
        tail = (tail + 1u) % kSlots;
        ++count;
        pthread_cond_signal(&not_empty);
        pthread_mutex_unlock(&mtx);
    }
    void FinishWrite() {
        pthread_mutex_lock(&mtx);
        eof = true;
        pthread_cond_broadcast(&not_empty);
        pthread_mutex_unlock(&mtx);
    }
    bool AcquireRead(size_t& out_slot, size_t& out_len) {
        pthread_mutex_lock(&mtx);
        while (count == 0u && !eof && !aborted) {
            pthread_cond_wait(&not_empty, &mtx);
        }
        if (aborted || count == 0u) {
            pthread_mutex_unlock(&mtx);
            return false;
        }
        out_slot = head;
        out_len = lens[head];
        pthread_mutex_unlock(&mtx);
        return true;
    }
    void ReleaseRead() {
        pthread_mutex_lock(&mtx);
        head = (head + 1u) % kSlots;
        --count;
        pthread_cond_signal(&not_full);
        pthread_mutex_unlock(&mtx);
    }
    void Abort() {
        pthread_mutex_lock(&mtx);
        aborted = true;
        pthread_cond_broadcast(&not_empty);
        pthread_cond_broadcast(&not_full);
        pthread_mutex_unlock(&mtx);
    }
};

struct SpillOutRing {
    static constexpr size_t kSlots = 16u;
    static constexpr size_t kChunk = 2u * 1024u * 1024u; // Evenly divides kSpillShardSize (512 MiB)

    struct Meta {
        uint32_t shard_idx = 0;
        size_t len = 0;
        bool shard_end = false;
    };

    std::vector<uint8_t> slab;
    Meta meta[kSlots]{};
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t not_empty = PTHREAD_COND_INITIALIZER;
    pthread_cond_t not_full = PTHREAD_COND_INITIALIZER;
    size_t head = 0;
    size_t tail = 0;
    size_t count = 0;
    bool eof = false;
    bool aborted = false;

    SpillOutRing() : slab(kSlots * kChunk) {
        InitPiMutex(&mtx);
        pthread_cond_init(&not_empty, nullptr);
        pthread_cond_init(&not_full, nullptr);
    }
    ~SpillOutRing() {
        pthread_cond_destroy(&not_full);
        pthread_cond_destroy(&not_empty);
        pthread_mutex_destroy(&mtx);
    }
    uint8_t* SlotPtr(size_t idx) { return slab.data() + idx * kChunk; }

    bool AcquireWrite(size_t& out_slot) {
        pthread_mutex_lock(&mtx);
        while (count == kSlots && !aborted) {
            pthread_cond_wait(&not_full, &mtx);
        }
        if (aborted) {
            pthread_mutex_unlock(&mtx);
            return false;
        }
        out_slot = tail;
        pthread_mutex_unlock(&mtx);
        return true;
    }
    void CommitWrite(uint32_t shard_idx, size_t len, bool shard_end) {
        pthread_mutex_lock(&mtx);
        meta[tail] = {shard_idx, len, shard_end};
        tail = (tail + 1u) % kSlots;
        ++count;
        pthread_cond_signal(&not_empty);
        pthread_mutex_unlock(&mtx);
    }
    void FinishWrite() {
        pthread_mutex_lock(&mtx);
        eof = true;
        pthread_cond_broadcast(&not_empty);
        pthread_mutex_unlock(&mtx);
    }
    bool AcquireRead(size_t& out_slot, Meta& out_meta) {
        pthread_mutex_lock(&mtx);
        while (count == 0u && !eof && !aborted) {
            pthread_cond_wait(&not_empty, &mtx);
        }
        if (aborted || count == 0u) {
            pthread_mutex_unlock(&mtx);
            return false;
        }
        out_slot = head;
        out_meta = meta[head];
        pthread_mutex_unlock(&mtx);
        return true;
    }
    void ReleaseRead() {
        pthread_mutex_lock(&mtx);
        head = (head + 1u) % kSlots;
        --count;
        pthread_cond_signal(&not_full);
        pthread_mutex_unlock(&mtx);
    }
    void Abort() {
        pthread_mutex_lock(&mtx);
        aborted = true;
        pthread_cond_broadcast(&not_empty);
        pthread_cond_broadcast(&not_full);
        pthread_mutex_unlock(&mtx);
    }
};

} // namespace

bool NupArchive::EnsureSpillEntry(uint32_t file_idx, const FileNode& fn, SpillEntry& out_entry,
                                  std::atomic<uint64_t>* shared_done_bytes) const {
    static_assert((kSpillShardSize % SpillOutRing::kChunk) == 0u);

    pthread_mutex_lock(&spill_mtx_);
    for (;;) {
        auto it = spills_.find(file_idx);
        if (it != spills_.end() && (!it->second.fds.empty() || it->second.zidx)) {
            out_entry = it->second;
            pthread_mutex_unlock(&spill_mtx_);
            if (shared_done_bytes) shared_done_bytes->fetch_add(fn.size, std::memory_order_relaxed);
            return true;
        }
        if (spilling_.find(file_idx) == spilling_.end()) {
            spilling_.insert(file_idx);
            break;
        }
        pthread_cond_wait(&spill_cv_, &spill_mtx_);
    }
    pthread_mutex_unlock(&spill_mtx_);

    auto release_claim = [&](bool ok_res, SpillEntry&& entry) -> bool {
        pthread_mutex_lock(&spill_mtx_);
        if (ok_res) {
            spills_[file_idx] = entry;
            out_entry = entry;
        }
        spilling_.erase(file_idx);
        pthread_cond_broadcast(&spill_cv_);
        pthread_mutex_unlock(&spill_mtx_);
        return ok_res;
    };

    ::mkdir(spill_dir_.c_str(), 0777);

    const uint32_t num_shards = static_cast<uint32_t>(
        std::max<uint64_t>(1ull, (fn.size + kSpillShardSize - 1ull) / kSpillShardSize));
    auto shard_expected_size = [&](uint32_t si) -> uint64_t {
        const uint64_t start = static_cast<uint64_t>(si) * kSpillShardSize;
        return std::min<uint64_t>(kSpillShardSize, fn.size - start);
    };
    auto format_shard_path = [&](uint32_t si, char* buf, size_t cap) {
        if (num_shards == 1u) {
            std::snprintf(buf, cap, "%s/nup_%016llX_%u_%llu.bin",
                          spill_dir_.c_str(),
                          static_cast<unsigned long long>(selected_.program_id),
                          file_idx, static_cast<unsigned long long>(fn.size));
        } else {
            std::snprintf(buf, cap, "%s/nup_%016llX_%u_%llu.s%02u",
                          spill_dir_.c_str(),
                          static_cast<unsigned long long>(selected_.program_id),
                          file_idx, static_cast<unsigned long long>(fn.size), si);
        }
    };

    const std::string fn_name(FileName(fn));

    // Fast reuse: check legacy single .bin file first if num_shards > 1, then all shards.
    if (num_shards > 1u) {
        char legacy_path[512];
        std::snprintf(legacy_path, sizeof(legacy_path), "%s/nup_%016llX_%u_%llu.bin",
                      spill_dir_.c_str(),
                      static_cast<unsigned long long>(selected_.program_id),
                      file_idx, static_cast<unsigned long long>(fn.size));
        struct stat st{};
        if (::stat(legacy_path, &st) == 0 && static_cast<uint64_t>(st.st_size) == fn.size) {
            const int rfd = ::open(legacy_path, O_RDONLY);
            if (rfd >= 0) {
                platform::Log("nup: reused cached large zstd member %s (%.1f MiB)",
                              fn_name.c_str(), static_cast<double>(fn.size) / (1024.0 * 1024.0));
                if (shared_done_bytes) shared_done_bytes->fetch_add(fn.size, std::memory_order_relaxed);
                return release_claim(true, SpillEntry{{rfd}, {std::string(legacy_path)}, nullptr, fn.size, fn.size});
            }
        }
    }

    auto try_open_all_shards = [&](SpillEntry& dst) -> bool {
        std::vector<int> fds;
        std::vector<std::string> paths;
        fds.reserve(num_shards);
        paths.reserve(num_shards);
        for (uint32_t si = 0; si < num_shards; ++si) {
            char spath[512];
            format_shard_path(si, spath, sizeof(spath));
            struct stat st{};
            if (::stat(spath, &st) != 0 || static_cast<uint64_t>(st.st_size) != shard_expected_size(si)) {
                for (int fd : fds) ::close(fd);
                return false;
            }
            const int rfd = ::open(spath, O_RDONLY);
            if (rfd < 0) {
                for (int fd : fds) ::close(fd);
                return false;
            }
            fds.push_back(rfd);
            paths.emplace_back(spath);
        }
        dst = SpillEntry{std::move(fds), std::move(paths), nullptr, fn.size, (num_shards == 1u) ? fn.size : kSpillShardSize};
        return true;
    };

    {
        SpillEntry reused{};
        if (try_open_all_shards(reused)) {
            platform::Log("nup: reused cached large zstd member %s (%.1f MiB, %u shard%s)",
                          fn_name.c_str(), static_cast<double>(fn.size) / (1024.0 * 1024.0),
                          num_shards, num_shards == 1u ? "" : "s");
            if (shared_done_bytes) shared_done_bytes->fetch_add(fn.size, std::memory_order_relaxed);
            return release_claim(true, std::move(reused));
        }
    }

    // Fast path for large (>= 32 MiB) zstd streams: compact seekable checkpoint index (.zidx).
    // Cuts SSD writes by 10x-25x (staying inside PS5's fast write burst and avoiding the ~2 MB/s
    // sustained write throttle) while decompressing/indexing at full Zen 2 CPU speed.
    char zidx_path[512]{};
    std::snprintf(zidx_path, sizeof(zidx_path), "%s/nup_%016llX_%u_%llu.zidx",
                  spill_dir_.c_str(),
                  static_cast<unsigned long long>(selected_.program_id),
                  file_idx, static_cast<unsigned long long>(fn.size));
    {
        auto zidx = std::make_shared<ZstdSeekIndex>();
        if (zidx->OpenExisting(zidx_path, fd_, fn.extent_offset, fn.extent_size, fn.size)) {
            platform::Log("nup: reused zidx %s (%.1f MiB, %zu checkpoints)",
                          fn_name.c_str(), static_cast<double>(fn.size) / (1024.0 * 1024.0),
                          zidx->CheckpointCount());
            if (shared_done_bytes) shared_done_bytes->fetch_add(fn.size, std::memory_order_relaxed);
            return release_claim(true, SpillEntry{{}, {}, std::move(zidx), fn.size, fn.size});
        }
        if (ZstdSeekIndex::ProbeIndexable(fd_, fn.extent_offset, fn.extent_size, fn.size)) {
            if (zidx->BuildAndOpen(zidx_path, fn_name.c_str(), fd_, fn.extent_offset,
                                   fn.extent_size, fn.size, shared_done_bytes)) {
                return release_claim(true, SpillEntry{{}, {}, std::move(zidx), fn.size, fn.size});
            }
        }
    }

    // Check which shards are already materialized on disk so resumed unpacks skip writing them
    // and fly through cached prefix shards in RAM at full zstd decode speed.
    std::vector<uint8_t> shard_cached(num_shards, 0u);
    uint32_t cached_shards = 0u;
    for (uint32_t si = 0; si < num_shards; ++si) {
        char spath[512];
        format_shard_path(si, spath, sizeof(spath));
        struct stat st{};
        if (::stat(spath, &st) == 0 && static_cast<uint64_t>(st.st_size) == shard_expected_size(si)) {
            shard_cached[si] = 1u;
            ++cached_shards;
        }
    }

    // Pipelined 3-stage buffered stream decompression:
    //   Reader thread (4 MiB pread + DONTNEED) -> Zstd decompressor -> Writer thread (2 MiB buffered
    //   write + 64 MiB periodic DONTNEED, NO O_DIRECT) so FreeBSD UFS2 write-behind clustering stays
    //   at full speed and never starves against concurrent buffered writers.
    const uint64_t t0 = platform::NowNs();

    ZSTD_DCtx* dctx = static_cast<ZSTD_DCtx*>(AcquireDctx());
    if (!dctx) {
        return release_claim(false, {});
    }

    SpillInRing in_ring;
    SpillOutRing out_ring;
    std::atomic<bool> io_failed{false};
    std::atomic<int> write_errno{0};

    platform::Log("nup: spill start %s (%.1f MiB, %u shard%s, cached=%u, mode=pipelined_buf)",
                  fn_name.c_str(), static_cast<double>(fn.size) / (1024.0 * 1024.0),
                  num_shards, num_shards == 1u ? "" : "s", cached_shards);

    struct ReaderArgs {
        const NupArchive* self;
        uint64_t extent_offset;
        uint64_t extent_size;
        SpillInRing* in_ring;
        SpillOutRing* out_ring;
        std::atomic<bool>* failed;
    } reader_args{this, fn.extent_offset, fn.extent_size, &in_ring, &out_ring, &io_failed};

    auto reader_entry = [](void* arg) -> void* {
        auto* a = static_cast<ReaderArgs*>(arg);
        uint64_t in_done = 0;
        while (in_done < a->extent_size && !a->failed->load(std::memory_order_relaxed)) {
            size_t slot = 0;
            if (!a->in_ring->AcquireWrite(slot)) break;
            const size_t take = static_cast<size_t>(
                std::min<uint64_t>(SpillInRing::kChunk, a->extent_size - in_done));
            const size_t got = a->self->PreadExact(
                a->self->fd_, a->extent_offset + in_done, a->in_ring->SlotPtr(slot), take);
            if (got != take) {
                a->failed->store(true, std::memory_order_release);
                a->in_ring->Abort();
                a->out_ring->Abort();
                return nullptr;
            }
#if defined(POSIX_FADV_DONTNEED) && defined(MARIACHII_HOST_BUILD)
            (void)::posix_fadvise(a->self->fd_, static_cast<off_t>(a->extent_offset + in_done),
                                  static_cast<off_t>(take), POSIX_FADV_DONTNEED);
#endif
            in_done += take;
            a->in_ring->CommitWrite(take);
        }
        a->in_ring->FinishWrite();
        return nullptr;
    };

    struct WriterArgs {
        const NupArchive* self;
        uint32_t file_idx;
        uint64_t file_size;
        uint32_t num_shards;
        const std::string* fn_name;
        uint64_t t0;
        SpillInRing* in_ring;
        SpillOutRing* out_ring;
        std::atomic<bool>* failed;
        std::atomic<int>* write_errno;
        std::atomic<uint64_t>* shared_done_bytes;
    } writer_args{this, file_idx, fn.size, num_shards, &fn_name, t0,
                  &in_ring, &out_ring, &io_failed, &write_errno, shared_done_bytes};

    auto writer_entry = [](void* arg) -> void* {
        auto* a = static_cast<WriterArgs*>(arg);
        int wfd = -1;
        uint32_t open_shard = UINT32_MAX;
        uint64_t shard_written = 0;
#if defined(POSIX_FADV_DONTNEED) && defined(MARIACHII_HOST_BUILD)
        uint64_t shard_adv_pos = 0;
        constexpr uint64_t kAdvInterval = 64ull * 1024ull * 1024ull;
#endif
        uint64_t shard_t0 = platform::NowNs();
        char cur_final_path[512]{};
        char cur_part_path[540]{};

        auto format_path = [&](uint32_t si, char* buf, size_t cap) {
            if (a->num_shards == 1u) {
                std::snprintf(buf, cap, "%s/nup_%016llX_%u_%llu.bin",
                              a->self->spill_dir_.c_str(),
                              static_cast<unsigned long long>(a->self->selected_.program_id),
                              a->file_idx, static_cast<unsigned long long>(a->file_size));
            } else {
                std::snprintf(buf, cap, "%s/nup_%016llX_%u_%llu.s%02u",
                              a->self->spill_dir_.c_str(),
                              static_cast<unsigned long long>(a->self->selected_.program_id),
                              a->file_idx, static_cast<unsigned long long>(a->file_size), si);
            }
        };

        auto fail_writer = [&](int err) {
            a->write_errno->store(err, std::memory_order_relaxed);
            a->failed->store(true, std::memory_order_release);
            if (wfd >= 0) {
                ::close(wfd);
                wfd = -1;
                ::unlink(cur_part_path);
            }
            a->out_ring->Abort();
            a->in_ring->Abort();
        };

        size_t slot = 0;
        SpillOutRing::Meta meta{};
        while (a->out_ring->AcquireRead(slot, meta)) {
            if (meta.shard_idx != open_shard) {
                open_shard = meta.shard_idx;
                shard_written = 0;
#if defined(POSIX_FADV_DONTNEED) && defined(MARIACHII_HOST_BUILD)
                shard_adv_pos = 0;
#endif
                shard_t0 = platform::NowNs();
                format_path(open_shard, cur_final_path, sizeof(cur_final_path));
                std::snprintf(cur_part_path, sizeof(cur_part_path), "%s.part", cur_final_path);
                wfd = ::open(cur_part_path, O_WRONLY | O_CREAT | O_TRUNC, 0666);
                if (wfd < 0) {
                    const int err = errno;
                    platform::Log("nup: FAIL | spill open(%s) errno=%d", cur_part_path, err);
                    a->out_ring->ReleaseRead();
                    fail_writer(err);
                    return nullptr;
                }
            }

            const uint8_t* ptr = a->out_ring->SlotPtr(slot);
            size_t wr = 0;
            while (wr < meta.len) {
                const ssize_t w = ::write(wfd, ptr + wr, meta.len - wr);
                if (w > 0) {
                    wr += static_cast<size_t>(w);
                } else if (w < 0 && errno == EINTR) {
                    continue;
                } else {
                    const int err = errno;
                    a->out_ring->ReleaseRead();
                    fail_writer(err);
                    return nullptr;
                }
            }
            shard_written += meta.len;
            a->out_ring->ReleaseRead();

            if (a->shared_done_bytes) {
                a->shared_done_bytes->fetch_add(meta.len, std::memory_order_relaxed);
            }

#if defined(POSIX_FADV_DONTNEED) && defined(MARIACHII_HOST_BUILD)
            if (shard_written - shard_adv_pos >= kAdvInterval) {
                (void)::posix_fadvise(wfd, static_cast<off_t>(shard_adv_pos),
                                      static_cast<off_t>(shard_written - shard_adv_pos),
                                      POSIX_FADV_DONTNEED);
                shard_adv_pos = shard_written;
            }
#endif

            if (meta.shard_end) {
#if defined(POSIX_FADV_DONTNEED) && defined(MARIACHII_HOST_BUILD)
                if (shard_written > shard_adv_pos) {
                    (void)::posix_fadvise(wfd, static_cast<off_t>(shard_adv_pos),
                                          static_cast<off_t>(shard_written - shard_adv_pos),
                                          POSIX_FADV_DONTNEED);
                }
#endif
                ::close(wfd);
                wfd = -1;
                if (::rename(cur_part_path, cur_final_path) != 0) {
                    const int err = errno;
                    ::unlink(cur_part_path);
                    fail_writer(err);
                    return nullptr;
                }
                const uint64_t now = platform::NowNs();
                const uint64_t shard_end_byte =
                    static_cast<uint64_t>(open_shard) * kSpillShardSize + shard_written;
                const double ssec = static_cast<double>(now - shard_t0) / 1e9;
                const double smibs = (ssec > 0.005)
                                         ? (static_cast<double>(shard_written) / (1024.0 * 1024.0)) / ssec
                                         : 0.0;
                const double csec = static_cast<double>(now - a->t0) / 1e9;
                const double cmibs = (csec > 0.005)
                                         ? (static_cast<double>(shard_end_byte) / (1024.0 * 1024.0)) / csec
                                         : 0.0;
                platform::Log("nup: shard %s [%u/%u] %.1f/%.1f MiB (shard=%.1f MiB/s avg=%.1f MiB/s)",
                              a->fn_name->c_str(), open_shard + 1u, a->num_shards,
                              static_cast<double>(shard_end_byte) / (1024.0 * 1024.0),
                              static_cast<double>(a->file_size) / (1024.0 * 1024.0),
                              smibs, cmibs);
                open_shard = UINT32_MAX;
            }
        }

        if (wfd >= 0) {
            ::close(wfd);
            wfd = -1;
            ::unlink(cur_part_path);
        }
        return nullptr;
    };

    pthread_t reader_tid{};
    pthread_t writer_tid{};
    const bool reader_started = (pthread_create(&reader_tid, nullptr, reader_entry, &reader_args) == 0);
    const bool writer_started = reader_started &&
                                (pthread_create(&writer_tid, nullptr, writer_entry, &writer_args) == 0);
    if (!reader_started || !writer_started) {
        io_failed.store(true, std::memory_order_release);
        in_ring.Abort();
        out_ring.Abort();
        if (reader_started) pthread_join(reader_tid, nullptr);
        if (writer_started) pthread_join(writer_tid, nullptr);
        ReleaseDctx(dctx);
        return release_claim(false, {});
    }

    // Stage 2: Decompress directly into OutRing slots (or skip_buf for already-cached prefix shards).
    std::vector<uint8_t> skip_buf;
    if (cached_shards > 0u) skip_buf.resize(SpillOutRing::kChunk);

    uint64_t out_done = 0;
    size_t last_res = 1;
    bool ok = true;

    bool have_out_slot = false;
    size_t cur_out_slot = 0;
    uint32_t cur_shard = 0;
    bool cur_skip = (shard_cached[0] != 0u);
    size_t cur_chunk_cap = static_cast<size_t>(std::min<uint64_t>(SpillOutRing::kChunk, fn.size));
    size_t cur_chunk_pos = 0;

    auto ensure_out_buf = [&]() -> uint8_t* {
        if (cur_skip) return skip_buf.data();
        if (!have_out_slot) {
            if (!out_ring.AcquireWrite(cur_out_slot)) return nullptr;
            have_out_slot = true;
        }
        return out_ring.SlotPtr(cur_out_slot);
    };

    auto commit_chunk = [&]() {
        const uint64_t chunk_end = out_done + cur_chunk_pos;
        const uint64_t shard_end_byte =
            static_cast<uint64_t>(cur_shard) * kSpillShardSize + shard_expected_size(cur_shard);
        const bool is_shard_end = (chunk_end == shard_end_byte);
        if (cur_skip) {
            if (shared_done_bytes) {
                shared_done_bytes->fetch_add(cur_chunk_pos, std::memory_order_relaxed);
            }
            if (is_shard_end) {
                platform::Log("nup: shard %s [%u/%u] %.1f/%.1f MiB (cached)",
                              fn_name.c_str(), cur_shard + 1u, num_shards,
                              static_cast<double>(chunk_end) / (1024.0 * 1024.0),
                              static_cast<double>(fn.size) / (1024.0 * 1024.0));
            }
        } else {
            out_ring.CommitWrite(cur_shard, cur_chunk_pos, is_shard_end);
            have_out_slot = false;
        }
        out_done = chunk_end;
        cur_chunk_pos = 0;
        if (out_done < fn.size) {
            cur_shard = static_cast<uint32_t>(out_done / kSpillShardSize);
            cur_skip = (shard_cached[cur_shard] != 0u);
            const uint64_t rem_in_shard =
                (static_cast<uint64_t>(cur_shard) * kSpillShardSize + shard_expected_size(cur_shard)) - out_done;
            cur_chunk_cap = static_cast<size_t>(std::min<uint64_t>(SpillOutRing::kChunk, rem_in_shard));
        }
    };

    size_t in_slot = 0;
    size_t in_len = 0;
    while (ok && !io_failed.load(std::memory_order_acquire) && in_ring.AcquireRead(in_slot, in_len)) {
        ZSTD_inBuffer zin{in_ring.SlotPtr(in_slot), in_len, 0};
        while (zin.pos < zin.size && ok) {
            if (out_done >= fn.size) {
                // Consume any trailing frame checksum/epilogue bytes cleanly.
                uint8_t dummy[16]{};
                ZSTD_outBuffer zout{dummy, sizeof(dummy), 0};
                const size_t before_in = zin.pos;
                last_res = ZSTD_decompressStream(dctx, &zout, &zin);
                if (ZSTD_isError(last_res) || zout.pos != 0u || zin.pos == before_in) {
                    ok = false;
                    break;
                }
                continue;
            }
            uint8_t* dst = ensure_out_buf();
            if (!dst) {
                ok = false;
                break;
            }
            ZSTD_outBuffer zout{dst, cur_chunk_cap, cur_chunk_pos};
            const size_t before_in = zin.pos;
            const size_t before_out = zout.pos;
            last_res = ZSTD_decompressStream(dctx, &zout, &zin);
            if (ZSTD_isError(last_res)) {
                platform::Log("nup: spill zstd err on %s: %s", fn_name.c_str(), ZSTD_getErrorName(last_res));
                ok = false;
                break;
            }
            cur_chunk_pos = zout.pos;
            if (cur_chunk_pos == cur_chunk_cap) {
                commit_chunk();
            } else if (zin.pos == before_in && cur_chunk_pos == before_out) {
                ok = false;
                break;
            }
        }
        in_ring.ReleaseRead();
    }
    if (ok && cur_chunk_pos > 0u) {
        commit_chunk();
    }

    if (!ok || io_failed.load(std::memory_order_acquire) || out_done != fn.size || last_res != 0u) {
        io_failed.store(true, std::memory_order_release);
        in_ring.Abort();
        out_ring.Abort();
    } else {
        out_ring.FinishWrite();
    }

    pthread_join(reader_tid, nullptr);
    pthread_join(writer_tid, nullptr);
    ReleaseDctx(dctx);

    if (!ok || io_failed.load(std::memory_order_acquire) || out_done != fn.size || last_res != 0u) {
        platform::Log("nup: FAIL | spill decode %s got=%llu exp=%llu errno=%d",
                      fn_name.c_str(), static_cast<unsigned long long>(out_done),
                      static_cast<unsigned long long>(fn.size), write_errno.load(std::memory_order_relaxed));
        return release_claim(false, {});
    }

    SpillEntry entry{};
    const bool opened = try_open_all_shards(entry);
    const double ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
    platform::Log("nup: cached large zstd member %s (%.1f MiB, %u shard%s) to SSD in %.1f ms (%.1f MiB/s)",
                  fn_name.c_str(), static_cast<double>(fn.size) / (1024.0 * 1024.0),
                  num_shards, num_shards == 1u ? "" : "s", ms,
                  (ms > 0.1) ? (static_cast<double>(fn.size) / (1024.0 * 1024.0)) / (ms / 1000.0) : 0.0);
    return release_claim(opened, std::move(entry));
}

bool NupArchive::PrewarmLargeZstd(SpillProgressFn cb, void* cb_user) const {
    if (!IsOpen()) return true;
    const uint32_t ndir_cnt = static_cast<uint32_t>(dirs_.size());
    std::vector<uint32_t> active_files;
    std::unordered_set<uint32_t> seen_files;

    auto collect_merged = [&](auto&& self, const std::vector<uint32_t>& layer_dirs) -> void {
        std::map<std::string_view, uint32_t> file_map;
        std::map<std::string_view, std::vector<uint32_t>> sub_map;
        for (uint32_t d : layer_dirs) {
            if (d == kNoDir || d >= ndir_cnt) continue;
            const auto& dn = dirs_[d];
            for (uint32_t i = 0; i < dn.child_count; ++i) {
                const uint32_t c = children_[dn.first_child + i];
                if (c >= ndir_cnt) {
                    const uint32_t fidx = c - ndir_cnt;
                    if (fidx < files_.size()) file_map[FileName(files_[fidx])] = fidx;
                } else {
                    sub_map[DirName(dirs_[c])].push_back(c);
                }
            }
        }
        for (const auto& kv : file_map) {
            if (seen_files.insert(kv.second).second) active_files.push_back(kv.second);
        }
        for (const auto& kv : sub_map) {
            self(self, kv.second);
        }
    };

    if (!selected_.romfs_layers.empty()) {
        collect_merged(collect_merged, selected_.romfs_layers);
    }
    for (const auto& pkg : packages_) {
        if (pkg.kind == kPkgAddon && pkg.romfs_dir != kNoDir) {
            collect_merged(collect_merged, {pkg.romfs_dir});
        }
    }

    // Pre-warm all large non-seekable zstd archives (> kSpillThreshold) in parallel at boot
    // so active loading/gameplay never stalls on synchronous on-demand .zidx builds or
    // /data write+rename stalls.
    std::vector<uint32_t> pending;
    uint64_t total_bytes = 0;
    for (uint32_t fidx : active_files) {
        const FileNode& fn = files_[fidx];
        if (fn.codec != kCodecZstd || fn.size <= kPrewarmThreshold) continue;

        char zidx_path[512]{};
        std::snprintf(zidx_path, sizeof(zidx_path), "%s/nup_%016llX_%u_%llu.zidx",
                      spill_dir_.c_str(),
                      static_cast<unsigned long long>(selected_.program_id),
                      fidx, static_cast<unsigned long long>(fn.size));
        struct stat zst{};
        if (::stat(zidx_path, &zst) == 0 && zst.st_size >= 64) {
            SpillEntry dummy{};
            if (EnsureSpillEntry(fidx, fn, dummy)) continue;
        }

        const uint32_t num_shards = static_cast<uint32_t>(
            std::max<uint64_t>(1ull, (fn.size + kSpillShardSize - 1ull) / kSpillShardSize));
        bool all_shards_cached = true;
        for (uint32_t si = 0; si < num_shards; ++si) {
            char spath[512];
            if (num_shards == 1u) {
                std::snprintf(spath, sizeof(spath), "%s/nup_%016llX_%u_%llu.bin",
                              spill_dir_.c_str(),
                              static_cast<unsigned long long>(selected_.program_id),
                              fidx, static_cast<unsigned long long>(fn.size));
            } else {
                std::snprintf(spath, sizeof(spath), "%s/nup_%016llX_%u_%llu.s%02u",
                              spill_dir_.c_str(),
                              static_cast<unsigned long long>(selected_.program_id),
                              fidx, static_cast<unsigned long long>(fn.size), si);
            }
            const uint64_t start = static_cast<uint64_t>(si) * kSpillShardSize;
            const uint64_t exp_sz = std::min<uint64_t>(kSpillShardSize, fn.size - start);
            struct stat st{};
            if (::stat(spath, &st) != 0 || static_cast<uint64_t>(st.st_size) != exp_sz) {
                all_shards_cached = false;
                break;
            }
        }
        if (all_shards_cached) {
            SpillEntry dummy{};
            (void)EnsureSpillEntry(fidx, fn, dummy);
            continue;
        }
        pending.push_back(fidx);
        total_bytes += fn.size;
    }

    if (pending.empty() || total_bytes == 0) return true;

    // Start largest archives first so concurrent file workers overlap maximally.
    std::sort(pending.begin(), pending.end(), [&](uint32_t a, uint32_t b) {
        return files_[a].size > files_[b].size;
    });

    ::mkdir(spill_dir_.c_str(), 0777);
    const size_t num_workers = std::min<size_t>(3u, pending.size());
    struct statvfs vfs{};
    if (::statvfs(spill_dir_.c_str(), &vfs) == 0) {
        const double free_gib = static_cast<double>(vfs.f_bavail) * static_cast<double>(vfs.f_frsize) /
                                (1024.0 * 1024.0 * 1024.0);
        const double total_gib = static_cast<double>(vfs.f_blocks) * static_cast<double>(vfs.f_frsize) /
                                 (1024.0 * 1024.0 * 1024.0);
        platform::Log("nup: pre-warming %zu large zstd RomFS archive(s) (%.1f MiB total, %zu worker%s) | %s free=%.2f/%.2f GiB",
                      pending.size(), static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                      num_workers, num_workers == 1u ? "" : "s",
                      spill_dir_.c_str(), free_gib, total_gib);
    } else {
        platform::Log("nup: pre-warming %zu large zstd RomFS archive(s) (%.1f MiB total, %zu worker%s) to SSD cache",
                      pending.size(), static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                      num_workers, num_workers == 1u ? "" : "s");
    }

    if (!cb && num_workers == 1u) {
        SpillEntry entry{};
        return EnsureSpillEntry(pending[0], files_[pending[0]], entry);
    }

    struct PrewarmCtx {
        const NupArchive* self;
        const std::vector<uint32_t>* pending;
        std::atomic<size_t> next_idx{0};
        std::atomic<uint64_t> done_bytes{0};
        std::atomic<size_t> active_workers{0};
        std::atomic<bool> all_ok{true};
    } ctx{this, &pending};
    ctx.active_workers.store(num_workers, std::memory_order_release);

    auto worker_fn = [](void* arg) -> void* {
        auto* c = static_cast<PrewarmCtx*>(arg);
        for (;;) {
            if (!c->all_ok.load(std::memory_order_acquire)) break;
            const size_t idx = c->next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= c->pending->size()) break;
            const uint32_t fidx = (*c->pending)[idx];
            const FileNode& fn = c->self->files_[fidx];
            SpillEntry entry{};
            if (!c->self->EnsureSpillEntry(fidx, fn, entry, &c->done_bytes)) {
                c->all_ok.store(false, std::memory_order_release);
                break;
            }
        }
        c->active_workers.fetch_sub(1u, std::memory_order_release);
        return nullptr;
    };

    std::vector<pthread_t> tids;
    tids.reserve(num_workers);
    for (size_t i = 0; i < num_workers; ++i) {
        pthread_t tid{};
        if (pthread_create(&tid, nullptr, worker_fn, &ctx) == 0) {
            tids.push_back(tid);
        } else {
            ctx.active_workers.fetch_sub(1u, std::memory_order_release);
            ctx.all_ok.store(false, std::memory_order_release);
        }
    }

    // Drive smooth ~30 Hz UI progress on the main thread with zero GPU/VSync blocking on I/O workers,
    // computing live instantaneous throughput over a 2.5-second sliding window.
    const uint64_t t_all = platform::NowNs();
    const std::string primary_name(FileName(files_[pending[0]]));
    if (cb) {
        struct RateSample {
            uint64_t ns = 0;
            uint64_t bytes = 0;
        };
        constexpr size_t kHistCap = 128u;
        RateSample hist[kHistCap]{};
        size_t hist_count = 0;
        hist[hist_count++] = {t_all, 0ull};

        cb(cb_user, 0ull, total_bytes, 0.0, primary_name.c_str());
        while (ctx.active_workers.load(std::memory_order_acquire) > 0u) {
            ::usleep(33000);
            const uint64_t now = platform::NowNs();
            const uint64_t cur = std::min<uint64_t>(ctx.done_bytes.load(std::memory_order_relaxed), total_bytes);
            hist[hist_count % kHistCap] = {now, cur};
            ++hist_count;

            // Find oldest sample within the last 2.5 seconds for responsive live MB/s.
            constexpr uint64_t kWinNs = 2'500'000'000ull;
            const size_t avail = std::min<size_t>(hist_count, kHistCap);
            const size_t oldest = (hist_count > kHistCap) ? (hist_count - kHistCap) : 0u;
            RateSample ref = hist[oldest % kHistCap];
            for (size_t k = 0; k < avail; ++k) {
                const RateSample& s = hist[(oldest + k) % kHistCap];
                if (now >= s.ns && now - s.ns <= kWinNs) {
                    ref = s;
                    break;
                }
            }
            const double dt = static_cast<double>(now - ref.ns) / 1e9;
            const double rate = (dt > 0.10 && cur >= ref.bytes)
                                    ? (static_cast<double>(cur - ref.bytes) / (1024.0 * 1024.0)) / dt
                                    : 0.0;
            cb(cb_user, cur, total_bytes, rate, primary_name.c_str());
        }
    }

    for (pthread_t tid : tids) {
        pthread_join(tid, nullptr);
    }

    const bool ok = ctx.all_ok.load(std::memory_order_acquire);
    if (cb && ok) {
        const double total_sec = static_cast<double>(platform::NowNs() - t_all) / 1e9;
        const double avg_rate = (total_sec > 0.05)
                                    ? (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) / total_sec
                                    : 0.0;
        cb(cb_user, total_bytes, total_bytes, avg_rate, primary_name.c_str());
    }
    return ok;
}

size_t NupArchive::ReadFileRange(uint32_t file_idx, uint64_t offset, uint8_t* dst, size_t size) const {
    if (fd_ < 0 || !dst || size == 0 || file_idx >= files_.size()) return 0;
    const FileNode& fn = files_[file_idx];
    if (offset >= fn.size) return 0;
    const size_t take = static_cast<size_t>(std::min<uint64_t>(size, fn.size - offset));

    // Fast path (78%+ of files): lock-free pread directly from the open NUP file!
    if (fn.codec == kCodecRaw) {
        return PreadExact(fd_, fn.extent_offset + offset, dst, take);
    }
    // Seekable LZ4B blocks: O(1) random access directly from NUP with zero SSD spilling!
    if (fn.codec == kCodecLz4Block) {
        return ReadLz4BlockRange(file_idx, fn, offset, dst, take);
    }

    // Large zstd member (> 24 MiB): stream small prefix reads (<= 1 MiB, e.g. archive TOC scans at
    // boot) directly in memory and cache the decoded prefix in a bounded 8 MiB LRU so repeated
    // header/TOC reads never re-decompress from offset 0 or spill 100+ MiB archives to SSD!
    if (fn.size > kSpillThreshold) {
        constexpr uint64_t kMaxPrefixStream = 1024ull * 1024ull;
        if (offset + take <= kMaxPrefixStream) {
            SpillEntry existing{};
            pthread_mutex_lock(&spill_mtx_);
            auto sit = spills_.find(file_idx);
            if (sit != spills_.end() && (!sit->second.fds.empty() || sit->second.zidx)) existing = sit->second;
            pthread_mutex_unlock(&spill_mtx_);
            if (!existing.fds.empty() || existing.zidx) {
                return ReadFromSpill(existing, offset, dst, take);
            }
            const size_t need = static_cast<size_t>(offset + take);
            std::shared_ptr<const std::vector<uint8_t>> pfx_cached;
            pthread_mutex_lock(&cache_mtx_);
            for (;;) {
                if (auto pit = prefix_map_.find(file_idx); pit != prefix_map_.end()) {
                    if (pit->second->data && pit->second->data->size() >= need) {
                        prefix_lru_.splice(prefix_lru_.begin(), prefix_lru_, pit->second);
                        pfx_cached = pit->second->data;
                        break;
                    }
                }
                if (inflight_prefix_.find(file_idx) == inflight_prefix_.end()) {
                    inflight_prefix_.insert(file_idx);
                    break;
                }
                singleflight_waits_.fetch_add(1u, std::memory_order_relaxed);
                pthread_cond_wait(&cache_cv_, &cache_mtx_);
            }
            pthread_mutex_unlock(&cache_mtx_);
            if (pfx_cached) {
                std::memcpy(dst, pfx_cached->data() + offset, take);
                return take;
            }
            // Round prefix up to 256 KiB (capped at kMaxPrefixStream and fn.size) to absorb
            // sequential header/TOC reads in a single decompression pass.
            const size_t cache_need = static_cast<size_t>(std::min<uint64_t>(
                std::min<uint64_t>(kMaxPrefixStream, fn.size),
                std::max<uint64_t>(need, 256ull * 1024ull)));
            ZSTD_DCtx* dctx = static_cast<ZSTD_DCtx*>(AcquireDctx());
            bool pfx_ok = false;
            std::shared_ptr<std::vector<uint8_t>> out_buf;
            size_t out_pos = 0;
            if (dctx) {
                out_buf = std::make_shared<std::vector<uint8_t>>(cache_need);
                std::vector<uint8_t> in_buf(128u * 1024u);
                uint64_t in_done = 0;
                bool ok = true;
                while (out_pos < cache_need && in_done < fn.extent_size && ok) {
                    const size_t rtake = static_cast<size_t>(
                        std::min<uint64_t>(in_buf.size(), fn.extent_size - in_done));
                    if (PreadExact(fd_, fn.extent_offset + in_done, in_buf.data(), rtake) != rtake) {
                        ok = false;
                        break;
                    }
                    in_done += rtake;
                    ZSTD_inBuffer zin{in_buf.data(), rtake, 0};
                    while (zin.pos < zin.size && out_pos < cache_need) {
                        ZSTD_outBuffer zout{out_buf->data(), cache_need, out_pos};
                        const size_t prev_in = zin.pos;
                        const size_t prev_out = zout.pos;
                        const size_t zr = ZSTD_decompressStream(dctx, &zout, &zin);
                        if (ZSTD_isError(zr)) {
                            ok = false;
                            break;
                        }
                        out_pos = zout.pos;
                        if (zin.pos == prev_in && zout.pos == prev_out) {
                            ok = false;
                            break;
                        }
                    }
                }
                ReleaseDctx(dctx);
                pfx_ok = ok && out_pos >= need;
                if (pfx_ok) {
                    out_buf->resize(out_pos);
                }
            }
            pthread_mutex_lock(&cache_mtx_);
            if (pfx_ok) {
                if (auto pit = prefix_map_.find(file_idx); pit != prefix_map_.end()) {
                    if (!pit->second->data || pit->second->data->size() < out_buf->size()) {
                        prefix_bytes_ -= pit->second->data ? pit->second->data->size() : 0u;
                        prefix_lru_.erase(pit->second);
                        prefix_map_.erase(pit);
                    }
                }
                if (prefix_map_.find(file_idx) == prefix_map_.end()) {
                    const size_t sz = out_buf->size();
                    while (prefix_bytes_ + sz > kPrefixCacheCap && !prefix_lru_.empty()) {
                        prefix_bytes_ -= prefix_lru_.back().data->size();
                        prefix_map_.erase(prefix_lru_.back().file_idx);
                        prefix_lru_.pop_back();
                    }
                    prefix_lru_.push_front({file_idx, out_buf});
                    prefix_map_[file_idx] = prefix_lru_.begin();
                    prefix_bytes_ += sz;
                }
            }
            inflight_prefix_.erase(file_idx);
            pthread_cond_broadcast(&cache_cv_);
            pthread_mutex_unlock(&cache_mtx_);
            if (pfx_ok) {
                std::memcpy(dst, out_buf->data() + offset, take);
                return take;
            }
        }
        SpillEntry entry{};
        if (!EnsureSpillEntry(file_idx, fn, entry)) return 0;
        return ReadFromSpill(entry, offset, dst, take);
    }

    // Small/medium zstd member (<= 24 MiB): 96 MiB LRU cache with singleflight dedup
    // so concurrent readers share a single decompression pass (decompress outside lock).
    std::shared_ptr<const std::vector<uint8_t>> cached;
    pthread_mutex_lock(&cache_mtx_);
    for (;;) {
        auto it = lru_map_.find(file_idx);
        if (it != lru_map_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            cached = it->second->data;
            break;
        }
        if (inflight_full_.find(file_idx) == inflight_full_.end()) {
            inflight_full_.insert(file_idx);
            break;
        }
        singleflight_waits_.fetch_add(1u, std::memory_order_relaxed);
        pthread_cond_wait(&cache_cv_, &cache_mtx_);
    }
    pthread_mutex_unlock(&cache_mtx_);

    if (!cached) {
        auto decoded = std::make_shared<std::vector<uint8_t>>();
        const bool ok = DecompressZstdToVector(fn, *decoded);

        pthread_mutex_lock(&cache_mtx_);
        if (ok) {
            cached = decoded;
            auto it2 = lru_map_.find(file_idx);
            if (it2 != lru_map_.end()) {
                lru_.splice(lru_.begin(), lru_, it2->second);
                cached = it2->second->data;
            } else {
                const size_t sz = decoded->size();
                while (lru_bytes_ + sz > kRamCacheCap && !lru_.empty()) {
                    lru_bytes_ -= lru_.back().data->size();
                    lru_map_.erase(lru_.back().file_idx);
                    lru_.pop_back();
                }
                lru_.push_front({file_idx, decoded});
                lru_map_[file_idx] = lru_.begin();
                lru_bytes_ += sz;
            }
        }
        inflight_full_.erase(file_idx);
        pthread_cond_broadcast(&cache_cv_);
        pthread_mutex_unlock(&cache_mtx_);

        if (!ok) return 0;
    }

    std::memcpy(dst, cached->data() + offset, take);
    return take;
}

bool NupArchive::LookupRawFileBacking(uint32_t file_idx, uint64_t offset, size_t len,
                                      int* out_fd, uint64_t* out_file_off,
                                      const char** out_path) const {
    if (fd_ < 0 || !out_fd || !out_file_off || len == 0 || file_idx >= files_.size()) return false;
    const FileNode& fn = files_[file_idx];
    if (offset > fn.size || len > fn.size - offset) return false;
    if (fn.codec == kCodecRaw) {
        *out_fd = fd_;
        *out_file_off = fn.extent_offset + offset;
        if (out_path) *out_path = archive_path_.c_str();
        return true;
    }
    if (fn.codec != kCodecZstd) {
        return false;
    }
    if (fn.size > kSpillThreshold) {
        pthread_mutex_lock(&spill_mtx_);
        auto sit = spills_.find(file_idx);
        bool ok = false;
        if (sit != spills_.end() && !sit->second.fds.empty() && sit->second.shard_size > 0) {
            const uint64_t sh = offset / sit->second.shard_size;
            const uint64_t off_in = offset % sit->second.shard_size;
            if (sh < sit->second.fds.size() && sit->second.fds[sh] >= 0 &&
                len <= sit->second.shard_size - off_in) {
                *out_fd = sit->second.fds[sh];
                *out_file_off = off_in;
                if (out_path) {
                    *out_path = (sh < sit->second.paths.size()) ? sit->second.paths[sh].c_str() : nullptr;
                }
                ok = true;
            }
        }
        pthread_mutex_unlock(&spill_mtx_);
        return ok;
    }
    return false;
}

int NupArchive::HasZstdMagic(uint32_t file_idx, void* reusable_dctx) const {
    if (fd_ < 0 || file_idx >= files_.size()) return -1;
    const FileNode& fn = files_[file_idx];
    if (fn.size < 4u) return 0;
    static constexpr uint8_t kZstdMagic[4] = {0x28u, 0xB5u, 0x2Fu, 0xFDu};
    uint8_t head[4]{};
    if (fn.codec == kCodecRaw) {
        if (PreadExact(fd_, fn.extent_offset, head, 4u) != 4u) return -1;
        return (std::memcmp(head, kZstdMagic, 4u) == 0) ? 1 : 0;
    }
    if (fn.codec == kCodecLz4Block) {
        if (ReadLz4BlockRange(file_idx, fn, 0ull, head, 4u) != 4u) return -1;
        return (std::memcmp(head, kZstdMagic, 4u) == 0) ? 1 : 0;
    }
    // First block decodes the first 4 bytes (at most 128 KiB + headers).
    const size_t comp_sz = static_cast<size_t>(std::min<uint64_t>(fn.extent_size, 132u * 1024u));
    std::vector<uint8_t> comp(comp_sz);
    if (PreadExact(fd_, fn.extent_offset, comp.data(), comp_sz) != comp_sz) return -1;
    ZSTD_DCtx* dctx = reusable_dctx ? static_cast<ZSTD_DCtx*>(reusable_dctx)
                                    : static_cast<ZSTD_DCtx*>(AcquireDctx());
    if (!dctx) return -1;
    if (reusable_dctx) {
        ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only);
        ZSTD_DCtx_setParameter(dctx, ZSTD_d_windowLogMax, 30);
    }
    ZSTD_inBuffer zin{comp.data(), comp.size(), 0};
    ZSTD_outBuffer zout{head, 4u, 0};
    bool ok = true;
    while (zout.pos < zout.size && zin.pos < zin.size) {
        const size_t prev_in = zin.pos;
        const size_t prev_out = zout.pos;
        const size_t r = ZSTD_decompressStream(dctx, &zout, &zin);
        if (ZSTD_isError(r) || (zin.pos == prev_in && zout.pos == prev_out)) {
            ok = false;
            break;
        }
    }
    if (!reusable_dctx) ReleaseDctx(dctx);
    if (!ok || zout.pos < 4u) return -1;
    return (std::memcmp(head, kZstdMagic, 4u) == 0) ? 1 : 0;
}

} // namespace mariachii::loader
