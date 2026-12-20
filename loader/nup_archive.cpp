#include "loader/nup_archive.h"

#include "loader/control_titles.h"
#include "loader/display_images.h"
#include "loader/npdm.h"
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

NupArchive::~NupArchive() {
    Close();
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
    uint32_t languages_revision = 0;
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
                    if (want_kind != kPkgAddon && pr.version >= languages_revision) {
                        if (const uint32_t mask = ControlTitles::SupportedLanguages(payload, tlv_sz)) {
                            out.supported_languages = mask;
                            languages_revision = pr.version;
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
    lru_.clear();
    lru_map_.clear();
    lru_bytes_ = 0;
    pthread_mutex_unlock(&cache_mtx_);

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

    InitPiMutex(&cache_mtx_);
    InitPiMutex(&spill_mtx_);

#ifdef MARIACHII_HOST_BUILD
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
    size_t raw_cnt = 0, zstd_cnt = 0;
    for (uint64_t i = 0; i < th.file_count; ++i) {
        NupFileRecord r{};
        std::memcpy(&r, base + pos, sizeof(r));
        pos += kFileRecordSize;
        if (r.codec > kCodecZstd || r.codec_flags != 0 ||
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
            else ++zstd_cnt;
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
    platform::Log("nup: opened %s in %.1f ms | program=%016llX pkgs=%zu dirs=%zu files=%zu (raw=%zu zstd=%zu) standalone=%d",
                  path, ms, static_cast<unsigned long long>(selected_.program_id),
                  packages_.size(), dirs_.size(), files_.size(), raw_cnt, zstd_cnt,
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

    ZSTD_DCtx* dctx = ZSTD_createDCtx();
    if (!dctx) return false;
    ZSTD_DCtx_setParameter(dctx, ZSTD_d_windowLogMax, 30);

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
    ZSTD_freeDCtx(dctx);
    if (!ok || out_pos != fn.size || last_res != 0) {
        out.clear();
        return false;
    }
    return true;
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
    return DecompressZstdToVector(fn, out);
}

size_t NupArchive::ReadFromSpill(const SpillEntry& entry, uint64_t offset, uint8_t* dst, size_t size) const {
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

bool NupArchive::EnsureSpillEntry(uint32_t file_idx, const FileNode& fn, SpillEntry& out_entry,
                                  uint64_t base_done, uint64_t total_bytes, uint64_t t_start_ns,
                                  SpillProgressFn cb, void* cb_user) const {
    pthread_mutex_lock(&spill_mtx_);
    auto it = spills_.find(file_idx);
    if (it != spills_.end() && !it->second.fds.empty()) {
        out_entry = it->second;
        pthread_mutex_unlock(&spill_mtx_);
        return true;
    }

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
                SpillEntry e{{rfd}, fn.size, fn.size};
                spills_[file_idx] = e;
                out_entry = e;
                pthread_mutex_unlock(&spill_mtx_);
                platform::Log("nup: reused cached large zstd member %s (%.1f MiB)",
                              std::string(FileName(fn)).c_str(), static_cast<double>(fn.size) / (1024.0 * 1024.0));
                return true;
            }
        }
    }

    auto try_open_all_shards = [&]() -> bool {
        std::vector<int> fds;
        fds.reserve(num_shards);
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
        }
        SpillEntry e{std::move(fds), fn.size, (num_shards == 1u) ? fn.size : kSpillShardSize};
        spills_[file_idx] = e;
        out_entry = e;
        return true;
    };

    const std::string fn_name(FileName(fn));
    if (try_open_all_shards()) {
        pthread_mutex_unlock(&spill_mtx_);
        platform::Log("nup: reused cached large zstd member %s (%.1f MiB, %u shard%s)",
                      fn_name.c_str(), static_cast<double>(fn.size) / (1024.0 * 1024.0),
                      num_shards, num_shards == 1u ? "" : "s");
        return true;
    }

    // Stream-decompress into 512 MiB shards (keeps every file <= 512 MiB to avoid PS5 /data
    // single-file >2 GiB write throttling, and makes partial runs resumable per shard!).
    const uint64_t t0 = platform::NowNs();
    const uint64_t rate_t0 = (t_start_ns != 0) ? t_start_ns : t0;
    const uint64_t report_total = (total_bytes != 0) ? total_bytes : fn.size;

    ZSTD_DCtx* dctx = ZSTD_createDCtx();
    if (!dctx) {
        pthread_mutex_unlock(&spill_mtx_);
        return false;
    }
    ZSTD_DCtx_setParameter(dctx, ZSTD_d_windowLogMax, 30);

    constexpr size_t kAlign = 4096u;
    constexpr size_t kInChunk = 4u * 1024u * 1024u;
    constexpr size_t kOutChunk = 16u * 1024u * 1024u; // Divides kSpillShardSize (512 MiB) evenly!
    static_assert((kSpillShardSize % kOutChunk) == 0u);
    void* in_raw = nullptr;
    void* out_raw = nullptr;
    if (::posix_memalign(&in_raw, kAlign, kInChunk) != 0 ||
        ::posix_memalign(&out_raw, kAlign, kOutChunk) != 0) {
        std::free(in_raw);
        std::free(out_raw);
        ZSTD_freeDCtx(dctx);
        pthread_mutex_unlock(&spill_mtx_);
        return false;
    }
    auto* in_buf = static_cast<uint8_t*>(in_raw);
    auto* out_buf = static_cast<uint8_t*>(out_raw);

    uint64_t in_done = 0;
    uint64_t out_done = 0;
    size_t out_pos = 0;
    size_t last_res = 1;
    bool ok = true;
    int write_errno = 0;
    uint64_t last_cb_ns = 0;

    uint32_t cur_shard = 0;
    uint64_t cur_shard_written = 0;
    uint64_t cur_shard_target = shard_expected_size(0);
    int wfd = -1;
    bool w_direct = false;
    bool cur_shard_skip = false;
    char cur_final_path[512]{};
    char cur_part_path[540]{};

    auto open_shard = [&](uint32_t si) -> bool {
        cur_shard = si;
        cur_shard_written = 0;
        cur_shard_target = shard_expected_size(si);
        format_shard_path(si, cur_final_path, sizeof(cur_final_path));
        std::snprintf(cur_part_path, sizeof(cur_part_path), "%s.part", cur_final_path);
        struct stat st{};
        if (::stat(cur_final_path, &st) == 0 && static_cast<uint64_t>(st.st_size) == cur_shard_target) {
            cur_shard_skip = true;
            wfd = -1;
            w_direct = false;
            return true;
        }
        cur_shard_skip = false;
        w_direct = false;
#ifdef O_DIRECT
        wfd = ::open(cur_part_path, O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0666);
        if (wfd >= 0) {
            w_direct = true;
        } else
#endif
        {
            wfd = ::open(cur_part_path, O_WRONLY | O_CREAT | O_TRUNC, 0666);
        }
        if (wfd < 0) {
            write_errno = errno;
            platform::Log("nup: FAIL | spill open(%s) errno=%d", cur_part_path, errno);
            return false;
        }
        return true;
    };

    auto close_and_commit_shard = [&]() -> bool {
        if (cur_shard_skip) return true;
        if (wfd >= 0) {
            ::close(wfd);
            wfd = -1;
        }
        if (::rename(cur_part_path, cur_final_path) != 0) {
            write_errno = errno;
            ::unlink(cur_part_path);
            return false;
        }
        return true;
    };

    auto disable_w_direct = [&]() {
#ifdef O_DIRECT
        if (w_direct && wfd >= 0) {
            const int fl = ::fcntl(wfd, F_GETFL, 0);
            if (fl >= 0) ::fcntl(wfd, F_SETFL, fl & ~O_DIRECT);
            w_direct = false;
        }
#endif
    };

    auto write_exact = [&](const uint8_t* ptr, size_t len) -> bool {
        size_t wr = 0;
        while (wr < len) {
            const ssize_t w = ::write(wfd, ptr + wr, len - wr);
            if (w > 0) {
                wr += static_cast<size_t>(w);
            } else if (w < 0 && errno == EINTR) {
                continue;
            } else if (w < 0 && errno == EINVAL && w_direct) {
                disable_w_direct();
                continue;
            } else {
                write_errno = errno;
                return false;
            }
        }
        return true;
    };

    uint64_t shard_t0 = t0;
    auto emit_progress = [&](bool force) {
        const uint64_t live_file_done = out_done + out_pos;
        const uint64_t now = platform::NowNs();
        if (cb && (force || now - last_cb_ns >= 80'000'000ull)) {
            last_cb_ns = now;
            const uint64_t cum_done = base_done + live_file_done;
            const double sec = static_cast<double>(now - rate_t0) / 1e9;
            const double rate = (sec > 0.05) ? (static_cast<double>(cum_done) / (1024.0 * 1024.0)) / sec : 0.0;
            cb(cb_user, cum_done, report_total, rate, fn_name.c_str());
        }
    };

    auto flush_out = [&]() -> bool {
        if (out_pos == 0) return true;
        size_t off = 0;
        while (off < out_pos) {
            const size_t rem_shard = static_cast<size_t>(cur_shard_target - cur_shard_written);
            const size_t chunk = std::min<size_t>(out_pos - off, rem_shard);
            if (!cur_shard_skip) {
                if (w_direct && (chunk & (kAlign - 1u)) != 0u) {
                    const size_t aligned = chunk & ~(kAlign - 1u);
                    if (aligned > 0 && !write_exact(out_buf + off, aligned)) return false;
                    disable_w_direct();
                    if (!write_exact(out_buf + off + aligned, chunk - aligned)) return false;
                } else {
                    if (!write_exact(out_buf + off, chunk)) return false;
                }
            }
            cur_shard_written += chunk;
            off += chunk;
            if (cur_shard_written == cur_shard_target) {
                if (!close_and_commit_shard()) return false;
                const uint64_t now = platform::NowNs();
                const double ssec = static_cast<double>(now - shard_t0) / 1e9;
                const double smibs = (ssec > 0.005) ? (static_cast<double>(cur_shard_target) / (1024.0 * 1024.0)) / ssec : 0.0;
                const double csec = static_cast<double>(now - t0) / 1e9;
                const double cmibs = (csec > 0.005) ? (static_cast<double>(out_done + off) / (1024.0 * 1024.0)) / csec : 0.0;
                platform::Log("nup: shard %s [%u/%u] %.1f/%.1f MiB (shard=%.1f MiB/s avg=%.1f MiB/s%s)",
                              fn_name.c_str(), cur_shard + 1u, num_shards,
                              static_cast<double>(out_done + off) / (1024.0 * 1024.0),
                              static_cast<double>(fn.size) / (1024.0 * 1024.0),
                              smibs, cmibs, cur_shard_skip ? " cached" : "");
                shard_t0 = now;
                if (cur_shard + 1u < num_shards) {
                    if (!open_shard(cur_shard + 1u)) return false;
                }
            }
        }
        out_done += out_pos;
        out_pos = 0;
        return true;
    };

    if (!open_shard(0)) {
        std::free(in_raw);
        std::free(out_raw);
        ZSTD_freeDCtx(dctx);
        pthread_mutex_unlock(&spill_mtx_);
        return false;
    }

    platform::Log("nup: spill start %s (%.1f MiB, %u shard%s, w_direct=%d)",
                  fn_name.c_str(), static_cast<double>(fn.size) / (1024.0 * 1024.0),
                  num_shards, num_shards == 1u ? "" : "s", w_direct ? 1 : 0);

    emit_progress(true);
    while (in_done < fn.extent_size && ok) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(kInChunk, fn.extent_size - in_done));
        if (PreadExact(fd_, fn.extent_offset + in_done, in_buf, take) != take) {
            ok = false;
            break;
        }
        in_done += take;
        ZSTD_inBuffer zin{in_buf, take, 0};
        while (zin.pos < zin.size) {
            ZSTD_outBuffer zout{out_buf, kOutChunk, out_pos};
            const size_t before_in = zin.pos;
            const size_t before_out = zout.pos;
            last_res = ZSTD_decompressStream(dctx, &zout, &zin);
            if (ZSTD_isError(last_res)) {
                platform::Log("nup: spill zstd err on %s: %s", fn_name.c_str(), ZSTD_getErrorName(last_res));
                ok = false;
                break;
            }
            out_pos = zout.pos;
            if (out_pos == kOutChunk) {
                if (!flush_out()) {
                    ok = false;
                    break;
                }
            } else if (zin.pos == before_in && out_pos == before_out) {
                ok = false;
                break;
            }
            emit_progress(false);
        }
    }
    if (ok && out_pos > 0) {
        if (!flush_out()) ok = false;
    }
    std::free(in_raw);
    std::free(out_raw);
    ZSTD_freeDCtx(dctx);
    if (wfd >= 0) {
        ::close(wfd);
        wfd = -1;
        ::unlink(cur_part_path);
    }

    if (!ok || out_done != fn.size || last_res != 0) {
        pthread_mutex_unlock(&spill_mtx_);
        platform::Log("nup: FAIL | spill decode %s got=%llu exp=%llu errno=%d",
                      fn_name.c_str(), static_cast<unsigned long long>(out_done),
                      static_cast<unsigned long long>(fn.size), write_errno);
        return false;
    }

    const bool opened = try_open_all_shards();
    emit_progress(true);
    const double ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
    platform::Log("nup: cached large zstd member %s (%.1f MiB, %u shard%s) to SSD in %.1f ms (%.1f MiB/s)",
                  fn_name.c_str(), static_cast<double>(fn.size) / (1024.0 * 1024.0),
                  num_shards, num_shards == 1u ? "" : "s", ms,
                  (ms > 0.1) ? (static_cast<double>(fn.size) / (1024.0 * 1024.0)) / (ms / 1000.0) : 0.0);
    pthread_mutex_unlock(&spill_mtx_);
    return opened;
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

    // Only pre-warm genuinely huge non-seekable zstd archives (>= 128 MiB) so boot
    // avoids unpacking dozens of optional cutscene/audio blobs while preventing
    // multi-minute freezes when a title opens a multi-GiB packed RomFS container.
    constexpr uint64_t kPrewarmThreshold = 128ull * 1024ull * 1024ull;
    std::vector<uint32_t> pending;
    uint64_t total_bytes = 0;
    for (uint32_t fidx : active_files) {
        const FileNode& fn = files_[fidx];
        if (fn.codec != kCodecZstd || fn.size < kPrewarmThreshold) continue;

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

    ::mkdir(spill_dir_.c_str(), 0777);
    struct statvfs vfs{};
    if (::statvfs(spill_dir_.c_str(), &vfs) == 0) {
        const double free_gib = static_cast<double>(vfs.f_bavail) * static_cast<double>(vfs.f_frsize) /
                                (1024.0 * 1024.0 * 1024.0);
        const double total_gib = static_cast<double>(vfs.f_blocks) * static_cast<double>(vfs.f_frsize) /
                                 (1024.0 * 1024.0 * 1024.0);
        platform::Log("nup: pre-warming %zu large zstd RomFS archive(s) (%.1f MiB total) | %s free=%.2f/%.2f GiB",
                      pending.size(), static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                      spill_dir_.c_str(), free_gib, total_gib);
    } else {
        platform::Log("nup: pre-warming %zu large zstd RomFS archive(s) (%.1f MiB total) to SSD cache",
                      pending.size(), static_cast<double>(total_bytes) / (1024.0 * 1024.0));
    }
    const uint64_t t_all = platform::NowNs();
    uint64_t done_base = 0;
    bool all_ok = true;
    for (uint32_t fidx : pending) {
        const FileNode& fn = files_[fidx];
        SpillEntry entry{};
        if (!EnsureSpillEntry(fidx, fn, entry, done_base, total_bytes, t_all, cb, cb_user)) {
            all_ok = false;
            break;
        }
        done_base += fn.size;
    }
    return all_ok;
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

    // Large zstd member (> 16 MiB): stream small prefix reads (<= 1 MiB, e.g. archive TOC scans at
    // boot) directly in memory without decompressing and spilling 100+ MiB archives to SSD!
    if (fn.size > kSpillThreshold) {
        constexpr uint64_t kMaxPrefixStream = 1024ull * 1024ull;
        if (offset + take <= kMaxPrefixStream) {
            SpillEntry existing{};
            pthread_mutex_lock(&spill_mtx_);
            auto sit = spills_.find(file_idx);
            if (sit != spills_.end() && !sit->second.fds.empty()) existing = sit->second;
            pthread_mutex_unlock(&spill_mtx_);
            if (!existing.fds.empty()) {
                return ReadFromSpill(existing, offset, dst, take);
            }
            const size_t need = static_cast<size_t>(offset + take);
            ZSTD_DCtx* dctx = ZSTD_createDCtx();
            if (dctx) {
                ZSTD_DCtx_setParameter(dctx, ZSTD_d_windowLogMax, 30);
                std::vector<uint8_t> out_buf(need);
                std::vector<uint8_t> in_buf(128u * 1024u);
                uint64_t in_done = 0;
                size_t out_pos = 0;
                bool ok = true;
                while (out_pos < need && in_done < fn.extent_size && ok) {
                    const size_t rtake = static_cast<size_t>(
                        std::min<uint64_t>(in_buf.size(), fn.extent_size - in_done));
                    if (PreadExact(fd_, fn.extent_offset + in_done, in_buf.data(), rtake) != rtake) {
                        ok = false;
                        break;
                    }
                    in_done += rtake;
                    ZSTD_inBuffer zin{in_buf.data(), rtake, 0};
                    while (zin.pos < zin.size && out_pos < need) {
                        ZSTD_outBuffer zout{out_buf.data(), need, out_pos};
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
                ZSTD_freeDCtx(dctx);
                if (ok && out_pos >= need) {
                    std::memcpy(dst, out_buf.data() + offset, take);
                    return take;
                }
            }
        }
        SpillEntry entry{};
        if (!EnsureSpillEntry(file_idx, fn, entry)) return 0;
        return ReadFromSpill(entry, offset, dst, take);
    }

    // Small/medium zstd member (<= 16 MiB): 64 MiB LRU cache (decompress outside lock).
    std::shared_ptr<const std::vector<uint8_t>> cached;
    pthread_mutex_lock(&cache_mtx_);
    auto it = lru_map_.find(file_idx);
    if (it != lru_map_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        cached = it->second->data;
    }
    pthread_mutex_unlock(&cache_mtx_);

    if (!cached) {
        auto decoded = std::make_shared<std::vector<uint8_t>>();
        if (!DecompressZstdToVector(fn, *decoded)) return 0;
        cached = decoded;

        pthread_mutex_lock(&cache_mtx_);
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
        pthread_mutex_unlock(&cache_mtx_);
    }

    std::memcpy(dst, cached->data() + offset, take);
    return take;
}

bool NupArchive::LookupRawFileBacking(uint32_t file_idx, uint64_t offset, size_t len,
                                      int* out_fd, uint64_t* out_file_off) const {
    if (fd_ < 0 || !out_fd || !out_file_off || len == 0 || file_idx >= files_.size()) return false;
    const FileNode& fn = files_[file_idx];
    if (offset > fn.size || len > fn.size - offset) return false;
    if (fn.codec == kCodecRaw) {
        *out_fd = fd_;
        *out_file_off = fn.extent_offset + offset;
        return true;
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
    // First block decodes the first 4 bytes (at most 128 KiB + headers).
    const size_t comp_sz = static_cast<size_t>(std::min<uint64_t>(fn.extent_size, 132u * 1024u));
    std::vector<uint8_t> comp(comp_sz);
    if (PreadExact(fd_, fn.extent_offset, comp.data(), comp_sz) != comp_sz) return -1;
    ZSTD_DCtx* dctx = reusable_dctx ? static_cast<ZSTD_DCtx*>(reusable_dctx) : ZSTD_createDCtx();
    if (!dctx) return -1;
    if (reusable_dctx) ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only);
    ZSTD_DCtx_setParameter(dctx, ZSTD_d_windowLogMax, 30);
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
    if (!reusable_dctx) ZSTD_freeDCtx(dctx);
    if (!ok || zout.pos < 4u) return -1;
    return (std::memcmp(head, kZstdMagic, 4u) == 0) ? 1 : 0;
}

} // namespace mariachii::loader
