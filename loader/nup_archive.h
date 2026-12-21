#pragma once

#include "loader/title_language.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <pthread.h>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mariachii::loader {

struct DisplayImages;

// Native, lock-free-raw NUP v1 (NX Package) container reader.
// Layout matches PS5_Lichii's FileSys::NupContainer:
//   Superblock (0x80 bytes, magic "NUP\x01")
//   TOC (magic "TOC\x01", packages, dirs, files, children, string pool)
//   Blob region (16-byte aligned extents, codec 0=raw, 1=zstd)
class NupArchive {
public:
    static constexpr uint32_t kNoDir = 0xFFFFFFFFu;
    static constexpr uint8_t kCodecRaw = 0;
    static constexpr uint8_t kCodecZstd = 1;
    static constexpr uint8_t kPkgBase = 0;
    static constexpr uint8_t kPkgUpdate = 1;
    static constexpr uint8_t kPkgAddon = 2;
    static constexpr uint8_t kFlagStandaloneUpdate = 0x01;

    struct PackageInfo {
        uint64_t title_id = 0;
        uint32_t version = 0;
        uint8_t kind = 0;
        bool standalone_update = false;
        uint32_t root_dir = kNoDir;
        uint32_t exefs_dir = kNoDir;
        uint32_t romfs_dir = kNoDir;
        uint64_t meta_offset = 0;
        uint32_t meta_size = 0;
    };

    struct DirNode {
        uint32_t name_offset = 0;
        uint32_t name_length = 0;
        uint32_t first_child = 0;
        uint32_t child_count = 0;
    };

    struct FileNode {
        uint64_t size = 0;
        uint64_t extent_offset = 0;
        uint64_t extent_size = 0;
        uint32_t name_offset = 0;
        uint32_t name_length = 0;
        uint8_t codec = 0;
    };

    struct SelectedProgram {
        bool ok = false;
        bool is_switch2 = false;
        uint64_t program_id = 0;
        uint32_t exefs_dir = kNoDir;
        uint32_t base_romfs_dir = kNoDir;
        uint32_t overlay_romfs_dir = kNoDir;
        std::vector<uint32_t> romfs_layers;
        std::string embedded_program_path;
        std::string display_version;
        uint32_t supported_languages = 0;
        size_t boot_program_package = SIZE_MAX;
        size_t boot_base_package = SIZE_MAX;
        bool standalone_update = false;
    };

    struct NupMetadata {
        uint64_t program_id = 0;
        std::string title;
        std::string publisher;
        std::string display_version;
        uint32_t supported_languages = 0; // NACP SupportedLanguageFlag of the newest program package
        uint32_t package_version = 0;
        unsigned updates = 0, addons = 0;
        bool has_base = false, standalone = false;
        bool valid_table = false, boot_candidate = false;
        std::vector<std::string> alternate_titles;
        LocalizedTitles localized_titles;
        std::vector<uint8_t> icon_bytes; // Raw JPEG/PNG bytes from MetaIcon / MetaLocalizedIcons
    };

    NupArchive() = default;
    ~NupArchive();

    NupArchive(const NupArchive&) = delete;
    NupArchive& operator=(const NupArchive&) = delete;

    // Fast header probe (reads ~256 B) for UI library scanning.
    static bool ProbeQuick(const char* path, uint64_t* out_program_id);
    // Fast metadata + embedded icon probe (reads superblock + package table + ~40-64 KiB meta block).
    static bool ProbeMetadata(const char* path, NupMetadata& out, DisplayImages* images = nullptr);
    static bool IsNupPath(const char* path);

    // Opens the .nup file and parses its TOC into memory.
    bool Open(const char* path, const char* spill_dir = nullptr);
    void Close();

    bool IsOpen() const { return fd_ >= 0 && selected_.ok; }
    const SelectedProgram& Selected() const { return selected_; }
    const std::vector<PackageInfo>& Packages() const { return packages_; }
    const std::vector<DirNode>& Dirs() const { return dirs_; }
    const std::vector<FileNode>& Files() const { return files_; }
    const std::vector<uint32_t>& Children() const { return children_; }
    std::string_view DirName(const DirNode& d) const {
        return (d.name_offset <= name_pool_.size() && d.name_length <= name_pool_.size() - d.name_offset)
                   ? std::string_view(name_pool_.data() + d.name_offset, d.name_length)
                   : std::string_view{};
    }
    std::string_view FileName(const FileNode& f) const {
        return (f.name_offset <= name_pool_.size() && f.name_length <= name_pool_.size() - f.name_offset)
                   ? std::string_view(name_pool_.data() + f.name_offset, f.name_length)
                   : std::string_view{};
    }

    // Finds a direct child file inside `dir_idx` by exact name. Returns UINT32_MAX if absent.
    uint32_t FindChildFile(uint32_t dir_idx, const char* name) const;
    // Walks a slash-delimited subdirectory path inside `pkg_idx` (exact first, then case-insensitive).
    uint32_t FindPackageSubdirectory(size_t pkg_idx, const char* path) const;
    // Resolves ordered RomFS layers for a sibling program index in multi-program .nup containers.
    std::vector<uint32_t> FindProgramRomFsLayers(uint8_t program_index) const;

    // Reads an entire member file (raw or zstd) into `out`.
    bool ReadFileAll(uint32_t file_idx, std::vector<uint8_t>& out) const;

    // Thread-safe range read from a member file (lock-free pread for raw extents;
    // 64 MiB LRU RAM cache for zstd <= 16 MiB; persistent SSD spill file for zstd > 16 MiB).
    size_t ReadFileRange(uint32_t file_idx, uint64_t offset, uint8_t* dst, size_t size) const;

    // Resolves a byte range [offset, offset + len) inside a member file to a direct read-only
    // host file descriptor and byte offset when backed by a single contiguous raw extent or
    // already-materialized spill shard (lock-free for codec=raw).
    bool LookupRawFileBacking(uint32_t file_idx, uint64_t offset, size_t len,
                              int* out_fd, uint64_t* out_file_off) const;

    // Optional progress callback invoked while pre-warming large (> 16 MiB) non-seekable zstd
    // RomFS archives into the persistent SSD spill cache before guest execution starts.
    using SpillProgressFn = void (*)(void* user, uint64_t done_bytes, uint64_t total_bytes,
                                     double rate_mibs, const char* file_name);
    bool PrewarmLargeZstd(SpillProgressFn cb = nullptr, void* cb_user = nullptr) const;

    // Checks whether the first 4 uncompressed bytes of `file_idx` are the zstd magic (28 B5 2F FD).
    // Returns 1 if true, 0 if false, -1 on I/O or decompression error.
    int HasZstdMagic(uint32_t file_idx, void* reusable_dctx = nullptr) const;

private:
    struct LruEntry {
        uint32_t file_idx = 0;
        std::shared_ptr<const std::vector<uint8_t>> data;
    };

    struct SpillEntry {
        std::vector<int> fds;
        uint64_t size = 0;
        uint64_t shard_size = 0;
    };

    static constexpr size_t kRamCacheCap = 8ull * 1024 * 1024;
    static constexpr uint64_t kSpillThreshold = 16ull * 1024 * 1024;
    static constexpr uint64_t kSpillShardSize = 512ull * 1024 * 1024;

    bool SelectBestProgram();
    bool DecompressZstdToVector(const FileNode& fn, std::vector<uint8_t>& out) const;
    bool EnsureSpillEntry(uint32_t file_idx, const FileNode& fn, SpillEntry& out_entry,
                          uint64_t base_done = 0, uint64_t total_bytes = 0, uint64_t t_start_ns = 0,
                          SpillProgressFn cb = nullptr, void* cb_user = nullptr) const;
    size_t ReadFromSpill(const SpillEntry& entry, uint64_t offset, uint8_t* dst, size_t size) const;
    size_t PreadExact(int fd, uint64_t offset, uint8_t* dst, size_t size) const;

    int fd_ = -1;
    uint64_t file_size_ = 0;
    uint64_t blob_offset_ = 0;
    std::string archive_path_;
    std::string spill_dir_;

    std::vector<PackageInfo> packages_;
    std::vector<DirNode> dirs_;
    std::vector<FileNode> files_;
    std::vector<uint32_t> children_;
    std::string name_pool_;
    SelectedProgram selected_{};

    mutable pthread_mutex_t cache_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    mutable std::list<LruEntry> lru_;
    mutable std::unordered_map<uint32_t, std::list<LruEntry>::iterator> lru_map_;
    mutable size_t lru_bytes_ = 0;

    mutable pthread_mutex_t spill_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    mutable std::unordered_map<uint32_t, SpillEntry> spills_;
};

} // namespace mariachii::loader
