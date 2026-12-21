#pragma once

#include "ui/config.h"
#include "ui/game_db.h"
#include "ui/artwork_catalog.h"
#include "loader/display_images.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mariachii::ui {

enum class LibraryIssue {
    None, Incomplete, InvalidPackage, InvalidHomebrew, RequiresBase, Unsupported, Missing,
    InvalidExecutable, Storage, Startup
};

struct LaunchProblem {
    std::string source;
    LibraryIssue issue = LibraryIssue::None;
};

struct TitleEntry {
    std::string id_key;       // Local selection key. Retained for shortcuts and older profiles.
    std::string Identity() const;
    LibraryIssue issue = LibraryIssue::None;
    std::string version;
    uint32_t package_version = 0;
    unsigned updates = 0, addons = 0;
    std::string title;        // Human-readable display title
    std::vector<std::string> alternate_titles;
    bool title_from_path = false; // Last-resort display label only. Never used for matching.
    GameNames names;
    bool SelectLanguage(unsigned language);
    void SetTitle(std::string name);
    std::string publisher;    // Publisher / subtitle
    std::string exefs_dir;    // Path to exefs/ if launchable directly
    std::string romfs_dir;    // Path to romfs/ if present
    std::string source_path;  // Folder or archive path
    std::string format_tag;   // "EXEFS", "NUP"
    std::string cover_path;   // Resolved cover image path (.png/.jpg/.tga/.dat)
    std::vector<uint8_t> cover_bytes; // Embedded icon, kept in memory only
    std::string image_archive;
    loader::DisplayImages embedded;
    std::string logo_path;
    std::string background_path;
    GameDetails details;
    std::vector<std::string> logo_choices, background_choices;
    std::string selected_logo, selected_background;
    const std::string& Logo() const { return selected_logo.empty() ? logo_path : selected_logo; }
    const std::string& Background() const { return selected_background.empty() ? background_path : selected_background; }
    std::string size_label;   // e.g. "21.8 GiB" or "Extracted"
    uint64_t program_id = 0;  // 64-bit Horizon Program ID (from main.npdm if present)
    uint64_t save_program = 0; // Retain the runtime ID for homebrew with an anonymous module.
    uint32_t languages = 0;   // Languages the game supports (control-data slot mask), 0 when unknown
    uint64_t size_bytes = 0;
    bool ready_to_launch = false;
    bool favorite = false;

    // Distinct card visual theme colors (R, G, B in [0..1])
    float accent_a[3] = {1.0f, 0.22f, 0.38f};
    float accent_b[3] = {1.0f, 0.56f, 0.18f};
    char monogram[4] = "NX";
    int32_t cover_tex_id = -1; // Runtime GPU texture handle
};

struct CacheStats {
    uint32_t shader_cache_files = 0;
    uint64_t shader_cache_bytes = 0;
    uint32_t romfs_index_files = 0;
    uint64_t romfs_index_bytes = 0;
    uint32_t save_dirs = 0;
};

class GameLibrary {
public:
    void Scan(const MariachiiConfig& cfg);
    void ScanRoots(const MariachiiConfig& cfg, const std::vector<std::string>& roots);
    bool titles_changed = false;
    bool details_changed = false;
    void ApplySort(const MariachiiConfig& cfg);
    const TitleEntry* FindShortcut(const std::string& target) const;

    std::vector<TitleEntry>& Entries() { return entries_; }
    const std::vector<TitleEntry>& Entries() const { return entries_; }
    const std::string& ActiveRoot() const { return active_root_; }

    static void ResolveArtwork(TitleEntry& entry, const std::string& folder,
                               const std::string& root = "/data/mariachii");
    static std::vector<uint8_t> ReadArtwork(const std::string& archive, const loader::DisplayImage& image,
                                            const std::string& local_file);
    static CacheStats QueryCacheStats();
    static uint32_t ClearShaderCache();
    static uint32_t ClearRomFsCaches();
    bool Migrate(MariachiiConfig& cfg) const;
    static std::string FormatBytes(uint64_t bytes);
    static void ResolveCoverForSelection(const std::string& exefs_or_nup, const std::string& id_key,
                                         uint64_t program_id, std::string& out_path,
                                         std::vector<uint8_t>& out_bytes);

private:
    std::vector<TitleEntry> entries_;
    std::string active_root_;
};

} // namespace mariachii::ui
