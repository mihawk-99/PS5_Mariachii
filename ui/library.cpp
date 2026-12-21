#include "ui/library.h"
#include "ui/assets.h"
#include "ui/artwork.h"
#include "loader/control_titles.h"
#include <zstd.h>
#include "loader/npdm.h"
#include "loader/nro_loader.h"
#include "loader/nup_archive.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mariachii::ui {

namespace {

bool DirExists(const std::string& p) {
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool FileExists(const std::string& p, uint64_t* out_size = nullptr) {
    struct stat st {};
    if (::stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    if (out_size) *out_size = static_cast<uint64_t>(st.st_size);
    return true;
}

std::string ToLower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string StripKnownExt(std::string s) {
    const std::string low = ToLower(s);
    if (low.ends_with(".nup") || low.ends_with(".nro")) {
        s.resize(s.size() - 4);
    }
    return s;
}

std::string PrettifyName(const std::string& raw) {
    const std::string stem = StripKnownExt(raw);
    std::string out;
    bool cap = true;
    for (char c : stem) {
        if (c == '_' || c == '-') {
            out.push_back(' ');
            cap = true;
        } else {
            out.push_back(cap ? static_cast<char>(std::toupper(static_cast<unsigned char>(c))) : c);
            cap = false;
        }
    }
    return out;
}

bool ProbeLocalNacp(const std::string& folder, loader::ControlTitles& names) {
    if (folder.empty()) return false;
    for (const char* rel : {"/control.nacp", "/control/control.nacp"}) {
        FILE* fp = std::fopen((folder + rel).c_str(), "rb");
        if (!fp) continue;
        std::vector<uint8_t> bytes(0x4000);
        const auto size = std::fread(bytes.data(), 1, bytes.size(), fp);
        std::fclose(fp);
        names.Read(bytes.data(), size);
        names.version = loader::ControlTitles::DisplayVersion(bytes.data(), size);
        names.languages = loader::ControlTitles::SupportedLanguages(bytes.data(), size);
        if (!names.title.empty()) return true;
    }
    return false;
}

uint32_t Fnv1a(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) h = (h ^ c) * 16777619u;
    return h;
}

std::string FindFirstWithExts(const std::string& stem) {
    static constexpr const char* kExts[] = {".png", ".jpg", ".jpeg", ".tga", ".bmp"};
    for (const char* ext : kExts) {
        const std::string p = stem + ext;
        if (FileExists(p)) return p;
    }
    return {};
}

std::string FindLocalCoverFile(const std::string& folder) {
    if (folder.empty()) return {};
    if (auto p = FindFirstWithExts(folder + "/cover"); !p.empty()) return p;
    if (auto p = FindFirstWithExts(folder + "/icon"); !p.empty()) return p;
    static constexpr const char* kIconNames[] = {
        "/icon_AmericanEnglish.dat", "/icon_BritishEnglish.dat", "/icon_Japanese.dat",
        "/control/icon_AmericanEnglish.dat", "/control/icon_BritishEnglish.dat",
    };
    for (const char* rel : kIconNames) {
        const std::string p = folder + rel;
        if (FileExists(p)) return p;
    }
    return {};
}

std::string FindMariachiiCachedCover(uint64_t prog_id, const std::string& id_key) {
    if (prog_id != 0) {
        char up[96], lo[96];
        std::snprintf(up, sizeof(up), "/data/mariachii/covers/%016llX", static_cast<unsigned long long>(prog_id));
        if (auto p = FindFirstWithExts(up); !p.empty()) return p;
        std::snprintf(lo, sizeof(lo), "/data/mariachii/covers/%016llx", static_cast<unsigned long long>(prog_id));
        if (auto p = FindFirstWithExts(lo); !p.empty()) return p;
    }
    if (!id_key.empty()) {
        if (auto p = FindFirstWithExts("/data/mariachii/covers/" + id_key); !p.empty()) return p;
    }
    return {};
}

void ResolveCoverInternal(const std::string& folder, const std::string& id_key, uint64_t prog_id,
                          const std::string& matched_nup,
                          const loader::NupArchive::NupMetadata* preloaded_nup_meta,
                          std::string& out_path, std::vector<uint8_t>& out_bytes) {
    out_path.clear();
    out_bytes.clear();

    // 1. Direct cover/icon image inside title folder
    if (auto p = FindLocalCoverFile(folder); !p.empty()) {
        out_path = std::move(p);
        return;
    }

    // 2. Mariachii cover cache (/data/mariachii/covers/<PROGRAM_ID>.{png,jpg,tga} or <id_key>.*)
    if (auto p = FindMariachiiCachedCover(prog_id, id_key); !p.empty()) {
        out_path = std::move(p);
        return;
    }

    // 3. Native embedded icon from NUP container (MetaIcon / MetaLocalizedIcons)
    loader::NupArchive::NupMetadata local_meta{};
    const loader::NupArchive::NupMetadata* meta = preloaded_nup_meta;
    if (meta == nullptr && !matched_nup.empty()) {
        if (loader::NupArchive::ProbeMetadata(matched_nup.c_str(), local_meta)) {
            meta = &local_meta;
        }
    }
    if (meta != nullptr && !meta->icon_bytes.empty()) {
        // Embedded images belong to the package. Never export them during discovery or launch.
        out_bytes = meta->icon_bytes;
        return;
    }
}

uint32_t RemoveFilesInDir(const char* dir_path, const char* prefix, const char* suffix) {
    DIR* d = ::opendir(dir_path);
    if (!d) return 0;
    uint32_t removed = 0;
    while (struct dirent* e = ::readdir(d)) {
        if (e->d_name[0] == '.') continue;
        std::string name = e->d_name;
        if (prefix && prefix[0] && name.rfind(prefix, 0) != 0) continue;
        if (suffix && suffix[0] &&
            (name.size() < std::strlen(suffix) ||
             name.compare(name.size() - std::strlen(suffix), std::strlen(suffix), suffix) != 0)) {
            continue;
        }
        const std::string full = std::string(dir_path) + "/" + name;
        struct stat st {};
        if (::stat(full.c_str(), &st) == 0) {
            if (S_ISDIR(st.st_mode)) {
                removed += RemoveFilesInDir(full.c_str(), nullptr, nullptr);
                ::rmdir(full.c_str());
            } else if (::unlink(full.c_str()) == 0) {
                ++removed;
            }
        }
    }
    ::closedir(d);
    return removed;
}

void AccumDirStats(const char* dir_path, uint32_t& files, uint64_t& bytes) {
    DIR* d = ::opendir(dir_path);
    if (!d) return;
    while (struct dirent* e = ::readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string full = std::string(dir_path) + "/" + e->d_name;
        struct stat st {};
        if (::stat(full.c_str(), &st) == 0) {
            if (S_ISDIR(st.st_mode)) {
                AccumDirStats(full.c_str(), files, bytes);
            } else if (S_ISREG(st.st_mode)) {
                ++files;
                bytes += static_cast<uint64_t>(st.st_size);
            }
        }
    }
    ::closedir(d);
}

void AssignPaletteFromHash(TitleEntry& t, uint32_t h) {
    static constexpr float kPal[][6] = {
        {1.00f, 0.22f, 0.38f, 1.00f, 0.56f, 0.16f}, // Coral -> Sunset
        {0.22f, 0.52f, 1.00f, 0.12f, 0.86f, 0.72f}, // Electric Blue -> Mint
        {0.68f, 0.28f, 0.98f, 1.00f, 0.24f, 0.58f}, // Violet -> Magenta
        {0.16f, 0.82f, 0.48f, 0.96f, 0.78f, 0.18f}, // Emerald -> Gold
        {0.96f, 0.42f, 0.18f, 0.98f, 0.78f, 0.24f}, // Flame -> Amber
    };
    const auto& p = kPal[h % 5u];
    t.accent_a[0] = p[0]; t.accent_a[1] = p[1]; t.accent_a[2] = p[2];
    t.accent_b[0] = p[3]; t.accent_b[1] = p[4]; t.accent_b[2] = p[5];
}

} // namespace

std::string GameLibrary::FormatBytes(uint64_t bytes) {
    char buf[48];
    if (bytes >= (1024ull * 1024 * 1024)) {
        std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    } else if (bytes >= (1024ull * 1024)) {
        std::snprintf(buf, sizeof(buf), "%.1f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    } else if (bytes >= 1024ull) {
        std::snprintf(buf, sizeof(buf), "%.0f KiB", static_cast<double>(bytes) / 1024.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
    }
    return buf;
}

std::string TitleEntry::Identity() const {
    if (!program_id) return id_key;
    char key[20]{};
    std::snprintf(key, sizeof(key), "@%016llX", static_cast<unsigned long long>(program_id));
    return key;
}

bool GameLibrary::Migrate(MariachiiConfig& cfg) const {
    bool changed = false;
    for (const auto& entry : entries_) {
        if (entry.program_id) changed |= cfg.MigrateGame(entry.id_key, entry.Identity());
    }
    return changed;
}

bool TitleEntry::SelectLanguage(unsigned language) {
    auto selected = names.Display(language);
    if (selected.empty()) return false;
    title_from_path = false;
    if (selected == title) return false;
    SetTitle(std::move(selected));
    return true;
}

void TitleEntry::SetTitle(std::string name) {
    title = std::move(name);
    size_t mi = 0;
    bool new_word = true;
    for (char c : title) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            if (new_word && mi < 3) {
                monogram[mi++] = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            }
            new_word = false;
        } else {
            new_word = true;
        }
    }
    if (mi < 2) {
        mi = 0;
        for (char c : title) {
            if (std::isalnum(static_cast<unsigned char>(c)) && mi < 3) {
                monogram[mi++] = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            }
        }
    }
    if (mi == 0) std::snprintf(monogram, sizeof(monogram), "NX");
    else monogram[mi] = '\0';
}

void GameLibrary::Scan(const MariachiiConfig& cfg) {
    // Internal storage first, then mariachii/roms on USB / extended storage: an unpacked
    // game is ~22 GiB, more than a base PS5 often has free internally.
    ScanRoots(cfg, {cfg.data_root + "/roms",
                           "/mnt/usb0/mariachii/roms", "/mnt/usb1/mariachii/roms", "/mnt/usb2/mariachii/roms",
                           "/mnt/usb3/mariachii/roms", "/mnt/usb4/mariachii/roms", "/mnt/usb5/mariachii/roms",
                           "/mnt/usb6/mariachii/roms", "/mnt/usb7/mariachii/roms",
                           "/mnt/ext0/mariachii/roms", "/mnt/ext1/mariachii/roms"});
}

void GameLibrary::ScanRoots(const MariachiiConfig& cfg, const std::vector<std::string>& roots) {
    GameDB db;
    db.ReadLocal(cfg.data_root + "/artwork");
    titles_changed = details_changed = false;
    entries_.clear();
    active_root_.clear();
    for (const auto& source : roots) {
        const char* root = source.c_str();
        DIR* d = ::opendir(root);
        if (!d) continue;
        std::vector<std::string> names;
        while (struct dirent* e = ::readdir(d)) {
            if (e->d_name[0] == '.') continue;
            names.emplace_back(e->d_name);
        }
        ::closedir(d);
        if (names.empty()) continue;
        if (active_root_.empty()) active_root_ = root;

        for (const auto& name : names) {
            const std::string full = std::string(root) + "/" + name;
            struct stat st {};
            if (::stat(full.c_str(), &st) != 0) continue;

            TitleEntry t{};
            t.id_key = name;
            // An unrelated game on removable storage may use exactly the same filename.
            const auto collision = std::find_if(entries_.begin(), entries_.end(),
                    [&](const auto& title) { return title.id_key == name; });
            if (collision != entries_.end()) t.id_key = full;
            t.source_path = full;
            t.favorite = cfg.IsFavorite(name);

            std::string matched_nup;
            std::string matched_nro;
            uint64_t matched_nup_sz = 0;
            bool matched_nup_exact_pid = false, saw_nup = false, saw_nro = false;
            uint64_t best_arch_sz = 0;
            std::string cover_folder;

            if (S_ISDIR(st.st_mode)) {
                cover_folder = full;
                const std::string exefs = full + "/exefs";
                const std::string romfs = full + "/romfs";
                const std::string main_nso = exefs + "/main";
                const std::string npdm_path = exefs + "/main.npdm";

                if (DirExists(exefs) && FileExists(main_nso)) {
                    t.exefs_dir = exefs;
                    t.ready_to_launch = true;
                    t.format_tag = "EXEFS";
                    if (DirExists(romfs)) t.romfs_dir = romfs;
                    const auto npdm = loader::ParseNpdmFile(npdm_path.c_str());
                    if (npdm.ok) {
                        t.program_id = npdm.program_id;
                    }
                }
                // Inspect directory for matching NUP, package size, and companion cover-hash files
                if (DIR* sub = ::opendir(full.c_str())) {
                    while (struct dirent* se = ::readdir(sub)) {
                        if (se->d_name[0] == '.') continue;
                        const std::string sn = se->d_name;
                        const std::string sl = ToLower(sn);
                        const std::string sf = full + "/" + sn;
                        uint64_t fsz = 0;
                        if (!FileExists(sf, &fsz)) continue;
                        if (sl.ends_with(".nup")) {
                            saw_nup = true;
                            uint64_t nup_pid = 0;
                            if (loader::NupArchive::ProbeQuick(sf.c_str(), &nup_pid)) {
                                const bool exact = (t.program_id != 0 && nup_pid == t.program_id);
                                if (matched_nup.empty() || (exact && !matched_nup_exact_pid) ||
                                    (exact == matched_nup_exact_pid && fsz > matched_nup_sz)) {
                                    matched_nup = sf;
                                    matched_nup_sz = fsz;
                                    matched_nup_exact_pid = exact;
                                }
                                if (!t.ready_to_launch) {
                                    t.format_tag = "NUP";
                                    t.exefs_dir = sf;
                                    t.ready_to_launch = true;
                                    if (nup_pid != 0) t.program_id = nup_pid;
                                }
                            }
                            if (fsz > best_arch_sz) {
                                best_arch_sz = fsz;
                            }
                        } else if (sl.ends_with(".nro")) {
                            saw_nro = true;
                            if (!t.ready_to_launch) {
                                loader::NroMetadata nro_probe{};
                                if (loader::NroLoader::ProbeMetadata(sf.c_str(), &nro_probe) && nro_probe.ok) {
                                    t.format_tag = "NRO";
                                    t.exefs_dir = sf;
                                    t.ready_to_launch = true;
                                    matched_nro = sf;
                                    t.program_id = nro_probe.program_id;
                                    best_arch_sz = fsz;
                                }
                            }
                        } else if (sl.ends_with(".romfs")) {
                            if (fsz > best_arch_sz) {
                                best_arch_sz = fsz;
                            }
                        }
                    }
                    ::closedir(sub);
                }
                if (t.format_tag == "NUP") t.exefs_dir = matched_nup;
                else if (t.format_tag == "NRO") matched_nup.clear();
                if (!t.ready_to_launch) {
                    if (DirExists(exefs) || DirExists(romfs)) t.issue = LibraryIssue::Incomplete;
                    else if (saw_nup) t.issue = LibraryIssue::InvalidPackage;
                    else if (saw_nro) t.issue = LibraryIssue::InvalidHomebrew;
                    else if (best_arch_sz) t.issue = LibraryIssue::Incomplete;
                    else continue;
                }
                const uint64_t disp_sz = (matched_nup_sz > 0) ? matched_nup_sz : best_arch_sz;
                t.size_bytes = disp_sz;
                t.size_label = (disp_sz > 0) ? FormatBytes(disp_sz) : "Extracted ExeFS";
            } else if (S_ISREG(st.st_mode)) {
                const std::string sl = ToLower(name);
                if (sl.ends_with(".nup")) {
                    uint64_t nup_pid = 0;
                    if (!loader::NupArchive::ProbeQuick(full.c_str(), &nup_pid)) t.issue = LibraryIssue::InvalidPackage;
                    t.format_tag = "NUP";
                    t.exefs_dir = full;
                    t.ready_to_launch = true;
                    matched_nup = full;
                    if (nup_pid != 0) t.program_id = nup_pid;
                    t.size_bytes = static_cast<uint64_t>(st.st_size);
                    t.size_label = FormatBytes(t.size_bytes);
                } else if (sl.ends_with(".nro")) {
                    loader::NroMetadata nro_probe{};
                    if (!loader::NroLoader::ProbeMetadata(full.c_str(), &nro_probe) || !nro_probe.ok)
                        t.issue = LibraryIssue::InvalidHomebrew;
                    t.format_tag = "NRO";
                    t.exefs_dir = full;
                    t.ready_to_launch = true;
                    matched_nro = full;
                    t.program_id = nro_probe.program_id;
                    t.size_bytes = static_cast<uint64_t>(st.st_size);
                    t.size_label = FormatBytes(t.size_bytes);
                } else if (sl.ends_with(".xci") || sl.ends_with(".nsp") || sl.ends_with(".nsz") ||
                           sl.ends_with(".xcz") || sl.ends_with(".nca") || sl.ends_with(".nso")) {
                    t.issue = LibraryIssue::Unsupported;
                } else {
                    continue;
                }
            } else {
                continue;
            }

            // Probe NUP, NRO ASET, or local control.nacp metadata (embedded icon + title/publisher)
            loader::NupArchive::NupMetadata nup_meta{};
            bool has_nup_meta = false;
            if (!matched_nup.empty()) {
                has_nup_meta = loader::NupArchive::ProbeMetadata(matched_nup.c_str(), nup_meta, &t.embedded);
                if (t.embedded.logo || t.embedded.background) t.image_archive = matched_nup;
                if (has_nup_meta && t.exefs_dir == matched_nup && nup_meta.program_id != 0) {
                    t.program_id = nup_meta.program_id;
                }
            }
            loader::NroMetadata nro_meta{};
            const bool has_nro_meta = !matched_nro.empty() &&
                loader::NroLoader::ProbeMetadata(matched_nro.c_str(), &nro_meta,
                                                 has_nup_meta ? nullptr : &t.embedded) && nro_meta.ok;
            if (has_nro_meta && !has_nup_meta && (t.embedded.logo || t.embedded.background))
                t.image_archive = matched_nro;
            loader::ControlTitles local;
            const bool has_nacp = (!has_nup_meta || nup_meta.title.size() < 4) &&
                                  (!has_nro_meta || nro_meta.title.size() < 4) &&
                                  ProbeLocalNacp(cover_folder, local);
            if (has_nacp) {
                t.title = std::move(local.title);
                t.alternate_titles = std::move(local.aliases);
                t.names.embedded = std::move(local.localized);
            } else if (has_nup_meta && !nup_meta.title.empty()) {
                t.title = std::move(nup_meta.title);
                t.alternate_titles = std::move(nup_meta.alternate_titles);
                t.names.embedded = std::move(nup_meta.localized_titles);
            } else if (has_nro_meta && !nro_meta.title.empty()) {
                t.title = std::move(nro_meta.title);
                t.alternate_titles = std::move(nro_meta.alternate_titles);
                t.names.embedded = std::move(nro_meta.localized_titles);
            } else {
                t.title_from_path = true;
                t.title = PrettifyName(name);
            }

            if (has_nup_meta && !nup_meta.publisher.empty()) {
                t.publisher = nup_meta.publisher;
            } else if (has_nro_meta && !nro_meta.author.empty()) {
                t.publisher = nro_meta.author;
            } else if (has_nacp && !local.publisher.empty()) {
                t.publisher = std::move(local.publisher);
            }

            if (t.format_tag == "NUP" || (t.format_tag == "EXEFS" && has_nup_meta)) {
                if (!has_nup_meta) t.issue = LibraryIssue::InvalidPackage;
                else {
                    t.version = nup_meta.display_version;
                    t.package_version = nup_meta.package_version;
                    t.updates = nup_meta.updates;
                    t.addons = nup_meta.addons;
                    if (t.format_tag == "NUP") {
                        if (!nup_meta.has_base && !nup_meta.standalone && !nup_meta.boot_candidate)
                            t.issue = LibraryIssue::RequiresBase;
                        else if (!nup_meta.valid_table || (!nup_meta.boot_candidate && !nup_meta.updates))
                            t.issue = LibraryIssue::InvalidPackage;
                    }
                }
            } else if (t.format_tag == "NRO") {
                t.version = nro_meta.version;
                if (has_nro_meta && nro_meta.library_id) {
                    t.save_program = nro_meta.program_id;
                    t.program_id = nro_meta.library_id;
                }
            }
            else if (has_nacp) t.version = local.version;
            t.languages = has_nup_meta && nup_meta.supported_languages ? nup_meta.supported_languages :
                          has_nacp ? local.languages : 0u;
            if (t.issue != LibraryIssue::None) t.ready_to_launch = false;
            if (collision != entries_.end() && t.program_id && collision->program_id == t.program_id &&
                (collision->ready_to_launch || !t.ready_to_launch)) continue;
            AssignPaletteFromHash(t, Fnv1a(t.Identity()));
            ResolveArtwork(t, cover_folder, cfg.data_root);
            ArtworkService::ResolveChoice(t, cfg);
            if (!t.title_from_path) t.names.original = t.title;
            if (t.format_tag != "NRO") db.Resolve(t.program_id, t.names);
            if (!t.SelectLanguage(cfg.CatalogLanguage())) t.SetTitle(std::move(t.title));
            ResolveCoverInternal(cover_folder, t.id_key, t.program_id, matched_nup,
                                 has_nup_meta ? &nup_meta : nullptr, t.cover_path, t.cover_bytes);
            if (t.cover_path.empty() && t.cover_bytes.empty() && has_nro_meta && !nro_meta.icon_bytes.empty()) {
                t.cover_bytes = std::move(nro_meta.icon_bytes);
            }
            if (collision != entries_.end() && !collision->ready_to_launch && t.ready_to_launch &&
                t.program_id && t.program_id == collision->program_id) {
                t.id_key = name;
                *collision = std::move(t);
            } else entries_.push_back(std::move(t));
        }
    }

    ApplySort(cfg);
    size_t covers = 0, logos = 0, backgrounds = 0;
    for (const auto& t : entries_) {
        covers += !t.cover_bytes.empty() || !t.cover_path.empty();
        logos += t.embedded.logo || !t.logo_path.empty();
        backgrounds += t.embedded.background || !t.background_path.empty();
    }
    platform::Log("ui_lib: scanned %zu titles, icons=%zu logos=%zu backgrounds=%zu",
                  entries_.size(), covers, logos, backgrounds);
}

void GameLibrary::ResolveArtwork(TitleEntry& entry, const std::string& folder, const std::string& root) {
    // Check the same well-known locations in unpacked titles. Preserve read-only
    // support for the user's existing library on earlier installations.
    auto find = [&](const char* group, std::initializer_list<const char*> stems) -> std::string {
        if (!folder.empty()) {
            for (const char* suffix : {"", "/artwork", "/control", "/menu", "/romfs", "/romfs/artwork", "/romfs/menu"}) {
                const auto location = folder + suffix;
                if (*suffix && !DirExists(location)) continue;
                for (auto* name : stems)
                    if (auto p = FindFirstWithExts(location + "/" + name); !p.empty()) return p;
            }
        }
        const std::string dir = root + "/" + group + "/";
        struct stat st{};
        if (::stat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return {};
        if (entry.program_id) {
            char key[17]{};
            std::snprintf(key, sizeof(key), "%016llX", static_cast<unsigned long long>(entry.program_id));
            if (auto p = FindFirstWithExts(dir + key); !p.empty()) return p;
            if (auto p = FindFirstWithExts(dir + ToLower(key)); !p.empty()) return p;
        }
        const auto& key = entry.id_key;
        if (key.empty() || key.find_first_of("/\\") != std::string::npos) return {};
        if (auto p = FindFirstWithExts(dir + key); !p.empty()) return p;
        const auto lower = ToLower(key);
        if (lower.ends_with(".nup") || lower.ends_with(".nro"))
            return FindFirstWithExts(dir + key.substr(0, key.size() - 4));
        return {};
    };
    entry.logo_path = find("logos", {"logo", "wheel", "title_logo", "TitleLogo"});
    entry.background_path = find("backgrounds", {"background", "hero", "banner", "title_background", "TitleBackground"});
    ArtworkService::ResolveCached(entry, root + "/artwork");
}

std::vector<uint8_t> GameLibrary::ReadArtwork(const std::string& archive, const loader::DisplayImage& image,
                                              const std::string& local_file) {
    std::vector<uint8_t> bytes;
    if (image && image.size <= image.kMaxBytes && image.stored && image.stored <= image.kMaxBytes &&
        (image.zstd || image.stored == image.size)) {
        uint64_t size = 0;
        if (FileExists(archive, &size) && image.offset <= size && image.stored <= size - image.offset) {
            if (FILE* f = std::fopen(archive.c_str(), "rb")) {
                bytes.resize(image.stored);
                const bool read = !std::fseek(f, static_cast<long>(image.offset), SEEK_SET) &&
                                  std::fread(bytes.data(), 1, bytes.size(), f) == bytes.size();
                std::fclose(f);
                if (read && !image.zstd) return bytes;
                if (read) {
                    std::vector<uint8_t> decoded(image.size);
                    if (ZSTD_decompress(decoded.data(), decoded.size(), bytes.data(), bytes.size()) == image.size)
                        return decoded;
                }
                bytes.clear();
            }
        }
    }
    if (!local_file.empty()) ReadBytes(local_file.c_str(), bytes);
    return bytes;
}

const TitleEntry* GameLibrary::FindShortcut(const std::string& target) const {
    if (target.empty()) return nullptr;
    const TitleEntry* unavailable = nullptr;
    for (const auto& entry : entries_) {
        if (entry.id_key != target && entry.source_path != target && entry.exefs_dir != target &&
            entry.Identity() != target) continue;
        if (entry.ready_to_launch) return &entry;
        if (!unavailable) unavailable = &entry;
    }
    return unavailable;
}

void GameLibrary::ApplySort(const MariachiiConfig& cfg) {
    for (auto& e : entries_) {
        e.favorite = cfg.IsFavorite(e.Identity()) || cfg.IsFavorite(e.id_key);
    }
    std::stable_sort(entries_.begin(), entries_.end(), [&](const TitleEntry& a, const TitleEntry& b) {
        if (cfg.sort_mode == SortMode::Recent) {
            const auto ar = cfg.Rank(a.Identity()), br = cfg.Rank(b.Identity());
            if (ar != br) return ar < br;
            if (a.ready_to_launch != b.ready_to_launch) return a.ready_to_launch;
        }
        if (cfg.sort_mode == SortMode::FavoritesFirst) {
            if (a.favorite != b.favorite) return a.favorite > b.favorite;
            if (a.ready_to_launch != b.ready_to_launch) return a.ready_to_launch > b.ready_to_launch;
            return ToLower(a.title) < ToLower(b.title);
        }
        if (cfg.sort_mode == SortMode::ReadyFirst) {
            if (a.ready_to_launch != b.ready_to_launch) return a.ready_to_launch > b.ready_to_launch;
            if (a.favorite != b.favorite) return a.favorite > b.favorite;
            return ToLower(a.title) < ToLower(b.title);
        }
        return ToLower(a.title) < ToLower(b.title);
    });
}

void GameLibrary::ResolveCoverForSelection(const std::string& exefs_or_nup, const std::string& id_key,
                                           uint64_t program_id, std::string& out_path,
                                           std::vector<uint8_t>& out_bytes) {
    out_path.clear();
    out_bytes.clear();
    std::string folder;
    std::string matched_nup;
    if (loader::NroLoader::IsNroPath(exefs_or_nup.c_str())) {
        loader::NroMetadata nro_meta{};
        if (loader::NroLoader::ProbeMetadata(exefs_or_nup.c_str(), &nro_meta) && !nro_meta.icon_bytes.empty()) {
            out_bytes = std::move(nro_meta.icon_bytes);
            return;
        }
    }
    if (loader::NupArchive::IsNupPath(exefs_or_nup.c_str())) {
        matched_nup = exefs_or_nup;
        const size_t sl = exefs_or_nup.rfind('/');
        if (sl != std::string::npos) folder = exefs_or_nup.substr(0, sl);
    } else if (exefs_or_nup.size() >= 6 && exefs_or_nup.compare(exefs_or_nup.size() - 6, 6, "/exefs") == 0) {
        folder = exefs_or_nup.substr(0, exefs_or_nup.size() - 6);
    } else {
        folder = exefs_or_nup;
    }
    if (!folder.empty() && DirExists(folder)) {
        if (DIR* sub = ::opendir(folder.c_str())) {
            while (struct dirent* se = ::readdir(sub)) {
                if (se->d_name[0] == '.') continue;
                const std::string sl = ToLower(se->d_name);
                const std::string sf = folder + "/" + se->d_name;
                uint64_t fsz = 0;
                if (!FileExists(sf, &fsz)) continue;
                if (sl.ends_with(".nup") && matched_nup.empty()) {
                    uint64_t npid = 0;
                    if (loader::NupArchive::ProbeQuick(sf.c_str(), &npid) &&
                        (program_id == 0 || npid == program_id)) {
                        matched_nup = sf;
                    }
                }
            }
            ::closedir(sub);
        }
    }
    ResolveCoverInternal(folder, id_key, program_id, matched_nup, nullptr, out_path, out_bytes);
}

CacheStats GameLibrary::QueryCacheStats() {
    CacheStats s{};
    AccumDirStats("/data/mariachii/mesa_cache", s.shader_cache_files, s.shader_cache_bytes);
    if (DIR* d = ::opendir("/data/mariachii")) {
        while (struct dirent* e = ::readdir(d)) {
            std::string n = e->d_name;
            if (n.rfind("romfs_cache", 0) == 0 && n.ends_with(".idx")) {
                uint64_t sz = 0;
                if (FileExists("/data/mariachii/" + n, &sz)) {
                    ++s.romfs_index_files;
                    s.romfs_index_bytes += sz;
                }
            }
        }
        ::closedir(d);
    }
    if (DIR* sd = ::opendir("/data/mariachii/save")) {
        while (struct dirent* e = ::readdir(sd)) {
            if (e->d_name[0] != '.') ++s.save_dirs;
        }
        ::closedir(sd);
    }
    return s;
}

uint32_t GameLibrary::ClearShaderCache() {
    const uint32_t n = RemoveFilesInDir("/data/mariachii/mesa_cache", nullptr, nullptr);
    platform::Log("ui_lib: cleared shader cache (%u files)", n);
    return n;
}

uint32_t GameLibrary::ClearRomFsCaches() {
    const uint32_t n = RemoveFilesInDir("/data/mariachii", "romfs_cache", ".idx");
    platform::Log("ui_lib: cleared RomFS index caches (%u files)", n);
    return n;
}

} // namespace mariachii::ui
