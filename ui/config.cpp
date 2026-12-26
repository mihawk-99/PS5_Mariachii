// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/config.h"
#include "ui/avatars.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>

namespace mariachii::ui {

namespace {

std::string Trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

uint32_t ParseU32(const std::string& v, uint32_t def_val) {
    if (v.empty()) return def_val;
    char* end = nullptr;
    unsigned long x = std::strtoul(v.c_str(), &end, 10);
    return (end != v.c_str()) ? static_cast<uint32_t>(x) : def_val;
}

} // namespace

bool MariachiiConfig::Load(const char* path) {
    const auto location = ProfileRoot() + "/config.ini";
    if (!path) path = location.c_str();
    FILE* fp = std::fopen(path, "r");
    if (!fp) return false;
    favorites.clear();
    christmas_gift = false;
    compile_timeout_guard = false;
    download_events = true;
    downloads_explained = false;
    game_language = 0;
    overlay_theme = OverlayTheme::Jardin;
    overlay_size_pct = kMinOverlaySize;
    collections.clear();
    artwork.clear();
    last_played.clear();
    bool reading_shelf = false;
    unsigned saved_theme = kThemes;
    recent.clear();
    std::string mapping;
    bool circle_is_a = true;
    char buf[512]{};
    while (std::fgets(buf, sizeof(buf), fp)) {
        std::string line = Trim(buf);
        if (line.empty() || line[0] == '#' || line[0] == ';' || line[0] == '[') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = Trim(line.substr(0, eq));
        const std::string v = Trim(line.substr(eq + 1));

        if (k == "overlay_mode") {
            const uint32_t m = ParseU32(v, 3);
            overlay_mode = static_cast<OverlayMode>(m < static_cast<uint32_t>(OverlayMode::Count) ? m : 3u);
        } else if (k == "overlay_pos") {
            const uint32_t p = ParseU32(v, 0);
            overlay_pos = static_cast<OverlayPos>(p < static_cast<uint32_t>(OverlayPos::Count) ? p : 0u);
        } else if (k == "overlay_opacity_pct") {
            const uint32_t op = ParseU32(v, 82);
            overlay_opacity_pct = (op >= 40 && op <= 100) ? op : 82u;
        } else if (k == "overlay_theme") {
            overlay_theme = v == "sol" ? OverlayTheme::Sol : OverlayTheme::Jardin;
        } else if (k == "overlay_size_pct") {
            const auto pct = v.size() <= 3 && v.find_first_not_of("0123456789") == std::string::npos
                                 ? ParseU32(v, kMinOverlaySize) : kMinOverlaySize;
            overlay_size_pct = pct >= kMinOverlaySize && pct <= kMaxOverlaySize && pct % kOverlaySizeStep == 0
                                 ? pct : kMinOverlaySize;
        } else if (k == "vsync_locked_60") {
            vsync_locked_60 = (ParseU32(v, 1) != 0);
        } else if (k == "compile_timeout_guard") {
            compile_timeout_guard = (v == "1");
        } else if (k == "frame_gen_mode") {
            if (v == "off" || v == "Off" || v == "0") {
                frame_gen_mode = FrameGenMode::Off;
            } else if (v == "mihawkgen" || v == "MihawkGen" || v == "1") {
                frame_gen_mode = FrameGenMode::MihawkGen;
            } else if (v == "lsfg4" || v == "LSFG 4" || v == "LSFG4" || v == "2") {
                frame_gen_mode = FrameGenMode::Lsfg4;
            } else {
                const uint32_t m = ParseU32(v, static_cast<uint32_t>(FrameGenMode::MihawkGen));
                frame_gen_mode = (m < static_cast<uint32_t>(FrameGenMode::Count))
                                     ? static_cast<FrameGenMode>(m)
                                     : FrameGenMode::MihawkGen;
            }
        } else if (k == "frame_gen_target_fps") {
            frame_gen_target_fps = SanitizeFrameGenTargetFps(ParseU32(v, 120u));
        } else if (k == "tex_cache_mib") {
            const uint32_t mb = ParseU32(v, 2750);
            tex_cache_mib = (mb >= 2048 && mb <= 3200) ? mb : 2750u;
        } else if (k == "anisotropy_mode") {
            anisotropy_mode = std::min(ParseU32(v, 0), 3u);
        } else if (k == "shader_disk_cache") {
            shader_disk_cache = (ParseU32(v, 1) != 0);
        } else if (k == "guest_mem_mode") {
            guest_mem_mode = std::min(ParseU32(v, 0), 2u);
        } else if (k == "packer_mode") {
            packer_mode = std::min(ParseU32(v, 0), 2u);
        } else if (k == "startup_mode") {
            startup_mode = std::min(ParseU32(v, 0), 1u);
        } else if (k == "nintendo_ab_layout") {
            circle_is_a = (ParseU32(v, 1) != 0);
        } else if (k == "button_map") {
            mapping = v;
        } else if (k == "controller_colors" && v.size() == 3) {
            for (int i = 0; i < 3; ++i) finishes[i] = v[i] >= '0' && v[i] <= '7' ? v[i] - '0' : 0;
        } else if (k == "theme") {
            saved_theme = ParseU32(v, 0);
        } else if (k == "large_text") {
            large_text = ParseU32(v, 0) != 0;
        } else if (k == "high_contrast") {
            high_contrast = ParseU32(v, 0) != 0;
        } else if (k == "clear_hints") {
            clear_hints = ParseU32(v, 0) != 0;
        } else if (k == "profile_frame") {
            frame = std::min(ParseU32(v, 0), 3u);
        } else if (k == "seasonal_hat") {
            hat = std::min(ParseU32(v, 0), 4u);
        } else if (k == "collectible") {
            collectible = std::min(ParseU32(v, 0), 6u);
        } else if (k == "collection") {
            reading_shelf = AddCollection(v);
        } else if (k == "member" && reading_shelf && !v.empty()) {
            auto& shelf = collections.back();
            if (!shelf.Contains(v)) shelf.games.push_back(v);
        } else if (k == "art_choice") {
            const size_t split = v.find('|'), end = v.rfind('|');
            if (split && split < end) ChooseArt({v.substr(0, split), v.substr(split + 1, end - split - 1), v.substr(end + 1)});
        } else if (k == "dark") {
            dark = ParseU32(v,0) != 0;
        } else if (k == "music") {
            music = ParseU32(v,1) != 0;
        } else if (k == "sounds") {
            sounds = ParseU32(v,1) != 0;
        } else if (k == "clock24") {
            clock24 = ParseU32(v,0) != 0;
        } else if (k == "background_art") {
            background_art = ParseU32(v,1) != 0;
        } else if (k == "interface_language") {
            interface_language = InterfaceIndex(v);
        } else if (k == "game_language") {
            game_language = loader::GameLanguageIndex(v);
        } else if (k == "home_download_notice") {
            downloads_explained = v == "1";
        } else if (k == "download_artwork") {
            download_artwork = ParseU32(v,1) != 0;
        } else if (k == "download_events") {
            download_events = ParseU32(v,1) != 0;
        } else if (k == "christmas_gift") {
            christmas_gift = ParseU32(v,0) == 1;
        } else if (k == "show_logos") {
            show_logos = ParseU32(v,1) != 0;
        } else if (k == "avatar") {
            avatar = SafeAvatar(ParseU32(v, 0));
        } else if (k == "music_track") {
            music_track = 0;
            for (uint32_t i = 0; i < kMenuSongs.size(); ++i)
                if (v == kMenuSongs[i].file) music_track = i;
        } else if (k == "sound_volume") {
            sound_volume = std::min(ParseU32(v, 70), 100u);
        } else if (k == "music_volume") {
            volume = std::min(ParseU32(v,45),100u);
        } else if (k == "start_page") {
            start_page = std::min(ParseU32(v,0),2u);
        } else if (k == "player" && !v.empty()) {
            player = v.substr(0,18);
        } else if (k == "recent" && !v.empty() && recent.size() < 64) {
            if(std::find(recent.begin(),recent.end(),v)==recent.end()) recent.push_back(v);
        } else if (k == "stick_deadzone_pct") {
            const uint32_t dz = ParseU32(v, 10);
            stick_deadzone_pct = (dz <= 30u) ? dz : 10u;
        } else if (k == "overlay_hotkey") {
            overlay_hotkey = std::min(ParseU32(v, 0), 2u);
        } else if (k == "quit_hotkey") {
            quit_hotkey = std::min(ParseU32(v, 0), kQuitHotkeyCount - 1u);
        } else if (k == "sort_mode") {
            const uint32_t sm = ParseU32(v, 0);
            sort_mode = static_cast<SortMode>(sm < static_cast<uint32_t>(SortMode::Count) ? sm : 0u);
        } else if (k == "last_played") {
            last_played = v;
        } else if (k == "favorite" && !v.empty()) {
            if (!IsFavorite(v)) favorites.push_back(v);
        }
    }
    const bool read = !std::ferror(fp);
    if (std::fclose(fp) || !read) return false;
    SetTheme(saved_theme < kThemes ? saved_theme : unsigned(dark));
    buttons = PadMap::Default(circle_is_a);
    if (!mapping.empty()) buttons.Decode(mapping);
    if (!last_played.empty()) Remember(last_played);
    platform::Log("ui_cfg: loaded %s (overlay=%u pos=%u tex=%uMiB mem=%u packer=%u ab=%d quit_hk=%u)",
                  path, static_cast<unsigned>(overlay_mode), static_cast<unsigned>(overlay_pos),
                  tex_cache_mib, guest_mem_mode, packer_mode, buttons.target[1] == 1 ? 1 : 0, quit_hotkey);
    return true;
}

bool MariachiiConfig::Save(const char* path) const {
    if (!profile_ready) return false;
    const auto location = ProfileRoot() + "/config.ini";
    if (!path) path = location.c_str();
    const std::string tmp = std::string(path) + ".tmp";
    FILE* fp = std::fopen(tmp.c_str(), "w");
    if (!fp) {
        platform::Log("ui_cfg: WARN failed to save %s", path);
        return false;
    }
    std::fprintf(fp, "# PS5_Mariachii Configuration\n");
    std::fprintf(fp, "[Overlay]\n");
    std::fprintf(fp, "overlay_mode=%u\n", static_cast<unsigned>(overlay_mode));
    std::fprintf(fp, "overlay_pos=%u\n", static_cast<unsigned>(overlay_pos));
    std::fprintf(fp, "overlay_opacity_pct=%u\n", overlay_opacity_pct);
    std::fprintf(fp, "overlay_theme=%s\n", overlay_theme == OverlayTheme::Sol ? "sol" : "jardin");
    std::fprintf(fp, "overlay_size_pct=%u\n", overlay_size_pct);
    std::fprintf(fp, "\n[Graphics]\n");
    std::fprintf(fp, "vsync_locked_60=%u\n", vsync_locked_60 ? 1u : 0u);
    std::fprintf(fp, "compile_timeout_guard=%u\n", compile_timeout_guard ? 1u : 0u);
    std::fprintf(fp, "frame_gen_mode=%u\n", static_cast<unsigned>(frame_gen_mode));
    std::fprintf(fp, "frame_gen_target_fps=%u\n", SanitizeFrameGenTargetFps(frame_gen_target_fps));
    std::fprintf(fp, "tex_cache_mib=%u\n", tex_cache_mib);
    std::fprintf(fp, "anisotropy_mode=%u\n", anisotropy_mode);
    std::fprintf(fp, "shader_disk_cache=%u\n", shader_disk_cache ? 1u : 0u);
    std::fprintf(fp, "\n[System]\n");
    std::fprintf(fp, "guest_mem_mode=%u\n", guest_mem_mode);
    std::fprintf(fp, "packer_mode=%u\n", packer_mode);
    std::fprintf(fp, "startup_mode=%u\n", startup_mode);
    std::fprintf(fp, "\n[Controls]\n");
    std::fprintf(fp, "nintendo_ab_layout=%u\n", buttons.target[1] == 1 ? 1u : 0u);
    std::fprintf(fp, "controller_colors=%u%u%u\n", finishes[0], finishes[1], finishes[2]);
    std::fprintf(fp, "button_map=%s\n", buttons.Encode().c_str());
    std::fprintf(fp, "stick_deadzone_pct=%u\n", stick_deadzone_pct);
    std::fprintf(fp, "overlay_hotkey=%u\n", overlay_hotkey);
    std::fprintf(fp, "quit_hotkey=%u\n", quit_hotkey);
    std::fprintf(fp, "\n[Menu]\n");
    std::fprintf(fp, "dark=%u\nmusic=%u\nsounds=%u\nclock24=%u\n",
                 unsigned(dark),unsigned(music),unsigned(sounds),unsigned(clock24));
    std::fprintf(fp, "music_track=%s\nsound_volume=%u\n", kMenuSongs[SongIndex(music_track)].file, sound_volume);
    std::fprintf(fp, "interface_language=%s\n", kInterfaceLanguages[SafeInterface(interface_language)].tag);
    std::fprintf(fp, "game_language=%s\n", loader::kTitleLanguages[loader::SafeGameLanguage(game_language)].game_code);
    std::fprintf(fp, "home_download_notice=%u\n", unsigned(downloads_explained));
    std::fprintf(fp, "download_artwork=%u\n", unsigned(download_artwork));
    std::fprintf(fp, "download_events=%u\nchristmas_gift=%u\n", unsigned(download_events), unsigned(christmas_gift));
    std::fprintf(fp, "background_art=%u\nshow_logos=%u\navatar=%u\nmusic_volume=%u\nstart_page=%u\n",
                 unsigned(background_art),unsigned(show_logos),avatar,volume,start_page);
    std::fprintf(fp, "player=%s\n",player.c_str());
    std::fprintf(fp, "theme=%u\nlarge_text=%u\nhigh_contrast=%u\nclear_hints=%u\n", Theme(),
                 unsigned(large_text), unsigned(high_contrast), unsigned(clear_hints));
    std::fprintf(fp, "profile_frame=%u\nseasonal_hat=%u\ncollectible=%u\n", frame, hat, collectible);
    for (const auto& shelf : collections) {
        std::fprintf(fp, "collection=%s\n", shelf.name.c_str());
        for (const auto& key : shelf.games) std::fprintf(fp, "member=%s\n", key.c_str());
    }
    for (const auto& art : artwork)
        std::fprintf(fp, "art_choice=%s|%s|%s\n", art.key.c_str(), art.logo.c_str(), art.background.c_str());
    std::fprintf(fp, "\n[Library]\n");
    for (const auto& entry : recent) std::fprintf(fp, "recent=%s\n",entry.c_str());
    std::fprintf(fp, "sort_mode=%u\n", static_cast<unsigned>(sort_mode));
    if (!last_played.empty()) {
        std::fprintf(fp, "last_played=%s\n", last_played.c_str());
    }
    for (const auto& f : favorites) {
        std::fprintf(fp, "favorite=%s\n", f.c_str());
    }
    const bool written = std::fflush(fp) == 0 && ::fsync(::fileno(fp)) == 0 && !std::ferror(fp);
    if (std::fclose(fp) != 0 || !written || std::rename(tmp.c_str(), path) != 0) {
        std::remove(tmp.c_str());
        platform::Log("ui_cfg: WARN failed to save %s", path);
        return false;
    }
    return true;
}

void MariachiiConfig::Remember(const std::string& key) {
    if(key.empty()) return;
    last_played=key;
    recent.erase(std::remove(recent.begin(),recent.end(),key),recent.end());
    recent.insert(recent.begin(), key);
    if(recent.size()>64) recent.resize(64);
}

size_t MariachiiConfig::Rank(const std::string& key) const {
    return static_cast<size_t>(std::find(recent.begin(),recent.end(),key)-recent.begin());
}

bool MariachiiConfig::IsFavorite(const std::string& key) const {
    return std::find(favorites.begin(), favorites.end(), key) != favorites.end();
}

void MariachiiConfig::ToggleFavorite(const std::string& key) {
    auto it = std::find(favorites.begin(), favorites.end(), key);
    if (it != favorites.end()) {
        favorites.erase(it);
    } else {
        favorites.push_back(key);
    }
}

std::string MariachiiConfig::ProfileRoot() const {
    return profile ? data_root + "/profiles/" + std::to_string(profile) : data_root;
}

bool Collection::Contains(const std::string& key) const {
    return std::find(games.begin(), games.end(), key) != games.end();
}

void Collection::Toggle(const std::string& key) {
    if (!std::erase(games, key)) games.push_back(key);
}

bool MariachiiConfig::AddCollection(const std::string& name) {
    const auto label = Trim(name);
    if (label.empty() || label.size() > 30 || label.find_first_of("\r\n") != std::string::npos ||
        collections.size() >= kMaxCollections) return false;
    for (const auto& shelf : collections) if (shelf.name == label) return false;
    collections.push_back({label, {}});
    return true;
}

bool MariachiiConfig::MigrateGame(const std::string& old, const std::string& key) {
    if (old.empty() || old == key) return false;
    bool changed = false;
    auto replace = [&](auto& values) {
        auto first = std::find(values.begin(), values.end(), old);
        if (first == values.end()) return;
        changed = true;
        *first = key;
        auto found = std::find(values.begin(), values.end(), key);
        values.erase(std::remove(found + 1, values.end(), key), values.end());
    };
    replace(recent);
    replace(favorites);
    if (last_played == old) { last_played = key; changed = true; }
    for (auto& shelf : collections) replace(shelf.games);
    for (auto& art : artwork) if (art.key == old) { art.key = key; changed = true; }
    return changed;
}

const ArtChoice* MariachiiConfig::Choice(const std::string& key) const {
    for (const auto& art : artwork) if (art.key == key) return &art;
    return nullptr;
}

void MariachiiConfig::ChooseArt(ArtChoice choice) {
    if (choice.key.empty() || choice.key.find_first_of("|\r\n") != std::string::npos) return;
    for (const auto* file : {&choice.logo, &choice.background}) {
        if (file->size() > 100 || file->find_first_of("/\\|\r\n") != std::string::npos ||
            file->find("..") != std::string::npos) return;
    }
    std::erase_if(artwork, [&](const auto& item) { return item.key == choice.key; });
    if (!choice.logo.empty() || !choice.background.empty()) artwork.push_back(std::move(choice));
}

void MariachiiConfig::ApplyPreset(unsigned preset) {
    buttons = PadMap::Default(preset != 1);
    stick_deadzone_pct = 10;
    if (preset == 2) { // Use the triggers for the two primary face actions.
        buttons.Assign(7, 1);
        buttons.Assign(6, 0);
        stick_deadzone_pct = 5;
    } else if (preset == 3) {
        buttons.Assign(4, 7);
        buttons.Assign(5, 6);
        buttons.Assign(6, 5);
        buttons.Assign(7, 4);
    }
}

unsigned MariachiiConfig::Preset() const {
    for (unsigned i = 0; i < 4; ++i) {
        MariachiiConfig trial;
        trial.ApplyPreset(i);
        if (buttons.target == trial.buttons.target && stick_deadzone_pct == trial.stick_deadzone_pct) return i;
    }
    return 4;
}

} // namespace mariachii::ui
