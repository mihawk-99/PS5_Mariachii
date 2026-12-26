// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "loader/title_language.h"
#include "ui/interface_language.h"
#include "ui/pad_map.h"
#include "ui/menu_music.h"
#include <cstdint>
#include <string>
#include <vector>

namespace mariachii::ui {

enum class OverlayMode : uint32_t {
    Off = 0,
    Minimal = 1,  // FPS pill only
    Compact = 2,  // FPS + Frame Time + CPU/GPU
    Full = 3,     // 120 frame-time bars, CPU/GPU, memory and shader activity
    Count = 4
};

enum class OverlayTheme : uint8_t { Jardin, Sol };

enum class OverlayPos : uint32_t {
    TopLeft = 0,
    TopRight = 1,
    BottomLeft = 2,
    BottomRight = 3,
    Count = 4
};

enum class SortMode : uint32_t {
    FavoritesFirst = 0,
    TitleAZ = 1,
    ReadyFirst = 2,
    Recent = 3,
    Count = 4
};

enum class FrameGenMode : uint32_t {
    Off = 0,
    MihawkGen = 1,
    Lsfg4 = 2,
    Count = 3
};

struct Collection {
    std::string name;
    std::vector<std::string> games;
    bool Contains(const std::string& key) const;
    void Toggle(const std::string& key);
};

struct ArtChoice {
    std::string key, logo, background;
};

struct MariachiiConfig {
    static constexpr unsigned kPlayers = 8;
    static constexpr unsigned kThemes = 7;
    static constexpr unsigned kMaxCollections = 32;
    std::string data_root = "/data/mariachii";
    unsigned profile = 0;
    bool profile_ready = true; // False until a damaged player selection is explicitly resolved.
    std::string ProfileRoot() const;
    std::string DiaryPath() const { return ProfileRoot() + "/play-diary.txt"; }
    bool offline = false, large_text = false, high_contrast = false, clear_hints = false;
    uint32_t theme = 0, frame = 0, hat = 0, collectible = 0;
    unsigned Theme() const { return theme < 2 ? unsigned(dark) : theme; }
    void SetTheme(unsigned value) {
        theme = value < kThemes ? value : 0;
        dark = theme == 1 || theme == 3 || theme == 6;
    }
    std::vector<Collection> collections;
    std::vector<ArtChoice> artwork;
    bool AddCollection(const std::string& name);
    bool MigrateGame(const std::string& old_key, const std::string& key);
    const ArtChoice* Choice(const std::string& key) const;
    void ChooseArt(ArtChoice choice);
    void ApplyPreset(unsigned preset);
    unsigned Preset() const;
    // Performance Overlay
    OverlayMode overlay_mode = OverlayMode::Full;
    OverlayPos overlay_pos = OverlayPos::TopLeft;
    uint32_t overlay_opacity_pct = 82; // 60, 75, 82, 92
    OverlayTheme overlay_theme = OverlayTheme::Jardin;
    static constexpr int kMinOverlaySize = 80, kMaxOverlaySize = 130, kOverlaySizeStep = 5;
    uint32_t overlay_size_pct = kMinOverlaySize;

    // Graphics & Display
    bool vsync_locked_60 = true;
    bool compile_timeout_guard = false;
    FrameGenMode frame_gen_mode = FrameGenMode::MihawkGen; // Default: built-in adaptive MihawkGen
    uint32_t frame_gen_target_fps = 120;                   // Pure adaptive target FPS (60/75/90/120/144)
    uint32_t tex_cache_mib = 2750;     // 2500 (Base PS5), 2750 (PS5 Pro), 3000 (High)
    uint32_t anisotropy_mode = 0;      // 0=Auto, 1=4x, 2=8x, 3=16x
    bool shader_disk_cache = true;

    static constexpr uint32_t kFrameGenTargetPresets[] = {60u, 75u, 90u, 120u, 144u};
    static constexpr uint32_t kFrameGenTargetCount = 5u;
    static constexpr const char* kFrameGenDirRel = "framegen";
    static constexpr const char* kLsfg4DllName = "Lossless.dll";

    static const char* FrameGenModeName(FrameGenMode mode) {
        switch (mode) {
            case FrameGenMode::Off: return "Off";
            case FrameGenMode::MihawkGen: return "MihawkGen";
            case FrameGenMode::Lsfg4: return "LSFG 4";
            default: return "MihawkGen";
        }
    }

    static uint32_t SanitizeFrameGenTargetFps(uint32_t fps) {
        for (uint32_t p : kFrameGenTargetPresets) {
            if (fps == p) return p;
        }
        if (fps < 60u) return 60u;
        if (fps > 144u) return 144u;
        uint32_t best = 120u;
        uint32_t best_diff = 1000u;
        for (uint32_t p : kFrameGenTargetPresets) {
            const uint32_t d = (fps > p) ? (fps - p) : (p - fps);
            if (d < best_diff) {
                best_diff = d;
                best = p;
            }
        }
        return best;
    }

    static uint32_t FrameGenTargetIndex(uint32_t fps) {
        const uint32_t s = SanitizeFrameGenTargetFps(fps);
        for (uint32_t i = 0; i < kFrameGenTargetCount; ++i) {
            if (kFrameGenTargetPresets[i] == s) return i;
        }
        return 3u; // 120 FPS
    }

    // Memory & System
    uint32_t guest_mem_mode = 0;       // 0=9809 MiB (NX2 Default), 1=Auto Fit, 2=8192 MiB (Base PS5)
    uint32_t packer_mode = 0;          // 0=Auto (Smart Boot/Race), 1=Aggressive, 2=Off
    uint32_t startup_mode = 0;         // 0=Mariachii Frontend, 1=Auto-Launch Last Played

    // DualSense Controls
    PadMap buttons{};
    uint32_t stick_deadzone_pct = 10;  // 5, 10, 15
    uint32_t overlay_hotkey = 0;       // 0=L3+R3, 1=Touchpad Click, 2=Disabled
    uint32_t quit_hotkey = 0;          // 0=Touchpad+L1, 1=Touchpad+R1, 2=Touchpad+Options, 3=L1+R1+Options, 4=L3+R3+L1+R1, 5=Disabled

    static constexpr uint32_t kQuitHotkeyCount = 6;

    static const char* QuitHotkeyName(uint32_t mode) {
        switch (mode) {
            case 0: return "Touchpad + L1";
            case 1: return "Touchpad + R1";
            case 2: return "Touchpad + Options";
            case 3: return "L1 + R1 + Options";
            case 4: return "L3 + R3 + L1 + R1";
            case 5: return "Disabled";
            default: return "Touchpad + L1";
        }
    }

    static std::string QuitShortcut(uint32_t mode, unsigned language) {
        const std::string_view binding(QuitHotkeyName(mode));
        if (binding.starts_with("Touchpad"))
            return Words(language).touchpad + std::string(binding.substr(8));
        return Translate(language, binding.data());
    }

    // PS5 ScePadData button mask required to trigger the Quit-to-Main-Menu shortcut (0 = disabled).
    static uint32_t QuitHotkeyButtonMask(uint32_t mode) {
        constexpr uint32_t kL3 = 0x00000002u;
        constexpr uint32_t kR3 = 0x00000004u;
        constexpr uint32_t kOptions = 0x00000008u;
        constexpr uint32_t kL1 = 0x00000400u;
        constexpr uint32_t kR1 = 0x00000800u;
        constexpr uint32_t kTouchpad = 0x00100000u;
        switch (mode) {
            case 0: return kTouchpad | kL1;
            case 1: return kTouchpad | kR1;
            case 2: return kTouchpad | kOptions;
            case 3: return kL1 | kR1 | kOptions;
            case 4: return kL3 | kR3 | kL1 | kR1;
            case 5: return 0u;
            default: return kTouchpad | kL1;
        }
    }

    // Library and appearance
    bool dark = false, music = true, sounds = true, clock24 = false;
    bool background_art = true, show_logos = true, download_artwork = true;
    bool download_events = true, christmas_gift = false;
    // Version one of the Home disclosure is recorded independently for each player.
    bool downloads_explained = false;
    bool NeedsDownloadNotice() const {
        return profile_ready && !offline && !downloads_explained && (download_artwork || download_events);
    }
    bool CanDownloadArt() const {
        return profile_ready && !offline && downloads_explained && download_artwork;
    }
    uint32_t finishes[3]{};
    uint32_t avatar = 0, volume = 45, start_page = 0;
    uint32_t interface_language = 0;
    uint32_t game_language = 0; // Control-data slot, independent of Home and the library.
    unsigned CatalogLanguage() const {
        return loader::SafeLanguage(loader::LanguageTag(kInterfaceLanguages[SafeInterface(interface_language)].tag));
    }
    uint32_t music_track = 0, sound_volume = 70;
    std::string player = "Player";
    std::vector<std::string> recent;
    void Remember(const std::string& key);
    size_t Rank(const std::string& key) const;
    SortMode sort_mode = SortMode::Recent;
    std::string last_played;           // folder name or path
    std::vector<std::string> favorites;

    static constexpr const char* kConfigPath = "/data/mariachii/config.ini";

    bool Load(const char* path = nullptr);
    bool Save(const char* path = nullptr) const;

    bool IsFavorite(const std::string& key) const;
    void ToggleFavorite(const std::string& key);
};

} // namespace mariachii::ui
