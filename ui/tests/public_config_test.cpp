// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
#include "platform/ps5/log.h"
#include "ui/players.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace mariachii::platform {
void Log(const char*, ...) {}
}

int main() {
    using namespace mariachii::ui;
    char dir[] = "/tmp/mariachii-config-XXXXXX";
    if (!::mkdtemp(dir)) return 1;
    MariachiiConfig player;
    player.data_root = dir;
    bool ok = Players::Open(player) && player.download_artwork && !player.offline;
    ok &= player.overlay_size_pct == 80 && player.overlay_theme == OverlayTheme::Jardin;
    ok &= player.NeedsDownloadNotice() && !player.CanDownloadArt();
    // A user can pause requests before the first Home visit, without a profile.
    std::ofstream(player.data_root + "/offline.mode").close();
    ok &= Players::Open(player) && player.offline && player.download_artwork && !player.NeedsDownloadNotice();
    ok &= Players::SetOffline(player, false) && Players::Open(player) && !player.offline;
    std::ofstream(player.ProfileRoot() + "/config.ini") << "player=Test\noverlay_mode=2\noverlay_hotkey=1\n";
    ok &= Players::Open(player) && player.download_artwork;
    // Existing profiles keep their detail level and shortcut at the new minimum size.
    ok &= player.overlay_size_pct == 80 && player.overlay_theme == OverlayTheme::Jardin &&
          player.overlay_mode == OverlayMode::Compact && player.overlay_hotkey == 1;
    player.overlay_size_pct = 115;
    player.overlay_theme = OverlayTheme::Sol;
    ok &= player.NeedsDownloadNotice();
    player.downloads_explained = true;
    player.download_artwork = false;
    ok &= player.Save() && Players::Open(player) && !player.download_artwork;
    ok &= player.overlay_size_pct == 115 && player.overlay_theme == OverlayTheme::Sol;
    ok &= Players::Switch(player, 1, "Guest") && player.download_artwork && player.NeedsDownloadNotice();
    ok &= player.overlay_size_pct == 80 && player.overlay_theme == OverlayTheme::Jardin;
    ok &= Players::Switch(player, 0) && !player.download_artwork && !player.NeedsDownloadNotice();
    ok &= player.overlay_size_pct == 115 && player.overlay_theme == OverlayTheme::Sol;
    ok &= Players::Switch(player, 1) && player.download_artwork;
    ok &= Players::SetOffline(player, true) && Players::Open(player) && player.offline && player.download_artwork;
    ok &= Players::Switch(player, 0) && player.offline && !player.download_artwork;
    ok &= Players::SetOffline(player, false) && Players::Open(player) && !player.offline && !player.download_artwork;
    ok &= Players::Switch(player, 1) && !player.offline && player.download_artwork;
    ok &= !player.compile_timeout_guard;
    player.compile_timeout_guard = true;
    ok &= player.Save() && Players::Open(player) && player.compile_timeout_guard;
    for (const char* size : {"79", "98", "135", "105abc", "4294967396"}) {
        std::ofstream(player.ProfileRoot() + "/config.ini") << "overlay_theme=unknown\noverlay_size_pct=" << size << '\n';
        ok &= player.Load() && player.overlay_size_pct == 80 && player.overlay_theme == OverlayTheme::Jardin;
        ok &= !player.compile_timeout_guard;
    }
    std::filesystem::remove_all(dir);
    if (!ok) std::fprintf(stderr, "Unexpected standalone profile preference\n");
    return ok ? 0 : 1;
}
