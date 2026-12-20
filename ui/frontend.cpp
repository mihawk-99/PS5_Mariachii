#include "ui/frontend.h"
#ifndef MARIACHII_PUBLIC_BUILD
#include "ui/tests/home_preview.h"
#endif
#include "ui/menu.h"
#include "ui/theme.h"
#include <sys/stat.h>
#include "ui/creator.h"
#include "ui/artwork.h"
#include "ui/menu_audio.h"
#include "platform/ps5/log.h"
#include "platform/ps5/pad_state.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <unistd.h>



namespace mariachii::ui {
namespace {

constexpr const char* kModeFile = "/data/mariachii/frontend_test.flag";
#ifdef MARIACHII_PUBLIC_BUILD
constexpr const char* kPreviewPath = nullptr;
#else
constexpr const char* kPreviewPath = "/data/mariachii/ui_preview.ppm";
#endif

LaunchSelection Choose(const TitleEntry& entry, const MariachiiConfig& cfg) {
    LaunchSelection sel;
    sel.launch = entry.ready_to_launch;
    sel.title = entry.title;
    sel.id_key = entry.id_key;
    sel.exefs_dir = entry.exefs_dir;
    sel.program_id = entry.program_id;
    sel.cover_tex_id = entry.cover_tex_id;
    sel.quit_hotkey = cfg.quit_hotkey;
    sel.interface_language = cfg.interface_language;
    sel.game_language = cfg.LanguageFor(entry.Identity());
    sel.dark = cfg.dark;
    std::memcpy(sel.accent_a, entry.accent_a, sizeof(sel.accent_a));
    std::memcpy(sel.accent_b, entry.accent_b, sizeof(sel.accent_b));
    std::memcpy(sel.monogram, entry.monogram, sizeof(sel.monogram));
    return sel;
}

#ifndef MARIACHII_PUBLIC_BUILD
// The menu-only smoke test uses the real navigation and rendering path. It never
// saves settings, deletes data or starts a title. The legacy empty flag still boots.
LaunchSelection Preview(GameLibrary& lib, UiRenderer& renderer, MenuAudio& audio, MariachiiConfig cfg,
                        FrontendMode mode) {
    const bool launch = mode == FrontendMode::TestLaunch;
    const bool test_art = mode == FrontendMode::TestArtwork;
    // Automated input must never accept a new player's disclosure.
    if (!cfg.downloads_explained) cfg.offline = true;
    const bool motion = mode == FrontendMode::TestMotion;
    ArtworkService artwork(cfg.data_root + "/artwork");
    cfg.start_page = 0;
    cfg.SetTheme(0);
    if (motion) {
        cfg.background_art = cfg.show_logos = true;
        cfg.favorites.clear();
        lib.ApplySort(cfg);
    }
    if (test_art) {
        // Render first run with an in-memory library. Real packages and the
        // user's configuration are never moved or modified for this preview.
        GameLibrary empty;
        Menu welcome(empty, cfg);
        welcome.LoadImages(renderer);
        welcome.Draw(renderer, 0.f);
        const bool captured = renderer.PresentStandaloneFrame("/data/mariachii/ui_export_setup.ppm");
        welcome.ReleaseImages(renderer);
        if (!captured) {
            platform::Log("ui_preview: FAIL setup");
            return {};
        }
    }
    Menu menu(lib, cfg);
    menu.LoadImages(renderer);
    const auto start = platform::NowNs();
    bool ok = true;
    auto tick = start;
    float now = 0;
    auto frame = [&](int key = -1, const char* name = nullptr, float turn = 0.f, float delta = -1.f) {
        if (!ok) return;
        MenuInput input{};
        if (key >= 0) {
            input.pressed = input.held = PadMap::masks[key];
            input.directions = input.held & 0xf0u;
        }
        input.sticks[2] = turn;
        if (motion && menu.Current() == Page::Test) {
            input.held |= PadMap::masks[0] | PadMap::masks[7];
            input.triggers[0] = .32f;
            input.triggers[1] = .86f;
            input.sticks[0] = -.71f;
            input.sticks[1] = .60f;
            input.sticks[3] = -.39f;
        }
        // Time the live samples against the console clock. Isolate consecutive
        // visual samples from the synchronous cost of copying each image.
        const auto stamp = platform::NowNs();
        now += delta < 0 ? static_cast<float>(stamp - tick) * 1e-9f : delta;
        tick = stamp;
        if (menu.Step(input, now) != MenuAction::None) {
            ok = false;
            return;
        }
        if (test_art) {
            const bool changed = artwork.Update(lib, cfg, menu.Selected(), menu.Current() == Page::Language);
            menu.UpdateArtwork(changed, artwork.Progress());
        }
        audio.Update(cfg, menu.Sound(), menu.PlayingSong());
        menu.Draw(renderer, now);
        if (menu.InStudio() && !renderer.Studio().Buttons()) {
            ok = false;
            return;
        }
        char path[112]{};
        if (name) std::snprintf(path, sizeof(path), "/data/mariachii/ui_%s.ppm", name);
        ok = renderer.PresentStandaloneFrame(name ? path : nullptr);
        if (motion && name) tick = platform::NowNs();
    };
    // Capture the grid after the tile lift and row animation. The motion
    // walkthrough records the intermediate frames separately.
    auto grid = [&](const char* name) {
        for (int k = 0; ok && k < 36; ++k) frame();
        frame(-1, name);
    };
    auto sample = [&](const char* name, bool navigate = false) {
        for (int k = 0; k < 14; ++k) frame();
        constexpr int count = 90;
        uint64_t times[count]{};
        const auto t0 = platform::NowNs();
        auto prev = t0;
        unsigned late = 0, moves = 0, delayed = 0, missing = 0;
        for (int k = 0; k < count && ok; ++k) {
            const int move = navigate && k % 3 == 0 ? ((k / 36) % 2 ? 14 : 15) : -1;
            frame(move, nullptr, menu.InStudio() ? (k < count / 2 ? .42f : -.42f) : 0.f);
            if (navigate) {
                const bool ready = menu.ArtworkReady();
                moves += move >= 0;
                delayed += move >= 0 && !ready;
                missing += !ready;
            }
            const auto now = platform::NowNs();
            times[k] = now - prev;
            prev = now;
            if (times[k] > 25'000'000ull) ++late;
        }
        if (!ok || prev <= t0) return;
        if (navigate) {
            platform::Log("ui_art_test: moves=%u first_frame_misses=%u unready_frames=%u checked_frames=%d",
                          moves, delayed, missing, count);
            if (missing && lib.Entries().size() <= UiRenderer::kArtPairs) ok = false;
        }
        std::sort(times, times + count);
        platform::Log("ui_sample: %s presents=%d rate=%.2f p50=%.2f p95=%.2f max=%.2f over25ms=%u", name, count,
                      1e9 * count / (prev - t0), times[45] * 1e-6, times[85] * 1e-6, times[89] * 1e-6, late);
    };
    if (motion) {
        auto shot = [&](const char* name, float dt, int button = -1) { frame(button, name, 0, dt); };
        auto wait_art = [&] {
            for (int i = 0; ok && menu.PreparingArtwork() && i < 480; ++i) frame();
            ok &= !menu.PreparingArtwork();
        };
        wait_art();
        if (!menu.Selected()) ok = false;
        menu.StartIntro(now);
        audio.Update(cfg, MenuSound::Startup);
        shot("motion_intro", .50f);
        shot("motion_home", .95f);
        sample("home");
        if (lib.Entries().size() > 1) {
            sample("carousel", true);
            wait_art();
            shot(nullptr, .50f);
            shot(nullptr, .36f);
            for (int i = 0; i < 14 && ok; ++i) {
                char name[40];
                std::snprintf(name, sizeof(name), "motion_move%02d", i);
                shot(name, 1.f / 60, i == 0 ? 15 : -1);
            }
            wait_art();
            shot("motion_next", .42f);
        }
        const auto selected = menu.Selected() ? menu.Selected()->id_key : "";
        shot(nullptr, .15f, 5);
        shot("motion_lift", .135f);
        shot("motion_grid", .40f);
        shot(nullptr, .06f, 4);
        shot(nullptr, .45f);
        ok &= menu.Selected() && selected == menu.Selected()->id_key;
        shot(nullptr, .15f, 6);
        ok &= menu.Current() == Page::Art;
        shot("motion_gallery", .54f);
        shot(nullptr, .18f, 15);
        wait_art();
        shot("motion_gallery_next", .57f);
        shot(nullptr, .17f, 1);
        shot("motion_sleep", 37);
        shot(nullptr, 24);
        ok &= menu.Slideshow();
        shot("motion_idle", 1.06f);
        sample("slideshow");
        shot(nullptr, 9.1f);
        wait_art();
        shot("motion_slide", 1.52f);
        shot(nullptr, .12f, 0);
        ok &= menu.Current() == Page::Browse && menu.Selected() && selected == menu.Selected()->id_key;
        shot(nullptr, .5f, 3);
        shot("motion_star", .29f);
        ok &= menu.Selected() && menu.Selected()->favorite;
        shot(nullptr, .87f, 7);
        shot("motion_diary", .40f);
        ok &= menu.Current() == Page::Diary;
        sample("diary");
        shot(nullptr, .1f, 4);
        shot("motion_calendar", .36f);
        shot(nullptr, .1f, 1);
        shot(nullptr, .1f, 9);
        shot(nullptr, .1f);
        shot("motion_settings", .34f);
        for (int i = 0; i < 3; ++i) frame(13);
        frame(0);
        shot("motion_display", .40f);
        frame(1);
        frame(13);
        frame(0);
        frame(0);
        frame(3);
        for (int i = 0; i < 10; ++i) frame(-1, nullptr, .65f, 1.f / 40);
        frame(9, "motion_inputs", .65f);
        frame();
        ok &= menu.Current() == Page::Studio;
        frame(1);
        frame(1);
        frame(1);
        shot(nullptr, .6f);
        ok &= menu.Current() == Page::Browse;
        for (size_t i = 0; menu.Selected() && !menu.Selected()->ready_to_launch && i < lib.Entries().size(); ++i)
            frame(15);
        wait_art();
        if (ok && menu.StartLaunch(now)) {
            shot("motion_flight", .18f);
            shot("motion_arrive", .30f);
            ok &= menu.LaunchReady();
            shot(nullptr, .02f, 1);
            ok &= !menu.Launching();
        } else ok = false;
        renderer.WaitIdle();
        menu.ReleaseImages(renderer);
        platform::Log("ui_motion: %s entries=%zu launch=0", ok ? "PASS" : "FAIL", lib.Entries().size());
        return {};
    }
    if (test_art) {
        frame();
        bool captured_progress = false;
        while (ok && artwork.Busy() && platform::NowNs() - start < 260'000'000'000ull) {
            const auto p = artwork.Progress();
            if (!captured_progress && p.percent >= 15 && p.percent < 90) {
                frame(-1, "export_progress");
                captured_progress = true;
            } else frame();
        }
        frame();
        if (artwork.Busy()) ok = false;
        for (unsigned n = 0; n < 480 && menu.PreparingArtwork(); ++n) frame();
        if (menu.PreparingArtwork()) ok = false;
        if (menu.Slideshow()) frame(1);
        const size_t count = std::min(lib.Entries().size(), size_t(UiRenderer::kArtPairs));
        unsigned pairs = 0, composed = 0, missed = 0;
        // Capture the first presented frame of each move, before any settling delay.
        // The timing sample below is separate so readback cannot inflate its results.
        for (size_t j = 0; j < count && ok; ++j) {
            char name[40];
            std::snprintf(name, sizeof(name), "export_art%zu", j);
            frame(j ? 15 : -1, name);
            if (!menu.ArtworkReady()) ++missed;
            const auto* entry = menu.Selected();
            if (entry && (entry->embedded.logo || !entry->logo_path.empty()) &&
                (entry->embedded.background || !entry->background_path.empty())) {
                ++pairs;
                if (entry->cover_tex_id < 0) ++composed;
            }
            if (j == 1) {
                frame(-1, "export_follow1");
                frame(-1, "export_follow2");
            }
            // The first frame may still show the outgoing art. Also capture
            // the destination and verify that it belongs to the selected game.
            for (unsigned n = 0; ok && n < 180 && menu.LoadingArtwork(); ++n) frame();
            std::snprintf(name, sizeof(name), "export_settled%zu", j);
            frame(-1, name, 0.f, .45f);
            if (!entry || menu.SceneKey() != entry->id_key || !menu.ArtworkReady() || menu.Dissolve() < 1.f)
                ok = false;
        }
        platform::Log("ui_art_test: sampled=%zu pairs=%u composed=%u first_frame_misses=%u", count, pairs,
                      composed, missed);
        if (missed && lib.Entries().size() <= UiRenderer::kArtPairs) ok = false;
        if (count > 1) sample("carousel", true);
        frame(5);
        frame(4);
        for (unsigned n = 0; n < 120 && menu.LoadingArtwork(); ++n) frame();
    }
    if (!launch) {
        sample("home");
        frame(-1, "export_home");
        if (lib.Entries().size() > 1) {
            frame(15);
            for (unsigned i = 0; i < 16; ++i) frame();
            frame(-1, "export_next");
            frame(14);
        }
        frame(5);
        grid("export_grid");
        frame(4);
    }
    if (launch) {
        frame(-1, "01_library");
        if (menu.Selected()) {
            frame(2, "02_drawer");
            frame(1);
        }
    }
    frame(9, launch ? "03_settings" : "export_settings");
    if (!launch) {
        sample("settings");
        frame(15);
        frame(1, "export_night");
        frame(9);
        frame(14);
        frame(13);
        frame(0, "export_audio");
        const auto saved_track = cfg.music_track;
        frame(0);
        for (size_t i = 0; i < kMenuSongs.size(); ++i) {
            const auto expected = (saved_track + i) % kMenuSongs.size();
            if (!audio.Available(expected) || menu.PlayingSong() != expected) ok = false;
            for (int j = 0; j < 17; ++j) frame();
            if (cfg.music && cfg.volume && !audio.WasMixed(expected)) ok = false;
            if (i == 1) frame(-1, "export_songs");
            frame(13);
        }
        frame(1);
        if (cfg.music_track != saved_track || menu.PlayingSong() != saved_track) ok = false;
        frame(1);
        frame(13);
        frame(0, "export_overlay");
        frame(1);
        frame(13);
        frame(0, "export_display");
        const bool vsync = cfg.vsync_locked_60;
        frame(0, "export_vsync");
        if (cfg.vsync_locked_60 == vsync) ok = false;
        frame(0);
        if (cfg.vsync_locked_60 != vsync) ok = false;
        if (test_art) {
            // This preview owns a private configuration. Commit one language
            // through the same buttons used by the player, then restore it.
            const unsigned saved_language = cfg.interface_language;
            frame(12);
            frame(12, "export_downloads");
            frame(1);
            for (int i = 0; i < 3; ++i) frame(13);
            auto choose = [&](unsigned target, const char* capture) {
                frame(0, capture);
                if (menu.Current() != Page::Language) ok = false;
                const int steps = int(target) - int(cfg.interface_language);
                for (int n = 0; ok && n < std::abs(steps); ++n) frame(steps > 0 ? 15 : 14);
                frame(0);
                if (cfg.interface_language != target || menu.Current() != Page::Settings) ok = false;
            };
            choose(InterfaceIndex("ja"), "export_language");
            frame(-1, "export_settings_ja");
            if (!renderer.HasTitleGlyph(U'日') || !renderer.HasTitleGlyph(U'語')) ok = false;
            frame(1);
            while (ok && artwork.Busy() && platform::NowNs() - start < 275'000'000'000ull) frame();
            if (artwork.Busy()) ok = false;
            frame();
            frame(5);
            for (unsigned n = 0; ok && n < 180 && menu.LoadingArtwork(); ++n) frame();
            grid("export_localized");
            if (lib.Entries().size() > 10) {
                frame(13);
                frame(13);
                grid("export_localized_more");
            }
            size_t translated = 0, embedded = 0, offline = 0, supplemental = 0;
            for (const auto& t : lib.Entries()) {
                translated += t.names.Translation(2) != nullptr;
                embedded += loader::NameIn(t.names.embedded, 2) != nullptr;
                offline += loader::NameIn(t.names.offline, 2) != nullptr;
                supplemental += loader::NameIn(t.names.supplemental, 2) != nullptr;
            }
            platform::Log("ui_gamedb: preview titles=%zu localized=%zu embedded=%zu offline=%zu "
                          "by_name=%zu", lib.Entries().size(), translated, embedded, offline, supplemental);
            frame(4);
            frame(9);
            for (int n = 0; n < 6; ++n) frame(13);
            choose(saved_language, nullptr);
            for (int n = 0; n < 3; ++n) frame(12);
            frame(0);
        }
        frame(1);
    } else {
        frame(13);
        frame(13);
        frame(13);
    }
    frame(13);
    frame(0, launch ? "04_system" : "export_controls");
    if (!launch) {
        frame(0, "export_dual");
        sample("dual");
        frame(9);
        frame(5, "export_joy");
        sample("joy");
        frame(5, "export_pro");
        sample("pro");
        frame(9);
        frame(2, "export_map");
        frame(1);
        frame(1);
        frame(1);
        frame(13);
        frame(0);
        sample("profile");
        // Exercise the real picker using Preview's private copy of the profile.
        const auto saved_avatar = cfg.avatar;
        constexpr const char* sheets[]{"export_avatars", "export_avatars_fiesta", "export_avatars_legends",
                                       "export_avatars_snacks", "export_avatars_space",
                                       "export_avatars_friends", "export_avatars_christmas"};
        static_assert(std::size(sheets) == kMaxAvatarGroups);
        const auto starting_group = menu.AvatarCandidate() / kAvatarsPerGroup;
        const auto tabs = menu.AvatarTabs();
        for (unsigned i = 0; ok && i < tabs; ++i) {
            if (i) frame(5);
            const auto group = (starting_group + i) % tabs;
            if (menu.Current() != Page::Profile || cfg.avatar != saved_avatar ||
                menu.AvatarCandidate() / kAvatarsPerGroup != group) ok = false;
            frame(-1, sheets[group], 0, .3f);
        }
        frame(1);
        if (cfg.avatar != saved_avatar || menu.Current() != Page::Settings) ok = false;
        frame(0);
        frame(4);
        const auto chosen = menu.AvatarCandidate();
        frame(0);
        if (cfg.avatar != chosen || chosen / kAvatarsPerGroup != (starting_group + tabs - 1) % tabs) ok = false;
        frame(0);
        frame(-1, "export_avatar_selected", 0, .3f);
        frame(5);
        const auto returned = menu.AvatarCandidate();
        frame(0);
        if (cfg.avatar != returned || returned / kAvatarsPerGroup != starting_group ||
            menu.Current() != Page::Settings) ok = false;
        cfg.avatar = saved_avatar;
        frame(1, "export_return");
    }
    renderer.WaitIdle();
    LaunchSelection sel;
    for (auto& t : lib.Entries()) {
        if (!t.ready_to_launch) continue;
        sel = Choose(t, cfg);
        break;
    }
    if (ok && sel.launch)
        MariachiiFrontend::PresentLoadingFrame(&renderer, sel, "Getting ready", .68f, 1.4f,
                                               launch ? "/data/mariachii/ui_05_loader.ppm"
                                                      : "/data/mariachii/ui_export_loader.ppm");
    if (!launch || !ok) sel = {};
    menu.ReleaseImages(renderer, sel.cover_tex_id);
    platform::Log("ui_preview: %s launch=%d", ok ? "PASS" : "FAIL", sel.launch ? 1 : 0);
    return sel;
}
#endif
} // namespace

FrontendMode MariachiiFrontend::ReadMode() {
    FILE* file = std::fopen(kModeFile, "rb");
    if (!file) return FrontendMode::Normal;
    char mode[48]{};
    if (std::fgets(mode, sizeof(mode), file)) mode[std::strcspn(mode, "\r\n")] = 0;
    std::fclose(file);
    if (std::strcmp(mode, "home-once") == 0) return FrontendMode::HomeOnce;
#ifdef MARIACHII_PUBLIC_BUILD
    return FrontendMode::Normal;
#else
    if (std::strcmp(mode, "menu-art") == 0) return FrontendMode::TestArtwork;
    if (std::strcmp(mode, "menu-motion") == 0) return FrontendMode::TestMotion;
    if (std::strcmp(mode, "menu-experience") == 0) return FrontendMode::TestHome;
    if (std::strcmp(mode, "menu-only") == 0) return FrontendMode::TestMenu;
    return FrontendMode::TestLaunch;
#endif
}

bool MariachiiFrontend::SkipShortcut() {
    MariachiiFrontend startup;
    if (!startup.InitPad()) return false;
    // A newly opened pad can report a connected but neutral first sample.
    int connected_samples = 0;
    for (int i = 0; i < 12; ++i) {
        const auto in = startup.PollPad(platform::NowNs());
        if (in.SkipShortcut()) return true;
        if (startup.connected_ && ++connected_samples == 3) break;
        ::usleep(15000);
    }
    return false;
}

bool MariachiiFrontend::InitPad() {
    pads_.Init();
    if (pads_.AnyOpen()) {
        platform::Log("ui_pad: DualSense ready (open=%u)", pads_.OpenCount());
        return true;
    }
    return false;
}

void MariachiiFrontend::ShutdownPad() {
    pads_.Shutdown();
    connected_ = false;
}

MenuInput MariachiiFrontend::PollPad(uint64_t now) {
    MenuInput in{};
    if (!pads_.AnyOpen()) {
        if (now < retry_at_) return in;
        retry_at_ = now + 1'000'000'000ull;
        if (!InitPad()) return in;
    } else {
        pads_.Refresh(now);
    }
    platform::PadSample samples[platform::kMaxControllers];
    bool conn[platform::kMaxControllers];
    const uint32_t conn_mask = pads_.ReadAll(samples, conn);
    if (conn_mask == 0u) {
        connected_ = false;
        return in;
    }
    auto axis = [](uint8_t a) { return (static_cast<int>(a) - 128) / (a > 128 ? 127.f : 128.f); };
    for (uint32_t i = 0u; i < platform::kMaxControllers; ++i) {
        if (!conn[i]) continue;
        const auto& d = samples[i];
        in.held |= PadMap::WithTriggers(d.buttons, d.l2, d.r2);
        const float t0 = d.l2 / 255.f;
        const float t1 = d.r2 / 255.f;
        if (t0 > in.triggers[0]) in.triggers[0] = t0;
        if (t1 > in.triggers[1]) in.triggers[1] = t1;
        const float s0 = axis(d.left_x);
        const float s1 = axis(d.left_y);
        const float s2 = axis(d.right_x);
        const float s3 = axis(d.right_y);
        if (std::fabs(s0) > std::fabs(in.sticks[0])) in.sticks[0] = s0;
        if (std::fabs(s1) > std::fabs(in.sticks[1])) in.sticks[1] = s1;
        if (std::fabs(s2) > std::fabs(in.sticks[2])) in.sticks[2] = s2;
        if (std::fabs(s3) > std::fabs(in.sticks[3])) in.sticks[3] = s3;
    }
    if (in.Down(6) && in.triggers[0] == 0.f) in.triggers[0] = 1.f;
    if (in.Down(7) && in.triggers[1] == 0.f) in.triggers[1] = 1.f;
    uint32_t dirs = in.held & 0xf0u;
    if (in.sticks[0] < -.55f) dirs |= PadMap::masks[14];
    if (in.sticks[0] > .55f) dirs |= PadMap::masks[15];
    if (in.sticks[1] < -.55f) dirs |= PadMap::masks[12];
    if (in.sticks[1] > .55f) dirs |= PadMap::masks[13];
    // Suppress the shortcut still held when returning from a game.
    if (!connected_) {
        connected_ = true;
        platform::Log("ui_pad: controller connected");
        previous_ = in.held;
        repeat_ = dirs;
        next_repeat_ = now + 420'000'000ull;
    }
    in.pressed = in.held & ~previous_;
    previous_ = in.held;
    if (dirs != repeat_) {
        in.directions = dirs & ~repeat_;
        repeat_ = dirs;
        next_repeat_ = now + 300'000'000ull;
    } else if (dirs && now >= next_repeat_) {
        in.directions = dirs;
        next_repeat_ = now + 120'000'000ull;
    }
    return in;
}
LaunchSelection MariachiiFrontend::Run(gpu::VkContext* vk, UiRenderer* ren, MariachiiConfig& cfg,
                                       const char* error, FrontendMode mode, const char* initial_toast,
                                       const LaunchProblem& problem) {
    if (!vk || !ren || !ren->IsReady()) return {};
    ren->ClearDynamicTextures();
    const bool once = mode == FrontendMode::HomeOnce;
    const auto start_page = cfg.start_page;
    GameLibrary library;
    library.Scan(cfg);
#ifndef MARIACHII_PUBLIC_BUILD
    if (mode == FrontendMode::TestHome) {
        ArtworkService cached;
        auto offline = cfg;
        offline.offline = true;
        const auto start = platform::NowNs();
        do {
            cached.Update(library, offline, nullptr);
            if (cached.Busy()) ::usleep(3000);
        } while (cached.Busy() && platform::NowNs() - start < 10000000000ull);
        cached.Update(library, offline, nullptr);
        cached.Stop();
        auto present = [&](const char* name) {
            char path[112]{};
            if (name) std::snprintf(path, sizeof(path), "/data/mariachii/ui_check_%s.ppm", name);
            return ren->PresentStandaloneFrame(name ? path : nullptr);
        };
        auto backup = [&](const MariachiiConfig& player, uint64_t program) {
            return BackUpAfterPlay(ren, player, program);
        };
        const bool ok = test::CheckHome(library, *ren, cfg.data_root, SaveStore::UsbRoot(), present, backup);
        platform::Log("ui_preview: %s launch=0", ok ? "PASS" : "FAIL");
        return {};
    }
#endif
    auto audio = std::make_unique<MenuAudio>();
    bool audio_ok = audio->Start(cfg);
#ifndef MARIACHII_PUBLIC_BUILD
    if (mode == FrontendMode::TestLaunch || mode == FrontendMode::TestMenu ||
        mode == FrontendMode::TestArtwork || mode == FrontendMode::TestMotion)
        return Preview(library, *ren, *audio, cfg, mode);
#endif
    ArtworkService artwork(cfg.data_root + "/artwork");
    if (once) cfg.start_page = 0;
    Menu menu(library, cfg);
    cfg.start_page = start_page;
    menu.Explain(problem);
    menu.LoadImages(*ren);
    menu.LoadDiary();
    const bool welcome = !error && !initial_toast && !library.Entries().empty();
    bool intro_pending = welcome && cfg.NeedsDownloadNotice();
    if (welcome && !intro_pending) {
        menu.StartIntro();
        audio->Update(cfg, MenuSound::Startup);
    }
    InitPad();
    if (error && *error) menu.Notify(error);
    else if (initial_toast && *initial_toast) menu.Notify(initial_toast);
    else if (!audio_ok && cfg.music) menu.Notify("Music is unavailable");
    const auto start = platform::NowNs();
    uint64_t save_at = 0;
    LaunchSelection result;
    unsigned failures = 0, frame = 0;
    bool captured = false;
    platform::Log("ui_menu: interactive ready entries=%zu audio=%u once=%u", library.Entries().size(),
                  unsigned(audio_ok), unsigned(once));
    for (;;) {
        const uint64_t now = platform::NowNs();
        const float seconds = static_cast<float>(now - start) * 1e-9f;
        auto input = PollPad(now);
        const auto action = menu.Step(input, seconds);
        if (intro_pending && !cfg.NeedsDownloadNotice()) {
            intro_pending = false;
            menu.StartIntro(seconds);
            audio->Update(cfg, MenuSound::Startup);
        } else {
            audio->Update(cfg, menu.Sound(), menu.PlayingSong());
        }
        if (menu.Sound() != MenuSound::None && cfg.music && !audio->Available(menu.PlayingSong()))
            menu.Notify("Song unavailable");
        if (action == MenuAction::RetryArt) {
            artwork.Stop();
        } else if (action == MenuAction::ClearArtwork) {
            menu.BeginArtworkClear(artwork);
        } else if (action == MenuAction::Refresh || action == MenuAction::PlayerChanged ||
                   action == MenuAction::ArtCleared || action == MenuAction::ArtClearFailed) {
            artwork.Stop();
            menu.ReleaseImages(*ren);
            library.Scan(cfg);
            if (action == MenuAction::PlayerChanged) {
                menu.ResetProfile();
                save_at = 0;
            } else menu.Reload();
            if (action == MenuAction::ArtCleared) menu.Notify(Words(cfg.interface_language).art_cleared);
            if (action == MenuAction::ArtClearFailed) menu.Notify(Words(cfg.interface_language).art_clear_failed);
            menu.LoadImages(*ren);
        } else if (action == MenuAction::Play && menu.Selected()) {
            struct stat st{};
            if (::stat(menu.Selected()->exefs_dir.c_str(), &st)) menu.MarkMissing();
            else menu.StartLaunch(seconds);
        }
        // Keep the selection stable until the transition completes or Circle cancels it.
        menu.UpdateDownloads(*ren, artwork);
        // Coalesce repeats from volume, color and other sliders. No menu writes during gameplay.
        if (menu.Changed() && menu.Current() != Page::Themes) {
            if (!save_at || input.pressed || input.directions) save_at = now + 400'000'000ull;
            if (now >= save_at) {
                if (!cfg.Save()) menu.Notify("Couldn't save settings");
                if (menu.Diary().Changed() && !menu.Diary().Save(cfg.DiaryPath().c_str())) menu.Notify("Couldn't save play diary");
                menu.Saved();
                save_at = 0;
            }
        }
        menu.Draw(*ren, seconds);
        const bool capture = once && !captured && seconds >= 1.30f &&
                             menu.Current() == Page::Browse && !menu.Launching() &&
                             (!menu.LoadingArtwork() || seconds >= 5.f);
        if (!ren->PresentStandaloneFrame(capture ? kPreviewPath : nullptr)) {
            if (++failures > 5) break;
            continue;
        }
        failures = 0;
        captured |= capture;
        ++frame;
        if (once && frame == 1 && ReadMode() == FrontendMode::HomeOnce) std::remove(kModeFile);
        if (menu.LaunchReady() && menu.Selected()) {
            result = Choose(*menu.Selected(), cfg);
            const auto pair = menu.LaunchImages();
            result.fanart = pair.background;
            result.wheel = pair.logo;
            cfg.Remember(menu.Selected()->Identity());
            if (!cfg.Save()) platform::Log("ui_menu: could not save preferences");
            if (menu.Diary().Changed() && !menu.Diary().Save(cfg.DiaryPath().c_str())) platform::Log("ui_diary: could not save favorites");
            break;
        }
    }
    artwork.Stop();
    audio.reset();
    ShutdownPad();
    menu.ReleaseImages(*ren, result.cover_tex_id, result.wheel, result.fanart);
    return result;
}

bool MariachiiFrontend::BackUpAfterPlay(UiRenderer* renderer, const MariachiiConfig& cfg, uint64_t program) {
    const auto profile = cfg.ProfileRoot();
    using Result = SaveStore::Result;
    const auto success = [](Result r) { return r == Result::Ok || r == Result::Empty; };
    MenuJobs worker;
    MenuJobs::Work job;
    job.action = MenuJobs::Action::Automatic;
    job.profile = profile;
    job.program = program;
    if (!renderer || !renderer->IsReady() || !worker.Start(std::move(job)))
        return success(SaveStore(profile, program).Backup(SaveStore::Kind::Automatic));

    // Fast backups need no interstitial. Slow ones must not look like a frozen last frame.
    const auto start = platform::NowNs();
    const auto& colors = kPalettes[cfg.Theme()];
    MenuJobs::Reply reply;
    while (!worker.Poll(reply)) {
        const float elapsed = float(platform::NowNs() - start) * 1e-9f;
        if (elapsed < .14f) {
            ::usleep(2000);
            continue;
        }
        renderer->BeginBuild();
        renderer->DrawGradientRect(0, 0, 1920, 1080, 0, Color::Hex(colors.base), Color::Hex(colors.paper), 2);
        renderer->DrawIcon(UiIcon::Spinner, 960, 464, 86, Color::Hex(colors.primary),
                           Color::Hex(colors.soft), elapsed * 4.f);
        renderer->DrawText(960, 558, Words(cfg.interface_language).backing_up,
                           cfg.large_text ? 42 : 36, Color::Hex(colors.ink), true, TextAlign::Center, 1580);
        renderer->DrawText(960, 638, cfg.player.c_str(), 25, Color::Hex(colors.muted), false, TextAlign::Center);
        if (!renderer->PresentStandaloneFrame()) ::usleep(16000);
    }
    return success(reply.result);
}

void MariachiiFrontend::PresentLoadingFrame(UiRenderer* r, const LaunchSelection& sel, const char* stage,
                                            float progress, float elapsed, const char* capture_path,
                                            const char* detail) {
    if (!r || !r->IsReady()) return;
    const bool dark = sel.dark;
    const auto ink = Color::Hex(dark ? 0xf4f8ff : 0x132842);
    const auto muted = Color::Hex(dark ? 0xc1d1e9 : 0x4b617f);
    const auto a = sel.accent_a, b = sel.accent_b;
    const auto p = std::clamp(progress, 0.f, 1.f);
    r->BeginBuild();
    DrawLaunchPlate(*r, dark, sel.cover_tex_id, sel.fanart, sel.wheel, sel.title.c_str(), sel.monogram, a, b);
    r->DrawRect(584, 705, 752, 10, 5, ink.WithAlpha(.12f));
    r->DrawGradientRect(584, 705, std::max(12.f, p * 752), 10, 5, Color::Hex(0xff913b), Color::Hex(0xff4665),
                        1);
    r->DrawIcon(UiIcon::Spinner, 601, 763, 33, muted, {0, 0, 0, 0}, elapsed * 6.28f);
    r->DrawText(633, 746, Translate(sel.interface_language, stage ? stage : "Getting ready"),
                24, muted, false, TextAlign::Left, 530);
    char value[36]{};
    std::snprintf(value, sizeof(value), "%d%%", int(p * 100 + .5f));
    r->DrawText(1336, 746, value, 24, ink, true, TextAlign::Right);
    if (detail && detail[0]) {
        r->DrawText(960, 790, detail, 20, muted, false, TextAlign::Center, 752);
    }
    if (sel.quit_hotkey < 5) {
        const auto hint =
            std::string(Words(sel.interface_language).return_hint) + " " +
            MariachiiConfig::QuitShortcut(sel.quit_hotkey, sel.interface_language);
        r->DrawText(960, 885, hint.c_str(), 22, muted, false, TextAlign::Center);
    }
    const float split = 960 + (r->MeasureText(kGitHubProfile, 21, true) - XCreditWidth(*r, 21)) * .5f;
    r->DrawText(split - 22, 995, kGitHubProfile, 21, ink, true, TextAlign::Right);
    r->DrawRect(split, 994, 1.5f, 32, 0, ink.WithAlpha(.25f));
    DrawXCredit(*r, split + 22, 1010, 21, ink);
    r->PresentStandaloneFrame(capture_path);
}
} // namespace mariachii::ui
