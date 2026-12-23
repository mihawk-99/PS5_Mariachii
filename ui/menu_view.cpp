// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/menu.h"
#include "ui/creator.h"
#include "ui/perf_overlay.h"
#include "ui/theme.h"
#include "host/linux/paths.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <string_view>

namespace mariachii::ui {
namespace {
constexpr char kAppName[] = "Mariachii";
constexpr Color H(uint32_t hex, float alpha = 1) {
    return Color::Hex(hex, alpha);
}
constexpr Color clear{0, 0, 0, 0};
constexpr Color white = H(0xffffff), coral = H(0xff4c64), gold = H(0xffca41);
constexpr auto Center = TextAlign::Center, Left = TextAlign::Left, Right = TextAlign::Right;
enum Glyph {
    Search,
    Music,
    Muted,
    Settings,
    Star,
    More,
    Qr,
    ChevronLeft,
    ChevronRight,
    ChevronDown,
    Clock,
    Player,
    Check,
    Close,
    Sort,
    Sun,
    Moon,
    Volume,
    Sound,
    Pad,
    Grid,
    Display,
    Sliders,
    Overlay,
    Sparkle,
    Keyboard,
    Back,
    List,
    Info,
    GitHub,
    Hat
};
struct Finish {
    const char* title;
    uint32_t primary, accent = 0;
};
constexpr Finish colors[3][8]{{{"Glacier White", 0xeff0f7},
                               {"Midnight Black", 0x26262b},
                               {"Cosmic Red", 0xb51c43},
                               {"Starlight Blue", 0x36b5e1},
                               {"Galactic Purple", 0x7253a6},
                               {"Nova Pink", 0xe83f8a}, {"Oro", 0xffbe43}, {"Aurora", 0x51e4d0, 0x7752e1}},
                              {{"Light Blue & Light Red", 0x84cefb, 0xff866c},
                               {"Light Purple & Light Green", 0xb8a3e3, 0xb3edbc},
                               {"Poppy & Azure", 0xf45243, 0x4caaeb},
                               {"Mint & Rose", 0x74e5cb, 0xf3a7c2},
                               {"Pearl White", 0xe9ecf4},
                               {"Graphite", 0x393b41}, {"Oro", 0xffbe43}, {"Aurora", 0x51e4d0, 0x7752e1}},
                              {{"Graphite", 0x323337},
                               {"Pearl White", 0xe5e5e9},
                               {"Slate Blue", 0x335176},
                               {"Berry", 0x822739},
                               {"Forest", 0x245247},
                               {"Lavender", 0x8d80a8}, {"Oro", 0xffbe43}, {"Aurora", 0x51e4d0, 0x7752e1}}};
std::string TimeText(bool clock24, const std::tm& local) {
    char buf[32] = "";
    if (clock24) std::snprintf(buf, sizeof(buf), "%02d:%02d", local.tm_hour, local.tm_min);
    else
        std::snprintf(buf, sizeof(buf), "%d:%02d %s", (local.tm_hour + 11) % 12 + 1, local.tm_min,
                      local.tm_hour < 12 ? "AM" : "PM");
    return buf;
}
std::string Percent(unsigned n) {
    return std::to_string(n) + "%";
}
} // namespace

class MenuPainter {
    Menu& m;
    UiRenderer& r;
    const MariachiiConfig& c;
    const InterfaceText& words;
    const char* tabs[3]{words.home, words.library, words.favorites};
    const char* sort_names[4]{words.favorites_first, words.by_title, words.ready_first, words.recent};
    const TitleEntry* t;
    const bool dark;
    const ThemeColors& palette;
    const Color ink, muted, base, paper, soft, accent, stroke, button, primary, secondary;
    Atmosphere atmosphere;
    float star_x = 0;

public:
    MenuPainter(Menu& menu, UiRenderer& renderer)
        : m(menu), r(renderer), c(menu.cfg_), words(Words(c.interface_language)), t(menu.Selected()), dark(c.dark),
          palette(kPalettes[c.Theme()]),
          ink(H(c.high_contrast ? (dark ? 0xffffff : 0x090914) : palette.ink)),
          muted(H(c.high_contrast ? (dark ? 0xf9f9ff : 0x191629) : palette.muted)),
          base(H(palette.base)), paper(H(palette.paper)), soft(H(palette.soft)), accent(H(palette.accent)),
          stroke(ink.WithAlpha(c.high_contrast ? .42f : .14f)), button(H(palette.button)),
          primary(H(palette.primary)), secondary(H(palette.secondary)) {
        const auto lighting = [&](const Menu::Scene& scene) {
            const auto* entry = Find(scene);
            const int art = scene.pair.background >= 0 ? scene.pair.background : entry ? entry->cover_tex_id : -1;
            return Atmosphere::For(m.today_.month, m.local_.tm_hour + m.local_.tm_min / 60.f,
                                   r.Dominant(art), dark);
        };
        atmosphere = lighting(m.scene_);
        if (!m.outgoing_.key.empty())
            atmosphere.accent = Blend(lighting(m.outgoing_).accent, atmosphere.accent, m.Dissolve());
        if (c.Theme() >= 2) atmosphere.accent = Blend(atmosphere.accent, primary, .75f);
    }
    void Draw();

private:
    // Keep localized labels whole. Titles and user-entered text can still elide.
    void Text(float x, float cy, const char* label, float size, Color color, bool bold = false,
              TextAlign align = Left, float width = 0) {
        if (c.large_text && width > 0 && size >= 18 && size <= 35) size *= 1.18f;
        if (width > 0) {
            const float length = r.MeasureText(label, size, bold);
            if (length > width) size = std::max(16.f, size * (width - 1) / length);
        }
        r.DrawText(x, cy - size * .704f, label, size, color, bold, align, width);
    }
    void Text(float x, float cy, const std::string& s, float size, Color color, bool bold = false,
              TextAlign align = Left, float width = 0) {
        if (c.large_text && width > 0 && size >= 18 && size <= 35) size *= 1.14f;
        r.DrawText(x, cy - size * .704f, s.c_str(), size, color, bold, align, width);
    }
    void Icon(Glyph id, float cx, float cy, float size, Color tint, float rotation = 0) {
        if (r.RightToLeft() && (id == ChevronLeft || id == ChevronRight))
            id = id == ChevronLeft ? ChevronRight : ChevronLeft;
        const float u = float(id % 8) / 8, v = float(id / 8) / 4;
        r.DrawRegion(m.glyphs_, cx - size * .5f, cy - size * .5f, size, size, 0, u, v, u + .125f, v + .25f,
                     tint, rotation);
    }
    void Circle(float x, float y, float d, Color color) {
        r.DrawRect(x - d * .5f, y - d * .5f, d, d, d * .5f, color);
    }
    void Portrait(uint32_t index, float cx, float cy, float size, bool focus, bool alive = false) {
        index = SafeAvatar(index);
        const float since = m.now_ - m.motion_.favorite;
        const float cheer = alive && since < 1.25f ? Smooth(since / .18f) * Smooth((1.25f - since) / .22f) : 0;
        const float sleep = alive ? Smooth((m.now_ - m.motion_.activity - 33) / 3.f) : 0.f;
        const float tick = std::fmod(m.now_ + index * .5f, 5.71f);
        const float blink = alive ? Smooth(1.f - std::abs(tick - 3.4f) / .125f) : 0;
        const float expression = cheer > 0 ? -cheer : std::max(sleep, blink);
        size *= 1.f + .105f * cheer;
        cy -= cheer * (3 + 5 * std::sin(since * 10.f)) - sleep * std::sin(m.now_ * 2) * 1.9f;
        r.DrawShadow(cx - size * .5f, cy - size * .5f + 5, size, size, size / 2, H(0x081327, .24f), 13);
        Circle(cx, cy, size + 8, white);
        const bool bonus = alive && c.collectible && (m.page_ != Page::Profile || size < 100);
        if (bonus) Prize(c.collectible, cx, cy, size);
        else if (index < kAvatarCount)
            r.DrawPortrait(m.avatars_[index / kAvatarsPerGroup], index, cx, cy, size, expression);
        else if (FriendAvatar(index) && m.friend_ready_[index - kFriendsFirst])
            Image(UiRenderer::kFriends + int(index - kFriendsFirst), cx - size / 2, cy - size / 2, size, size, size / 2);
        else if (ChristmasAvatar(index) && m.christmas_ready_) {
            const unsigned cell = index - kChristmasFirst;
            const float u = (cell % kAvatarColumns) / float(kAvatarColumns);
            const float v = (cell / kAvatarColumns) / float(kAvatarRows);
            r.DrawRegion(UiRenderer::kChristmas, cx - size / 2, cy - size / 2, size, size, size / 2,
                         u + .0005f, v + .0005f, u + 1.f / kAvatarColumns - .0005f, v + 1.f / kAvatarRows - .0005f);
        } else {
            const auto* item = FriendAvatar(index) ? &kFriendsList[index - kFriendsFirst] : nullptr;
            r.DrawGradientRect(cx - size / 2, cy - size / 2, size, size, size / 2,
                               H(item ? item->color : 0x027883), H(0x112044), 2);
            if (item) Text(cx, cy, std::string(1, item->name[0]), size * .55f, gold, true, Center);
            else Icon(Sparkle, cx, cy, size * .54f, white);
        }
        if (alive) Frame(cx, cy, size);
        if (focus) Ring(cx - size * .5f, cy - size * .5f, size, size, size / 2);
        if (sleep > 0) {
            const float rise = std::sin(m.now_ * 2) * 5;
            Text(cx + 48, cy - 19 + rise, "z", 16, ink.WithAlpha(sleep), true);
            Text(cx + 59, cy - 35 + rise, "Z", 21, ink.WithAlpha(sleep), true);
        }
        if (cheer > 0) {
            Icon(Sparkle, cx + 53, cy - 30, 30 * cheer, gold);
            Icon(Sparkle, cx - 49, cy + 20, 22 * cheer, coral);
        }
    }
    void Ring(float x, float y, float w, float h, float radius) {
        r.DrawRect(x - 5, y - 5, w + 10, h + 10, radius + 5, clear, paper, 5);
        r.DrawRect(x - 9, y - 9, w + 18, h + 18, radius + 9, clear, ink, 4);
    }
    void Image(int id, float x, float y, float width, float height, float radius = 0) {
        float aspect = r.Aspect(id);
        if (!aspect) return;
        float u = std::min(width / height / aspect, 1.f) * .5f,
              v = std::min(aspect * height / width, 1.f) * .5f;
        r.DrawRegion(id, x, y, width, height, radius, .5f - u, .5f - v, .5f + u, .5f + v);
    }
    void Card(const TitleEntry& entry, float x, float y, float size, bool focus, float radius = 23) {
        r.DrawShadow(x, y + 11, size, size, radius, H(0x051737, dark ? .55f : .20f), 21);
        const auto pair = entry.cover_tex_id < 0 ? m.images_.Card(entry) : HomeImages::Pair{};
        if (entry.cover_tex_id >= 0) {
            Image(entry.cover_tex_id, x, y, size, size, radius);
        } else if (pair.background >= 0 || pair.logo >= 0) {
            // No package icon. Compose a square tile from the same cached artwork.
            if (pair.background >= 0) Image(pair.background, x, y, size, size, radius);
            else r.DrawGradientRect(x, y, size, size, radius, soft, paper, 2);
            if (pair.logo >= 0 && r.Aspect(pair.logo) > 0) {
                const float a = r.Aspect(pair.logo);
                const float w = std::min(size * .89f, size * .53f * a), h = w / a;
                const float cy = pair.background >= 0 ? .67f : .5f;
                if (pair.background >= 0)
                    r.DrawGradientRect(x, y, size, size, radius, H(0x051026, 0), H(0x051026, .66f));
                r.DrawGameLogo(pair.logo, x + (size - w) * .5f, y + size * cy - h * .5f, w, h,
                               pair.background >= 0 || dark);
            }
        } else {
            const auto* a = entry.accent_a;
            const auto* b = entry.accent_b;
            r.DrawGradientRect(x, y, size, size, radius, {a[0], a[1], a[2], 1}, {b[0], b[1], b[2], 1}, 2);
            r.DrawGradientRect(x, y, size, size, radius, H(0x15223d, 0), H(0x102037, .46f));
            Icon(Hat, x + size * .5f, y + size * .30f, size * .35f, white);
            Text(x + size * .5f, y + size * .62f, entry.monogram, size * .215f, white, true, Center,
                 size * .85f);
            Text(x + size * .5f, y + size * .843f, entry.title, size * .072f, white, true, Center, size * .85f);
        }
        if (entry.favorite) {
            Circle(x + size - 35, y + size - 35, 49, H(0x0d2039, .91f));
            r.DrawIcon(UiIcon::Star, x + size - 35, y + size - 35, 32, gold);
        }
        if (focus) Ring(x, y, size, size, radius);
    }
    float Hint(float right, float cy, UiIcon id, const char* label) {
        const Color face[]{H(0x3387ed), H(0xf04662), H(0xe051a1), H(0x00988a)};
        const float size = c.large_text || c.clear_hints ? 25 : 21;
        const float length = std::min(298.f, r.MeasureText(label, size, c.clear_hints));
        const float x = right - length - (c.clear_hints ? 34 : 28);
        if (c.clear_hints) r.DrawRect(x - 25, cy - 27, right - x + 42, 54, 16, soft, stroke, 2);
        const float px = std::min(size, size * length / std::max(1.f, r.MeasureText(label, size, c.clear_hints)));
        r.DrawText(right, cy - px * .704f, label, px, c.clear_hints ? ink : muted, c.clear_hints, Right, length + 2);
        r.DrawIcon(id, x, cy, c.clear_hints ? 42 : 34, face[static_cast<int>(id)], ink.WithAlpha(.065f));
        return x - (c.clear_hints ? 60 : 55);
    }
    void Shoulder(float cx, float cy, const char* s, float w = 38) {
        r.DrawRect(cx - w * .5f, cy - 13, w, 26, 7, paper.WithAlpha(.58f), muted.WithAlpha(.58f), 1.35f);
        Text(cx, cy, s, 15, ink, true, Center);
    }
    void Credits(float x, float y, float room, bool centered = false) {
        if (room <= 0) return;
        const float github = 47 + r.MeasureText(kGitHubProfile, 21, true) + 43;
        const float length = github + 47 + XCreditWidth(r, 21);
        const float s = std::min(1.f, room / length);
        if (centered) x += (room - length * s) * .5f;
        Icon(GitHub, x + 17 * s, y, 35 * s, ink);
        Text(x + 47 * s, y, kGitHubProfile, 21 * s, ink, true);
        x += github * s;
        Icon(Qr, x - 15 * s, y, 26 * s, ink);
        r.DrawRect(x + 21 * s, y - 16 * s, 1.5f, 32 * s, 0, ink.WithAlpha(.22f));
        DrawXCredit(r, x + 47 * s, y, 21 * s, ink);
    }
    const char* Control(const char* label) const { return Translate(c.interface_language, label); }
    const char* ModelName(unsigned model) const {
        return model == 0 ? words.gamepad : model == 1 ? "Joy-Con 2" : "Pro Controller";
    }
    std::string Physical(unsigned index) const {
        if (index == 8) return std::string("Create / ") + words.touchpad;
        return Control(PadMap::physical[index]);
    }
    void Flag(unsigned index, float x, float y, float w);
    void LanguagePanel();
    void Welcome();
    void Header();
    void Footer();
    const TitleEntry* Find(const Menu::Scene& scene) const;
    void Backdrop(const Menu::Scene& scene, float alpha, bool full);
    void Lockup(const TitleEntry& shown, HomeImages::Pair pair, float x);
    void Tiles();
    void FlyingStar();
    void Intro();
    void Art();
    void Launch();
    void Diary();
    void Hero();
    void Gallery();
    void SettingsPanel();
    void ProfilePanel();
    void AvatarTabs(unsigned group);
    void KeyboardPanel();
    void AboutPanel();
    void LicensesPanel();
    void FrameGenSetupPanel();
    void Studio();
    void MappingPanel();
    void ArtworkPanel();
    void ThemeDecor(bool home);
    void Bunting(float start, float end, float y, float drop, float span);
    void ThemePanel();
    void Prize(unsigned number, float x, float y, float size);
    void Frame(float x, float y, float size);
    void Details();
    void Collections();
    void SavePanel();
    void ArtPanel();
    void DecisionPanel();
    void PlayerPanel();
    void RewardPanel();
    void MemoryCard();
    void BusyPanel();
    void DownloadPanel(bool clearing);
    void MorePanels();
    void Scroller(float x, float y, float h, int first, int amount, int count);
    void Toast();
    void Panel(float x, float y, float w, float h, const std::string& title) {
        r.DrawShadow(x, y + 25, w, h, 36, H(0x02162b, .25f), 62);
        r.DrawGradientRect(x, y, w, h, 36, paper, Blend(paper, base, .51f));
        if (m.page_ == Page::Options)
            Text(x + 46, y + 65, title, 37, ink, true, Left, w - 160);
        else Text(x + 46, y + 65, title.c_str(), 37, ink, true, Left, w - 160);
        Circle(x + w - 63, y + 65, 48, soft);
        r.DrawIcon(UiIcon::Circle, x + w - 63, y + 65, 30, H(0xf04662));
    }
    void Row(float x, float cy, float width, int i, const char* title, Glyph id, const std::string& value = {},
             int toggle = -1, bool danger = false);
};

void MenuPainter::Flag(unsigned index, float x, float y, float w) {
    const float h = w * .75f, radius = w * .145f;
    constexpr unsigned columns = 8, rows = kInterfaceCount / columns;
    constexpr float su = 1.f / columns, sv = 1.f / rows;
    const float u = (index % columns) * su, v = (index / columns) * sv;
    constexpr float du = .5f / (192 * columns), dv = .5f / (144 * rows);
    r.DrawShadow(x, y + 3, w, h, radius, H(0x101a32, .17f), 7);
    r.DrawRegion(m.flags_, x, y, w, h, radius, u + du, v + dv, u + su - du, v + sv - dv);
    r.DrawGradientRect(x, y, w, h, radius, H(0xffffff, .14f), H(0x0b1d3e, .07f));
    r.DrawRect(x, y, w, h, radius, clear, ink.WithAlpha(.13f), 1.4f);
}

void MenuPainter::LanguagePanel() {
    const bool game = m.page_ == Page::GameLanguage;
    const float x = game ? 148 : 96, y = game ? 75 : 46, w = 1920 - x * 2, h = 1080 - y * 2;
    Panel(x, y, w, h, game ? words.game_language : words.choose_language);
    Text(x + 48, y + (game ? 124 : 109), game ? words.game_language_hint : words.language_hint,
         game ? 23 : 22, muted, false, Left, w - (game ? 106 : 384));
    if (!game) {
        const float sway = std::sin(m.now_ * 1.65f) * 2;
        const float cx = x + w - 228, cy = y + 74 + sway;
        const auto leaf = Blend(H(0x17a184), accent, .24f);
        for (float side : {-1.f, 1.f}) {
            r.DrawPetal(cx + side * 59, cy + 3, 78, side * 1.2f, leaf, true);
            r.DrawPetal(cx + side * 36, cy - 20, 58, side * .71f, leaf.WithAlpha(.62f), true);
            Icon(Sparkle, cx + side * 98, cy - side * 12, 17 + side * sway, secondary);
        }
        for (unsigned i = 0; i < 6; ++i) {
            const float a = i * 1.0472f + sway * .025f;
            Circle(cx + 21 * std::cos(a), cy + 21 * std::sin(a), 27, Blend(primary, coral, .46f));
        }
        Circle(cx, cy, 26, paper);
        Circle(cx, cy, 18, gold);
    }
    const unsigned count = game ? std::size(kGameGrid) : kInterfaceCount;
    const unsigned columns = game ? kGameColumns : kInterfaceColumns;
    const unsigned selected = game ? GameLanguageCell(c.game_language) : SafeInterface(c.interface_language);
    const float gap = game ? 16 : 11, start = game ? 176 : 149;
    const float width = (w - 86 + 18) / columns - 18;
    const float height = game ? 91 : (h - start - 109 + gap) / kInterfaceRows - gap;
    for (unsigned i = 0; i < count; ++i) {
        const float left = x + 43 + (i % columns) * (width + 18);
        const float top = y + start + (i / columns) * (height + gap);
        const bool current = i == selected, focus = i == unsigned(m.row_);
        const auto locale = game ? GameChoice(kGameGrid[i]) : InterfaceChoice(i);
        if (focus) {
            r.DrawShadow(left, top + 5, width, height, 20, H(0x071b41, .25f), 13);
            r.DrawGradientRect(left, top, width, height, 20, button, Blend(button, accent, .36f), 1);
            r.DrawRect(left - 3, top - 3, width + 6, height + 6, 23, clear, primary, 2);
        } else {
            r.DrawRect(left, top, width, height, 20, current ? accent.WithAlpha(.12f) : soft,
                       current ? accent.WithAlpha(.60f) : ink.WithAlpha(c.high_contrast ? .33f : .05f),
                       current ? 2 : 1);
        }
        const float cy = top + height * .5f;
        Flag(locale.flag, left + 18, cy - 24, 64);
        const auto fg = focus ? base : ink;
        const auto sub = focus ? base.WithAlpha(.88f) : muted;
        Text(left + 100, cy - 13, locale.native, 23, fg, true, Left, width - 146);
        Text(left + 100, cy + 15, locale.english, 17, sub, false, Left, width - 142);
        if (current) {
            Circle(left + width - 28, cy, 28, coral);
            Icon(Check, left + width - 28, cy, 18, white);
        }
    }
    r.DrawRect(x + 44, y + h - 88, w - 88, 1, 0, stroke);
    Credits(x + 44, y + h - 48, 794);
    const auto right = Hint(x + w - 50, y + h - 48, UiIcon::Circle, words.cancel);
    Hint(right, y + h - 48, UiIcon::Cross, words.select);
}

void MenuPainter::Welcome() {
    constexpr float w = 886, h = 682, x = (1920 - w) / 2, y = 198;
    const float left = x + 53;
    r.DrawShadow(x, y + 23, w, h, 45, H(0x0a234a, dark ? .45f : .15f), 61);
    r.DrawGradientRect(x, y, w, h, 45, paper, H(dark ? 0x162338 : 0xf7faff, .98f));
    r.DrawRect(x, y, w, h, 45, clear, white.WithAlpha(dark ? .11f : .91f), 2);
    Circle(left + 7, y + 58, 14, coral);
    Text(left + 28, y + 58, words.no_items, 21, muted, true, Left, 728);
    Text(left, y + 123, words.welcome, 49, ink, true, Left, 775);
    Text(left, y + 204, words.place_games, 25, muted, false, Left, 775);
    r.DrawRect(left, y + 242, 780, 78, 20, accent.WithAlpha(.085f));
    // Folder tab and body are drawn together so the path stays legible on a TV.
    r.DrawRect(left + 26, y + 266, 20, 11, 4, accent);
    r.DrawRect(left + 26, y + 271, 38, 25, 5, accent);
    r.DrawRect(left + 26, y + 277, 38, 19, 5, H(dark ? 0xbcd9ff : 0x478aff));
    Text(left + 89, y + 280, host::DisplayPath("/data/mariachii/roms").c_str(), 31, accent, true, Left, 675);
    Text(left, y + 361, words.recommended, 25, ink, true, Left, 778);
    Text(left, y + 399, words.homebrew, 22, muted, false, Left, 778);
    r.DrawRect(left, y + 438, 780, 1, 0, stroke);
    Circle(left + 17, y + 484, 34, H(dark ? 0x429477 : 0x16876e));
    Icon(Check, left + 17, y + 484, 21, white);
    Text(left + 49, y + 484, words.system_ready, 25, ink, true, Left, 725);
    Text(left, y + 528, words.system_detail, 22, muted, false, Left, 780);
    r.DrawRect(left, y + 580, 400, 70, 35, button);
    r.DrawIcon(UiIcon::Cross, left + 44, y + 615, 37, dark ? H(0x3178db) : H(0x8abfff));
    Text(left + 223, y + 615, words.refresh_library, 23, base, true, Center, 316);
    r.DrawRect(left + 421, y + 580, 359, 70, 35, soft);
    r.DrawIcon(UiIcon::Triangle, left + 462, y + 615, 35, H(0x00a58d));
    Flag(SafeInterface(c.interface_language), left + 494, y + 600, 40);
    Text(left + 553, y + 615, words.change_language, 23, ink, true, Left, 203);
}

void MenuPainter::Header() {
    Icon(Hat, 143, 71, 81, white);
    Text(195, 65, kAppName, 35, ink, true);
    Icon(GitHub, 208, 109, 24, ink);
    Text(226, 109, "by mihawk-99", 18, ink, true);
    float lengths[3]{}, total = 0;
    for (int i = 0; i < 3; ++i) {
        lengths[i] = r.MeasureText(tabs[i], 23, true);
        total += lengths[i];
    }
    const float scale = std::min(1.f, 415.f / std::max(total, 1.f));
    const float half = (total * scale + 98.f) * .5f;
    float tab_x = 960 - half;
    Shoulder(tab_x - 57, 79, "L1");
    Shoulder(960 + half + 57, 79, "R1");
    for (int i = 0; i < 3; ++i) {
        const float width = lengths[i] * scale;
        Text(tab_x + width / 2, 79, tabs[i], 23 * scale, ink, m.tab_ == i, Center);
        if (i == 2) star_x = tab_x + width + 9;
        if (m.tab_ == i) {
            const auto box = m.motion_.underline.Move({tab_x,108,width,4}, m.now_, .24f);
            r.DrawGradientRect(box.x, box.y, box.w, box.h, 2, secondary, primary, 1);
        }
        tab_x += width + 49;
    }
    const Glyph items[]{Search, c.music ? Music : Muted, Settings};
    for (int i = 0; i < 3; ++i) {
        const float x = 1370 + i * 70;
        if (m.focus_ == 2 && i == m.header_) {
            Circle(x, 79, 53, ink);
            Icon(items[i], x, 79, 29, base);
        } else Icon(items[i], x, 79, 30, ink);
    }
    r.DrawRect(1563, 60, 1.5f, 38, 0, muted.WithAlpha(.43f));
    Text(1694, 79, TimeText(c.clock24, m.local_), 21, ink, false, Right);
    Portrait(c.avatar, 1770, 79, 82, m.focus_ == 2 && m.header_ == 3, true);
}

void MenuPainter::Footer() {
    r.DrawRect(104, 977, 1712, 1.4f, 0, stroke);
    float x = 1815;
    if (m.tab_ || m.focus_) x = Hint(x, 1025, UiIcon::Circle, words.back);
    if (t && m.focus_ != 2) {
        x = Hint(x, 1025, UiIcon::Triangle, t->favorite ? words.unfavorite : words.favorite);
        x = Hint(x, 1025, UiIcon::Square, words.details);
    }
    x = Hint(x, 1025, UiIcon::Cross, m.focus_ ? words.select : t ? words.play : m.tab_ == 2 ? words.library : words.refresh);
    Text(x, 1025, words.settings, 21, muted, false, Right);
    const float options = x - r.MeasureText(words.settings, 21) - 60;
    Shoulder(options, 1025, "OPTIONS", 91);
    Credits(104, 1025, options - 184);
}
const TitleEntry* MenuPainter::Find(const Menu::Scene& scene) const {
    if (scene.key.empty()) return nullptr;
    const auto* current = m.ArtworkTarget();
    if (current && current->id_key == scene.key) return current;
    for (const auto& entry : m.library_.Entries())
        if (entry.id_key == scene.key) return &entry;
    return nullptr;
}

void MenuPainter::Backdrop(const Menu::Scene& scene, float alpha, bool full) {
    if (alpha <= 0) return;
    const auto* shown = Find(scene);
    const int art = !shown || !c.background_art ? -1 :
                    scene.pair.background >= 0 ? scene.pair.background : shown->cover_tex_id;
    const float aspect = r.Aspect(art);
    const float drift = std::sin(m.now_ * .22f) * 13.f;
    const float breath = .5f + .5f * std::sin(.162f * m.now_);
    const size_t start = r.Mark();
    if (aspect <= 0) {
        r.DrawGradientRect(0, 0, 1920, 1080, 0, soft, base);
    } else if (full && (aspect < 1.45f || aspect > 2.15f)) {
        // Keep the complete cover when the only artwork is portrait or square.
        r.DrawGradientRect(0, 0, 1920, 1080, 0, base, Blend(base, atmosphere.accent, .52f), 2);
        const float w = std::min(1670.f, 872.f * aspect), h = w / aspect;
        const float x = 960 - w * .5f + drift, y = 540 - h * .5f - breath * 10;
        r.DrawShadow(x, y + 20, w, h, 42, H(0x041534, .34f), 49);
        r.DrawImage(art, x, y, w, h, 42);
    } else if (aspect < 1.4f) {
        r.DrawRect(0, 0, 1920, 900, 0, base);
        r.DrawCoverBackground(art, 1385 + drift);
    } else {
        const float zoom = 1.022f + breath * .022f;
        const float h = full ? 1080.f : 972.f;
        Image(art, 960 * (1 - zoom) + drift, h * (1 - zoom) * .5f, 1920 * zoom, h * zoom);
    }
    if (alpha < 1) r.TransformFrom(start, alpha);
}

void MenuPainter::Lockup(const TitleEntry& entry, HomeImages::Pair pair, float x) {
    const auto* shown = &entry;
    if (c.show_logos && pair.logo >= 0 && r.Aspect(pair.logo) > 0) {
        const float a = r.Aspect(pair.logo);
        const float w = std::min(685.f, 235 * a), h = w / a;
        r.DrawGameLogo(pair.logo, x, 290 - h / 2, w, h, dark);
    } else {
        const auto& title = shown->title;
        // Balance longer titles as a two-line lockup instead of shrinking them into a strip.
        auto length = [&](const std::string& line) { return r.MeasureText(line.c_str(), 80, true) / 80; };
        const float limit = 770;
        const float first_size = limit / std::max(1.f, length(title));
        size_t split = std::string::npos;
        float widest = 1e6f;
        if (first_size < 68) {
            for (size_t pos = title.find(' '); pos != std::string::npos; pos = title.find(' ', pos + 1)) {
                if (!pos || pos + 1 == title.size()) continue;
                const float width = std::max(length(title.substr(0, pos)), length(title.substr(pos + 1)));
                if (width < widest) {
                    widest = width;
                    split = pos;
                }
            }
        }
        if (split == std::string::npos) {
            Text(x, 292, title, std::clamp(first_size, 42.f, 98.f), ink, true, Left, limit + 1);
        } else {
            const float sz = std::clamp(limit / widest, 40.f, 79.f);
            Text(x, 279 - sz * .53f, title.substr(0, split), sz, ink, true, Left, limit + 1);
            Text(x, 279 + sz * .53f, title.substr(split + 1), sz, ink, true, Left, limit + 1);
        }
        r.DrawGradientRect(x + 3, 382, 104, 7, 3.5f, H(0xff9038), coral, 1);
    }
    // Leave unknown fields out. Each separator sits between two real values.
    float anchor = x;
    auto field = [&](const std::string& value, float max_width, bool title) {
        if (value.empty()) return;
        if (anchor > x) {
            Circle(anchor + 21, 437, 5, ink.WithAlpha(.65f));
            anchor += 42;
        }
        Text(anchor, 437, value, 23, ink, title, Left, max_width);
        anchor += std::min(max_width, r.MeasureText(value.c_str(), 23, title));
    };
    const auto& d = shown->details;
    const auto studio = d.studio.empty() ? shown->publisher.substr(0, shown->publisher.find(" | v")) : d.studio;
    field(studio, d.year.empty() && d.genre.empty() ? 640.f : 342.f, true);
    field(d.year, 66, false);
    field(d.genre, 307, false);
}

void MenuPainter::Hero() {
    r.DrawRect(0, 0, 1920, 1080, 0, base);
    if (!t) {
        r.DrawGradientRect(0, 0, 1920, 1080, 0, paper, base, 2);
        r.DrawGradientRect(0, 0, 1920, 626, 0, accent.WithAlpha(.05f), accent.WithAlpha(0));
        ThemeDecor(true);
        Welcome();
        return;
    }
    const float fade = m.Dissolve();
    if (fade < 1) Backdrop(m.outgoing_, 1, false);
    Backdrop(m.scene_, fade, false);
    if (c.background_art) {
        if (dark) r.DrawRect(0, 0, 1920, 970, 0, H(0x03112a, .14f));
        r.DrawGradientRect(0, 0, 1060, 976, 0, base, base.WithAlpha(0), 1);
        r.DrawGradientRect(0, 0, 789, 976, 0, base.WithAlpha(.68f), base.WithAlpha(0), 1);
        r.DrawGradientRect(0, -1, 1920, 210, 0, base, base.WithAlpha(0));
        r.DrawGradientRect(0, -1, 1920, 145, 0, base.WithAlpha(.58f), base.WithAlpha(0));
        r.DrawGradientRect(0, 495, 1920, 585, 0, base.WithAlpha(0), base, 0, 365.f / 585);
        if (c.Theme() != 6 && !c.high_contrast) atmosphere.Paint(r, m.now_, false);
    }
    if (c.Theme() != 6) r.DrawGradientRect(0, 780, 1920, 300, 0, atmosphere.accent.WithAlpha(0),
                       atmosphere.accent.WithAlpha(dark ? .09f : .06f));
    ThemeDecor(true);
    if (c.high_contrast) {
        r.DrawGradientRect(0, 0, 1230, 765, 0, base, base.WithAlpha(0), 1);
        r.DrawGradientRect(0, 0, 1920, 165, 0, base, base.WithAlpha(.1f));
    }
    const auto details = r.Mark();
    const auto* shown = Find(m.scene_);
    if (!shown) {
        Icon(Sparkle, 128, 290, 46, accent);
        Text(171, 290, words.loading_art, 34, muted, true);
    } else {
        if (fade < 1) {
            if (const auto* old = Find(m.outgoing_)) {
                const auto mark = r.Mark();
                Lockup(*old, m.outgoing_.pair, 104 - 29.f * m.direction_ * fade);
                r.TransformFrom(mark, 1.f - Smooth(fade / .75f));
            }
        }
        const auto mark = r.Mark();
        Lockup(*shown, m.scene_.pair, 104 + 31.f * m.direction_ * (1 - fade));
        if (fade < 1) r.TransformFrom(mark, Smooth((fade - .14f) / .86f));
    }
    r.DrawShadow(104, 499, 255, 76, 38, atmosphere.accent.WithAlpha(.31f), 24);
    r.DrawRect(104, 487, 255, 76, 38, button);
    const float play = 231.5f - (std::min(181.f, r.MeasureText(words.play, 24, true)) + 43) * .5f;
    r.DrawIcon(UiIcon::Play, play + 16, 525, 32, base);
    Text(play + 43, 525, words.play, 24, base, true, Left, 181);
    for (int i = 0; i < 2; ++i) {
        const float cx = 416 + 95 * i;
        r.DrawShadow(cx - 38, 494, 76, 76, 38, H(0x06213c, .14f), 17);
        Circle(cx, 525, 76, paper.WithAlpha(.95f));
        if (i == 0 && t->favorite) r.DrawIcon(UiIcon::Star, cx, 525, 40, H(0xffb02e));
        else Icon(i == 0 ? Star : More, cx, 525, 32, ink);
    }
    if (m.focus_ == 1) {
        if (!m.action_) Ring(104, 487, 255, 76, 38);
        else Ring(378 + (m.action_ - 1) * 95, 487, 76, 76, 38);
    }
    const auto* group = c.recent.empty() ? words.your_games : words.recent;
    Text(104, 662, group, 32, ink, true, Left, 832);
    // Keep the trigger shortcuts close to the shelf and out of the artwork.
    float right = 1650;
    const auto shortcut = [&](const char* key, const char* label) {
        const float w = std::min(250.f, r.MeasureText(label, 20, true));
        r.DrawRect(right - w - 81, 640, w + 81, 46, 23, paper.WithAlpha(.89f));
        Shoulder(right - w - 50, 663, key);
        Text(right - 16, 663, label, 20, ink, true, Right, w + 1);
        right -= w + 97;
    };
    shortcut("R2", words.diary);
    if (c.background_art) shortcut("L2", words.art_gallery);
    shortcut("L3", words.collections);
    const int n = static_cast<int>(m.order_.size());
    if (n > 1) {
        for (int i = 0; i < 2; ++i) {
            Circle(1738 + i * 56, 663, 44, paper.WithAlpha(.9f));
            Icon(i ? ChevronRight : ChevronLeft, 1738 + i * 56, 663, 22, ink);
        }
    }
    const float reveal = Smooth((m.now_ - m.motion_.tab - .14f) / .21f);
    if (reveal < 1.f) r.TransformFrom(details, reveal, 0, (1.f - reveal) * 13);
    Tiles();
}

void MenuPainter::Tiles() {
    auto& motion = m.motion_;
    ++motion.frame;
    const bool grid = m.tab_ != 0;
    const int count = static_cast<int>(m.order_.size());
    const int end = std::min(count, m.first_ + (grid ? 10 : Menu::kVisible));
    const float age = m.now_ - motion.tab;
    const float enter = Smooth((age - .23f) / .14f);
    TileRect target{};
    for (int i = m.first_; i < end; ++i) {
        const auto& entry = m.library_.Entries()[m.order_[i]];
        const bool active = i == m.index_;
        const int slot = i - m.first_;
        TileRect dest = grid ? TileRect{104.f + (slot % 5) * 348.f, 265.f + (slot / 5) * 352.f, 302, 302}
                             : TileRect{104.f + 248.f * slot, 713.f, 224, 224};
        if (active && !m.focus_) {
            dest = dest.Scale(grid ? 1.012f : 1.024f);
            dest.y -= grid ? 2 : 4;
        }
        const auto [box, opacity] = motion.Position(entry.id_key, dest, m.now_, active, grid);
        const auto start = r.Mark();
        if (active && m.Launching()) continue;
        if (active) target = dest;
        if (active && !m.focus_)
            r.DrawShadow(box.x, box.y + 8, box.w, box.w, 25, atmosphere.accent.WithAlpha(.40f), 29);
        Card(entry, box.x, box.y, box.w, false);
        if (grid && enter > 0)
            Text(box.x + 1, box.y + box.w + 28, entry.title, 21, ink.WithAlpha(enter), active, Left, 303);
        if (opacity < 1.f) r.TransformFrom(start, opacity);
    }
    if (target.w && !m.focus_) {
        const bool shared = age < MenuMotion::kLayoutTime;
        if (shared) motion.selection = {};
        const auto selection = shared ? motion.selected : motion.selection.Move(target, m.now_, .204f, true);
        Ring(selection.x, selection.y, selection.w, selection.h, 23);
        r.DrawRect(selection.x - 12, selection.y - 12, selection.w + 24, selection.h + 24, 35, clear,
                   atmosphere.accent.WithAlpha(.88f), 2.5f);
    } else motion.selection = {};
}

void MenuPainter::FlyingStar() {
    const float t = (m.now_ - m.motion_.favorite) / .56f;
    if (t < 0 || t > 1.54f || m.page_ != Page::Browse || !star_x) return;
    const float f = Smooth(t);
    const auto card = m.motion_.selected;
    const float from_x = m.tab_ ? card.x + card.w - 35 : 416;
    const float from_y = m.tab_ ? card.y + card.h - 35 : 525;
    const float x = Mix(from_x, star_x, f);
    const float y = Mix(from_y, 56, f) - std::sin(f * 3.14159f) * 122.f;
    const float size = (33 + 24 * std::sin(f * 3.14159f)) * Smooth((1.42f - t) * 2.7f);
    if (size > 1) {
        r.DrawShadow(x-10, y-10, 20, 20, 10, H(0xf38b21, .42f), 15);
        r.DrawIcon(UiIcon::Star, x, y, size, gold);
    }
    const float burst = Unit((t - .94f) / .58f);
    if (burst > 0)
        for (int i = 0; i < 8; ++i) {
            const float v = i * .785398f;
            const float d = 9 + burst * 35;
            Circle(star_x + d * std::cos(v), 56 + d * std::sin(v), 8 - burst*7,
                   gold.WithAlpha(1 - burst));
        }
}

void MenuPainter::Intro() {
    const float s = m.now_ - m.motion_.intro;
    if (s < 0 || s >= 1.12f) return;
    const float arrive = Smooth(s / .56f), dock = Smooth((s - .65f) / .47f);
    r.DrawGradientRect(0, 0, 1920, 1080, 0, paper.WithAlpha(1 - dock),
                       Blend(base, atmosphere.light, .21f).WithAlpha(1 - dock), 2);
    const auto mark = r.Mark();
    const float x = Mix(960, 143, dock);
    const float y = Mix(436 + 72 * (1 - arrive) - std::sin(arrive * 3.14159f) * 84, 71, dock);
    const float size = Mix(254.f * (.42f + arrive * .58f), 81, dock);
    Icon(Hat, x, y, size, white, (arrive - 1) * 6.283185f);
    for (int i = 0; i < 4; ++i) {
        float a = Unit((s - .27f - i * .046f) / .37f);
        const float pulse = 32 * std::sin(a * 3.14159f);
        if (pulse > 1)
            Icon(Sparkle, x + (i % 2 ? 1 : -1) * (112 + a * 59), y - 60 + 116 * (i / 2), pulse, i % 2 ? coral : gold);
    }
    const auto label = r.Mark();
    Text(960, 608 + 22 * (1 - arrive), kAppName, 81, ink, true, Center);
    Credits(610, 708, 700, true);
    r.TransformFrom(label, Smooth((s - .09f) / .33f) * (1 - Smooth(dock * 3)));
    r.TransformFrom(mark, 1 - Smooth((dock - .86f) * 7));
}

void MenuPainter::Launch() {
    if (!t) return;
    const float a = Unit((m.now_ - m.motion_.launch) / .46f);
    const auto pair = m.LaunchImages();
    const auto source = m.motion_.selected;
    DrawLaunchPlate(r, dark, t->cover_tex_id, pair.background, pair.logo, t->title.c_str(), t->monogram,
                    t->accent_a, t->accent_b, a, source);
    if (r.Aspect(pair.logo) <= 0 || a >= .78f) return;
    const auto flight = r.Mark();
    const float rise = Smooth(a / .85f);
    const float size = Mix(source.w, 453.f, rise);
    const float x = Mix(source.x + source.w * .5f, 960.f, rise) - .5f * size;
    const float y = Mix(source.y + source.h * .5f, 476.f, rise) - .5f * size;
    Card(*t, x, y, size, false, Mix(23, 62, rise));
    r.TransformFrom(flight, 1.f - Smooth((a - .34f) / .44f));
}

void MenuPainter::Art() {
    const float fade = m.Dissolve();
    if (fade < 1) Backdrop(m.outgoing_, 1, true);
    Backdrop(m.scene_, fade, true);
    atmosphere.Paint(r, m.now_, true);
    const auto* entry = Find(m.scene_);
    if (m.idle_ || m.page_ != Page::Art) return;
    const auto hints = r.Mark();
    r.DrawGradientRect(0, 778, 1920, 302, 0, H(0x091426,0), H(0x091426,.79f));
    Text(105, 981, entry ? entry->title : std::string(words.loading_art), 36, white, true, Left, 1180);
    Icon(ChevronLeft, 1422, 981, 36, white);
    Icon(ChevronRight, 1484, 981, 36, white);
    r.DrawIcon(UiIcon::Circle, 1564, 981, 38, coral, H(0x040b25,.68f));
    Text(1598, 981, words.back, 24, white, true, Left, 215);
    r.TransformFrom(hints, 1 - Smooth((m.now_ - m.motion_.activity - 2.6f) / .45f));
}

void MenuPainter::ArtworkPanel() {
    const auto progress = m.artwork_progress_;
    const bool names = progress.stage == ArtStage::Titles;
    const char* stage = words.connecting;
    if (names) stage = words.updating;
    if (progress.stage == ArtStage::Catalog) stage = words.catalog;
    if (progress.stage == ArtStage::Matching) stage = words.matching;
    if (progress.stage == ArtStage::Images) stage = words.saving_images;
    constexpr float x = 1332, y = 149, w = 488;
    r.DrawShadow(x, y + 8, w, 102, 27, H(0x02162b, .20f), 22);
    r.DrawRect(x, y, w, 102, 27, paper.WithAlpha(.97f), stroke, 1);
    Icon(Sparkle, x + 42, y + 47, 34, primary, m.now_ * .45f);
    const bool known = progress.percent <= 100;
    Text(x + 76, y + 30, names ? words.names_progress : words.art_progress, 22, ink, true, Left, w - 177);
    Text(x + 76, y + 62, stage, 17, muted, false, Left, w - 104);
    if (known) Text(x + w - 22, y + 30, std::to_string(progress.percent) + "%", 20, accent, true, Right, 75);
    r.DrawRect(x + 76, y + 84, w - 104, 5, 2.5f, stroke);
    const float offset = known ? 0 : (w - 104) * .36f * (1.f - std::cos(m.now_ * 4.f));
    const float filled = (w - 104) * (known ? .01f * progress.percent : .28f);
    if (filled > 0) r.DrawGradientRect(x + 76 + offset, y + 84, filled, 5, 2.5f, secondary, primary, 1);
}

void MenuPainter::Gallery() {
    r.DrawGradientRect(0, 0, 1920, 1080, 0, paper, base, 2);
    r.DrawGradientRect(0, 0, 1920, 626, 0, accent.WithAlpha(.065f), accent.WithAlpha(0));
    const auto heading = r.Mark();
    ThemeDecor(false);
    const bool filtered = m.tab_ == 1 && m.shelf_ != ShelfKind::All;
    const std::string title = m.query_.empty() ? (filtered ? m.ShelfName() : std::string(tabs[m.tab_])) : words.search;
    Text(104, 207, title, 47, ink, true, Left, 750);
    const float cx = 104 + std::min(750.f, r.MeasureText(title.c_str(), 47, true)) + 44;
    Shoulder(1022, 207, "L3", 50);
    Text(1062, 207, words.collections, 21, ink, true, Left, 239);
    const int n = static_cast<int>(m.order_.size());
    r.DrawRect(cx - 29, 186, 58, 42, 21, ink.WithAlpha(.08f));
    Text(cx, 207, std::to_string(n), 20, ink, true, Center, 52);
    if (!m.query_.empty()) Text(cx + 53, 207, m.query_, 29, muted, false, Left, 560);
    const char* order = sort_names[static_cast<int>(c.sort_mode)];
    const float width = std::clamp(r.MeasureText(order, 19) + 133, 306.f, 478.f);
    r.DrawShadow(1816 - width, 184, width, 58, 29, H(0x081327, .16f), 14);
    r.DrawRect(1816 - width, 178, width, 58, 29, paper);
    if (m.focus_ == 1) Ring(1816 - width, 178, width, 58, 29);
    Icon(Sort, 1854 - width, 207, 23, muted);
    Text(1886 - width, 207, order, 19, ink, false, Left, width - 128);
    Icon(ChevronDown, 1780, 207, 23, ink);
    if (!n) {
        const bool search = !m.query_.empty();
        Circle(960, 441, 135, ink.WithAlpha(.055f));
        Icon(search ? Search : Star, 960, 441, 71, ink);
        Text(960, 563, filtered ? words.empty_shelf : search ? words.no_games : words.no_stars, 40, ink, true, Center);
        Text(960, 626, (search || filtered) ? words.show_all : words.add_here, 24,
             muted, false, Center);
        return;
    }
    const float reveal = Smooth((m.now_ - m.motion_.tab) / .20f);
    if (reveal < 1.f) r.TransformFrom(heading, reveal, 0, (1.f - reveal) * -12);
    Tiles();
    if (n > 10) {
        const float rows = (n + 4) / 5;
        r.DrawRect(1852, 265, 5, 669, 2, stroke);
        r.DrawRect(1852, 265 + (m.first_ / 5) * 669.f / rows, 5, 2 * 669.f / rows, 2, muted);
    }
}
void MenuPainter::Row(float x, float cy, float w, int i, const char* title, Glyph id, const std::string& value,
                      int toggle, bool danger) {
    const bool focus = m.row_ == i;
    const Color fg = danger ? H(0xee4961) : ink;
    r.DrawRect(x, cy - 34, w, 68, 20, focus ? paper : soft, focus ? ink : clear, focus ? 3 : 0);
    if (m.page_ == Page::Settings && i == 6) Flag(SafeInterface(c.interface_language), x + 17, cy - 15, 40);
    else if (m.page_ == Page::Settings && i == 7) Flag(GameChoice(c.game_language).flag, x + 17, cy - 15, 40);
    else Icon(id, x + 37, cy, 27, fg);
    const bool slider = (m.page_ == Page::Audio && (i == 2 || i == 4)) ||
                        (m.page_ == Page::Overlay && (i == 2 || i == 5));
    const bool overlay_theme = m.page_ == Page::Overlay && i == 4;
    const float spare = overlay_theme ? 478.f : slider ? 516.f : std::max(215.f, 149.f + r.MeasureText(value.c_str(), 20, focus));
    Text(x + 74, cy, title, 22, fg, focus, Left, w - spare);
    if (overlay_theme) {
        DrawOverlayThemes(r, c.overlay_theme, x + w - 19, cy);
    } else if (m.page_ == Page::Songs) {
        if (focus && c.music && c.volume) {
            for (int j = 0; j < 4; ++j) {
                const float h = 15 + 8 * std::sin(m.now_ * 9 + 2.1f * j);
                r.DrawRect(x + w - 103 + j * 8, cy - h * .5f, 5, h, 2.5f, coral);
            }
        }
        if (i == static_cast<int>(SongIndex(c.music_track))) Icon(Check, x + w - 36, cy, 25, accent);
    } else if (toggle >= 0) {
        r.DrawRect(x + w - 90, cy - 16, 62, 32, 16, toggle ? coral : H(0x8f9eb2));
        Circle(x + w - (toggle ? 44 : 74), cy, 25, white);
        if (!value.empty()) Text(x + w - 113, cy, value, 19, muted, false, Right, 203);
    } else if (!value.empty()) {
        Text(x + w - 52, cy, value, 20, focus ? accent : muted, focus, Right, w - 333);
        Icon(ChevronRight, x + w - 27, cy, 19, muted);
    } else if (m.page_ != Page::Sort) Icon(ChevronRight, x + w - 33, cy, 21, muted);
    if (m.page_ == Page::Sort && i == static_cast<int>(c.sort_mode)) Icon(Check, x + w - 38, cy, 25, accent);
}

void MenuPainter::SettingsPanel() {
    const auto& hud = Words(0); // Performance overlay controls stay in English.
    const char* title = words.settings;
    const char* note = "";
    std::string file_note;
    switch (m.page_) {
        case Page::Access: title = words.access; break;
        case Page::Sort: title = words.sort_library; break;
        case Page::Audio:
            title = words.audio;
            if (m.row_ == 0) note = words.preview_hint;
            else if (m.row_ == 1) note = words.music_hint;
            else if (m.row_ == 3) note = words.sounds_hint;
            else note = words.volume_hint;
            break;
        case Page::Songs:
            title = words.choose_song;
            note = c.music && c.volume ? words.preview_on
                                       : words.preview_off;
            break;
        case Page::Overlay:
            title = hud.overlay;
            note = hud.overlay_hint;
            break;
        case Page::Display: {
            title = words.display;
            const char* fg_hint = words.gen_off;
            if (c.frame_gen_mode == FrameGenMode::MihawkGen) {
                fg_hint = words.gen_builtin;
            } else if (c.frame_gen_mode == FrameGenMode::Lsfg4 && m.row_ == 1) {
                file_note = m.lsfg4_info_.IsReady()
                    ? std::string(words.dll_verified) + " " + host::DisplayPath(m.lsfg4_info_.resolved_path.c_str())
                    : std::string(words.dll_install) + " " + host::DisplayPath(gpu::DefaultLsfg4Directory(c.data_root).c_str());
                fg_hint = file_note.c_str();
            }
            const char* hints[]{
                c.vsync_locked_60 ? words.vsync_on : words.vsync_off,
                fg_hint,
                words.gen_fps_hint, words.gen_guide,
                words.bg_hint,
                words.logo_hint,
                words.time_hint,
                c.offline ? words.privacy : words.events_hint,
                c.offline ? words.privacy : words.download_hint,
                words.privacy, words.clear_details};
            if (m.row_ >= 0 && m.row_ < static_cast<int>(std::size(hints))) {
                note = hints[m.row_];
            }
            break;
        }
        case Page::Controls:
            title = words.controls;
            note = words.controls_hint;
            break;
        default: break;
    }
    const float w = c.interface_language || c.large_text ? 954.f : 846.f;
    const int visible = std::min(9, m.RowCount());
    const int first = std::clamp(m.row_ - 7, 0, m.RowCount() - visible);
    const float h = 250.f + visible * 79.f + (*note ? 43.f : 0.f);
    const float x = (1920 - w) * .5f, y = (1080 - h) * .5f;
    Panel(x, y, w, h, title);
    const auto row = [&](int i, const char* name, Glyph icon, const std::string& v = "", int tick = -1,
                         bool red = false) {
        if (i >= first && i < first + visible)
            Row(x + 41, y + 157 + (i - first) * 79, w - 82, i, name, icon, v, tick, red);
    };
    const auto slider = [&](int i, const char* label, Glyph icon, unsigned level, int low, int high) {
        row(i, label, icon, Percent(level));
        const float sx = x + w - 444, cy = y + 157 + (i - first) * 79;
        const float fill = 245.f * (std::clamp(static_cast<int>(level), low, high) - low) / (high - low);
        r.DrawRect(sx, cy - 3, 245, 6, 3, muted.WithAlpha(.35f));
        if (fill > 0) r.DrawRect(sx, cy - 3, fill, 6, 3, coral);
        Circle(sx + fill, cy, 27, stroke);
        Circle(sx + fill, cy, 23, white);
    };
    if (m.page_ == Page::Settings) {
        row(0, words.theme, dark ? Moon : Sun, ThemeName(c.Theme(), words));
        row(1, words.audio, c.music ? Music : Muted, c.music ? kMenuSongs[SongIndex(c.music_track)].title : words.off);
        row(2, hud.overlay, Overlay);
        row(3, words.display, Display);
        row(4, words.controls, Pad);
        row(5, words.profile, Player, c.player);
        row(6, words.language, Keyboard, kInterfaceLanguages[SafeInterface(c.interface_language)].native);
        row(7, words.game_language, Pad, GameChoice(c.game_language).native);
        row(8, words.startup, Grid, tabs[c.start_page]);
        row(9, words.access, Sun);
        row(10, words.profiles, Player);
        row(11, words.about, GitHub, "mihawk-99");
        Scroller(x + w - 24, y + 123, visible * 79 - 11, first, visible, m.RowCount());
    } else if (m.page_ == Page::Access) {
        row(0, words.big_text, Keyboard, "", c.large_text);
        row(1, words.contrast, Sun, "", c.high_contrast);
        row(2, words.button_hints, Pad, "", c.clear_hints);
    } else if (m.page_ == Page::Sort) {
        for (int i = 0; i < 4; ++i)
            row(i, sort_names[i], i == 0 ? Star : i == 1 ? List : i == 2 ? Check : Clock);
    } else if (m.page_ == Page::Audio) {
        row(0, words.song, List, kMenuSongs[SongIndex(c.music_track)].title);
        row(1, words.music, c.music ? Music : Muted, "", c.music);
        slider(2, words.music_level, Volume, c.volume, 0, 100);
        row(3, words.sounds, Sound, "", c.sounds);
        slider(4, words.sound_level, Volume, c.sound_volume, 0, 100);
    } else if (m.page_ == Page::Songs) {
        for (int i = 0; i < m.RowCount(); ++i) row(i, kMenuSongs[i].title, Music);
    } else if (m.page_ == Page::Overlay) {
        const char* mode[]{hud.off, "FPS", hud.compact, hud.full};
        const char* corner[]{hud.top_left, hud.top_right, hud.bottom_left, hud.bottom_right};
        const char* shortcut[]{"L3 + R3", hud.touchpad, hud.disabled};
        row(0, hud.show, Overlay, mode[static_cast<int>(c.overlay_mode)]);
        row(1, hud.position, Display, corner[static_cast<int>(c.overlay_pos)]);
        slider(2, hud.opacity, Sliders, c.overlay_opacity_pct, 45, 96);
        row(3, hud.shortcut, Pad, shortcut[c.overlay_hotkey]);
        row(4, hud.theme, Sparkle);
        slider(5, "Size", Sliders, c.overlay_size_pct, MariachiiConfig::kMinOverlaySize, MariachiiConfig::kMaxOverlaySize);
    } else if (m.page_ == Page::Display) {
        const std::string fg_val = (c.frame_gen_mode == FrameGenMode::Off)
                                       ? std::string(words.off)
                                       : std::string(MariachiiConfig::FrameGenModeName(c.frame_gen_mode));
        const std::string target_val =
            std::to_string(MariachiiConfig::SanitizeFrameGenTargetFps(c.frame_gen_target_fps)) + " FPS";
        std::string lsfg_badge = m.Lsfg4Label(false);
        if (m.lsfg4_info_.IsReady() && !m.lsfg4_info_.file_version.empty()) {
            lsfg_badge += " (v" + m.lsfg4_info_.file_version + ")";
        }
        row(0, "VSync", Display, "", c.vsync_locked_60);
        row(1, words.gen_mode, Sparkle, fg_val);
        row(2, words.gen_target, Sliders, target_val);
        row(3, words.gen_setup, List, lsfg_badge);
        row(4, words.backgrounds, Grid, "", c.background_art);
        row(5, words.logos, Star, "", c.show_logos);
        row(6, words.clock, Clock, "", c.clock24);
        row(7, words.download_events, Star, "", c.download_events && !c.offline);
        row(8, words.download, Sparkle, "", c.download_artwork && !c.offline);
        row(9, words.offline, Muted, "", c.offline);
        row(10, words.clear_art, Grid);
        Scroller(x + w - 24, y + 123, visible * 79 - 11, first, visible, m.RowCount());
    } else if (m.page_ == Page::Controls) {
        row(0, words.explore, Pad, ModelName(m.view_.model));
        row(1, words.mapping, Sliders);
        row(2, words.a_button, Pad, Physical(c.buttons.Source(1)));
        row(3, words.drift, Sliders, Percent(c.stick_deadzone_pct));
        row(4, words.return_menu, Back, MariachiiConfig::QuitShortcut(c.quit_hotkey, c.interface_language));
        const char* preset[]{words.standard, words.cross_a, words.triggers, words.swap_sides, words.custom};
        row(5, words.presets, Sliders, preset[c.Preset()]);
    }
    if (*note) Text(960, y + h - 127, note, 19, muted, false, Center, w - 84);
    r.DrawRect(x + 44, y + h - 89, w - 88, 1, 0, stroke);
    Credits(x + 44, y + h - 44, w - 88, true);
}

void MenuPainter::AvatarTabs(unsigned group) {
    r.DrawRect(405, 314, 1110, 70, 35, soft);
    Shoulder(451, 349, "L1", 46);
    Shoulder(1469, 349, "R1", 46);
    const auto count = m.AvatarTabs();
    std::array<const char*, kMaxAvatarGroups> labels{};
    for (unsigned i = 0; i < kAvatarGroups.size(); ++i) labels[i] = words.*kAvatarGroups[i].label;
    labels[kPermanentGroups - 1] = words.avatars_friends;
    labels[kPermanentGroups] = words.avatars_christmas;
    const float px = c.large_text ? 26 : 22;
    std::array<float, kMaxAvatarGroups> widths{};
    float total = 0;
    for (unsigned i = 0; i < count; ++i) {
        widths[i] = r.MeasureText(labels[i], px, true);
        total += widths[i];
    }
    // Slide the visible range for longer translations instead of shrinking the whole strip.
    unsigned first = 0, end = count;
    while (end > first + 1 && total + 24 * (end - first) > 920) {
        if (group - first < end - 1 - group) total -= widths[--end];
        else total -= widths[first++];
    }
    if (first) Icon(ChevronLeft, 491, 349, 16, muted);
    if (end < count) Icon(ChevronRight, 1429, 349, 16, muted);
    const float gap = (920.f - total) / (end - first);
    float x = 500 + gap / 2;
    for (unsigned i = first; i < end; ++i) {
        const float w = widths[i];
        Text(x + w / 2, 347, labels[i], px, i == group ? ink : muted, i == group, Center);
        if (i == group) {
            const auto box = m.motion_.avatar_tab.Move({x, 374, w, 4}, m.now_, .18f);
            r.DrawGradientRect(box.x, box.y, box.w, box.h, 2, secondary, primary, 1);
        }
        x += w + gap;
    }
}

void MenuPainter::ProfilePanel() {
    Panel(362, 56, 1196, 968, words.profile);
    Portrait(m.candidate_, 481, 227, 132, false, true);
    const bool friends = FriendAvatar(m.candidate_);
    Text(584, friends ? 186 : 206, c.player, 36, ink, true, Left, 560);
    if (friends) {
        const auto& portrait = kFriendsList[m.friend_cell_];
        const char* name = portrait.name;
        std::string status;
        if (!m.friend_ready_[m.friend_cell_]) {
            status = std::string(name) + " · " + (m.events_.Running() ? words.download_events : words.missing_art);
            name = status.c_str();
        }
        Text(584, 232, name, 24, ink, true, Left, 634);
        if (portrait.pet_label) {
            const auto* label = words.*portrait.pet_label;
            const auto tint = c.high_contrast ? ink : accent;
            const float width = std::min(570.f, r.MeasureText(label, c.large_text ? 23.6f : 20.f, true));
            r.DrawRect(584, 253, width + 59, 40, 20, soft);
            // Paw print beside the dedication, clear of the portrait.
            for (float side : {-1.f, 1.f}) {
                Circle(608 + side * 9, 271, 5.8f, tint);
                Circle(608 + side * 3.5f, 265.5f, 6.2f, tint);
                Circle(608 + side * 3.4f, 279, 9, tint);
            }
            Circle(608, 275.5f, 10, tint);
            Text(629, 273, label, 20, tint, true, Left, 570);
        } else {
            Text(584, 273, words.friends_dedication, 22, muted, false, Left, 634);
        }
    } else Text(584, 255, words.choose_avatar, 23, muted, false, Left, 560);
    Hint(1496, 183, UiIcon::Square, words.edit_name);
    Hint(1496, 229, UiIcon::Triangle, words.profiles);
    Shoulder(1456 - std::min(230.f, r.MeasureText(words.rewards, c.large_text ? 24 : 21)), 275, "R2", 46);
    Text(1496, 275, words.rewards, 21, muted, false, Right, 230);

    const unsigned group = m.candidate_ / kAvatarsPerGroup;
    AvatarTabs(group);
    for (unsigned cell = 0; cell < kAvatarsPerGroup; ++cell) {
        const auto id = group * kAvatarsPerGroup + cell;
        const float cx = 500 + 184.f * (cell % kAvatarColumns), cy = 469 + 138.f * (cell / kAvatarColumns);
        if (friends && cell >= kFriendsList.size()) {
            r.DrawRect(cx - 57, cy - 57, 114, 114, 57, soft, muted.WithAlpha(.14f), 1.5f);
            Icon(Sparkle, cx, cy, 30, muted.WithAlpha(.30f));
            continue;
        }
        Portrait(id, cx, cy, 114, id == m.candidate_);
        if (!c.collectible && id == c.avatar) {
            Circle(cx + 40, cy + 41, 39, accent);
            Icon(Check, cx + 40, cy + 41, 22, white);
        }
    }
    const float end = Hint(1496, 983, UiIcon::Circle, words.cancel);
    const float left = Hint(end, 983, UiIcon::Cross, words.use_avatar);
    Credits(423, 983, left - 423);
}

void MenuPainter::KeyboardPanel() {
    const bool rename = m.page_ == Page::Rename;
    const bool naming = m.page_ == Page::NewName;
    const char* prompt = m.name_for_ == TextPurpose::Player ? words.name_slot :
                         m.name_for_ == TextPurpose::Backup ? words.copy_name : words.shelf_name;
    Panel(429, 164, 1062, 772, naming ? prompt : rename ? words.edit_name : words.search_games);
    r.DrawRect(476, 333, 968, 76, 19, soft);
    Text(504, 371, m.draft_.empty() ? (naming ? prompt : rename ? words.your_name : words.game_title) : m.draft_, 30,
         m.draft_.empty() ? muted : ink, true, Left, 903);
    const std::string chars =
        m.caps_ ? "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-_ " : "abcdefghijklmnopqrstuvwxyz0123456789.-_ ";
    for (int i = 0; i < 40; ++i) {
        const int column = r.RightToLeft() ? 9 - i % 10 : i % 10;
        const float x = 476 + column * 98, y = 446 + (i / 10) * 78;
        r.DrawRect(x, y, 86, 66, 15, m.row_ == i ? ink : soft);
        Text(x + 43, y + 33, i == 39 ? words.space : chars.substr(i, 1), i == 39 ? 17 : 25,
             m.row_ == i ? base : ink, true, Center);
    }
    Shoulder(504, 805, "L1");
    Text(539, 805, words.letter_case, 20, muted);
    float x = Hint(1056, 805, UiIcon::Square, words.erase);
    Hint(x, 805, UiIcon::Triangle, words.space);
    r.DrawRect(1181, 771, 262, 68, 34, button);
    Text(1312, 805, (std::string("R1   ") + (naming || rename ? words.save_name : words.search)).c_str(),
         22, base, true, Center, 237);
    r.DrawRect(476, 857, 968, 1, 0, stroke);
    Credits(476, 896, 968, true);
}

void MenuPainter::AboutPanel() {
    Panel(502, 124, 916, 832, words.about);
    Icon(Hat, 960, 297, 148, white);
    Text(960, 411, kAppName, 49, ink, true, Center);
    Credits(553, 481, 814, true);
    r.DrawRect(843, 526, 234, 234, 19, white);
    r.DrawImage(m.qr_, 855, 538, 210, 210, 0);
    Text(960, 804, words.scan_code, 21, muted, false, Center, 814);
    r.DrawRect(553, 852, 814, 1, 0, stroke);
    Text(553, 885, "© 2026 Mihawk  ·  GNU GPL v3", 21, ink, true, Left, 440);
    Text(553, 920, kFFmpegCredit, 19, muted, false, Left, 440);
    Hint(1367, 901, UiIcon::Square, words.licenses);
}

void MenuPainter::FrameGenSetupPanel() {
    const float w = 1044.f, h = 842.f;
    const float x = (1920.f - w) * .5f, y = (1080.f - h) * .5f;
    Panel(x, y, w, h, words.gen_setup);

    const auto& info = m.lsfg4_info_;
    const bool ready = info.IsReady();
    const bool old_v3 = (info.status == gpu::Lsfg4Status::OlderVersionLsfg3Only);
    const Color status_col = ready ? H(0x1EE08A) : (old_v3 ? H(0xF59F00) : coral);

    // Live DLL Detection Status Card
    const float cx = x + 44.f, cw = w - 88.f;
    r.DrawRect(cx, y + 114.f, cw, 112.f, 20.f, soft, status_col.WithAlpha(dark ? .65f : .55f), 2.f);
    Circle(cx + 42.f, y + 170.f, 44.f, status_col.WithAlpha(.20f));
    Icon(ready ? Check : Display, cx + 42.f, y + 170.f, 24.f, status_col);
    Text(cx + 82.f, y + 150.f, m.Lsfg4Label(true), 25.f, ink, true, Left, cw - 104.f);
    std::string sub = host::DisplayPath(info.resolved_path.c_str());
    if ((!c.interface_language || c.interface_language == InterfaceIndex("en-gb")) && !info.detail.empty()) {
        sub = info.detail;
    } else if (info.status == gpu::Lsfg4Status::Missing) {
        sub = std::string(words.dll_install) + " " + host::DisplayPath(gpu::DefaultLsfg4Directory(c.data_root).c_str());
    } else if (ready || info.status == gpu::Lsfg4Status::IncompleteShaders) {
        sub = "LSFG 4  ·  " + std::to_string(info.lsfg4_shader_count) + "/" +
              std::to_string(gpu::Lsfg4Inspection::kExpectedShaderCount);
        if (!info.file_version.empty()) sub += "  ·  v" + info.file_version;
    }
    Text(cx + 82.f, y + 188.f, sub.c_str(), 18.5f, muted, false, Left, cw - 104.f);

    // Step-by-step Visual Instructions (3 numbered cards)
    auto step_card = [&](float sy, const char* num, const char* heading,
                         const char* line1, const char* code_path, bool accent_pill) {
        r.DrawRect(cx, sy, cw, 134.f, 18.f, soft);
        Circle(cx + 38.f, sy + 40.f, 34.f, accent);
        Text(cx + 38.f, sy + 40.f, num, 19.f, white, true, Center);
        Text(cx + 72.f, sy + 40.f, heading, 22.f, ink, true, Left, cw - 92.f);
        Text(cx + 72.f, sy + 76.f, line1, 18.f, muted, false, Left, cw - 92.f);
        if (code_path && *code_path) {
            r.DrawRect(cx + 70.f, sy + 94.f, cw - 92.f, 30.f, 9.f,
                       accent_pill ? accent.WithAlpha(dark ? .22f : .12f) : base.WithAlpha(.72f));
            Text(cx + 84.f, sy + 109.f, code_path, 17.f, accent_pill ? accent : ink, true, Left, cw - 118.f);
        }
    };

    step_card(y + 246.f, "1", words.dll_find, words.dll_browse,
              "Steam\\steamapps\\common\\Lossless Scaling\\Lossless.dll", false);

    const std::string target_path = gpu::DefaultLsfg4DllPath(c.data_root);
    step_card(y + 396.f, "2", words.dll_copy, words.dll_transfer, target_path.c_str(), true);

    step_card(y + 546.f, "3", words.dll_enable, words.dll_rescan_hint, words.dll_runtime, false);

    r.DrawRect(cx, y + h - 102.f, cw, 1.f, 0.f, stroke);
    Hint(cx + 52.f + std::min(298.f, r.MeasureText(words.dll_rescan, 25, true)),
         y + h - 54.f, UiIcon::Cross, words.dll_rescan);
    Hint(cx + cw - 12.f, y + h - 54.f, UiIcon::Circle, words.back);
}

void MenuPainter::LicensesPanel() {
    Panel(502, 196, 916, 688, words.licenses);
    Text(960, 354, "Mariachii  ·  © 2026 Mihawk", 31, ink, true, Center, 814);
    Text(960, 408, words.license_summary, 22, ink, false, Center, 814);
    Text(960, 452, "GNU GPL v3  ·  ui/LICENSE-Mariachii.txt", 20, muted, false, Center, 814);
    r.DrawRect(553, 501, 814, 1, 0, stroke);
    Text(960, 541, "FFmpeg  ·  GNU LGPL v2.1+", 24, ink, true, Center, 814);
    Text(960, 578, kFFmpegCredit, 21, ink, false, Center, 814);
    Text(960, 613, "LICENSES/LGPL-2.1.txt", 20, muted, false, Center, 814);
    Text(960, 682, "PS5 Controller  ·  Taohid Animation", 24, ink, true, Center, 814);
    Text(960, 723, "CC BY 4.0  ·  ui/Controllers.txt", 20, muted, false, Center, 814);
    r.DrawRect(553, 779, 814, 1, 0, stroke);
    Text(960, 831, "PPSA99021/NOTICE.md", 20, ink, true, Center, 814);
}

void MenuPainter::MappingPanel() {
    const bool listening = m.page_ == Page::Bind;
    const float x = 1149, w = 704, y = 166;
    Panel(x, y, w, 765, words.mapping);
    Text(x + 46, y + 114, words.controller_button, 19, muted, false, Left, 285);
    Text(x + w - 50, y + 114, words.game_action, 19, muted, false, Right);
    for (int i = 0; i < 16; ++i) {
        const float sx = x + 35 + (i % 2) * 322, sy = y + 173 + (i / 2) * 64;
        const bool active = i == m.binding_;
        const auto source = c.buttons.Source(i);
        Color fg = active ? base : ink;
        r.DrawRect(sx, sy - 27, 311, 54, 15, active ? ink : soft);
        Text(sx + 15, sy, Physical(source).c_str(), 18, fg, active, Left, 146);
        Icon(ChevronRight, sx + 169, sy, 17, fg.WithAlpha(.57f));
        Text(sx + 296, sy, Control(PadMap::actions[i]), 18, fg, true, Right, 116);
    }
    Text(x + w / 2, y + 712, listening ? words.touch_cancel : words.cycle_button,
         19, muted, false, Center, w - 60);
    r.DrawRect(245, 846, 684, 83, 42, button);
    std::string label =
        Physical(c.buttons.Source(m.binding_)) + "    /    " + Control(PadMap::actions[m.binding_]);
    if (listening)
        label = std::string(words.press_button) + " " + Control(PadMap::actions[m.binding_]) + "    " +
                std::to_string(std::max(0, static_cast<int>(std::ceil(m.deadline_ - m.now_)))) + " " + words.seconds;
    Text(587, 888, label.c_str(), 24, base, true, Center, 618);
}

void MenuPainter::Studio() {
    const bool mapping = m.page_ == Page::Mapping || m.page_ == Page::Bind;
    const bool inspect = m.page_ == Page::Inspect;
    const bool testing = m.page_ == Page::Test;
    auto v = m.view_;
    v.dark = dark;
    const unsigned model = v.model;
    if (mapping) {
        v.center_x = r.LayoutX(588);
        v.center_y = 493;
        v.height = 595;
        v.zoom = 1;
    }
    if (inspect) v.height = 665;
    if (!r.DrawStudio(v)) {
        r.DrawRect(0, 0, 1920, 1080, 0, base);
        Text(960, 495, words.unavailable, 40, ink, true, Center);
        Text(960, 574, words.circle_back, 27, muted, false, Center);
        return;
    }
    auto& renderer = r.Studio();
    m.joint_count_ = static_cast<int>(renderer.Buttons());
    const int input = model ? m.binding_ : static_cast<int>(c.buttons.Source(m.binding_));
    if (mapping) {
        for (int i = 0; i < m.joint_count_; ++i)
            if (renderer.InputIndex(i) == input) {
                v.highlight = i;
                break;
            }
    }
    if ((mapping || inspect) && v.highlight >= 0) {
        const int idx = renderer.InputIndex(v.highlight);
        const std::string_view name = renderer.ButtonName(v.highlight);
        // Tilt toward the selected side, top or rear so even hidden buttons are visible.
        if (idx >= 4 && idx <= 7) v.pitch += idx >= 6 ? 1.12f : .77f;
        else if (name == "Sync") v.pitch += 1.f;
        else if (name == "GL" || name == "GR" || name.find("release") != std::string_view::npos)
            v.yaw += 3.14159f;
        else if (model == 1 && idx < 0) v.yaw += name.starts_with("Left") ? -.38f : .38f;
        r.DrawStudio(v);
        float x, y;
        renderer.Point(v.highlight, x, y);
        // The projected point is already in screen space. Only the surrounding
        // menu changes direction, never the model or its physical buttons.
        x = r.LayoutX(x);
        r.DrawRect(x - 31, y - 31, 62, 62, 31, clear, H(0xffffff, .94f), 3);
        r.DrawRect(x - 34, y - 34, 68, 68, 34, clear, H(0x3086ff), 4);
    }
    Icon(Hat, 87, 75, 70, white);
    r.DrawRect(144, 45, 1, 60, 0, stroke);
    Text(172, 58, ModelName(model), 32, ink, true, Left, 395);
    Text(173, 98, model == 1 ? words.pair : words.wireless, 19, muted);
    r.DrawRect(682, 43, 556, 68, 34, ink.WithAlpha(.064f));
    const float cx[]{772, 936, 1125}, width[]{171, 153, 213};
    for (unsigned i = 0; i < 3; ++i) {
        if (i == model) {
            r.DrawShadow(cx[i] - width[i] / 2, 52, width[i], 56, 28, H(0x101e34, .13f), 11);
            r.DrawRect(cx[i] - width[i] / 2, 49, width[i], 56, 28, paper);
        }
        Text(cx[i], 77, ModelName(i), 19, ink, i == model, Center, width[i] - 16);
    }
    if (!testing && m.page_ != Page::Bind) {
        Shoulder(641, 77, "L1");
        Shoulder(1279, 77, "R1");
    }
    if (testing) {
        Shoulder(1670, 77, "OPTIONS", 92);
        Text(1736, 77, words.back, 21, ink);
    } else if (mapping) {
        if (m.page_ == Page::Bind) Text(1843, 77, std::string(words.touchpad) + "   " + words.cancel, 20, ink, false, Right);
        else Hint(1844, 77, UiIcon::Circle, words.back);
    } else {
        const float end = Hint(1850, 77, UiIcon::Circle, words.back);
        const float width = std::min(end - 1456, r.MeasureText(words.reset_view, 20));
        Shoulder(end - width - 63, 77, "OPTIONS", 92);
        Text(end, 77, words.reset_view, 20, ink, false, Right, width);
    }
    Credits(63, 1022, 590);
    if (mapping) {
        MappingPanel();
        if (m.page_ != Page::Bind) {
            float x = Hint(1848, 1022, UiIcon::Cross, words.change);
            Hint(x, 1022, UiIcon::Triangle, words.test);
        }
        return;
    }
    if (testing) {
        std::string held;
        for (int i = 0; i < m.joint_count_; ++i) {
            const int idx = renderer.InputIndex(i);
            if (idx >= 0 && idx < 32 && v.pressure[idx] > .12f) {
                if (!held.empty()) held += "  +  ";
                held += Control(renderer.ButtonName(i));
            }
        }
        // Exact analog positions stay visible even when the back triggers face away.
        for (int side = 0; side < 2; ++side) {
            const float x = r.LayoutX(side ? 1698 : 222);
            const float h = Unit(m.physical_.triggers[side]);
            const float sx = m.physical_.sticks[2 * side], sy = m.physical_.sticks[2 * side + 1];
            r.DrawShadow(x - 109, 369, 218, 329, 37, H(0x081632,.18f), 24);
            r.DrawRect(x - 109, 361, 218, 329, 37, paper.WithAlpha(.94f));
            Text(x - 78, 408, side ? "R2" : "L2", 23, ink, true);
            Text(x + 78, 408, Percent(static_cast<unsigned>(h * 100 + .5f)), 22, muted, true, Right);
            r.DrawRect(x - 78, 439, 156, 11, 5.5f, stroke);
            if (h > .002f) r.DrawGradientRect(x-78, 439, 156*h, 11, 5.5f, H(0xff9440), coral, 1);
            Circle(x, 552, 141, soft);
            r.DrawLine(x-70, 552, x+70, 552, 1.5f, stroke);
            r.DrawLine(x, 482, x, 622, 1.5f, stroke);
            const float magnitude = std::max(1.f, std::hypot(sx, sy));
            const float dx = x + (r.RightToLeft() ? -sx : sx) * 59 / magnitude, dy = 552 + sy * 59 / magnitude;
            Circle(dx, dy, 26, m.physical_.Down(10 + side) ? coral : accent);
            Circle(dx, dy, 10, paper);
            Text(x, 653, side ? "R3" : "L3", 20, ink, true, Center);
        }
        Text(960, 947, held.empty() ? words.try_buttons : held, 27, ink, true, Center, 1200);
        Text(960, 1004, words.end_test, 20, muted, false, Center);
        return;
    }
    Text(65, 924, words.rotate, 19, muted);
    Text(65, 964, words.zoom, 19, muted);
    if (inspect) {
        Icon(ChevronLeft, 692, 927, 26, ink);
        Icon(ChevronRight, 1228, 927, 26, ink);
        Text(960, 925, Control(renderer.ButtonName(m.joint_)), 31, ink, true, Center);
        Text(960, 980, words.choose_button, 20, muted, false, Center);
    } else {
        const unsigned finish_count = 6 + unsigned(m.Earned() >= 3) + unsigned(m.Earned() >= 6);
        for (unsigned i = 0; i < finish_count; ++i) {
            const auto& sw = colors[model][i];
            const float x = 960 + (float(i) - float(finish_count - 1) * .5f) * 66, y = 929;
            if (i == v.finish) r.DrawRect(x - 30, y - 30, 60, 60, 30, clear, H(0x367af8), 4);
            r.DrawShadow(x - 21, y - 19, 42, 42, 21, H(0x18233a, .27f), 8);
            if (sw.accent) r.DrawGradientRect(x - 21, y - 21, 42, 42, 21, H(sw.primary), H(sw.accent), 1);
            else r.DrawGradientRect(x - 21, y - 21, 42, 42, 21, H(sw.primary), H(sw.primary));
            r.DrawGradientRect(x - 21, y - 21, 42, 42, 21, H(0xffffff, .32f), H(0x000000, .12f));
        }
        Icon(ChevronLeft, 960 - 33 * (finish_count + 1), 929, 24, ink);
        Icon(ChevronRight, 960 + 33 * (finish_count + 1), 929, 24, ink);
        Text(960, 995, colors[model][v.finish].title, 22, ink, true, Center);
    }
    Hint(1847, 910, UiIcon::Cross, inspect ? words.hold : words.inspect);
    Hint(1847, 962, UiIcon::Square, words.mapping);
    Hint(1847, 1014, UiIcon::Triangle, words.test);
}

void MenuPainter::Diary() {
    const auto date = m.diary_date_;
    const int days = date.Days(), first = date.FirstColumn();
    const auto token = [](std::string_view names, int index) {
        while (index-- > 0) {
            const auto next = names.find(' ');
            if (next == std::string_view::npos) return std::string{};
            names.remove_prefix(next + 1);
        }
        return std::string(names.substr(0, names.find(' ')));
    };
    const auto duration = [&](unsigned seconds) {
        if (!seconds) return std::string("0 ") + words.minutes;
        if (seconds < 60) return std::to_string(seconds) + " " + words.seconds;
        const auto mins = std::to_string(seconds / 60 % 60) + " " + words.minutes;
        if (seconds < 3600) return mins;
        return std::to_string(seconds / 3600) + " " + words.hours + "  " + mins;
    };
    const auto season = Atmosphere::For(date.month, m.local_.tm_hour, atmosphere.accent, dark);
    r.DrawGradientRect(0, 0, 1920, 1080, 0, Blend(base, season.light, .19f), base, 2);
    Icon(Hat, 143, 86, 85, white, -.07f);
    Text(213, 87, words.diary, 43, ink, true, Left, 766);
    const float end = Hint(1815, 88, UiIcon::Circle, words.back);
    const float today = Hint(end, 88, UiIcon::Cross, words.diary_today);
    Hint(today, 88, UiIcon::Square, words.memories);
    for (const auto& [x, w] : {std::pair{104.f, 1006.f}, std::pair{1144.f, 672.f}}) {
        r.DrawShadow(x, 188, w, 761, 38, H(0x0b2343,.134f), 37);
        r.DrawRect(x, 172, w, 772, 38, paper);
    }
    Shoulder(179, 241, "L1", 54);
    Shoulder(1036, 241, "R1", 54);
    const std::string month = token(words.months, date.month - 1);
    Text(607, 240, month + "   " + std::to_string(date.year), 37, ink, true, Center, 711);
    constexpr float left = 155, cell = 129, top = 369, height = 88;
    for (int col = 0; col < 7; ++col)
        Text(left + cell * (col + .5f), 323, token(words.weekdays, col), 20, muted, true, Center, cell - 13);
    r.DrawRect(154, 351, 906, 1.5f, 0, stroke);
    unsigned month_time = 0, discoveries = 0;
    for (int day = 1; day <= days; ++day) {
        const DiaryDate shown{date.year, date.month, day};
        const auto& log = m.diary_.On(shown);
        const unsigned seconds = PlayDiary::Total(log);
        const int position = first + day - 1;
        const float x = left + (position % 7) * cell + 5, y = top + (position / 7) * height;
        const bool active = day == date.day;
        const bool today = shown == m.today_;
        bool found = false;
        for (const auto& record : log)
            if (record.discovered) { found = true; ++discoveries; }
        month_time += seconds;
        Color fill = log.empty() ? soft : Blend(soft, season.accent, .13f + .17f * Unit(seconds/3600.f));
        r.DrawRect(x, y, cell - 10, height - 9, 20, active ? button : fill,
                   today && !active ? season.accent : clear, today ? 3.f : 0.f);
        Text(x + 27, y + 28, std::to_string(day), 23, active ? base : ink, true, Center);
        if (found) r.DrawIcon(UiIcon::Star, x + 91, y + 25, 24, active && dark ? H(0xc67406) : gold);
        if (seconds) {
            const float length = 83 * Unit(std::sqrt(seconds / 10800.f));
            r.DrawRect(x + 17, y + 56, 84, 6, 3, (active ? base : ink).WithAlpha(.14f));
            r.DrawRect(x + 17, y + 56, std::max(8.f, length), 6, 3, active ? base : season.accent);
        }
    }

    season.Landscape(r, 1172, 199, 616, 167, m.now_, dark);
    r.DrawRect(1195, 222, 251, 55, 27.5f, paper.WithAlpha(.93f));
    char date_text[32]{};
    std::snprintf(date_text, sizeof(date_text), "%04d / %02d / %02d", date.year, date.month, date.day);
    Text(1320, 249, date_text, 25, ink, true, Center, 224);
    const auto& entries = m.diary_.On(date);
    Text(1187, 422, token(words.weekdays, (first + date.day - 1) % 7) + "  " +
         std::to_string(date.day), 34, ink, true, Left, 259);
    Text(1771, 422, duration(PlayDiary::Total(entries)), 31, ink, true, Right, 305);
    r.DrawRect(1187, 459, 586, 1, 0, stroke);
    if (entries.empty()) {
        Icon(Sparkle, 1480, 564, 65, season.accent);
        Text(1480, 644, words.diary_empty, 24, muted, false, Center, 566);
    }
    const size_t begin = m.diary_page_ * 4;
    for (size_t i = begin; i < std::min(begin + 4, entries.size()); ++i) {
        const auto& item = entries[i];
        const auto index = m.diary_entries_[i - begin];
        const auto* found = index < 0 ? nullptr : &m.library_.Entries()[index];
        const float y = 506 + 73 * (i - begin);
        if (found && found->cover_tex_id >= 0) Image(found->cover_tex_id, 1187, y-25, 50, 50, 13);
        else {
            Circle(1212, y, 50, soft);
            Icon(Pad, 1212, y, 27, muted);
        }
        if (item.discovered) r.DrawIcon(UiIcon::Star, 1236, y + 17, 22, gold, H(0x142b47));
        const auto description = found ? found->title : std::string(words.diary_missing);
        Text(1259, y, description, 21, ink, true, Left, 320);
        if (item.seconds) Text(1772, y, duration(item.seconds), 20, muted, false, Right, 174);
    }
    if (entries.size() > 4) {
        Shoulder(1380, 777, "L2");
        Shoulder(1580, 777, "R2");
        Text(1480, 777, std::to_string(m.diary_page_+1) + " / " + std::to_string((entries.size()+3)/4), 18, ink, true, Center);
    }
    r.DrawRect(1187, 809, 586, 1, 0, stroke);
    Text(1187, 850, words.diary_month, 20, muted, false, Left, 320);
    Text(1772, 850, duration(month_time), 22, ink, true, Right, 242);
    Text(1187, 895, words.diary_favorites, 20, muted, false, Left, 420);
    r.DrawIcon(UiIcon::Star, 1698, 895, 26, gold);
    Text(1772, 895, std::to_string(discoveries), 22, ink, true, Right);
    Credits(104, 1025, 850);
    Portrait(c.avatar, 1780, 1018, 60, false, true);
    Text(1723, 1017, c.player, 22, ink, true, Right, 411);
}

void MenuPainter::Toast() {
    if (m.toast_.empty() || m.now_ >= m.toast_until_) return;
    const bool details = m.page_ == Page::Options;
    const float width = std::min(details ? 890.f : 1320.f, 86 + r.MeasureText(m.toast_.c_str(), 22, true));
    const float center = details ? 1816 - width / 2 : 960.f;
    const float x = center - width / 2, y = details ? 57 : m.InStudio() ? 131 : 873;
    r.DrawShadow(x, y + 6, width, 64, 32, H(0x061325, .26f), 21);
    r.DrawRect(x, y, width, 64, 32, button);
    Text(center, y + 32, m.toast_, 22, base, true, Center, width - 39);
}

#include "ui/menu_panels.inc"

void MenuPainter::Draw() {
    r.BeginBuild(m.Mirrored());
    if (c.NeedsDownloadNotice()) {
        m.notice_drawn_ = true;
        DownloadPanel(false);
        return;
    }
    if (m.InStudio()) Studio();
    else if (m.page_ == Page::Options) Details();
    else if (m.page_ == Page::Memories) MemoryCard();
    else if (m.page_ == Page::Artwork) ArtPanel();
    else if (m.page_ == Page::Diary) {
        Diary();
        const float p = Smooth((m.now_ - m.motion_.panel) / .25f);
        if (p < 1) r.DrawRect(0, 0, 1920, 1080, 0, base.WithAlpha((1 - p) * .50f));
    } else {
        const bool art = m.page_ == Page::Art;
        const float reveal = art ? Smooth((m.now_ - m.motion_.art) / (m.idle_ ? .86f : .28f)) : 0;
        if (art && reveal >= 1) { Art(); return; }
        if (m.tab_ == 0 || (m.tab_ == 1 && m.library_.Entries().empty() && m.query_.empty())) Hero();
        else Gallery();
        Header();
        Footer();
        FlyingStar();
        if (m.page_ == Page::Browse && !m.Launching() && !c.offline &&
            m.artwork_progress_.stage != ArtStage::Idle) ArtworkPanel();
        if (art) {
            const auto mark = r.Mark();
            Art();
            r.TransformFrom(mark, reveal);
        } else if (m.page_ != Page::Browse) {
            r.BlurBackdrop();
            r.DrawRect(0, 0, 1920, 1080, 0, H(0x0b1b34, dark ? .57f : .25f));
            const auto mark = r.Mark();
            if (m.page_ == Page::ClearArtwork) DownloadPanel(true);
            else if (m.LanguagePicker()) LanguagePanel();
            else if (m.page_ == Page::Profile) ProfilePanel();
            else if (m.page_ == Page::Search || m.page_ == Page::Rename || m.page_ == Page::NewName) KeyboardPanel();
            else if (m.page_ >= Page::Shelves) MorePanels();
            else if (m.page_ == Page::FrameGenSetup) FrameGenSetupPanel();
            else if (m.page_ == Page::About) AboutPanel();
            else if (m.page_ == Page::Licenses) LicensesPanel();
            else SettingsPanel();
            const float enter = Smooth((m.now_ - m.motion_.panel) / .182f);
            if (enter < 1.f) r.TransformFrom(mark, .83f + enter * .17f, 0, 19.f * (1 - enter), .96f + .04f * enter);
        } else if (m.Launching()) Launch();
        else if (m.now_ - m.motion_.wake < .23f) {
            const auto mark = r.Mark();
            Art();
            r.TransformFrom(mark, 1 - Smooth((m.now_ - m.motion_.wake) / .23f));
        } else if (!m.library_.Entries().empty()) Intro();
    }
    if (m.Busy()) BusyPanel();
    Toast();
}

void Menu::Draw(UiRenderer& renderer, float now) {
    now_ = now;
    UpdateClock();
    if (!InStudio()) {
        renderer.CloseStudio();
        if (font_dirty_) {
            renderer.PrepareTitles(library_, cfg_.interface_language, LanguagePicker(), cfg_.game_language);
            font_dirty_ = false;
        }
        if (jobs_.Current() != MenuJobs::Action::ClearArtwork) VisibleImages(renderer);
    }
    MenuPainter(*this, renderer).Draw();
}

} // namespace mariachii::ui
