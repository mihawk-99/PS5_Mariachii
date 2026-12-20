#include "ui/menu_appearance.inc"

namespace {
std::string Stamp(std::time_t when, bool clock24) {
    std::tm t{};
    if (when <= 0 || !localtime_r(&when, &t)) return "—";
    char date[32]{};
    std::strftime(date, sizeof(date), clock24 ? "%Y-%m-%d   %H:%M:%S" : "%Y-%m-%d   %I:%M:%S %p", &t);
    return date;
}

std::string CopyKind(const SaveStore::Snapshot& copy, const InterfaceText& words) {
    using Kind = SaveStore::Kind;
    if (copy.usb >= 0) return std::string(words.import_usb) + "   ·   USB " + std::to_string(copy.usb + 1);
    if (copy.kind == Kind::Automatic) return words.automatic;
    if (copy.kind == Kind::Previous) return words.previous_save;
    if (copy.kind == Kind::Recycled) return words.bin;
    return words.manual;
}

const char* Advice(LibraryIssue issue, const InterfaceText& w) {
    switch (issue) {
        case LibraryIssue::Incomplete: return w.problem_folder;
        case LibraryIssue::InvalidPackage: return w.problem_package;
        case LibraryIssue::InvalidHomebrew: return w.problem_nro;
        case LibraryIssue::RequiresBase: return w.problem_base;
        case LibraryIssue::Unsupported: return w.problem_type;
        case LibraryIssue::Missing: return w.problem_missing;
        case LibraryIssue::InvalidExecutable: return w.problem_executable;
        case LibraryIssue::Storage: return w.storage_error;
        case LibraryIssue::Startup: return w.problem_start;
        default: return w.missing;
    }
}

// Break at spaces first, then at complete UTF-8 characters for scripts without spaces.
std::vector<std::string> Wrap(UiRenderer& r, const std::string& text, float size, float width) {
    std::vector<std::string> lines;
    for (size_t start = 0; start < text.size();) {
        start = text.find_first_not_of(" \n\r\t", start);
        if (start == std::string::npos) break;
        size_t p = start, last = start;
        while (p < text.size() && text[p] != '\n' && text[p] != '\r') {
            const auto next = p + 1;
            if (text[p] == ' ' || text[p] == '\t') last = p;
            size_t end = next;
            while (end < text.size() && (uint8_t(text[end]) & 0xc0) == 0x80) ++end;
            if (p > start && r.MeasureText(text.substr(start, end - start).c_str(), size, false) > width) {
                if (last > start) p = last;
                break;
            }
            p = end;
        }
        lines.emplace_back(text.substr(start, p - start));
        start = p;
    }
    return lines;
}
} // namespace

void MenuPainter::Scroller(float x, float y, float h, int first, int amount, int count) {
    if (count <= amount || amount <= 0) return;
    r.DrawRect(x, y, 5, h, 2.5f, stroke);
    const float bar = std::max(24.f, h * amount / count);
    r.DrawRect(x, y + (h - bar) * first / (count - amount), 5, bar, 2.5f, accent);
}

void MenuPainter::Details() {
    r.DrawRect(0, 0, 1920, 1080, 0, base);
    if (!t) return;
    Backdrop(m.scene_, 1, false);
    r.DrawGradientRect(0, 0, 1510, 1080, 0, base, base.WithAlpha(0), 1);
    r.DrawGradientRect(0, 0, 1920, 220, 0, base.WithAlpha(.92f), base.WithAlpha(0));
    r.DrawGradientRect(0, 246, 1920, 834, 0, base.WithAlpha(0), base, 0, .56f);
    ThemeDecor(false);
    Icon(Info, 125, 89, 39, accent);
    Text(163, 89, words.details, 26, ink, true, Left, 722);
    const auto& d = t->details;
    const float aspect = r.Aspect(m.scene_.pair.logo);
    if (aspect > 0 && c.show_logos && Find(m.scene_) == t) {
        const float w = std::min(850.f, aspect * 239), h = w / aspect;
        r.DrawGameLogo(m.scene_.pair.logo, 104, 284 - h * .5f, w, h, dark);
    } else {
        Card(*t, 105, 172, 191, false, 28);
        Text(340, 256, t->title, 54, ink, true, Left, 844);
        Text(342, 322, d.genre, 23, muted, false, Left, 824);
    }

    const float x = 104, top = 435, width = 1064;
    r.DrawShadow(x, top + 17, width, 514, 34, H(0x061834, .12f), 32);
    r.DrawRect(x, top, width, 514, 34, paper, stroke, 1);
    const auto metric = [&](int col, int row, float step, const char* label, const std::string& value) {
        const float xx = x + 43 + step * col, yy = top + 53 + row * 100;
        Text(xx, yy, label, 19, muted, true, Left, step - 18);
        Text(xx, yy + 37, value.empty() ? std::string("—") : value, 25, ink, true, Left, step - 19);
    };
    metric(0, 0, 332, words.studio_name, d.studio.empty() ? t->publisher : d.studio);
    metric(1, 0, 332, words.released, d.release.empty() ? d.year : d.release);
    metric(2, 0, 332, words.playtime, Duration(m.History(*t).seconds, words));
    // Package revision counters are not player-facing release versions.
    const float step = t->version.empty() ? 332.f : 249.f;
    metric(0, 1, step, words.max_players, d.players);
    int col = 1;
    if (!t->version.empty()) metric(col++, 1, step, words.game_version, t->version);
    metric(col++, 1, step, words.updates, std::to_string(t->updates));
    metric(col, 1, step, words.addons, std::to_string(t->addons));
    r.DrawRect(x + 43, top + 236, width - 86, 1, 0, stroke);
    if (!t->ready_to_launch) {
        Icon(Info, x + 64, top + 309, 38, accent);
        Text(x + 101, top + 309, Advice(t->issue, words), 26, ink, true, Left, width - 143);
        Text(x + 43, top + 397, t->source_path, 20, muted, false, Left, width - 88);
        m.description_pages_ = 1;
    } else {
        const std::string_view summary = d.overview.empty() ? std::string_view(words.no_summary) : d.overview;
        if (m.description_ != summary || m.description_large_ != c.large_text) {
            m.description_ = summary;
            m.description_large_ = c.large_text;
            m.lines_ = Wrap(r, m.description_, c.large_text ? 26 : 23, width - 94);
        }
        const int per = c.large_text ? 4 : 5;
        m.description_pages_ = std::max(1, (int(m.lines_.size()) + per - 1) / per);
        m.description_page_ = std::min(m.description_page_, m.description_pages_ - 1);
        for (int i = 0; i < per; ++i) {
            const int n = i + per * m.description_page_;
            if (n >= int(m.lines_.size())) break;
            Text(x + 43, top + 280 + i * (c.large_text ? 42 : 35), m.lines_[n], c.large_text ? 26 : 23, ink);
        }
        if (m.description_pages_ > 1) {
            Shoulder(x + 64, top + 472, "L2");
            Shoulder(x + 116, top + 472, "R2");
            Text(x + 158, top + 472, words.more_info, 20, muted, true, Left, width - 328);
            Text(x + width - 40, top + 472, std::to_string(m.description_page_ + 1) + " / " +
                 std::to_string(m.description_pages_), 20, accent, true, Right);
        }
    }
    constexpr float bx = 1227, panel = 589;
    const float by = 317 - 41 * std::max(0, m.RowCount() - 7), height = 58 + 82 * m.RowCount();
    r.DrawShadow(bx, by + 17, panel, height, 34, H(0x061834, .17f), 32);
    r.DrawRect(bx, by, panel, height, 34, paper, stroke, 1);
    const char* names[]{t->ready_to_launch ? words.play : words.refresh, words.saves, words.collections,
                        words.art_gallery, words.controls, words.game_language, words.sort_library,
                        words.refresh_library};
    const Glyph icons[]{Pad, Clock, List, Display, Sliders, Keyboard, Sort, Grid};
    for (int i = 0; i < m.RowCount(); ++i) {
        const float y = by + 71 + i * 82;
        const bool focus = m.row_ == i;
        const Color col = focus ? base : ink;
        if (focus) r.DrawRect(bx + 29, y - 35, panel - 58, 70, 22, button);
        if (!i && t->ready_to_launch) r.DrawIcon(UiIcon::Play, bx + 72, y, 34, col);
        else Icon(i ? icons[i] : Grid, bx + 72, y, 30, col);
        if (i == 5) {
            Text(bx + panel - 80, y, GameLanguageName(c.LanguageFor(t->Identity()), words), 20,
                 focus ? col : muted, false, Right, 170);
            Text(bx + 112, y, names[i], 25, col, focus, Left, panel - 373);
        } else Text(bx + 112, y, names[i], 25, col, focus, Left, panel - 193);
        Icon(ChevronRight, bx + panel - 63, y, 22, col.WithAlpha(.77f));
    }
    float end = Hint(1816, 1019, UiIcon::Circle, words.back);
    end = Hint(end, 1019, UiIcon::Cross, words.select);
    end = Hint(end, 1019, UiIcon::Triangle, t->favorite ? words.unfavorite : words.favorite);
    Credits(104, 1019, end - 104);
}

void MenuPainter::Collections() {
    Panel(403, 57, 1114, 966, words.collections);
    r.DrawRect(450, 181, 1020, 70, 35, soft);
    const bool custom = m.custom_shelves_;
    r.DrawRect(custom ? 961 : 523, 187, 436, 58, 29, paper, stroke, 1);
    Shoulder(493, 216, "L1", 46);
    Shoulder(1428, 216, "R1", 46);
    Text(741, 215, words.smart, 24, custom ? muted : ink, !custom, Center, 410);
    Text(1179, 215, words.my_shelves, 24, custom ? ink : muted, custom, Center, 410);
    const int count = m.RowCount(), rows = std::min(8, count);
    const int first = std::clamp(m.row_ - 5, 0, count - rows);
    const std::string id = t ? t->Identity() : "";
    const char* smart[]{words.every_game, words.recent, words.most_played, words.never_played};
    const Glyph icons[]{Grid, Clock, Star, Sparkle};
    for (int offset = 0; offset < rows; ++offset) {
        const int i = first + offset;
        const float y = 314 + 73 * offset;
        const bool focus = m.row_ == i;
        const bool add = custom && i == int(c.collections.size());
        if (focus) r.DrawRect(450, y - 32, 1020, 64, 21, button);
        const Color col = focus ? base : ink;
        const std::string name = custom ? (add ? std::string(words.new_shelf) : c.collections[i].name) :
                                 i < 4 ? std::string(smart[i]) : m.genres_[i - 4];
        Icon(custom ? (add ? Sparkle : List) : i < 4 ? icons[i] : Hat, 495, y, 29, col);
        Text(536, y, name, 25, col, focus, Left, 729);
        if (custom && !add) {
            const auto& shelf = c.collections[i];
            if (shelf.Contains(id)) Icon(Check, 1346, y, 26, col);
            Text(1425, y, std::to_string(shelf.games.size()), 22, col, true, Right, 62);
        } else Icon(ChevronRight, 1423, y, 26, col);
    }
    Scroller(1483, 284, rows * 73 - 11, first, rows, count);
    if (custom && m.row_ < int(c.collections.size())) {
        const bool contains = c.collections[m.row_].Contains(id);
        const char* toggle = contains ? words.remove_game : words.add_game;
        if (t) Text(450, 878, t->title, 23, muted, true, Left, 588);
        Shoulder(1113, 878, "Options", 101);
        Text(1180, 878, words.remove_collection, 19, muted, false, Left, 284);
        float end = Hint(1462, 955, UiIcon::Square, words.rename);
        if (t || m.shelf_from_game_) end = Hint(end, 955, UiIcon::Triangle, m.shelf_from_game_ ? words.browse_more : toggle);
        Hint(end, 955, UiIcon::Cross, m.shelf_from_game_ ? toggle : words.browse_more);
    } else {
        Credits(450, 955, 586);
        Hint(1462, 955, UiIcon::Cross, words.select);
    }
}

void MenuPainter::ArtPanel() {
    r.DrawRect(0, 0, 1920, 1080, 0, base);
    if (!t) return;
    Backdrop(m.scene_, 1, true);
    r.DrawGradientRect(0, 0, 1920, 1080, 0, base.WithAlpha(0), base, 0, 1);
    const float a = r.Aspect(m.scene_.pair.logo);
    if (a > 0 && Find(m.scene_) == t) {
        const float w = std::min(821.f, a * 341);
        r.DrawGameLogo(m.scene_.pair.logo, 100 + (880 - w) / 2, 538 - w / (2 * a), w, w / a, dark);
    }
    Panel(1065, 348, 761, 576, words.art_gallery);
    const auto position = [&](const std::vector<std::string>& names, const std::string& file) {
        if (file.empty()) return std::string(words.automatic);
        const auto it = std::find(names.begin(), names.end(), file);
        if (it == names.end()) return std::string(words.custom);
        return std::to_string(it - names.begin() + 1) + " / " + std::to_string(names.size());
    };
    Row(1105, 509, 681, 0, words.backgrounds, Display, position(t->background_choices, m.choice_.background));
    Row(1105, 592, 681, 1, words.logos, Star, position(t->logo_choices, m.choice_.logo));
    Row(1105, 675, 681, 2, words.retry_art, Grid);
    Row(1105, 758, 681, 3, words.auto_art, Sparkle);
    Shoulder(1134, 855, "<  >", 60);
    Text(1184, 855, words.preview_art, 22, muted, false, Left, 563);
    const float end = Hint(1815, 1019, UiIcon::Circle, words.cancel);
    const float left = Hint(end, 1019, UiIcon::Cross, m.row_ < 2 ? words.use_art : words.select);
    Credits(100, 1019, left - 100);
}

void MenuPainter::SavePanel() {
    using Kind = SaveStore::Kind;
    const auto& history = m.saves_;
    Panel(231, 65, 1458, 950, words.saves);
    if (t) {
        Card(*t, 288, 196, 134, false);
        Text(449, 230, t->title, 28, ink, true, Left, 425);
        Text(449, 284, c.player, 23, muted, false, Left, 425);
    }
    const auto latest = std::find_if(history.copies.begin(), history.copies.end(), [](const auto& s) {
        return s.usb < 0 && s.kind != Kind::Recycled;
    });
    Text(289, 393, words.last_save, 21, muted, true, Left, 530);
    Text(289, 434, history.files ? Stamp(history.modified, c.clock24) : std::string(words.no_save),
         27, ink, true, Left, 550);
    Text(289, 500, words.latest_copy, 21, muted, true, Left, 530);
    Text(289, 541, latest == history.copies.end() ? std::string(words.no_copies) : Stamp(latest->created, c.clock24),
         27, ink, true, Left, 550);
    Row(282, 639, 560, 0, words.backup, Clock);
    Row(282, 719, 560, 1, words.export_usb, Back);
    Row(282, 799, 560, 2, words.to_bin, Close, {}, -1, true);
    Text(292, 874, words.auto_recovery, 19, muted, false, Left, 552);
    r.DrawRect(885, 194, 1, 700, 0, stroke);
    Text(937, 217, words.timeline, 30, ink, true, Left, 562);
    const int count = int(history.copies.size());
    if (!count) {
        Circle(1277, 488, 163, soft);
        Icon(Clock, 1277, 488, 89, accent);
        Text(1277, 629, words.no_copies, 25, ink, true, Center, 595);
        if (!history.usb) Text(1277, 685, words.usb_tip, 20, muted, false, Center, 648);
    }
    const int rows = std::min(6, count), first = std::clamp(m.row_ - 6, 0, count - rows);
    if (rows) r.DrawRect(954, 318, 3, 107 * (rows - 1) + 4, 1.5f, stroke);
    for (int i = 0; i < rows; ++i) {
        const auto& item = history.copies[first + i];
        const bool selected = m.row_ == 3 + first + i;
        const float y = 320 + i * 107;
        const auto kind = CopyKind(item, words);
        const auto col = item.usb >= 0 ? H(0x038377) : item.kind == Kind::Recycled ? H(0xc74552) :
                         item.kind == Kind::Automatic ? accent : H(0x804fc5);
        Circle(955, y, 25, paper);
        Circle(955, y, selected ? 23 : 16, selected ? primary : col);
        r.DrawRect(988, y - 46, 630, 92, 22, selected ? button : soft);
        const auto fg = selected ? base : ink;
        Circle(1037, y, 56, selected ? base.WithAlpha(.14f) : paper);
        Icon(item.usb >= 0 ? Back : item.kind == Kind::Recycled ? Close : item.kind == Kind::Automatic ? Clock : Star,
             1037, y, 26, selected ? fg : col);
        Text(1084, y - 17, item.label.empty() ? kind : item.label, 22, fg, true, Left, 465);
        Text(1084, y + 18, Stamp(item.created, c.clock24), 17, fg, false, Left, 245);
        if (!item.label.empty()) Text(1556, y + 18, kind, 17, fg, false, Right, 221);
        Icon(ChevronRight, 1585, y, 18, fg);
    }
    Scroller(1634, 274, rows * 107 - 14, first, rows, count);
    r.DrawRect(288, 921, 1344, 1, 0, stroke);
    float end = Hint(1635, 966, UiIcon::Square, words.refresh);
    const bool usb = m.row_ > 2 && m.row_ < count + 3 && history.copies[m.row_ - 3].usb >= 0;
    end = Hint(end, 966, UiIcon::Cross, usb ? words.import_usb : m.row_ > 2 ? words.restore : words.select);
    Credits(288, 966, end - 288);
}

void MenuPainter::DecisionPanel() {
    const bool remove = m.decision_ == Menu::Decision::RemoveShelf;
    const bool recycle = m.decision_ == Menu::Decision::Recycle;
    const bool usb = !remove && !recycle && m.restore_.usb >= 0;
    Panel(452, 285, 1016, 510, remove ? words.remove_shelf : recycle ? words.bin_title : words.restore_title);
    if (remove) {
        Icon(List, 551, 475, 60, accent);
        Text(624, 475, c.collections[m.decision_row_].name, 29, ink, true, Left, 772);
    } else if (t) {
        Card(*t, 509, 411, 119, false);
        Text(666, recycle ? 445 : 424, t->title, 29, ink, true, Left, 733);
        const auto& copy = m.restore_;
        if (!recycle) {
            const auto label = copy.label.empty() ? CopyKind(copy, words) :
                               usb ? copy.label + "   ·   USB " + std::to_string(copy.usb + 1) : copy.label;
            Text(666, 471, label, 24, accent, true, Left, 733);
        }
        const auto stamp = Stamp(recycle ? m.saves_.modified : copy.created, c.clock24);
        Text(666, recycle ? 495 : 514, c.player + "   ·   " + stamp, 22, muted, false, Left, 733);
    }
    const char* note = remove ? words.shelf_note : recycle ? words.bin_note :
                       m.saves_.files ? words.before_restore : words.no_save;
    Text(960, 593, note, 24, muted, false, Center, 902);
    const char* commit = remove ? words.remove_collection : recycle ? words.to_bin : usb ? words.import_usb : words.restore;
    for (int i = 0; i < 2; ++i) {
        const float x = 509 + i * 468;
        const bool chosen = m.row_ == i;
        r.DrawRect(x, 665, 434, 79, 25, chosen ? button : soft);
        Text(x + 217, 704, i ? commit : words.cancel, 24, chosen ? base : ink, true, Center, 399);
    }
}

void MenuPainter::PlayerPanel() {
    const int rows = std::min(6, m.RowCount()), first = std::clamp(m.row_ - 3, 0, m.RowCount() - rows);
    const float h = 274 + rows * 105, top = 540 - h * .5f;
    Panel(521, top, 878, h, words.switch_player);
    for (int n = 0; n < rows; ++n) {
        const int i = n + first;
        const float y = top + 178 + n * 105;
        const bool focus = m.row_ == i;
        const auto fg = focus ? base : ink;
        r.DrawRect(566, y - 46, 787, 92, 28, focus ? button : soft);
        if (i >= int(m.players_.size())) {
            Icon(Player, 636, y, 39, fg);
            Text(710, y, m.free_player_ ? words.new_player : words.refresh, 26, fg, true, Left, 531);
        } else {
            const auto& player = m.players_[i];
            if (player.collectible) Prize(player.collectible, 635, y, 73);
            else Portrait(player.avatar, 635, y, 69, false);
            Text(710, y, player.name, 27, fg, true, Left, 537);
            if (c.profile_ready && player.slot == c.profile) Icon(Check, 1297, y, 32, fg);
        }
    }
    Scroller(1369, top + 132, rows * 105 - 12, first, rows, m.RowCount());
    Text(960, top + h - 91, c.profile_ready ? words.hold_circle : words.profile_error, 22, muted, false, Center, 778);
    Credits(564, top + h - 41, 792, true);
}

void MenuPainter::RewardPanel() {
    Panel(264, 58, 1392, 964, words.rewards);
    const auto earned = m.Earned();
    const auto seconds = m.diary_.Playtime();
    const auto next = Memories::kGoals[std::min(earned, 5u)];
    Portrait(c.avatar, 442, 277, 155, false, true);
    Text(573, 224, c.player, 32, ink, true, Left, 476);
    Text(573, 278, words.milestone, 23, muted, true, Left, 415);
    Text(1569, 278, Duration(seconds, words) + (earned < 6 ? "  /  " + Duration(next, words) : ""), 24, ink,
         true, Right, 468);
    r.DrawRect(573, 317, 994, 14, 7, soft);
    const float fill = 994 * std::min(1.f, float(seconds) / next);
    if (fill > 0) r.DrawGradientRect(573, 317, fill, 14, 7, secondary, primary, 1);
    for (int i = 0; i < 7; ++i) {
        const float x = 424 + i * 179, y = 505;
        const bool locked = unsigned(i) > earned;
        Circle(x, y, 143, paper);
        if (i) Prize(i, x, y, 136);
        else Portrait(c.avatar, x, y, 133, false);
        if (locked) Circle(x, y, 138, paper.WithAlpha(.6f));
        if (!m.row_ && i == m.reward_) Ring(x - 69, y - 69, 138, 138, 69);
        if (c.collectible == unsigned(i)) {
            Circle(x + 49, y + 45, 40, button);
            Icon(Check, x + 49, y + 45, 22, base);
        }
        Text(x, 610, i ? Duration(Memories::kGoals[i - 1], words) : std::string(words.standard),
             20, locked ? muted : ink, true, Center, 162);
    }
    const char* frames[]{words.off, "Menta", "Coral", "Oro"};
    const char* hats[]{words.off, "Primavera", "Verano", "Otoño", "Invierno"};
    Row(346, 707, 1228, 1, words.frame, Sparkle, frames[c.frame % 4]);
    Row(346, 789, 1228, 2, words.season_hat, Hat, hats[c.hat % 5]);
    Icon(Pad, 390, 874, 30, accent);
    Text(431, 874, words.controls, 22, muted, true, Left, 350);
    Text(1133, 874, std::string("Oro   ·   ") + Duration(Memories::kGoals[2], words), 22,
         earned >= 3 ? accent : muted, true, Right, 312);
    Text(1531, 874, std::string("Aurora   ·   ") + Duration(Memories::kGoals[5], words), 22,
         earned >= 6 ? accent : muted, true, Right, 350);
    const auto end = Hint(1566, 960, UiIcon::Cross, m.row_ ? words.change : words.use_avatar);
    Credits(347, 960, end - 347);
}

void MenuPainter::MemoryCard() {
    const auto& card = m.memories_;
    const auto& data = card.data;
    constexpr Color vanilla = H(0xfff5de), navy = H(0x1a2351), pink = H(0xf65d58);
    r.DrawGradientRect(0, 0, 1920, 1080, 0, soft, base, 2);
    r.DrawShadow(144, 72, 1632, 862, 53, H(0x08122e, .32f), 49);
    r.DrawRect(144, 56, 1632, 867, 53, vanilla);
    r.DrawGradientRect(166, 78, 1588, 823, 38, H(0x132658), H(0x803e82));
    r.DrawGradientRect(166, 454, 1588, 447, 38, H(0xfe6b55, 0), H(0xe75552, .88f));
    for (int i = 0; i < 34; ++i) {
        const float x = 206 + i * 45, y = 112 + (i * 239) % 242;
        if (x > 549 && x < 1371) continue;
        Icon(Sparkle, x, y, 13 + (i % 3) * 7, vanilla.WithAlpha(.65f + .25f * std::sin(m.now_ + i)));
    }
    Bunting(181, 664, 96, 59, 67);
    Bunting(1256, 1739, 96, 59, 67);
    Icon(Hat, 960, 137, 74, gold);
    Text(960, 211, std::string("Mariachii  ·  ") + words.memories, 26, vanilla, true, Center, 718);
    r.DrawRect(601, 266, 58, 37, 10, white.WithAlpha(.22f));
    r.DrawRect(1261, 266, 58, 37, 10, white.WithAlpha(.22f));
    Text(630, 284, "L1", 20, vanilla, true, Center);
    Text(1290, 284, "R1", 20, vanilla, true, Center);
    Text(960, 281, card.period.c_str(), 54, vanilla, true, Center, 546);
    Text(960, 357, c.player + "    ·    " + Duration(data.seconds, words), 27, white, true, Center, 921);
    r.DrawRect(282, 410, 1356, 355, 38, vanilla);
    if (data.seconds) {
        const Color gray = H(0x684268);
        Text(344, 468, words.most_played, 23, gray, true, Left, 671);
        for (size_t i = 0; i < card.top.size(); ++i) {
            const float y = 544 + 76 * i;
            Circle(368, y, 48, i ? H(0xecd7bc) : pink);
            Text(368, y, std::to_string(i + 1), 21, i ? navy : white, true, Center);
            Text(418, y, card.top[i].title, 26, navy, true, Left, 427);
            Text(1032, y, Duration(card.top[i].seconds, words), 23, gray, true, Right, 171);
        }
        r.DrawRect(1080, 459, 2, 255, 1, gray.WithAlpha(.2f));
        const auto summary = [&](int i, const char* label, const std::string& value) {
            Text(1132, 466 + i * 94, label, 19, gray, true, Left, 446);
            Text(1132, 507 + i * 94, value, 30, navy, true, Left, 446);
        };
        summary(0, words.discoveries, std::to_string(data.discoveries));
        summary(1, words.longest, data.longest ? Duration(data.longest, words) : "—");
        summary(2, words.genre, card.genre.empty() ? "—" : card.genre);
    } else {
        Icon(Moon, 960, 532, 86, H(0x734779));
        Text(960, 640, words.no_activity, 32, navy, true, Center, 1140);
    }
    for (int side = 0; side < 2; ++side) {
        const float x = side ? 1657 : 263;
        for (int i = 0; i < 12; ++i) {
            const float a = i * .5236f + m.now_ * .031f;
            Circle(x + 47 * std::sin(a), 801 + 47 * std::cos(a), 36, i % 2 ? gold : H(0xff952d));
        }
        Circle(x, 801, 67, H(0xffb631));
        Circle(x, 801, 37, H(0xd83354));
    }
    const auto progress = std::to_string(Memories::Earned(data.seconds)) + " / 6";
    Text(960, 830, (std::string(words.played_days) + "   " + std::to_string(data.days) +
        "     ·     " + words.milestone + "   " + progress).c_str(), 25, vanilla, true, Center, 980);
    float end = Hint(1816, 1011, UiIcon::Circle, words.back);
    end = Hint(end, 1011, UiIcon::Cross, card.annual ? words.monthly : words.annual);
    end = Hint(end, 1011, UiIcon::Triangle, words.rewards);
    end = Hint(end, 1011, UiIcon::Square, words.postcard);
    if (end > 347) Credits(104, 1011, end - 104);
}

void MenuPainter::DownloadPanel(bool clearing) {
    const float w = 1140, h = clearing ? 440 : 766, left = 960 - w / 2, top = 540 - h / 2;
    if (!clearing) {
        r.DrawGradientRect(0, 0, 1920, 1080, 0, base, Blend(paper, primary, .11f), 2);
        Bunting(0, 520, 0, 72, 76);
        Bunting(1400, 1920, 0, 72, 76);
    }
    r.DrawShadow(left, top + 18, w, h, 44, H(0x061341, dark ? .36f : .14f), 64);
    r.DrawRect(left, top, w, h, 44, paper);
    const float x = left + 68;
    auto paragraph = [&](float y, const char* line) {
        Text(960, top + y, line, 28, ink, false, Center, w - 118);
    };
    if (clearing) {
        Icon(Grid, x + 24, top + 78, 46, accent);
        Text(x + 72, top + 78, words.clear_art, 39, ink, true, Left, w - 213);
        paragraph(170, words.clear_details);
        paragraph(226, c.offline ? words.privacy : c.download_artwork ? words.clear_resume : words.online_required);
    } else {
        Icon(Hat, x + 36, top + 84, 85, white);
        Text(x + 94, top + 84, "mariachii", 43, ink, true, Left, 258);
        const auto lang = SafeInterface(c.interface_language);
        Shoulder(x + 622, top + 84, "L1", 48);
        Flag(lang, x + 675, top + 67, 46);
        Text(x + 743, top + 84, kInterfaceLanguages[lang].native, 22, ink, true, Left, 189);
        Shoulder(x + 980, top + 84, "R1", 48);
        r.DrawRect(x, top + 150, w - 136, 1, 0, stroke);
        Text(960, top + 222, words.auto_downloads, 46, ink, true, Center, w - 124);
        paragraph(290, words.home_gets);
        r.DrawRect(620, top + 330, 680, 58, 29, soft);
        Text(960, top + 359, "Switchbrew     ·     LaunchBox     ·     GitHub", 24, ink, true, Center, 612);
        paragraph(445, words.provider_data);
        paragraph(493, words.image_privacy);
        paragraph(541, words.share_cache);
        paragraph(589, words.privacy);
    }
    const float y = top + h - 87;
    auto action = [&](float start, bool filled, UiIcon key, const char* name) {
        const auto fg = filled ? base : ink;
        r.DrawRect(start, y - 38, 486, 76, 38, filled ? button : soft);
        r.DrawIcon(key, start + 56, y, 38, fg);
        Text(start + 265, y, name, 25, fg, true, Center, 352);
    };
    action(x, !clearing, clearing ? UiIcon::Triangle : UiIcon::Cross, clearing ? words.clear_art : words.proceed);
    action(x + 518, clearing, UiIcon::Circle, clearing ? words.cancel : words.offline);
}

void MenuPainter::BusyPanel() {
    const bool image = m.jobs_.Current() == MenuJobs::Action::Image;
    const float x = image ? 1121 : 707, y = image ? 219 : 479;
    if (!image) r.DrawRect(0, 0, 1920, 1080, 0, H(0x051325, .32f));
    r.DrawShadow(x, y + 13, 506, 117, 31, H(0x021326, .2f), 28);
    r.DrawRect(x, y, 506, 117, 31, paper, stroke, 1);
    r.DrawIcon(UiIcon::Spinner, x + 62, y + 58, 45, accent, stroke, m.now_ * 4.f);
    const auto action = m.jobs_.Current();
    const auto* status = image ? words.loading_art : action == MenuJobs::Action::Backup ? words.backing_up :
                         action == MenuJobs::Action::Restore ? words.restoring : words.working;
    Text(x + 109, y + 58, status, 26, ink, true, Left, 358);
}

void MenuPainter::MorePanels() {
    switch (m.page_) {
        case Page::Themes: ThemePanel(); break;
        case Page::Saves: SavePanel(); break;
        case Page::Decision: DecisionPanel(); break;
        case Page::Shelves: Collections(); break;
        case Page::Rewards: RewardPanel(); break;
        case Page::Players: PlayerPanel(); break;
        case Page::Access: SettingsPanel(); break;
        default: break;
    }
}
