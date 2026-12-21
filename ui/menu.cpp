#include "ui/menu.h"
#include "ui/artwork.h"
#include "ui/library_model.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <tuple>

namespace mariachii::ui {
namespace {
std::string Fold(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
constexpr const char* kKeys = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-_ ";
} // namespace

Menu::Menu(GameLibrary& lib, MariachiiConfig& cfg, std::string mounts, ArtworkTransport* event_source)
    : library_(lib), cfg_(cfg), mounts_(std::move(mounts)), events_(event_source) {
    avatars_.fill(-1);
    dirty_ = cfg_.profile_ready && library_.Migrate(cfg_);
    UpdateClock();
    tab_ = library_.Entries().empty() ? 0 : static_cast<int>(cfg_.start_page);
    Filter(cfg_.last_played);
    ResetPose();
    if (!cfg_.profile_ready) OpenPlayers(false);
}

const TitleEntry* Menu::Selected() const {
    if (index_ < 0 || index_ >= static_cast<int>(order_.size())) return nullptr;
    return &library_.Entries()[order_[index_]];
}

void Menu::Notify(const std::string& msg) {
    constexpr std::string_view failed = "Failed to launch ";
    const auto locale = cfg_.interface_language;
    if (msg.starts_with(failed))
        toast_ = std::string(Words(locale).failed_launch) + " " + msg.substr(failed.size());
    else toast_ = Translate(locale, msg.c_str());
    toast_until_ = now_ + 2.7f;
}

void Menu::Reload() {
    dirty_ |= library_.Migrate(cfg_);
    font_dirty_ = true;
    artwork_key_.clear();
    logo_ = background_ = -1;
    scene_ = outgoing_ = {};
    motion_ = {};
    motion_.activity = now_;
    if (library_.Entries().empty()) {
        tab_ = focus_ = 0;
        query_.clear();
    }
    Filter(cfg_.last_played);
    GoTo(Page::Browse);
    Notify("Library refreshed");
}

void Menu::RefreshTitles() {
    font_dirty_ = true;
    const std::string keep = Selected() ? Selected()->id_key : "";
    const auto* visible = ArtworkTarget();
    const std::string art = page_ == Page::Art && visible ? visible->id_key : "";
    library_.ApplySort(cfg_);
    Filter(keep);
    if (!art.empty()) {
        const auto it = std::find_if(order_.begin(), order_.end(), [&](size_t i) {
            return library_.Entries()[i].id_key == art;
        });
        art_index_ = it == order_.end() ? static_cast<size_t>(index_) : size_t(it - order_.begin());
    }
    if (page_ == Page::Diary) ResolveDiaryPage();
}

void Menu::Filter(const std::string& keep) {
    artwork_key_.clear();
    order_.clear();
    const auto& all = library_.Entries();
    const auto key = Fold(query_);
    const auto normalized = ArtworkCatalog::Normalize(query_);
    for (size_t i = 0; i < all.size(); ++i) {
        if (tab_ == 2 && !all[i].favorite) continue;
        if (tab_ == 1 && !InShelf(all[i])) continue;
        if (!key.empty()) {
            const auto& t = all[i];
            // The on-screen keyboard has no accents. Search the displayed
            // translation as well as the original name and known aliases.
            const auto match = [&](const std::string& s) {
                return Fold(s).find(key) != std::string::npos ||
                       (!normalized.empty() && ArtworkCatalog::Normalize(s).find(normalized) != std::string::npos);
            };
            const auto translated = [&](const loader::LocalizedTitles& labels) {
                return std::any_of(labels.begin(), labels.end(), [&](const auto& item) { return match(item.name); });
            };
            if (!match(t.title) && !match(t.names.original) && !match(t.names.listed) &&
                !std::any_of(t.alternate_titles.begin(), t.alternate_titles.end(), match) &&
                !translated(t.names.embedded) && !translated(t.names.offline) &&
                !translated(t.names.supplemental)) continue;
        }
        order_.push_back(i);
    }
    if (tab_ == 0) {
        std::stable_sort(order_.begin(), order_.end(), [&](size_t a, size_t b) {
            auto ra = cfg_.Rank(all[a].Identity()), rb = cfg_.Rank(all[b].Identity());
            if (ra != rb) return ra < rb;
            return all[a].ready_to_launch && !all[b].ready_to_launch;
        });
    }
    if (tab_ == 1 && (shelf_ == ShelfKind::Recent || shelf_ == ShelfKind::Most)) {
        std::stable_sort(order_.begin(), order_.end(), [&](size_t a, size_t b) {
            const auto left = History(all[a]), right = History(all[b]);
            if (shelf_ == ShelfKind::Most) return left.seconds > right.seconds;
            if (left.last != right.last) return left.last > right.last;
            return cfg_.Rank(all[a].Identity()) < cfg_.Rank(all[b].Identity());
        });
    }
    const int n = static_cast<int>(order_.size());
    index_ = std::clamp(index_, 0, std::max(n - 1, 0));
    if (!keep.empty())
        for (int i = 0; i < n; ++i)
            if (all[order_[i]].id_key == keep || all[order_[i]].Identity() == keep) {
                index_ = i;
                break;
            }
    first_ = tab_ == 0 ? browse::FirstVisible(index_, 0, n, kVisible)
                       : std::max(0, index_ / kColumns - 1) * kColumns;
}

void Menu::ToggleStar() {
    const auto* t = Selected();
    if (!t) return;
    const std::string id = t->id_key;
    if (t->favorite) motion_.favorite = -100.f;
    else {
        diary_.Favorite(PlayDiary::Key(t->program_id, id), today_);
        motion_.favorite = now_;
    }
    const auto key = t->Identity();
    cfg_.ToggleFavorite(key);
    dirty_ = true;
    library_.ApplySort(cfg_);
    Filter(id);
    const bool added = cfg_.IsFavorite(key);
    sound_ = added ? MenuSound::Favorite : MenuSound::Disable;
    Notify(added ? "Added to Favorites" : "Removed from Favorites");
}

void Menu::Sort(int mode) {
    std::string keep = Selected() ? Selected()->id_key : "";
    cfg_.sort_mode = static_cast<SortMode>(mode);
    library_.ApplySort(cfg_);
    Filter(keep);
    dirty_ = true;
}

void Menu::GoTo(Page page, int row) {
    if (page == Page::Options) description_page_ = 0;
    if (page == Page::Profile && page_ != Page::Rename && page_ != Page::Rewards) {
        candidate_ = SafeAvatar(cfg_.avatar);
        if (candidate_ / kAvatarsPerGroup >= AvatarTabs()) candidate_ = 0;
        friend_cell_ = FriendAvatar(candidate_) ? candidate_ - kFriendsFirst : 0;
        avatar_cell_ = FriendAvatar(candidate_) ? 0 : candidate_ % kAvatarsPerGroup;
        motion_.avatar_tab = {};
    }
    sound_ = MenuSound::Open;
    page_ = page;
    motion_.panel = now_;
    row_ = row;
    toast_until_ = 0;
    if (page == Page::Search || page == Page::Rename) {
        draft_ = page == Page::Search ? query_ : cfg_.player;
        caps_ = true;
    }
    if (page == Page::Diary) ResolveDiaryPage();
    if (page == Page::Language) {
        row_ = static_cast<int>(SafeInterface(cfg_.interface_language));
        font_dirty_ = true;
    }
    if (page == Page::Studio) {
        view_.by_joint = false;
        view_.highlight = -1;
    }
}

void Menu::Back() {
    switch (page_) {
        case Page::Themes: GoTo(Page::Settings); break;
        case Page::Access: GoTo(Page::Settings, 8); break;
        case Page::Players:
            if (!cfg_.profile_ready) { Notify(Words(cfg_.interface_language).profile_error); break; }
            if (players_from_settings_) GoTo(Page::Settings, 9);
            else GoTo(Page::Profile);
            break;
        case Page::Saves: GoTo(Page::Options, 1); break;
        case Page::GameLanguage: GoTo(Page::Options, 5); break;
        case Page::Shelves:
            if (shelf_from_game_ && Selected()) GoTo(Page::Options, 2);
            else GoTo(Page::Browse);
            break;
        case Page::Rewards:
            if (reward_from_diary_) GoTo(Page::Memories);
            else GoTo(Page::Profile);
            break;
        case Page::Memories: GoTo(Page::Diary); break;
        case Page::Artwork: ApplyChoice(false); GoTo(Page::Options, 3); break;
        case Page::Decision:
            GoTo(decision_ == Decision::RemoveShelf ? Page::Shelves : Page::Saves, decision_row_);
            break;
        case Page::NewName:
            if (name_for_ == TextPurpose::Backup) GoTo(Page::Saves);
            else if (name_for_ == TextPurpose::Player) GoTo(Page::Players, edit_row_);
            else GoTo(Page::Shelves, edit_row_);
            break;
        case Page::Audio: GoTo(Page::Settings, 1); break;
        case Page::Songs: GoTo(Page::Audio); break;
        case Page::Overlay: GoTo(Page::Settings, 2); break;
        case Page::Display: GoTo(Page::Settings, 3); break;
        case Page::Controls:
            if (controls_from_game_) { controls_from_game_ = false; GoTo(Page::Options, 4); }
            else GoTo(Page::Settings, 4);
            break;
        case Page::Language:
            if (settings_origin_) GoTo(Page::Settings, 6);
            else GoTo(Page::Browse);
            break;
        case Page::Licenses: GoTo(Page::About); break;
        case Page::About:
            if (settings_origin_) GoTo(Page::Settings, 10);
            else GoTo(Page::Browse);
            break;
        case Page::Profile:
            if (settings_origin_) GoTo(Page::Settings, 5);
            else GoTo(Page::Browse);
            break;
        case Page::Rename: GoTo(Page::Profile); break;
        case Page::Bind: GoTo(Page::Mapping); break;
        case Page::Test: GoTo(studio_return_); break;
        case Page::Mapping:
            if (options_origin_ == 1) GoTo(Page::Controls, 1);
            else GoTo(Page::Studio);
            break;
        case Page::Studio: GoTo(Page::Controls); break;
        case Page::Inspect:
            ResetPose();
            GoTo(Page::Studio);
            break;
        default: GoTo(Page::Browse); break;
    }
    sound_ = MenuSound::Back;
}

int Menu::RowCount() const {
    switch (page_) {
        case Page::Options: return Selected() && Selected()->ready_to_launch ? 8 : 7;
        case Page::GameLanguage: return int(language_rows_.size());
        case Page::Settings: return 11;
        case Page::Access: return 3;
        case Page::Themes: return MariachiiConfig::kThemes;
        case Page::Players: return std::max(1, int(players_.size()) + int(free_player_ != 0));
        case Page::Shelves:
            return custom_shelves_ ? int(std::min<size_t>(cfg_.collections.size() + 1, MariachiiConfig::kMaxCollections))
                                   : int(genres_.size() + 4);
        case Page::Saves: return 3 + int(saves_.copies.size());
        case Page::Artwork: return 4;
        case Page::Rewards: return 3;
        case Page::Overlay: return 4;
        case Page::Audio: return 5;
        case Page::Songs: return static_cast<int>(kMenuSongs.size());
        case Page::Display: return 8;
        case Page::Controls: return 6;
        case Page::Sort: return 4;
        case Page::Decision: return 2;
        default: return 0;
    }
}

void Menu::ChangeOption(int step) {
    auto cycle = [&](uint32_t v, int count) {
        sound_ = MenuSound::Adjust;
        return static_cast<uint32_t>(browse::Step(v, step, count));
    };
    auto toggle = [&](bool& enabled) {
        enabled = !enabled;
        sound_ = enabled ? MenuSound::Enable : MenuSound::Disable;
    };
    auto slider = [&](uint32_t& value, int amount, int low, int high) {
        const auto v = static_cast<uint32_t>(std::clamp(static_cast<int>(value) + step * amount, low, high));
        if (value != v) sound_ = MenuSound::Adjust;
        value = v;
    };
    if (page_ == Page::Settings) {
        if (row_ == 0) ChooseTheme(cycle(cfg_.Theme(), MariachiiConfig::kThemes));
        else if (row_ == 7) cfg_.start_page = cycle(cfg_.start_page, 3);
        else return;
    } else if (page_ == Page::Access) {
        if (row_ == 0) toggle(cfg_.large_text);
        if (row_ == 1) toggle(cfg_.high_contrast);
        if (row_ == 2) toggle(cfg_.clear_hints);
    } else if (page_ == Page::Audio) {
        if (row_ == 0) cfg_.music_track = cycle(cfg_.music_track, kMenuSongs.size());
        if (row_ == 1) toggle(cfg_.music);
        if (row_ == 2) slider(cfg_.volume, 5, 0, 100);
        if (row_ == 3) toggle(cfg_.sounds);
        if (row_ == 4) slider(cfg_.sound_volume, 5, 0, 100);
    } else if (page_ == Page::Overlay) {
        if (row_ == 0)
            cfg_.overlay_mode = static_cast<OverlayMode>(cycle(static_cast<uint32_t>(cfg_.overlay_mode), 4));
        if (row_ == 1)
            cfg_.overlay_pos = static_cast<OverlayPos>(cycle(static_cast<uint32_t>(cfg_.overlay_pos), 4));
        if (row_ == 2) slider(cfg_.overlay_opacity_pct, 5, 45, 96);
        if (row_ == 3) cfg_.overlay_hotkey = cycle(cfg_.overlay_hotkey, 3);
    } else if (page_ == Page::Display) {
        if (row_ == 0) toggle(cfg_.vsync_locked_60);
        if (row_ == 1) toggle(cfg_.background_art);
        if (row_ == 2) toggle(cfg_.show_logos);
        if (row_ == 3) toggle(cfg_.clock24);
        if (row_ == 4 || row_ == 5) {
            if (cfg_.offline) { Notify(Words(cfg_.interface_language).privacy); return; }
            toggle(row_ == 4 ? cfg_.download_events : cfg_.download_artwork);
            if (row_ == 5 && cfg_.download_artwork) artwork_paused_ = false;
        }
        if (row_ == 6) {
            if (Players::SetOffline(cfg_, !cfg_.offline))
                sound_ = cfg_.offline ? MenuSound::Enable : MenuSound::Disable;
            else Notify("Couldn't save settings");
        }
        if (row_ == 1 || row_ == 2) {
            artwork_key_.clear();
            scene_ = outgoing_ = {};
        }
    } else if (page_ == Page::Controls) {
        if (row_ < 2) return;
        if (row_ == 2) {
            cfg_.buttons.Assign(cfg_.buttons.target[0] == 1 ? 1 : 0, 1);
            sound_ = MenuSound::Adjust;
        }
        if (row_ == 3) slider(cfg_.stick_deadzone_pct, 1, 0, 30);
        if (row_ == 4) cfg_.quit_hotkey = cycle(cfg_.quit_hotkey, MariachiiConfig::kQuitHotkeyCount);
        if (row_ == 5) cfg_.ApplyPreset(cycle(cfg_.Preset(), 4));
    } else return;
    if (sound_ != MenuSound::None) dirty_ = true;
}

MenuAction Menu::Confirm() {
    if (page_ == Page::Browse) {
        if (focus_ == 2) {
            if (header_ == 0) GoTo(Page::Search);
            if (header_ == 1) {
                cfg_.music = !cfg_.music;
                dirty_ = true;
                sound_ = cfg_.music ? MenuSound::Enable : MenuSound::Disable;
                Notify(cfg_.music ? "Music on" : "Music off");
            }
            if (header_ == 2) GoTo(Page::Settings);
            if (header_ == 3) {
                settings_origin_ = 0;
                GoTo(Page::Profile);
            }
        } else if (focus_ == 1 && tab_ != 0) GoTo(Page::Sort, static_cast<int>(cfg_.sort_mode));
        else if (!Selected()) {
            if (tab_ == 1 && shelf_ != ShelfKind::All) ApplyShelf(ShelfKind::All);
            else if (!query_.empty()) {
                query_.clear();
                Filter();
            } else if (tab_ == 2) {
                tab_ = 1;
                Filter();
            } else return MenuAction::Refresh;
        } else if (focus_ == 1 && action_ == 1) ToggleStar();
        else if (focus_ == 1 && action_ == 2) GoTo(Page::Options);
        else if (Selected()->ready_to_launch) return MenuAction::Play;
        else {
            GoTo(Page::Options);
            sound_ = MenuSound::Notice;
        }
    } else if (page_ == Page::Sort) {
        const int mode = row_;
        if (tab_ == 0) tab_ = 1;
        Sort(mode);
        GoTo(Page::Browse);
        sound_ = MenuSound::Confirm;
        focus_ = 0;
    } else if (page_ == Page::GameLanguage) {
        if (Selected() && row_ >= 0 && row_ < int(language_rows_.size())) {
            const auto key = Selected()->Identity();
            if (cfg_.LanguageFor(key) != language_rows_[row_]) {
                cfg_.ChooseLanguage(key, language_rows_[row_]);
                dirty_ = true;
            }
        }
        Back();
        sound_ = MenuSound::Confirm;
    } else if (page_ == Page::Settings) {
        switch (row_) {
            case 0:
                old_theme_ = cfg_.Theme();
                GoTo(Page::Themes, int(old_theme_));
                break;
            case 1: GoTo(Page::Audio); break;
            case 2: GoTo(Page::Overlay); break;
            case 3: GoTo(Page::Display); break;
            case 4: GoTo(Page::Controls); break;
            case 5:
                settings_origin_ = 1;
                GoTo(Page::Profile);
                break;
            case 6:
                settings_origin_ = 1;
                GoTo(Page::Language);
                break;
            case 8: GoTo(Page::Access); break;
            case 9: OpenPlayers(true); break;
            case 10:
                settings_origin_ = 1;
                GoTo(Page::About);
                break;
            default: ChangeOption(1); break;
        }
    } else if (page_ == Page::Language) {
        if (cfg_.interface_language != unsigned(row_)) {
            cfg_.interface_language = SafeInterface(row_);
            for (auto& item : library_.Entries()) item.SelectLanguage(cfg_.CatalogLanguage());
            RefreshTitles();
            dirty_ = true;
        }
        Back();
        sound_ = MenuSound::Confirm;
    } else if (page_ == Page::Audio && row_ == 0) {
        GoTo(Page::Songs, static_cast<int>(SongIndex(cfg_.music_track)));
    } else if (page_ == Page::Songs) {
        cfg_.music_track = PlayingSong();
        dirty_ = true;
        Back();
        sound_ = MenuSound::Confirm;
    } else if (page_ == Page::Controls && row_ < 2) {
        options_origin_ = row_;
        joint_ = 0;
        binding_ = 0;
        ResetPose();
        GoTo(row_ ? Page::Mapping : Page::Studio);
    } else if (page_ == Page::Profile) {
        cfg_.avatar = candidate_;
        cfg_.collectible = 0;
        dirty_ = true;
        Back();
        sound_ = MenuSound::Confirm;
        Notify("Avatar updated");
    } else if (page_ == Page::Display && row_ == 7) {
        GoTo(Page::ClearArtwork);
    } else if (page_ == Page::About || page_ == Page::Licenses) Back();
    else ChangeOption(1);
    return MenuAction::None;
}

MenuAction Menu::UpdateKeyboard(const MenuInput& in) {
    const bool rename = page_ == Page::Rename;
    const size_t limit = rename || (page_ == Page::NewName && name_for_ == TextPurpose::Player) ? 18u : 30u;
    if (in.Tap(1)) {
        Back();
        return MenuAction::None;
    }
    row_ = browse::Move(row_, in.X(), in.Y(), 40, kKeyboardColumns);
    if (in.Tap(2) && !draft_.empty()) {
        size_t end = draft_.size() - 1;
        while (end && (static_cast<unsigned char>(draft_[end]) & 0xc0) == 0x80) --end;
        draft_.resize(end);
    }
    if (in.Tap(3) && draft_.size() < limit) draft_ += ' ';
    if (in.Tap(4)) caps_ = !caps_;
    if (in.Tap(0) && draft_.size() < limit) {
        char c = kKeys[row_];
        if (!caps_) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        draft_ += c;
    }
    if (in.Tap(9) || in.Tap(5)) {
        if (page_ == Page::NewName) return EnterName();
        if (rename) {
            if (draft_.find_first_not_of(' ') == std::string::npos) {
                sound_ = MenuSound::Notice;
                Notify("Enter a name");
                return MenuAction::None;
            }
            cfg_.player = draft_;
            dirty_ = true;
            Back();
        } else {
            query_ = draft_;
            tab_ = 1;
            index_ = 0;
            focus_ = 0;
            Filter();
            GoTo(Page::Browse);
        }
        sound_ = MenuSound::Confirm;
    }
    return MenuAction::None;
}
void Menu::ResetPose() {
    const unsigned model = view_.model;
    view_ = StudioView{};
    view_.model = model;
    view_.pitch = model == 0 ? -.009f : model == 1 ? .012f : -.042f;
    view_.yaw = model == 0 ? -.018f : model == 1 ? -.016f : -.073f;
    view_.roll = model == 0 ? .001f : model == 1 ? 0.f : .008f;
    view_.finish = cfg_.finishes[model];
    view_.height = 731;
}

void Menu::UpdateStudio(const MenuInput& in, float dt) {
    auto axis = [](float value) { return std::abs(value) > .12f ? value : 0.0f; };
    const float approach = 1.f - std::exp(-36.f * dt);
    if (page_ == Page::Bind) {
        if ((in.pressed & PadMap::touch) || now_ >= deadline_) {
            Back();
            Notify("Mapping unchanged");
            return;
        }
        if (!(in.held & 0xffff)) armed_ = true;
        if (armed_) {
            for (int i = 0; i < 16; ++i)
                if (in.Tap(i)) {
                    const bool changed = cfg_.buttons.Assign(i, binding_);
                    dirty_ |= changed;
                    Back();
                    sound_ = MenuSound::Confirm;
                    Notify(std::string(Translate(cfg_.interface_language, PadMap::physical[i])) +
                           "  /  " + Translate(cfg_.interface_language, PadMap::actions[binding_]));
                    break;
                }
        }
        return;
    }
    if (page_ == Page::Test) {
        physical_ = in;
        if (in.Tap(9)) armed_ = true;
        if (armed_ && !in.Down(9)) {
            armed_ = false;
            Back();
            ResetPose();
            return;
        }
    } else if (in.Tap(1)) {
        Back();
        return;
    } else if (in.Tap(4) || in.Tap(5)) {
        view_.model = browse::Step(view_.model, in.Tap(5) ? 1 : -1, 3);
        joint_ = joint_count_ = 0;
        ResetPose();
        return;
    } else if (in.Tap(3)) {
        studio_return_ = page_;
        GoTo(Page::Test);
        physical_ = {};
        armed_ = false;
        ResetPose();
        return;
    } else if (page_ == Page::Mapping) {
        binding_ = browse::Move(binding_, in.X(), in.Y(), 16, 2);
        if (in.Tap(2)) {
            cfg_.buttons = PadMap{};
            dirty_ = true;
            sound_ = MenuSound::Confirm;
            Notify("Default buttons restored");
        }
        if (in.Tap(0)) {
            GoTo(Page::Bind);
            armed_ = false;
            deadline_ = now_ + 10;
        }
        if (in.Tap(6) || in.Tap(7)) {
            sound_ = MenuSound::Adjust;
            auto old = cfg_.buttons.Source(binding_);
            dirty_ |= cfg_.buttons.Assign(browse::Step(old, in.Tap(7) ? 1 : -1, 16), binding_);
        }
    } else {
        if (in.Tap(2)) {
            options_origin_ = 0;
            GoTo(Page::Mapping);
            ResetPose();
            return;
        }
        if (in.Tap(9)) {
            ResetPose();
            sound_ = MenuSound::Adjust;
        }
        if (page_ == Page::Studio) {
            if (in.X()) {
                cfg_.finishes[view_.model] = browse::Step(view_.finish, in.X(), 6 + int(Earned() >= 3) + int(Earned() >= 6));
                view_.finish = cfg_.finishes[view_.model];
                dirty_ = true;
            }
            if (in.Tap(0) || in.Y()) {
                GoTo(Page::Inspect);
                joint_ = 0;
                ResetPose();
            }
        } else if (joint_count_ && (in.X() || in.Y())) {
            joint_ = browse::Step(joint_, in.X() ? in.X() : in.Y(), joint_count_);
            ResetPose();
        }
        view_.yaw += axis(in.sticks[2]) * dt * 3.1f;
        view_.pitch = std::clamp(view_.pitch + axis(in.sticks[3]) * dt * 2.5f, -1.45f, 1.45f);
        view_.zoom = std::clamp(view_.zoom + (in.triggers[1] - in.triggers[0]) * dt * 1.2f, .62f, 2.f);
    }
    view_.by_joint = page_ == Page::Inspect;
    view_.highlight = view_.by_joint ? joint_ : -1;
    for (int i = 0; i < 32; ++i) {
        float desired = 0;
        if (page_ == Page::Test) {
            if (i < 16) {
                const int source = view_.model ? static_cast<int>(cfg_.buttons.Source(i)) : i;
                if (source == 6 || source == 7) desired = in.triggers[source - 6];
                else if (source < 16)
                    desired = in.Down(source) || (view_.model && source == 8 && (in.held & PadMap::touch));
            }
            if (i == 17 && !view_.model) desired = (in.held & PadMap::touch) != 0;
        } else if (view_.by_joint && i == joint_) desired = in.Down(0);
        view_.pressure[i] += (desired - view_.pressure[i]) * approach;
    }
    for (int i = 0; i < 4; ++i) {
        const float desired = page_ == Page::Test ? in.sticks[i] : 0;
        view_.sticks[i] += (desired - view_.sticks[i]) * approach;
    }
}

MenuAction Menu::Step(const MenuInput& in, float now) {
    // Only actual focus changes make navigation sounds. Stick motion in the
    // controller viewer and blocked moves at the edge of a grid stay silent.
    const auto focus = [&] {
        return std::tuple{focus_, header_, action_, row_, candidate_, joint_, binding_,
                          view_.finish, draft_.size(), caps_, cfg_.sort_mode};
    };
    const auto previous = focus();
    const auto model = view_.model;
    const int tab = tab_, index = index_;
    sound_ = MenuSound::None;
    const auto result = HandleInput(in, now);
    if (!cfg_.NeedsDownloadNotice()) notice_drawn_ = false;
    if (result != MenuAction::None) sound_ = MenuSound::Confirm;
    if (sound_ == MenuSound::None) {
        if (tab != tab_ || model != view_.model) sound_ = MenuSound::Tab;
        else if (index != index_)
            sound_ = (in.X() < 0 || in.Y() < 0) ? MenuSound::TileLeft : MenuSound::TileRight;
        else if (previous != focus()) sound_ = MenuSound::Move;
    }
    return result;
}

MenuAction Menu::HandleInput(const MenuInput& in, float now) {
    const float dt = std::clamp(now - now_, 0.f, .08f);
    now_ = now;
    UpdateClock();
    const bool active = in.held || in.pressed || in.directions ||
        std::any_of(std::begin(in.sticks), std::end(in.sticks), [](float v) { return std::abs(v) > .25f; }) ||
        in.triggers[0] > .22f || in.triggers[1] > .22f;
    if (active) {
        motion_.activity = now;
        motion_.intro = -100;
    }
    if (cfg_.NeedsDownloadNotice()) {
        // A button that opened this profile cannot also dismiss an unseen notice.
        if (!notice_drawn_) return MenuAction::None;
        if (in.Tap(1)) {
            if (!Players::SetOffline(cfg_, true)) {
                // Keep this session offline even if the preference cannot be saved.
                cfg_.offline = true;
                Notify("Couldn't save settings");
            }
            sound_ = MenuSound::Back;
        } else if (in.Tap(0)) {
            cfg_.downloads_explained = true;
            dirty_ = true;
            sound_ = MenuSound::Confirm;
        } else if (in.Tap(4) || in.Tap(5)) {
            cfg_.interface_language = browse::Step(int(SafeInterface(cfg_.interface_language)),
                                                    in.Tap(5) ? 1 : -1, kInterfaceCount);
            for (auto& item : library_.Entries()) item.SelectLanguage(cfg_.CatalogLanguage());
            RefreshTitles();
            dirty_ = true;
            sound_ = MenuSound::Tab;
        }
        return MenuAction::None;
    }
    if (Busy()) {
        if (jobs_.Current() == MenuJobs::Action::ClearArtwork) {
            MenuJobs::Reply reply;
            if (!jobs_.Poll(reply)) return MenuAction::None;
            return reply.result == SaveStore::Result::Ok ? MenuAction::ArtCleared : MenuAction::ArtClearFailed;
        }
        CompleteJob();
        if (Busy() && in.Tap(1) && jobs_.Current() == MenuJobs::Action::Image) {
            jobs_.CancelImage();
            cancel_image_ = true;
        }
        return MenuAction::None;
    }
    if (launching_) {
        if (in.Tap(1)) CancelLaunch();
        return MenuAction::None;
    }
    if (page_ == Page::ClearArtwork) {
        if (in.Tap(1)) GoTo(Page::Display, 7);
        else if (in.Tap(3)) return MenuAction::ClearArtwork;
        return MenuAction::None;
    }
    if (page_ == Page::Art) {
        if ((idle_ && active) || in.Tap(1) || in.Tap(6)) {
            motion_.wake = now;
            page_ = Page::Browse;
            artwork_key_.clear();
            if (!idle_) sound_ = MenuSound::Back;
            idle_ = false;
        } else if (idle_ && now >= slide_at_ && !images_.Pending()) NextArt(1);
        else if (!idle_ && (in.X() || in.Tap(4) || in.Tap(5))) NextArt(in.X() ? in.X() : in.Tap(4) ? -1 : 1);
        return MenuAction::None;
    }
    if (page_ == Page::Diary) {
        if (in.Tap(2)) {
            memories_.date = diary_date_;
            memories_.annual = false;
            BuildMemories();
            GoTo(Page::Memories);
            return MenuAction::None;
        }
        UpdateDiary(in);
        return MenuAction::None;
    }
    if (InStudio()) {
        UpdateStudio(in, dt);
        return MenuAction::None;
    }
    if (page_ == Page::Search || page_ == Page::Rename || page_ == Page::NewName) return UpdateKeyboard(in);
    if (page_ == Page::Options) return DetailsInput(in);
    if (page_ >= Page::Shelves && page_ < Page::Studio) return ExtraInput(in);
    const int dx = in.X(), dy = in.Y();
    if (page_ != Page::Browse) {
        if (in.Tap(1)) Back();
        else if (page_ == Page::About && in.Tap(2)) GoTo(Page::Licenses);
        else if (page_ == Page::Language) {
            if (in.Tap(0)) return Confirm();
            row_ = browse::Move(row_, dx, dy, kInterfaceCount, 4);
        } else if (page_ == Page::Profile) {
            const int shift = int(in.Tap(5)) - int(in.Tap(4));
            const int group = candidate_ / kAvatarsPerGroup;
            if (in.Tap(3)) OpenPlayers(false);
            else if (in.Tap(7)) {
                reward_from_diary_ = false;
                reward_ = int(cfg_.collectible);
                GoTo(Page::Rewards);
            }
            else if (in.Tap(2)) GoTo(Page::Rename);
            else if (in.Tap(0)) return Confirm();
            else if (shift) {
                const unsigned first = browse::Step(group, shift, AvatarTabs()) * kAvatarsPerGroup;
                candidate_ = first + (first == kFriendsFirst ? friend_cell_ : avatar_cell_);
                sound_ = MenuSound::Tab;
            } else {
                const bool friends = FriendAvatar(candidate_);
                auto& cell = friends ? friend_cell_ : avatar_cell_;
                const int count = friends ? kFriendsList.size() : kAvatarsPerGroup;
                cell = browse::Move(cell, dx, dy, count, kAvatarColumns);
                candidate_ = group * kAvatarsPerGroup + cell;
            }
        } else {
            if (dy && RowCount()) row_ = browse::Step(row_, dy, RowCount());
            if (dx) ChangeOption(dx);
            if (in.Tap(0)) return Confirm();
        }
        return MenuAction::None;
    }
    if (in.Tap(10) && !library_.Entries().empty()) {
        OpenShelves(false);
        return MenuAction::None;
    }
    if (in.Tap(9)) {
        GoTo(Page::Settings);
        return MenuAction::None;
    }
    if (in.Tap(7)) {
        diary_date_ = today_;
        diary_page_ = 0;
        GoTo(Page::Diary);
        return MenuAction::None;
    }
    if (in.Tap(6) && Selected() && cfg_.background_art) {
        OpenArt(false);
        return MenuAction::None;
    }
    if (now - motion_.activity >= 60 && cfg_.background_art && Selected() &&
        artwork_progress_.stage == ArtStage::Idle) {
        OpenArt(true);
        return MenuAction::None;
    }
    if (in.pressed & PadMap::touch) {
        settings_origin_ = 0;
        GoTo(Page::About);
        return MenuAction::None;
    }
    if (in.Tap(4) || in.Tap(5)) {
        ChangeTab(browse::Step(tab_, in.Tap(5) ? 1 : -1, 3));
        return MenuAction::None;
    }
    if (in.Tap(1)) {
        if (focus_ || !query_.empty() || tab_) sound_ = MenuSound::Back;
        if (focus_) focus_ = 0;
        else if (!query_.empty()) {
            query_.clear();
            Filter();
        } else if (tab_ == 1 && shelf_ != ShelfKind::All) ApplyShelf(ShelfKind::All);
        else if (tab_) {
            ChangeTab(0);
        }
        return MenuAction::None;
    }
    if (in.Tap(2)) {
        if (Selected()) GoTo(Page::Options);
        else return MenuAction::Refresh;
    } else if (in.Tap(3) && library_.Entries().empty()) {
        settings_origin_ = 0;
        GoTo(Page::Language);
    } else if (in.Tap(3)) ToggleStar();
    else if (in.Tap(0)) return Confirm();
    else if (focus_ == 2) {
        header_ = browse::Step(header_, dx, 4);
        if (dy > 0) focus_ = order_.empty() ? 0 : 1;
    } else if (focus_ == 1) {
        if (tab_ == 0) action_ = browse::Step(action_, dx, 3);
        else if (dx) Sort(browse::Step(static_cast<int>(cfg_.sort_mode), dx, 4));
        if (dy) focus_ = dy < 0 ? 2 : 0;
    } else if (dy < 0 && (tab_ == 0 || index_ < kColumns)) {
        focus_ = order_.empty() ? 2 : 1;
        action_ = 0;
    } else if (!order_.empty() && (dx || dy)) {
        const int n = static_cast<int>(order_.size());
        const int prev = index_;
        index_ = tab_ == 0 ? browse::Step(index_, dx, n) : browse::Move(index_, dx, dy, n, kColumns);
        if (index_ != prev) {
            direction_ = dx ? dx : dy;
            // Repeated D-pad input arrives every 120 ms. Keep one coherent scene
            // visible until the user pauses, but advance the focus immediately.
            defer_until_ = (now_ - motion_.change < .15f) ? now_ + .155f : now_;
            motion_.change = now_;
        }
        if (tab_ == 0) {
            first_ = browse::FirstVisible(index_, first_, n, kVisible);
        } else {
            first_ =
                browse::FirstVisible(index_ / kColumns, first_ / kColumns, (n + kColumns - 1) / kColumns, 2) *
                kColumns;
        }
    }
    return MenuAction::None;
}

void Menu::SetClock(std::time_t wall) {
    fixed_time_ = true;
    if (localtime_r(&wall, &local_)) today_ = DiaryDate::Local(wall);
    CheckChristmas();
}

void Menu::UpdateClock() {
    if (fixed_time_ || now_ < next_clock_) return;
    SetClock(std::time(nullptr));
    fixed_time_ = false;
    next_clock_ = now_ + 1.f;
}

void Menu::ChangeTab(int tab) {
    std::string keep = Selected() ? Selected()->id_key : cfg_.last_played;
    tab_ = tab;
    focus_ = index_ = 0;
    query_.clear();
    Filter(keep);
    motion_.tab = now_;
    defer_until_ = now_;
}

const TitleEntry* Menu::ArtworkTarget() const {
    if (page_ == Page::Art && art_index_ < order_.size())
        return &library_.Entries()[order_[art_index_]];
    return Selected();
}

bool Menu::HasArt(const TitleEntry& t) const {
    return cfg_.background_art && (t.embedded.background || !t.background_path.empty() ||
            t.cover_tex_id >= 0 || !t.cover_bytes.empty() || !t.cover_path.empty());
}

void Menu::OpenArt(bool idle) {
    art_index_ = static_cast<size_t>(index_);
    bool found = false;
    for (size_t i = 0; i < order_.size(); ++i) {
        if (HasArt(library_.Entries()[order_[art_index_]])) { found = true; break; }
        art_index_ = (art_index_ + 1) % order_.size();
    }
    if (!found) {
        motion_.activity = now_;
        if (!idle) { Notify("No artwork available"); sound_ = MenuSound::Notice; }
        return;
    }
    idle_ = idle;
    motion_.art = now_;
    defer_until_ = now_;
    slide_at_ = now_ + 9.f;
    GoTo(Page::Art);
    if (idle) sound_ = MenuSound::None;
}

void Menu::NextArt(int step) {
    slide_at_ = now_ + 9.f;
    if (order_.empty()) { page_ = Page::Browse; idle_ = false; return; }
    for (int i = static_cast<int>(art_index_), n = 0; n < static_cast<int>(order_.size()); ++n) {
        i = browse::Step(i, step, static_cast<int>(order_.size()));
        if (static_cast<size_t>(i) == art_index_) break;
        if (!HasArt(library_.Entries()[order_[i]])) continue;
        art_index_ = static_cast<size_t>(i);
        direction_ = step;
        if (!idle_) sound_ = step > 0 ? MenuSound::TileRight : MenuSound::TileLeft;
        break;
    }
}

void Menu::UpdateDiary(const MenuInput& in) {
    if (in.Tap(1)) { Back(); return; }
    const int shift = int(in.Tap(5)) - int(in.Tap(4));
    const int days = in.X() + in.Y() * 7;
    const auto next = in.Tap(0) ? today_ : diary_date_.Move(days, shift);
    if (next != diary_date_) {
        diary_date_ = next;
        diary_page_ = 0;
        ResolveDiaryPage();
        sound_ = shift ? MenuSound::Tab : MenuSound::Move;
    } else if (in.Tap(6) || in.Tap(7)) {
        const int pages = static_cast<int>((diary_.On(diary_date_).size() + 3) / 4);
        if (pages > 1) {
            diary_page_ = browse::Step(static_cast<int>(diary_page_), in.Tap(7) ? 1 : -1, pages);
            ResolveDiaryPage();
            sound_ = MenuSound::Move;
        }
    }
}

void Menu::ResolveDiaryPage() {
    diary_entries_.fill(-1);
    const auto& entries = diary_.On(diary_date_);
    const size_t begin = diary_page_ * diary_entries_.size();
    const auto& games = library_.Entries();
    for (size_t i = begin; i < std::min(entries.size(), begin + diary_entries_.size()); ++i) {
        const auto found = std::find_if(games.begin(), games.end(), [&](const TitleEntry& entry) {
            return PlayDiary::Key(entry.program_id, entry.id_key) == entries[i].key;
        });
        if (found != games.end()) diary_entries_[i - begin] = static_cast<int>(found - games.begin());
    }
}

bool Menu::StartLaunch(float now) {
    if (cfg_.NeedsDownloadNotice() || Busy() || !Selected() || !Selected()->ready_to_launch ||
        page_ != Page::Browse) return false;
    events_.Stop();
    launching_ = true;
    motion_.launch = now;
    motion_.intro = -100;
    toast_until_ = 0;
    return true;
}

void Menu::CancelLaunch() {
    launching_ = false;
    sound_ = MenuSound::Back;
}

HomeImages::Pair Menu::LaunchImages() const {
    if (!Selected() || artwork_key_ != Selected()->id_key || images_.Pending()) return {};
    return {logo_, background_};
}

void Menu::QueueImages() {
    const auto* selected = ArtworkTarget();
    if (!selected || artwork_key_ == selected->id_key) return;
    artwork_key_ = selected->id_key;
    const int count = static_cast<int>(order_.size());
    const int end = std::min(count, first_ + (tab_ ? kColumns * 2 : kVisible));
    static_assert(UiRenderer::kArtWindow >= kVisible + 4 && UiRenderer::kArtWindow >= kColumns * 2);
    std::array<const TitleEntry*, UiRenderer::kArtPairs> near{};
    size_t size = 0;
    auto add = [&](int i) {
        const auto& entry = library_.Entries()[order_[browse::Step(i, 0, count)]];
        if (&entry == selected || std::find(near.begin(), near.end(), &entry) != near.end()) return;
        if (size < near.size()) near[size++] = &entry;
    };
    // Read the next move in either direction first, including wraparound.
    if (page_ == Page::Art) {
        add(static_cast<int>(art_index_) + 1);
        add(static_cast<int>(art_index_) - 1);
        add(index_);
    }
    if (!tab_) {
        for (int distance : {1, 2}) {
            add(index_ + distance);
            add(index_ - distance);
        }
    }
    for (int i = first_; i < end; ++i) add(i);
    if (!tab_) {
        for (int i = 0; i < 2; ++i) {
            add(end + i);
            add(first_ - i - 1);
        }
    }
    // Keep moving in the same direction once the shelf and both edges are
    // covered. Fill spare positions even when the entire library fits.
    const int center = page_ == Page::Art ? static_cast<int>(art_index_) : index_;
    for (int distance = 1; distance < count && size < near.size() && size + 1 < order_.size(); ++distance) {
        add(center + distance * direction_);
        // Reserve one in three read-ahead choices for a direction change.
        if (distance % 2 == 0) add(center - (distance / 2) * direction_);
    }
    images_.Select(*selected, cfg_, logo_, background_, {near.data(), size});
}

bool Menu::ArtworkReady() const {
    const auto* entry = Selected();
    if (!entry || tab_ != 0) return true;
    if (images_.Pending() || artwork_key_ != entry->id_key) return false;
    const bool logo = cfg_.show_logos && (entry->embedded.logo || !entry->Logo().empty());
    const bool bg = cfg_.background_art && (entry->embedded.background || !entry->Background().empty());
    const auto pair = images_.Card(*entry);
    return (!logo || logo_ >= 0) && (!bg || background_ >= 0) &&
           logo_ == pair.logo && background_ == pair.background;
}

void Menu::CheckChristmas() {
    if (!cfg_.profile_ready || cfg_.christmas_gift || !christmas_ready_ || !calendar_.Christmas(today_)) return;
    cfg_.christmas_gift = true;
    dirty_ = true;
    if (page_ == Page::Browse && now_ >= toast_until_) Notify(Words(cfg_.interface_language).christmas_gift);
}

void Menu::ApplyEvents(UiRenderer& ren, const EventPack& pack) {
    for (size_t i = 0; i < pack.portraits.size(); ++i)
        if (pack.portraits[i].w)
            friend_ready_[i] = ren.UploadEvent(UiRenderer::kFriends + int(i), pack.portraits[i]);
    if (pack.christmas.w) {
        christmas_ready_ = ren.UploadEvent(UiRenderer::kChristmas, pack.christmas);
        if (christmas_ready_) calendar_ = pack.calendar;
    }
    CheckChristmas();
}

void Menu::BeginArtworkClear(ArtworkService& artwork) {
    if (page_ != Page::ClearArtwork || Busy()) return;
    artwork.Stop();
    images_.Stop();
    artwork_progress_ = {};
    StartJob(MenuJobs::Action::ClearArtwork);
    artwork_paused_ = Busy();
}

void Menu::UpdateDownloads(UiRenderer& ren, ArtworkService& artwork) {
    if (Launching() || !cfg_.profile_ready || cfg_.NeedsDownloadNotice()) return;
    UpdateEvents(ren);
    if (artwork_paused_) return;
    const bool updated = artwork.Update(library_, cfg_, ArtworkTarget(), page_ == Page::Language);
    UpdateArtwork(updated, artwork.Progress());
}

void Menu::UpdateEvents(UiRenderer& ren) {
    if (cfg_.NeedsDownloadNotice() || !cfg_.profile_ready) return;
    if (auto pack = events_.Update(cfg_, now_)) ApplyEvents(ren, *pack);
}

void Menu::LoadImages(UiRenderer& ren) {
    font_dirty_ = true;
    QueueImages();
    glyphs_ = ren.LoadAsset("glyphs.png");
    rewards_ = ren.LoadAsset("rewards.png");
    for (size_t i = 0; i < kAvatarGroups.size(); ++i)
        avatars_[i] = ren.LoadAsset(kAvatarGroups[i].sheet);
    qr_ = ren.LoadAsset("mihawk.png");
    flags_ = ren.LoadAsset("flags.png");
    if (auto pack = events_.Load(cfg_.data_root)) ApplyEvents(ren, *pack);
    VisibleImages(ren);
}

void Menu::ReleaseImages(UiRenderer& ren, int32_t keep_cover, int wheel, int background) {
    events_.Stop();
    calendar_ = {};
    friend_ready_.fill(false);
    christmas_ready_ = false;
    images_.Stop();
    scene_ = outgoing_ = {};
    ren.ClearDynamicTextures(keep_cover, wheel, background);
    for (auto& entry : library_.Entries())
        if (entry.cover_tex_id != keep_cover) entry.cover_tex_id = -1;
    avatars_.fill(-1);
    logo_ = background_ = glyphs_ = qr_ = flags_ = rewards_ = -1;
    artwork_key_.clear();
}

void Menu::VisibleImages(UiRenderer& ren) {
    const int count = static_cast<int>(order_.size());
    const int end = std::min(count, first_ + (tab_ ? kColumns * 2 : kVisible));
    auto& all = library_.Entries();
    // Keep just the visible pages hot. Recycle the gallery before it can fill the descriptor pool.
    // Reserve the static interface textures, two grid rows and one diary page.
    constexpr int kStaticTextures = 4 + kAvatarGroups.size();
    constexpr int kCoverLimit = UiRenderer::kFriends - UiRenderer::kFirstDynamic - kStaticTextures - kColumns * 2 - 4;
    if (all.size() > kCoverLimit &&
        std::count_if(all.begin(), all.end(), [](const auto& t) { return t.cover_tex_id >= 0; }) > kCoverLimit) {
        ren.ClearCovers();
        for (auto& entry : all) entry.cover_tex_id = -1;
    }
    auto load = [&](TitleEntry& entry) {
        if (entry.cover_tex_id != -1) return;
        if (!entry.cover_path.empty()) entry.cover_tex_id = ren.LoadImageTexture(entry.cover_path.c_str());
        if (entry.cover_tex_id < 0 && !entry.cover_bytes.empty())
            entry.cover_tex_id = ren.LoadImageFromMemory(entry.cover_bytes.data(), entry.cover_bytes.size(),
                                                         ("cover:" + entry.id_key).c_str());
        if (entry.cover_tex_id < 0) entry.cover_tex_id = -2;
    };
    if (page_ == Page::Art && art_index_ < order_.size()) load(all[order_[art_index_]]);
    if (page_ == Page::Diary)
        for (const int id : diary_entries_) if (id >= 0) load(all[id]);
    for (int i = first_; i < end; ++i) load(all[order_[i]]);
    if (Dissolve() >= 1) outgoing_ = {};
    images_.Protect(scene_.pair, outgoing_.pair);
    QueueImages();
    images_.Pump(ren, logo_, background_);
    RefreshScene();
}

float Menu::Dissolve() const {
    const float span = idle_ ? 1.36f : page_ == Page::Art ? .36f : .21f;
    return outgoing_.key.empty() ? 1.f : Smooth((now_ - dissolve_) / span);
}

void Menu::RefreshScene() {
    const auto* t = ArtworkTarget();
    if (!t) { scene_ = outgoing_ = {}; return; }
    if (images_.Pending() || artwork_key_ != t->id_key) return;
    const auto pair = HomeImages::Pair{logo_, background_};
    if (scene_.key == t->id_key && scene_.pair.logo == logo_ && scene_.pair.background == background_) return;
    const bool skip = launching_ || page_ == Page::Diary || (tab_ != 0 && page_ != Page::Art);
    if (!skip && !scene_.key.empty() && (now_ < defer_until_ || Dissolve() < 1)) return;
    outgoing_ = skip ? Scene{} : std::move(scene_);
    scene_ = {t->id_key, pair};
    dissolve_ = now_;
}
} // namespace mariachii::ui
