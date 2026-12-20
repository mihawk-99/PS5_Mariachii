#include "ui/menu.h"
#include "ui/artwork.h"
#include "ui/library_model.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <set>

namespace mariachii::ui {
namespace {
using Action = MenuJobs::Action;
using Result = SaveStore::Result;
constexpr auto none = MenuAction::None;
}

void Menu::LoadDiary() {
    if (!cfg_.profile_ready) return;
    if (!diary_.Load(cfg_.DiaryPath().c_str())) {
        platform::Log("ui_diary: history unavailable, existing file preserved");
        Notify("Couldn't save play diary");
    }
    if (shelf_ != ShelfKind::All) Filter();
}

void Menu::ResetProfile() {
    shelf_ = ShelfKind::All;
    filter_name_.clear();
    query_.clear();
    draft_.clear();
    saves_ = {};
    memories_ = {};
    settings_origin_ = options_origin_ = 0;
    header_ = 2;
    focus_ = index_ = first_ = 0;
    tab_ = library_.Entries().empty() ? 0 : int(cfg_.start_page);
    dirty_ = false;
    notice_drawn_ = false;
    artwork_paused_ = false;
    Reload();
    LoadDiary();
    ResetPose();
    Notify(cfg_.player);
}

void Menu::Explain(const LaunchProblem& problem) {
    if (problem.issue == LibraryIssue::None || !cfg_.profile_ready) return;
    auto& titles = library_.Entries();
    const auto it = std::find_if(titles.begin(), titles.end(), [&](const TitleEntry& e) {
        return !problem.source.empty() && (e.exefs_dir == problem.source || e.source_path == problem.source);
    });
    if (it == titles.end()) return;
    it->ready_to_launch = false;
    it->issue = problem.issue;
    tab_ = 0;
    query_.clear();
    Filter(it->id_key);
    GoTo(Page::Options);
}

void Menu::MarkMissing() {
    if (!Selected()) return;
    auto& t = library_.Entries()[order_[index_]];
    t.ready_to_launch = false;
    t.issue = LibraryIssue::Missing;
    GoTo(Page::Options);
}

PlayDiary::Activity Menu::History(const TitleEntry& entry) const {
    return diary_.History(PlayDiary::Key(entry.program_id, entry.id_key));
}

bool Menu::InShelf(const TitleEntry& t) const {
    switch (shelf_) {
        case ShelfKind::All: return true;
        case ShelfKind::Recent: return History(t).seconds || cfg_.Rank(t.Identity()) < cfg_.recent.size();
        case ShelfKind::Most: return History(t).seconds > 0;
        case ShelfKind::Never: return !History(t).seconds && cfg_.Rank(t.Identity()) == cfg_.recent.size();
        case ShelfKind::Genre:
            for (const auto& genre : Genres(t.details.genre))
                if (genre == filter_name_) return true;
            return false;
        case ShelfKind::Custom:
            for (const auto& shelf : cfg_.collections)
                if (shelf.name == filter_name_) return shelf.Contains(t.Identity());
            return false;
    }
    return false;
}

std::string Menu::ShelfName() const {
    const auto& w = Words(cfg_.interface_language);
    switch (shelf_) {
        case ShelfKind::All: return w.every_game;
        case ShelfKind::Recent: return w.recent;
        case ShelfKind::Most: return w.most_played;
        case ShelfKind::Never: return w.never_played;
        default: return filter_name_;
    }
}

void Menu::OpenShelves(bool from_game) {
    custom_shelves_ = from_game || (tab_ == 1 && shelf_ == ShelfKind::Custom);
    shelf_from_game_ = from_game;
    std::set<std::string> genres;
    for (const auto& t : library_.Entries())
        for (auto& genre : Genres(t.details.genre)) genres.insert(std::move(genre));
    genres_.assign(genres.begin(), genres.end());
    GoTo(Page::Shelves);
    if (!from_game && tab_ == 1) {
        if (custom_shelves_) {
            for (size_t i = 0; i < cfg_.collections.size(); ++i)
                if (cfg_.collections[i].name == filter_name_) row_ = int(i);
        } else if (shelf_ == ShelfKind::Genre) {
            const auto it = std::find(genres_.begin(), genres_.end(), filter_name_);
            if (it != genres_.end()) row_ = 4 + int(it - genres_.begin());
        } else row_ = int(shelf_);
    }
}

void Menu::ApplyShelf(ShelfKind kind, const std::string& name) {
    shelf_ = kind;
    filter_name_ = name;
    focus_ = index_ = first_ = 0;
    tab_ = 1;
    query_.clear();
    Filter();
    motion_.tab = now_;
    defer_until_ = now_;
    GoTo(Page::Browse);
    sound_ = MenuSound::Confirm;
}

void Menu::OpenName(TextPurpose purpose, const std::string& initial) {
    name_for_ = purpose;
    draft_ = initial;
    caps_ = true;
    edit_row_ = row_;
    GoTo(Page::NewName);
}

MenuAction Menu::EnterName() {
    auto& w = Words(cfg_.interface_language);
    const auto begin = draft_.find_first_not_of(' ');
    if (begin == std::string::npos) { Notify(w.enter_name); return none; }
    auto name = draft_.substr(begin, draft_.find_last_not_of(' ') - begin + 1);
    if (name_for_ == TextPurpose::Player) {
        if (free_player_) return ChangePlayer(free_player_, name);
        Notify(w.profile_error);
        return none;
    }
    if (name_for_ == TextPurpose::Backup) {
        GoTo(Page::Saves);
        StartJob(Action::Backup, name);
        return none;
    }
    if (name_for_ == TextPurpose::RenameShelf) {
        auto& target = cfg_.collections[edit_row_];
        for (const auto& item : cfg_.collections) {
            if (&item != &target && item.name == name) { Notify(w.different_name); return none; }
        }
        if (shelf_ == ShelfKind::Custom && filter_name_ == target.name) filter_name_ = name;
        target.name = name;
    } else {
        if (!cfg_.AddCollection(name)) { Notify(w.different_name); return none; }
        if (shelf_from_game_ && Selected()) cfg_.collections.back().Toggle(Selected()->Identity());
    }
    dirty_ = true;
    GoTo(Page::Shelves, edit_row_);
    sound_ = MenuSound::Confirm;
    Notify(w.saved);
    return none;
}

MenuAction Menu::ShelvesInput(const MenuInput& in) {
    if (in.Tap(4) || in.Tap(5) || in.X()) {
        custom_shelves_ = !custom_shelves_;
        row_ = 0;
        sound_ = MenuSound::Tab;
    }
    if (!custom_shelves_) {
        if (in.Tap(0)) {
            if (row_ < 4) ApplyShelf(ShelfKind(row_));
            else ApplyShelf(ShelfKind::Genre, genres_[row_ - 4]);
        }
        return none;
    }
    if (row_ >= int(cfg_.collections.size())) {
        if (in.Tap(0) && cfg_.collections.size() < MariachiiConfig::kMaxCollections) OpenName(TextPurpose::Shelf);
        return none;
    }
    auto& shelf = cfg_.collections[row_];
    if (in.Tap(2)) OpenName(TextPurpose::RenameShelf, shelf.name);
    else if (in.Tap(9)) {
        decision_row_ = row_;
        decision_ = Decision::RemoveShelf;
        GoTo(Page::Decision);
    } else if (in.Tap(shelf_from_game_ ? 0 : 3) && Selected()) {
        const auto id = Selected()->Identity();
        shelf.Toggle(id);
        sound_ = shelf.Contains(id) ? MenuSound::Favorite : MenuSound::Disable;
        dirty_ = true;
        if (tab_ == 1 && shelf_ == ShelfKind::Custom && filter_name_ == shelf.name) {
            Filter(id);
            if (shelf_from_game_) GoTo(Page::Browse);
        }
    } else if (in.Tap(shelf_from_game_ ? 3 : 0)) ApplyShelf(ShelfKind::Custom, shelf.name);
    return none;
}

MenuAction Menu::DetailsInput(const MenuInput& in) {
    if (!Selected() || in.Tap(1) || in.Tap(2)) { Back(); return none; }
    if (in.Tap(3)) {
        ToggleStar();
        if (tab_ == 2 || !Selected()) GoTo(Page::Browse);
        return none;
    }
    if (in.Tap(6) || in.Tap(7)) {
        description_page_ = browse::Step(description_page_, in.Tap(7) ? 1 : -1, description_pages_);
        sound_ = MenuSound::Adjust;
    }
    if (in.Y() || in.X()) row_ = browse::Step(row_, in.Y() ? in.Y() : in.X(), RowCount());
    if (!in.Tap(0)) return none;
    switch (row_) {
        case 0:
            if (!Selected()->ready_to_launch) return MenuAction::Refresh;
            GoTo(Page::Browse);
            focus_ = 0;
            return MenuAction::Play;
        case 1: OpenSaveTimeline(); break;
        case 2: OpenShelves(true); break;
        case 3: OpenArtwork(); break;
        case 4: controls_from_game_ = true; GoTo(Page::Controls); break;
        case 5: OpenGameLanguage(); break;
        case 6: GoTo(Page::Sort, int(cfg_.sort_mode)); break;
        case 7: return MenuAction::Refresh;
    }
    return none;
}

void Menu::OpenGameLanguage() {
    if (!Selected()) return;
    // An unknown language list offers every language. The guest falls back to its own order.
    const uint32_t supported = Selected()->languages;
    language_rows_ = {-1};
    for (int slot = 0; slot < int(MariachiiConfig::kGameLanguageSlots); ++slot)
        if (!supported || (supported >> slot) & 1u) language_rows_.push_back(slot);
    const auto chosen = std::find(language_rows_.begin(), language_rows_.end(),
                                  cfg_.LanguageFor(Selected()->Identity()));
    GoTo(Page::GameLanguage, chosen == language_rows_.end() ? 0 : int(chosen - language_rows_.begin()));
}

void Menu::OpenPlayers(bool from_settings) {
    players_from_settings_ = from_settings;
    players_ = Players::List(cfg_);
    free_player_ = Players::FreeSlot(cfg_);
    GoTo(Page::Players);
    for (size_t i = 0; i < players_.size(); ++i)
        if (players_[i].slot == cfg_.profile) row_ = int(i);
}

MenuAction Menu::ChangePlayer(unsigned slot, const std::string& name) {
    if (cfg_.profile_ready && slot == cfg_.profile) { Back(); return none; }
    if ((diary_.Changed() && !diary_.Save(cfg_.DiaryPath().c_str())) || !Players::Switch(cfg_, slot, name)) {
        Notify(Words(cfg_.interface_language).profile_error);
        return none;
    }
    return MenuAction::PlayerChanged;
}

void Menu::OpenSaveTimeline() {
    if (!Selected() || (!Selected()->program_id && Selected()->format_tag != "NUP")) {
        Notify(Words(cfg_.interface_language).copy_failed);
        return;
    }
    saves_ = {};
    save_program_ = 0;
    GoTo(Page::Saves);
    StartJob(Action::Inspect);
}

void Menu::StartJob(Action action, const std::string& text) {
    MenuJobs::Work work;
    work.action = action;
    work.input = text;
    work.program = save_program_;
    if (action == Action::Inspect && !work.program && Selected()) {
        if (Selected()->format_tag == "NUP") work.archive = Selected()->exefs_dir;
        else work.program = Selected()->save_program ? Selected()->save_program : Selected()->program_id;
    }
    work.profile = cfg_.ProfileRoot();
    work.mounts = mounts_;
    work.directory = cfg_.data_root + "/artwork";
    work.download = cfg_.CanDownloadArt() && !artwork_paused_;
    work.snapshot = restore_;
    if (!jobs_.Start(std::move(work))) Notify(Words(cfg_.interface_language).storage_error);
}

void Menu::CompleteJob() {
    MenuJobs::Reply reply;
    if (!jobs_.Poll(reply)) return;
    const auto& w = Words(cfg_.interface_language);
    if (reply.action == Action::Image) {
        if (cancel_image_) { cancel_image_ = false; return; }
        if (reply.image.empty()) {
            Notify(cfg_.offline || !cfg_.download_artwork ? w.online_required : w.missing_art);
            return;
        }
        (preview_is_logo_ ? choice_.logo : choice_.background) = image_name_;
        (preview_is_logo_ ? preview_logo_ : preview_background_) = std::move(reply.image);
        PreviewImages();
        return;
    }
    if (reply.action != Action::Card) {
        if (!reply.program) {
            GoTo(Page::Options, 1);
            Notify(w.copy_failed);
            return;
        }
        save_program_ = reply.program;
        saves_ = std::move(reply.timeline);
        row_ = std::clamp(row_, 0, std::max(0, RowCount() - 1));
    }
    if (reply.result == Result::NoUsb) Notify(w.usb_needed);
    else if (reply.result == Result::Invalid) Notify(w.invalid_copy);
    else if (reply.result == Result::Empty) Notify(w.no_save);
    else if (reply.result == Result::IoError) Notify(w.storage_error);
    else {
        if (reply.action == Action::Backup) Notify(w.save_ok);
        if (reply.action == Action::Recycle) Notify(w.recycle_ok);
        if (reply.action == Action::Restore) Notify(w.restore_ok);
        if (reply.action == Action::Export || reply.action == Action::Card) Notify(w.export_ok);
    }
}

void Menu::HandleSaves(const MenuInput& in) {
    const auto& w = Words(cfg_.interface_language);
    if (in.Tap(2)) { StartJob(Action::Inspect); return; }
    if (!in.Tap(0)) return;
    if (row_ < 3 && !saves_.files) { Notify(w.no_save); return; }
    if (!row_) OpenName(TextPurpose::Backup);
    else if (row_ == 1) StartJob(Action::Export);
    else {
        decision_row_ = row_;
        decision_ = row_ == 2 ? Decision::Recycle : Decision::Restore;
        if (row_ > 2) restore_ = saves_.copies[row_ - 3];
        GoTo(Page::Decision);
    }
}

void Menu::OpenArtwork() {
    if (!Selected()) return;
    choice_ = {Selected()->Identity(), {}, {}};
    if (const auto* saved = cfg_.Choice(choice_.key)) choice_ = *saved;
    preview_logo_ = Selected()->selected_logo;
    preview_background_ = Selected()->selected_background;
    GoTo(Page::Artwork);
}

void Menu::CycleArtwork(int step) {
    if (!Selected() || row_ > 1) return;
    const auto& names = row_ ? Selected()->logo_choices : Selected()->background_choices;
    if (names.empty()) { Notify(Words(cfg_.interface_language).art_missing); return; }
    const auto& current = row_ ? choice_.logo : choice_.background;
    const auto found = std::find(names.begin(), names.end(), current);
    const int index = found == names.end() ? 0 : int(found - names.begin()) + 1;
    const int next = browse::Step(index, step, 1 + int(names.size()));
    sound_ = MenuSound::Adjust;
    if (!next) {
        (row_ ? choice_.logo : choice_.background).clear();
        (row_ ? preview_logo_ : preview_background_).clear();
        PreviewImages();
    } else {
        preview_is_logo_ = row_ != 0;
        image_name_ = names[next - 1];
        StartJob(Action::Image, image_name_);
    }
}

void Menu::PreviewImages() {
    if (Selected() && Selected()->Identity() == choice_.key) {
        auto& entry = library_.Entries()[order_[index_]];
        entry.selected_logo = preview_logo_;
        entry.selected_background = preview_background_;
        artwork_key_.clear();
    }
}

void Menu::ApplyChoice(bool save) {
    if (save) {
        cfg_.ChooseArt(choice_);
        dirty_ = true;
    }
    if (Selected()) {
        auto& entry = library_.Entries()[order_[index_]];
        ArtworkService::ResolveChoice(entry, cfg_);
    }
    artwork_key_.clear();
}

void Menu::BuildMemories() {
    memories_.Build(diary_, library_, Words(cfg_.interface_language));
}

void Menu::ChooseTheme(unsigned theme) {
    cfg_.SetTheme(theme);
    dirty_ = true;
}

void Menu::HandleRewards(const MenuInput& in) {
    const auto earned = Earned();
    const auto& w = Words(cfg_.interface_language);
    if (!row_) {
        if (in.X()) reward_ = browse::Step(reward_, in.X(), 7);
        if (in.Tap(0)) {
            if (unsigned(reward_) > earned) { Notify(Duration(Memories::kGoals[reward_ - 1], w)); return; }
            cfg_.collectible = unsigned(reward_);
            dirty_ = true;
            sound_ = MenuSound::Confirm;
            Notify(w.avatar_updated);
        }
    } else if (in.X() || in.Tap(0)) {
        auto& value = row_ == 1 ? cfg_.frame : cfg_.hat;
        const auto max = row_ == 1 ? std::min(3u, earned) : std::min(4u, earned);
        if (!max) { Notify(Duration(Memories::kGoals.front(), w)); return; }
        value = browse::Step(int(value), in.X() ? in.X() : 1, int(max + 1));
        dirty_ = true;
        sound_ = MenuSound::Adjust;
    }
}

MenuAction Menu::ExtraInput(const MenuInput& in) {
    const auto& w = Words(cfg_.interface_language);
    if (in.Tap(1)) {
        if (page_ == Page::Themes) cfg_.SetTheme(old_theme_);
        Back();
        return none;
    }
    if (page_ == Page::Memories) {
        const int delta = in.X() + int(in.Tap(5)) - int(in.Tap(4));
        if (in.Tap(0)) memories_.annual = !memories_.annual;
        if (delta || in.Tap(0)) {
            auto date = memories_.date.Move(0, delta * (memories_.annual ? 12 : 1));
            if (date.Valid() && date.year <= today_.year && (memories_.annual ||
                date.year < today_.year || date.month <= today_.month)) memories_.date = date;
            if (!memories_.annual && memories_.date.Number() > today_.Number()) memories_.date = today_;
            BuildMemories();
            sound_ = MenuSound::Tab;
        } else if (in.Tap(2)) {
            if (memories_.data.seconds) StartJob(Action::Card, memories_.Card(cfg_));
            else Notify(w.no_activity);
        } else if (in.Tap(3)) {
            reward_from_diary_ = true;
            reward_ = int(cfg_.collectible);
            GoTo(Page::Rewards);
        }
        return none;
    }
    if (page_ == Page::Themes) {
        if (in.X() || in.Y()) {
            row_ = browse::Move(row_, in.X(), in.Y(), RowCount(), 4);
            cfg_.SetTheme(unsigned(row_));
        }
        if (in.Tap(0)) {
            ChooseTheme(unsigned(row_));
            Back();
            sound_ = MenuSound::Confirm;
        }
        return none;
    }
    if (in.Y()) row_ = browse::Step(row_, in.Y(), RowCount());
    if (page_ == Page::Shelves) return ShelvesInput(in);
    if (page_ == Page::Access) {
        if (in.Tap(0) || in.X()) ChangeOption(1);
    } else if (page_ == Page::Players) {
        if (in.Tap(0)) {
            if (row_ < int(players_.size())) return ChangePlayer(players_[row_].slot);
            if (free_player_) OpenName(TextPurpose::Player);
            else OpenPlayers(players_from_settings_);
        }
    } else if (page_ == Page::Rewards) HandleRewards(in);
    else if (page_ == Page::Saves) HandleSaves(in);
    else if (page_ == Page::Decision) {
        if (in.X()) row_ = 1 - row_;
        if (in.Tap(0)) {
            if (!row_) Back();
            else if (decision_ == Decision::RemoveShelf) {
                const auto& shelf = cfg_.collections[decision_row_];
                const bool active = shelf_ == ShelfKind::Custom && filter_name_ == shelf.name;
                cfg_.collections.erase(cfg_.collections.begin() + decision_row_);
                if (active) {
                    shelf_ = ShelfKind::All;
                    filter_name_.clear();
                    Filter();
                }
                dirty_ = true;
                GoTo(Page::Shelves, std::min(decision_row_, int(cfg_.collections.size())));
            } else {
                GoTo(Page::Saves);
                StartJob(decision_ == Decision::Restore ? Action::Restore : Action::Recycle);
            }
        }
    } else if (page_ == Page::Artwork) {
        if (!Selected()) { Back(); return none; }
        if (in.X()) CycleArtwork(in.X());
        if (in.Tap(0)) {
            if (row_ == 2) {
                if (cfg_.offline || !cfg_.download_artwork) { Notify(w.online_required); return none; }
                artwork_paused_ = false;
                Notify(w.loading_art);
                return MenuAction::RetryArt;
            }
            if (row_ == 3) choice_.logo = choice_.background = "";
            ApplyChoice(true);
            GoTo(Page::Options, 3);
            sound_ = MenuSound::Confirm;
            Notify(w.saved);
        }
    }
    return none;
}

} // namespace mariachii::ui
