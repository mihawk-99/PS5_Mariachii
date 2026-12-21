#pragma once

#include "ui/avatars.h"
#include "ui/events.h"
#include "ui/library.h"
#include "ui/menu_sounds.h"
#include "ui/home_images.h"
#include "ui/menu_motion.h"
#include "ui/play_diary.h"
#include "ui/memories.h"
#include "ui/menu_jobs.h"
#include "ui/players.h"
#include "ui/ui_renderer.h"

namespace mariachii::ui {

struct MenuInput {
    uint32_t held = 0, pressed = 0, directions = 0;
    float sticks[4]{};
    float triggers[2]{};
    bool Down(int i) const { return (held & PadMap::masks[i]) != 0; }
    bool SkipShortcut() const { return Down(1); }
    bool Tap(int i) const { return (pressed & PadMap::masks[i]) != 0; }
    int X() const { return !!(directions & PadMap::masks[15]) - !!(directions & PadMap::masks[14]); }
    int Y() const { return !!(directions & PadMap::masks[13]) - !!(directions & PadMap::masks[12]); }
};

enum class MenuAction { None, Play, Refresh, PlayerChanged, RetryArt, ClearArtwork, ArtCleared, ArtClearFailed };
enum class ShelfKind { All, Recent, Most, Never, Genre, Custom };
enum class TextPurpose { Shelf, RenameShelf, Player, Backup };
enum class Page {
    Browse,
    Art,
    Diary,
    Options,
    Sort,
    GameLanguage,
    Settings,
    Audio,
    Songs,
    Overlay,
    Display,
    ClearArtwork,
    Controls,
    Profile,
    Language,
    About,
    Licenses,
    Search,
    Rename,
    Shelves,
    NewName,
    Players,
    Themes,
    Access,
    Rewards,
    Memories,
    Saves,
    Decision,
    Artwork,
    Studio,
    Inspect,
    Mapping,
    Bind,
    Test
};

// One state machine for the console, scripted previews and native offscreen tests.
class ArtworkService;
class Menu {
public:
    Menu(GameLibrary& library, MariachiiConfig& cfg, std::string mounts = "/mnt",
         ArtworkTransport* event_source = nullptr);
    MenuAction Step(const MenuInput& input, float now);
    void Draw(UiRenderer& renderer, float now);
    void Notify(const std::string& text);
    void StartIntro(float now = 0) { motion_.intro = now; }
    bool StartLaunch(float now);
    void CancelLaunch();
    bool LaunchReady() const { return launching_ && now_ - motion_.launch >= .46f; }
    bool Launching() const { return launching_; }
    bool Slideshow() const { return page_ == Page::Art && idle_; }
    PlayDiary& Diary() { return diary_; }
    DiaryDate DiarySelection() const { return diary_date_; }
    void SetClock(std::time_t wall);
    const TitleEntry* ArtworkTarget() const;
    HomeImages::Pair LaunchImages() const;
    const std::string& SceneKey() const { return scene_.key; }
    float Dissolve() const;
    void Reload();
    void UpdateArtwork(bool changed, ArtworkProgress progress) {
        if (changed) artwork_key_.clear();
        if (library_.details_changed) {
            font_dirty_ = true;
            library_.details_changed = false;
            if (page_ == Page::Memories) BuildMemories();
            if (shelf_ == ShelfKind::Genre) library_.titles_changed = true;
        }
        // A late catalog match can remove a game from the current search or
        // shelf. Keep its identity pinned throughout edits and confirmations.
        if (library_.titles_changed && (page_ == Page::Browse || page_ == Page::Diary || page_ == Page::Art)) {
            RefreshTitles();
            library_.titles_changed = false;
        }
        artwork_progress_ = progress;
    }
    const TitleEntry* Selected() const;
    Page Current() const { return page_; }
    MenuSound Sound() const { return sound_; }
    uint32_t PlayingSong() const {
        return SongIndex(page_ == Page::Songs ? static_cast<uint32_t>(row_) : cfg_.music_track);
    }
    bool Changed() const { return dirty_; }
    void Saved() { dirty_ = false; }
    bool InStudio() const { return page_ >= Page::Studio; }
    bool LoadingArtwork() const { return images_.Pending(); }
    bool PreparingArtwork() const { return images_.Warming(); }
    bool Busy() const { return jobs_.Current() != MenuJobs::Action::None; }
    void LoadDiary();
    void MarkMissing();
    void Explain(const LaunchProblem& problem);
    void ResetProfile();
    size_t VisibleCount() const { return order_.size(); }
    bool ArtworkReady() const;
    void LoadImages(UiRenderer& renderer);
    void UpdateEvents(UiRenderer& renderer);
    void UpdateDownloads(UiRenderer& renderer, ArtworkService& artwork);
    void BeginArtworkClear(ArtworkService& artwork);
    unsigned AvatarTabs() const { return kPermanentGroups + unsigned(cfg_.christmas_gift && christmas_ready_); }
    unsigned AvatarCandidate() const { return candidate_; }
    void ReleaseImages(UiRenderer& renderer, int32_t keep_cover = -1, int wheel = -1, int background = -1);

private:
    friend class MenuPainter;
    void RefreshTitles();
    void Filter(const std::string& keep = {});
    void GoTo(Page page, int row = 0);
    void Back();
    void ToggleStar();
    void Sort(int mode);
    void ResetPose();
    void UpdateStudio(const MenuInput& input, float dt);
    MenuAction UpdateKeyboard(const MenuInput& input);
    MenuAction EnterName();
    MenuAction ExtraInput(const MenuInput& input);
    MenuAction DetailsInput(const MenuInput& input);
    void OpenGameLanguage();
    MenuAction ShelvesInput(const MenuInput& input);
    MenuAction ChangePlayer(unsigned slot, const std::string& name = {});
    void OpenPlayers(bool from_settings);
    void OpenShelves(bool from_game);
    void OpenName(TextPurpose purpose, const std::string& initial = {});
    void OpenArtwork();
    void CycleArtwork(int step);
    void PreviewImages();
    void ApplyChoice(bool save);
    void StartJob(MenuJobs::Action action, const std::string& text = {});
    void CompleteJob();
    void BuildMemories();
    void OpenSaveTimeline();
    void HandleSaves(const MenuInput& in);
    void HandleRewards(const MenuInput& in);
    void ChooseTheme(unsigned theme);
    void ApplyShelf(ShelfKind kind, const std::string& name = {});
    PlayDiary::Activity History(const TitleEntry& t) const;
    bool InShelf(const TitleEntry& t) const;
    std::string ShelfName() const;
    unsigned Earned() const { return Memories::Earned(diary_.Playtime()); }
    void ChangeOption(int step);
    void QueueImages();
    void RefreshScene();
    void UpdateClock();
    void ApplyEvents(UiRenderer& renderer, const EventPack& pack);
    void CheckChristmas();
    void ChangeTab(int tab);
    void OpenArt(bool idle);
    void NextArt(int step);
    bool HasArt(const TitleEntry& entry) const;
    void UpdateDiary(const MenuInput& in);
    void ResolveDiaryPage();
    void VisibleImages(UiRenderer& renderer);
    MenuAction Confirm();
    MenuAction HandleInput(const MenuInput& input, float now);
    int RowCount() const;
    static constexpr int kVisible = 7, kColumns = 5, kKeyboardColumns = 10;
    bool font_dirty_ = true;
    GameLibrary& library_;
    MariachiiConfig& cfg_;
    const std::string mounts_;
    std::vector<size_t> order_;
    Page page_ = Page::Browse;
    bool artwork_paused_ = false;
    bool notice_drawn_ = false;
    MenuSound sound_ = MenuSound::None;
    int tab_ = 0, index_ = 0, first_ = 0, row_ = 0, focus_ = 0, header_ = 2, action_ = 0;
    int options_origin_ = 0, settings_origin_ = 0;
    ShelfKind shelf_ = ShelfKind::All;
    std::string filter_name_;
    std::vector<std::string> genres_;
    std::vector<int> language_rows_; // Automatic (-1), then each language the game supports.
    bool custom_shelves_ = false, shelf_from_game_ = false, controls_from_game_ = false;
    bool players_from_settings_ = false, reward_from_diary_ = false;
    std::vector<PlayerCard> players_;
    unsigned free_player_ = 0;
    TextPurpose name_for_ = TextPurpose::Shelf;
    int edit_row_ = 0, decision_row_ = 0, reward_ = 0, description_page_ = 0;
    int description_pages_ = 1;
    bool description_large_ = false;
    std::string description_;
    std::vector<std::string> lines_;
    unsigned old_theme_ = 0;
    enum class Decision { Restore, Recycle, RemoveShelf };
    Decision decision_ = Decision::Recycle;
    Memories memories_;
    MenuJobs jobs_;
    SaveStore::Timeline saves_;
    uint64_t save_program_ = 0;
    SaveStore::Snapshot restore_;
    ArtChoice choice_;
    std::string preview_logo_, preview_background_, image_name_;
    bool preview_is_logo_ = false, cancel_image_ = false;
    int rewards_ = -1;
    bool dirty_ = false, caps_ = true;
    ArtworkProgress artwork_progress_{};
    HomeImages images_;
    float now_ = 0, toast_until_ = 0;
    std::string toast_, query_, draft_, artwork_key_;
    struct Scene {
        std::string key;
        HomeImages::Pair pair;
    };
    Scene scene_, outgoing_;
    MenuMotion motion_{};
    float dissolve_ = -100.f, defer_until_ = -100.f;
    int direction_ = 1;
    PlayDiary diary_{};
    DiaryDate today_{}, diary_date_{};
    std::tm local_{};
    float next_clock_ = 0;
    bool idle_ = false, launching_ = false, fixed_time_ = false;
    size_t art_index_ = 0, diary_page_ = 0;
    std::array<int, 4> diary_entries_{};
    float slide_at_ = 0;
    uint32_t candidate_ = 0, avatar_cell_ = 0, friend_cell_ = 0;
    EventService events_;
    EventCalendar calendar_{};
    std::array<bool, kFriendsList.size()> friend_ready_{};
    bool christmas_ready_ = false;
    std::array<int, kAvatarGroups.size()> avatars_{};
    int glyphs_ = -1, qr_ = -1, flags_ = -1;
    int background_ = -1, logo_ = -1;
    StudioView view_{};
    MenuInput physical_{};
    int joint_ = 0, joint_count_ = 0, binding_ = 0;
    float deadline_ = 0;
    bool armed_ = false;
    Page studio_return_ = Page::Studio;
};

} // namespace mariachii::ui
