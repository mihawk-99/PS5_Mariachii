void TestRelocation() {
    using namespace ui;
    namespace fs = std::filesystem;
    char path[] = "/tmp/mariachii-paths-XXXXXX";
    Require(::mkdtemp(path), "relocation scratch");
    MariachiiConfig cfg;
    cfg.data_root = path;
    const auto inside = cfg.data_root + "/roms", drive = cfg.data_root + "/usb/roms";
    fs::create_directories(inside);
    fs::create_directories(drive);
    auto module = [&](const std::string& target, int id, int code) {
        loader::NroHeader h{};
        std::memcpy(h.magic, "NRO0", 4);
        h.file_size = sizeof(h) + 1;
        h.module_id[0] = id;
        std::ofstream file(target, std::ios::binary);
        file.write(reinterpret_cast<const char*>(&h), sizeof(h));
        file.put(char(code));
    };
    GameLibrary library;
    auto scan = [&]() { library.ScanRoots(cfg, {inside, drive}); };
    module(inside + "/first.nro", 17, 42);
    scan();
    Require(library.Entries().size() == 1 && library.Entries().front().ready_to_launch, "identify module");
    const auto key = library.Entries().front().Identity();
    const auto pid = library.Entries().front().program_id;
    cfg.Remember("first.nro");
    cfg.ToggleFavorite("first.nro");
    Require(cfg.AddCollection("Weekend"), "create shell collection");
    cfg.collections.front().Toggle("first.nro");
    Require(library.Migrate(cfg) && !library.Migrate(cfg), "migrate once");
    fs::rename(inside + "/first.nro", drive + "/moved.nro");
    scan();
    Require(library.Entries().size() == 1 && library.Entries().front().favorite &&
                library.Entries().front().Identity() == key && cfg.collections[0].Contains(key) &&
                cfg.Rank(key) == 0 && PlayDiary::Key(pid, "first.nro") ==
                PlayDiary::Key(library.Entries().front().program_id, "moved.nro"),
            "renaming and changing drive keeps recents, diary, shelves and favorites");
    Require(library.FindShortcut(key) && library.FindShortcut(key)->exefs_dir == drive + "/moved.nro",
            "the last-played shortcut follows the move to USB");
    module(inside + "/moved.nro", 18, 30);
    scan();
    Require(library.Entries().size() == 2 && library.Entries()[0].id_key != library.Entries()[1].id_key &&
            library.Entries()[0].favorite != library.Entries()[1].favorite, "same filename can mean two games");
    module(inside + "/moved.nro", 17, 42);
    scan();
    Require(library.Entries().size() == 1, "prefer internal duplicate");
    module(inside + "/sample.nro", 0, 61);
    scan();
    auto anonymous = [&]() {
        const auto it = std::find_if(library.Entries().begin(), library.Entries().end(),
                                     [](const auto& t) { return t.save_program != 0; });
        Require(it != library.Entries().end(), "anonymous application found");
        return it->Identity();
    };
    const auto first = anonymous();
    fs::rename(inside + "/sample.nro", drive + "/sample2.nro");
    scan();
    Require(first == anonymous(), "anonymous application identity excludes the path");
    fs::create_directories(inside + "/broken/exefs");
    fs::create_directories(inside + "/folder");
    std::ofstream(inside + "/folder/truncated.nro") << "partial";
    std::ofstream(inside + "/invalid.nup") << "partial";
    std::ofstream(inside + "/different.xci") << "unsupported";
    std::ofstream(inside + "/notes.txt") << "ignored";
    scan();
    auto issue = [&](LibraryIssue error) {
        return std::count_if(library.Entries().begin(), library.Entries().end(), [&](const auto& t) {
            return !t.ready_to_launch && t.issue == error;
        });
    };
    Require(library.Entries().size() == 6 && issue(LibraryIssue::InvalidPackage) == 1 &&
            issue(LibraryIssue::InvalidHomebrew) == 1 && issue(LibraryIssue::Incomplete) == 1 &&
            issue(LibraryIssue::Unsupported) == 1, "explain bad sources without treating unrelated files as games");
    const auto* quick = library.FindShortcut(key);
    Require(quick && quick->exefs_dir == inside + "/moved.nro" && library.FindShortcut("moved.nro") == quick &&
            library.FindShortcut(inside + "/moved.nro") == quick && !library.FindShortcut("first.nro"),
            "resolve the intended shortcut, never a different tile");
    const auto* invalid = library.FindShortcut("invalid.nup");
    Require(invalid && !invalid->ready_to_launch && invalid->issue == LibraryIssue::InvalidPackage,
            "a shortcut to an invalid package retains its diagnostic");
    cfg.downloads_explained = true;
    Menu missing(library, cfg);
    missing.Explain({invalid->source_path, invalid->issue});
    Require(missing.Current() == Page::Options && missing.Selected() == invalid,
            "use the source path for games that have no executable");

    // The loader reports the path, even if background metadata reordered the Home tiles.
    cfg.sort_mode = SortMode::TitleAZ;
    const auto source = drive + "/sample2.nro";
    Menu recovery(library, cfg);
    recovery.Explain({source, LibraryIssue::InvalidExecutable});
    auto affected = [&] {
        const auto* item = recovery.Selected();
        return item && item->exefs_dir == source && !item->ready_to_launch &&
               item->issue == LibraryIssue::InvalidExecutable;
    };
    Require(recovery.Current() == Page::Options && affected(), "diagnose only the failed source");
    for (auto& item : library.Entries())
        if (item.exefs_dir == source) item.SetTitle("A different name");
    library.titles_changed = true;
    recovery.UpdateArtwork(true, {});
    Require(library.titles_changed && affected(), "metadata cannot retarget a pending dialog");
    MenuInput circle;
    circle.pressed = circle.held = PadMap::masks[1];
    recovery.Step(circle, .1f);
    recovery.UpdateArtwork(false, {});
    Require(!library.titles_changed && recovery.Current() == Page::Browse && affected(),
            "apply the deferred sort when back home");
    circle.pressed = 0;
    Require(circle.SkipShortcut(), "Circle already held on the initial sample bypasses the shortcut");
    MenuInput cross;
    cross.held = PadMap::masks[0];
    Require(!cross.SkipShortcut() && !MenuInput{}.SkipShortcut(), "other buttons leave the shortcut alone");

    MariachiiConfig first_run;
    first_run.data_root = cfg.data_root;
    Require(Players::Open(first_run) && first_run.profile_ready && !first_run.profile, "no marker uses main player");
    fs::create_symlink("missing", cfg.data_root + "/active-player");
    Require(!Players::Open(first_run) && !first_run.profile_ready, "linked marker never falls back to main player");
    fs::remove(cfg.data_root + "/active-player");
    std::ofstream(cfg.data_root + "/active-player") << "damaged";
    MariachiiConfig corrupt;
    corrupt.data_root = cfg.data_root;
    Require(!Players::Open(corrupt) && !corrupt.profile_ready && !corrupt.Save(), "damaged player marker fails closed");
    Menu menu(library, corrupt);
    Require(menu.Current() == Page::Players && Players::Switch(corrupt, 0) && corrupt.profile_ready,
            "explicit player selection repairs marker");
    const auto existing = cfg.data_root + "/profiles/1/save";
    fs::create_directories(existing);
    std::ofstream(existing + "/preserve") << "original";
    Require(Players::FreeSlot(corrupt) == 2 && !Players::Switch(corrupt, 1, "New") &&
            Players::Switch(corrupt, 2, "New") && fs::file_size(existing + "/preserve") == 8,
            "missing config does not expose a save folder as a new player slot");
    for (unsigned i = 3; i < MariachiiConfig::kPlayers; ++i)
        fs::create_directories(cfg.data_root + "/profiles/" + std::to_string(i));
    Require(!Players::FreeSlot(corrupt), "never reuse an occupied player folder");
    fs::remove_all(path);
}

void TestPackageSaves() {
    namespace fs = std::filesystem;
    using namespace ui;
    using loader::NupArchive;
    char path[] = "/tmp/mariachii-package-XXXXXX";
    Require(::mkdtemp(path), "create package fixture");
    const std::string name = std::string(path) + "/sample.nup";
    // A tiny package whose selected executable and catalog entry have different IDs.
    constexpr uint64_t catalog = 0x2000, program = 0x2042;
    constexpr size_t toc = 0x80, packages = toc + 0x30, dir = packages + 3 * 0x40;
    constexpr size_t main = dir + 0x18, npdm = main + 0x50, children = npdm + 0x50;
    constexpr size_t names = children + 8, blob = (names + 13 + 15) & ~size_t(15);
    std::vector<uint8_t> data(blob + 0x100);
    auto put = [&](size_t offset, auto v) { std::memcpy(data.data() + offset, &v, sizeof(v)); };
    put(0, 0x0150554eu);
    put(4, 0x80u);
    put(8, uint64_t(toc));
    put(16, uint64_t(blob - toc));
    put(56, uint64_t(blob));
    put(64, uint64_t(data.size()));
    put(72, 3u);
    put(toc, 0x01434f54u);
    put(toc + 4, 3u);
    put(toc + 8, uint64_t{1});
    put(toc + 16, uint64_t{2});
    put(toc + 24, uint64_t(names - toc));
    put(toc + 32, uint64_t{13});
    auto package = [&](size_t i, uint64_t id, uint8_t type, unsigned version) {
        const auto at = packages + i * 0x40;
        put(at, id);
        put(at + 12, type == NupArchive::kPkgAddon ? UINT32_MAX : 0u);
        put(at + 16, UINT32_MAX);
        put(at + 20, version);
        put(at + 24, type);
    };
    package(0, catalog, NupArchive::kPkgBase, 10);
    package(1, catalog + 0x800, NupArchive::kPkgUpdate, 42);
    package(2, catalog + 0x1001, NupArchive::kPkgAddon, 2);
    put(dir + 12, 2u);
    put(main + 4, 4u);
    put(npdm, 4u);
    put(npdm + 4, 9u);
    put(npdm + 8, uint64_t{0x100});
    put(npdm + 16, uint64_t(blob));
    put(npdm + 24, uint64_t{0x100});
    put(children, 1u);
    put(children + 4, 2u);
    std::memcpy(data.data() + names, "mainmain.npdm", 13);
    std::memcpy(data.data() + blob, "META", 4);
    put(blob + 0x70, 0x80u);
    put(blob + 0x74, 0x18u);
    std::memcpy(data.data() + blob + 0x80, "ACI0", 4);
    put(blob + 0x90, program);
    std::ofstream(name, std::ios::binary).write(reinterpret_cast<const char*>(data.data()), data.size());
    NupArchive::NupMetadata info;
    Require(NupArchive::ProbeMetadata(name.c_str(), info) && info.valid_table && info.boot_candidate &&
            info.has_base && info.program_id == catalog && info.package_version == 42 &&
            info.updates == 1 && info.addons == 1, "identify the base, update version and extra content");
    const auto live = SaveStore(path, program).LivePath();
    fs::create_directories(live);
    std::ofstream(live + "/slot") << "progress";
    MenuJobs jobs;
    MenuJobs::Work task;
    task.action = MenuJobs::Action::Inspect;
    task.archive = name;
    task.program = catalog;
    task.profile = path;
    task.mounts = std::string(path) + "/mnt";
    Require(jobs.Start(task), "launch package inspection");
    MenuJobs::Reply reply;
    for (int i = 0; i < 5000 && !jobs.Poll(reply); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    Require(reply.result == SaveStore::Result::Ok && reply.program == program &&
            reply.timeline.files == 1 && reply.timeline.bytes == 8, "resolve the actual save before offering restore");
    fs::remove_all(path);
}

// Drive the real menu with controller events and temporary, synthetic local data.
void TestExperience(Surface& surface, ui::UiRenderer& renderer) {
    TestRelocation();
    TestPackageSaves();
    using namespace ui;
    namespace fs = std::filesystem;
    char scratch[] = "/tmp/mariachii-ui-XXXXXX";
    Require(::mkdtemp(scratch), "create isolated menu data");
    MariachiiConfig cfg;
    cfg.data_root = scratch;
    cfg.player = "Sol";
    cfg.avatar = 36;
    GameLibrary lib;
    constexpr const char* names[]{"Sol de la Sierra", "Moonlight Market", "Papel & Petals", "Tiny Tram"};
    for (int i = 0; i < 4; ++i) {
        TitleEntry g;
        g.id_key = "garden-" + std::to_string(i);
        g.program_id = 100 + i;
        g.SetTitle(names[i]);
        g.ready_to_launch = true;
        g.cover_path = i ? "" : "ui/assets/flags.png";
        g.background_path = g.cover_path;
        g.details = {"Atelier Alba", "2026", i == 0 ? "Adventure / Exploration" : "Puzzle", "2026-05-18", "2",
            "Ride the last tram into the hills and follow a trail of paper flowers. Each stop opens a different "
            "corner of the city, from a sunlit plaza to a garden above the clouds. Find the missing musicians "
            "and bring them together for one more song before the lanterns go out."};
        g.details.overview += " On the far side of the bridge, the station keeper will trade a pocketful "
            "of stars for a map to an abandoned observatory. Visit after sundown to see the whole valley "
            "by candlelight. A second player can join the journey and help ring the bells along the way.";
        g.version = "1.2.0";
        g.languages = (1u << 0) | (1u << 2) | (1u << 3) | (1u << 4); // en-US, ja, fr, de
        g.updates = 2;
        g.addons = 1;
        lib.Entries().push_back(g);
    }
    const auto initial = lib.Entries().front().Identity();
    cfg.last_played = lib.Entries().front().id_key;
    cfg.ToggleFavorite(cfg.last_played);
    cfg.Remember(cfg.last_played);
    cfg.downloads_explained = true;
    Menu menu(lib, cfg);
    Require(cfg.IsFavorite(initial) && cfg.Rank(initial) == 0, "old library keys migrate on first open");
    menu.LoadImages(renderer);
    std::tm stamp{};
    stamp.tm_year = 126;
    stamp.tm_mon = 9;
    stamp.tm_mday = 20;
    stamp.tm_hour = 19;
    stamp.tm_min = 30;
    stamp.tm_isdst = -1;
    const auto wall = std::mktime(&stamp);
    menu.SetClock(wall);
    for (int i = 0; i < 12; ++i)
        menu.Diary().Session(PlayDiary::Key(100 + i % 3, {}), wall - i * 86400, (7 - i % 3) * 3600 + 538);
    Require(menu.Diary().Save(cfg.DiaryPath().c_str()), "save sample play history");
    const auto history = menu.Diary().Recap(2026, 10);
    Require(history.seconds == 72 * 3600 + 12 * 538 && history.days == 12 && history.discoveries == 3 &&
            history.longest == 7 * 3600 + 538, "monthly discoveries, longest and active days");
    Require(menu.Diary().Recap(2026).seconds == history.seconds, "yearly totals");
    Memories card;
    card.date = DiaryDate::Local(wall);
    card.Build(menu.Diary(), lib, Words(0));
    const auto svg = card.Card(cfg);
    Require(card.genre == "Puzzle" && card.top.front().title == names[0] &&
            svg.find("Papel &amp; Petals") != std::string::npos &&
            svg.find("garden-") == std::string::npos && svg.find(cfg.data_root) == std::string::npos &&
            svg.find("https:") == std::string::npos, "recap uses local names and never includes paths");
    const auto mounts = cfg.data_root + "/volumes";
    Require(Memories::Export(svg, mounts) == SaveStore::Result::NoUsb, "postcard requires a removable drive");
    const auto cards = mounts + "/usb5/mariachii/memories";
    fs::create_directories(mounts + "/usb5");
    Require(Memories::Export(svg, mounts) == SaveStore::Result::Ok &&
            Memories::Export(svg, mounts) == SaveStore::Result::Ok, "postcard exports never overwrite");
    int exports = 0;
    for (const auto& entry : fs::directory_iterator(cards)) {
        std::ifstream in(entry.path());
        std::string body((std::istreambuf_iterator<char>(in)), {});
        Require(body == svg && entry.path().extension() == ".svg", "exported SVG equals selected month");
        ++exports;
        if (!surface.output.empty() && exports == 1)
            fs::copy_file(entry.path(), surface.output + "/postcard.svg", fs::copy_options::overwrite_existing);
    }
    Require(exports == 2, "two independent exports");
    card.top[0].title = "<script>test & text</script>";
    Require(card.Card(cfg).find("<script>") == std::string::npos, "user text is escaped in exported cards");
    float now = 5;
    auto key = [&](int button) {
        MenuInput in;
        if (button >= 0) {
            in.pressed = in.held = PadMap::masks[button];
            in.directions = in.pressed & 0xf0u;
        }
        now += .05f;
        return menu.Step(in, now);
    };
    auto press = [&](std::initializer_list<int> buttons) {
        for (int b : buttons) Require(key(b) == MenuAction::None, "stay in frontend");
    };
    // Navigate the same ten-column keyboard used for shelf, save and player names.
    auto type = [&](std::string_view name) {
        Require(menu.Current() == Page::NewName, "open name editor first");
        bool caps = true;
        int x = 0, y = 0;
        for (char c : name) {
            if (c == ' ') { press({3}); continue; }
            const bool upper = c >= 'A' && c <= 'Z';
            if (caps != upper) { press({4}); caps = upper; }
            const int target = c - (upper ? 'A' : 'a');
            Require(target >= 0 && target < 26, "alphabetic fixture");
            while (x < target % 10) { press({15}); ++x; }
            while (x > target % 10) { press({14}); --x; }
            while (y < target / 10) { press({13}); ++y; }
            while (y > target / 10) { press({12}); --y; }
            press({0});
        }
    };
    auto idle = [&]() {
        for (unsigned i = 0; i < 10000 && menu.Busy(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            key(-1);
        }
        Require(!menu.Busy(), "asynchronous work finished");
    };
    auto shot = [&](Page page, const std::string& name) {
        idle();
        if (menu.Current() != page) {
            std::fprintf(stderr, "%s: expected page %d got %d\n", name.c_str(), int(page), int(menu.Current()));
            Require(false, "new pages follow input");
        }
        now += 3;
        menu.Draw(renderer, now);
        for (int i = 0; i < 5000 && menu.LoadingArtwork(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            menu.Draw(renderer, now);
        }
        Require(!menu.LoadingArtwork(), "experience scene complete");
        now += .55f;
        menu.Draw(renderer, now);
        surface.Draw(renderer, name);
    };
    constexpr const char* themes[]{"light", "dark", "horchata", "noche", "jardin", "festival", "obsidian"};
    for (unsigned i = 0; i < std::size(themes); ++i) {
        Require(cfg.Theme() == i, "theme cycles in order");
        shot(Page::Browse, std::string("theme_") + themes[i]);
        press({9, 15, 1});
    }
    if (!surface.output.empty()) {
        menu.SetClock(LocalTime(2026, 9, 16, 14, 25));
        shot(Page::Browse, "holiday_fiesta");
        menu.SetClock(LocalTime(2026, 11, 2, 17, 45));
        shot(Page::Browse, "holiday_flowers");
        menu.SetClock(LocalTime(2026, 12, 24, 20, 15));
        shot(Page::Browse, "holiday_snow");
        menu.SetClock(wall);
    }
    menu.UpdateArtwork(false, ArtworkProgress::Images(5, 8));
    shot(Page::Browse, "downloading");
    menu.UpdateArtwork(true, {});
    press({9, 0, 15, 15});
    shot(Page::Themes, "themes");
    press({1, 1});
    Require(cfg.Theme() == 0, "preview cancels to original");
    press({9, 0, 15, 15, 0, 1});
    Require(cfg.Theme() == 2, "confirm theme");
    press({2});
    shot(Page::Options, "details");
    press({7});
    shot(Page::Options, "details_more");
    // Game language lists Automatic and the game's own languages. The choice belongs to this game.
    const auto chosen = menu.Selected()->Identity();
    press({13, 13, 13, 13, 13, 0});
    Require(menu.Current() == Page::GameLanguage && cfg.LanguageFor(chosen) < 0, "open game language");
    press({13, 13, 13});
    shot(Page::GameLanguage, "game_language");
    press({0});
    Require(menu.Current() == Page::Options && cfg.LanguageFor(chosen) == 3 && cfg.game_languages.size() == 1,
            "choose French for one game");
    shot(Page::Options, "details_language");
    press({0, 1});
    Require(menu.Current() == Page::Options && cfg.LanguageFor(chosen) == 3, "Circle keeps the language");
    press({0, 12, 12, 12, 0});
    Require(cfg.LanguageFor(chosen) < 0 && cfg.game_languages.empty(), "Automatic removes the choice");
    press({12, 12, 12, 12, 12});

    SaveStore store(cfg.ProfileRoot(), 100);
    fs::create_directories(store.LivePath());
    const auto progress = store.LivePath() + "/progress";
    std::ofstream(progress) << "garden";
    Require(store.Backup(SaveStore::Kind::Automatic) == SaveStore::Result::Ok, "auto fixture");
    press({13, 0});
    idle();
    press({0});
    type("Before the parade");
    press({5});
    idle();
    std::ofstream(progress) << "market";
    auto at = [&](const char* expected) {
        std::string s;
        return bool(std::ifstream(progress) >> s) && s == expected;
    };
    press({13, 13, 13});
    shot(Page::Saves, "save_history");
    press({0});
    shot(Page::Decision, "restore");
    press({0});
    Require(menu.Current() == Page::Saves && at("market"), "cancel is the safe default");
    press({0, 15, 0});
    idle();
    Require(at("garden"), "restore by controller");
    press({13, 13, 0, 15, 0});
    idle();
    Require(!fs::exists(progress), "move to bin by controller");
    press({13, 13, 13});
    shot(Page::Saves, "recycle");
    press({0, 15, 0});
    idle();
    Require(at("garden"), "restore recycled data");
    press({1, 13, 0, 0});
    type("Weekend");
    press({5});
    Require(cfg.collections.size() == 1 && cfg.collections[0].Contains(initial), "add selected game to new collection");
    shot(Page::Shelves, "collection");
    press({2, 4, 15, 15, 15, 15, 15, 15, 15, 15, 13, 0, 5});
    Require(cfg.collections.front().name == "Weekends", "rename shelf");
    press({3});
    Require(menu.VisibleCount() == 1 && menu.Selected()->Identity() == initial, "browse custom collection");
    shot(Page::Browse, "shelf");
    press({10, 4});
    shot(Page::Shelves, "smart_collections");
    press({13, 13, 0});
    Require(menu.VisibleCount() == 3 && menu.Selected()->Identity() == initial, "most played shelf");
    press({10, 13, 0});
    Require(menu.VisibleCount() == 1 && menu.Selected()->program_id == 103, "never played shelf");
    press({10, 13, 0});
    Require(menu.VisibleCount() == 1 && menu.Selected()->Identity() == initial, "genre filter");
    press({1, 1, 2, 13, 13, 13, 0});
    shot(Page::Artwork, "artwork");
    const auto options = cfg.data_root + "/artwork";
    fs::create_directories(options);
    const std::string filename = "bbbbbbbb-0000-0000-0000-cccccccccccc.png";
    const auto local = options + "/option-" + filename + ".png";
    fs::copy_file("ui/assets/flags.png", local);
    for (auto& t : lib.Entries()) if (t.Identity() == initial) t.background_choices = {filename};
    cfg.offline = true;
    press({15});
    shot(Page::Artwork, "alternative");
    Require(menu.Selected()->Background() == local && cfg.artwork.empty(), "preview is local and temporary");
    press({1});
    Require(menu.Selected()->selected_background.empty(), "cancel restores current art");
    press({0, 15});
    idle();
    press({0});
    Require(cfg.Choice(initial) && cfg.Choice(initial)->background == filename &&
            menu.Selected()->Background() == local, "save chosen variant");
    press({0, 13, 13});
    Require(key(0) == MenuAction::None, "cannot retry network requests while offline");
    cfg.offline = false;
    Require(key(0) == MenuAction::RetryArt, "request retry");
    press({13, 0, 1});
    Require(cfg.artwork.empty(), "automatic artwork selected");

    press({7, 2});
    shot(Page::Memories, "memories");
    press({0});
    shot(Page::Memories, "annual");
    press({4});
    shot(Page::Memories, "empty_card");
    press({5, 3, 15, 15, 15, 15, 15, 15, 0, 13, 15, 15, 15, 13, 15});
    Require(cfg.collectible == 6 && cfg.hat == 1 && cfg.frame == 3, "earned avatar, hat and frame equip");
    shot(Page::Rewards, "rewards");
    press({1, 1, 1});
    shot(Page::Browse, "personalized");

    press({9, 13, 13, 13, 13, 0, 12});
    shot(Page::Controls, "presets");
    const unsigned initial_preset = cfg.Preset();
    press({15});
    Require(initial_preset != cfg.Preset() && cfg.Preset() < 4, "controller preset applies");
    press({13, 0, 14});
    shot(Page::Studio, "aurora");
    press({14});
    shot(Page::Studio, "oro");
    press({5, 14});
    shot(Page::Studio, "joy_aurora");
    press({14});
    shot(Page::Studio, "joy_oro");
    press({5, 14});
    shot(Page::Studio, "pro_aurora");
    press({14});
    shot(Page::Studio, "pro_oro");
    press({5});
    press({1, 1, 12, 0, 12, 12, 0});
    Require(cfg.offline && fs::exists(cfg.data_root + "/offline.mode"), "offline preference persists");
    shot(Page::Display, "offline");
    press({1, 1, 9, 12, 12, 12, 0, 0, 13, 0, 13, 0});
    Require(cfg.high_contrast && cfg.large_text && cfg.clear_hints, "accessibility features");
    shot(Page::Access, "accessibility");
    press({1, 1});
    shot(Page::Browse, "large");
    press({2});
    shot(Page::Options, "large_details");
    press({1, 9, 12, 12, 0, 13, 0});
    type("Luna");
    Require(key(5) == MenuAction::PlayerChanged, "create second player");
    menu.ReleaseImages(renderer);
    menu.ResetProfile();
    menu.LoadImages(renderer);
    Require(cfg.profile == 1 && cfg.player == "Luna" && cfg.offline && cfg.collections.empty() &&
            cfg.favorites.empty() && !menu.Diary().Playtime() && !fs::exists(SaveStore(cfg.ProfileRoot(), 100).LivePath()),
            "second profile isolated, offline console-wide");
    press({9, 12, 12, 0});
    shot(Page::Players, "players");
    press({12});
    Require(key(0) == MenuAction::PlayerChanged, "switch back");
    menu.ReleaseImages(renderer);
    menu.ResetProfile();
    menu.LoadImages(renderer);
    Require(cfg.profile == 0 && cfg.player == "Sol" && cfg.collectible == 6 && cfg.Theme() == 2 &&
            cfg.collections.size() == 1 && cfg.favorites.size() == 1 && cfg.finishes[0] == 6 &&
            cfg.large_text && cfg.high_contrast && cfg.clear_hints && cfg.offline &&
            menu.Diary().Playtime() == history.seconds && at("garden"), "return restores player data");
    MariachiiConfig fresh;
    fresh.data_root = cfg.data_root;
    Require(Players::Open(fresh) && !fresh.profile && fresh.offline && fresh.Preset() == cfg.Preset(),
            "settings survive app restart");
    Require(Players::SetOffline(fresh, false), "return online");
    menu.MarkMissing();
    shot(Page::Options, "missing");
    Require(key(0) == MenuAction::Refresh, "missing source offers recovery instead of launch");
    if (!surface.output.empty()) {
        for (const auto* tag : {"de", "fr", "ru", "ja", "zh-hans", "ko", "th", "pt-br"}) {
            cfg.interface_language = InterfaceIndex(tag);
            menu.Reload();
            menu.MarkMissing();
            shot(Page::Options, std::string("diagnostics_") + tag);
            press({1, 9, 12, 12, 12});
            shot(Page::Settings, std::string("large_settings_") + tag);
            press({1, 7, 2});
            shot(Page::Memories, std::string("memories_") + tag);
            press({1, 1});
        }
    }
    menu.ReleaseImages(renderer);
    for (auto& item : lib.Entries()) {
        item.ready_to_launch = true;
        item.issue = LibraryIssue::None;
    }
    auto present = [&](const char* name) {
        if (name) surface.Draw(renderer, std::string("check_") + name);
        return true;
    };
    auto backup = [](const MariachiiConfig& c, uint64_t id) {
        return SaveStore(c.ProfileRoot(), id).Backup(SaveStore::Kind::Automatic) == SaveStore::Result::Ok;
    };
    Require(test::CheckHome(lib, renderer, scratch, {}, present, backup), "repeatable Home preview");
    Require(!fs::exists(std::string(scratch) + "/.mariachii-preview"), "clean preview");
    fs::remove_all(scratch);
}
