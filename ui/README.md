# Mariachii launcher

The launcher and controller viewer run directly on the application's Vulkan device. All views work offline, including controller setup. Home can fetch additional artwork over HTTPS. Preferences are stored alongside the existing game settings. The default appearance is light with Window Seat playing at 45% and menu sounds enabled at 70%.

## Using the launcher

| Action | DualSense |
|---|---|
| Switch between Home, Library and Favorites | L1 / R1 |
| View full-screen artwork | L2, then Left or Right to browse and Circle to return |
| Open the play diary | R2 |
| Launch a game or confirm a choice | Cross |
| Return or cancel | Circle |
| Add or remove a favorite | Triangle on a game |
| Choose a language before adding games | Triangle on empty Home |
| Scan for games again | Cross on empty Home |
| Open game options | Square |
| Open Settings | Options |
| Show the author credit and QR | Touchpad |
| Reach Search, Music, Settings and Profile | Up from the first row to the action bar, then Up again |
| Switch avatar collections | L1 / R1 in Profile |
| Edit a profile name | Square on the avatar picker |
| Submit a search or name | R1 or Options |

The launcher uses `launch.txt` and automated input overrides in the same order as before. The in-game shortcut defaults to Touchpad + L1. It returns to the launcher.

## Home and the play diary

The first button press skips the opening flourish. Moving through the shelf changes the focus ring, artwork tint and musical note. Menu navigation never vibrates the controller. Home keeps the selected game in view when switching layouts. Circle can cancel a launch while the cover is moving. Motion uses one built-in timing profile. Older animation preferences are ignored.

Artwork moves gently with seasonal details and changes in daylight. After one minute without input on a shelf with artwork, the launcher shows an automatic slideshow. Each image stays up for nine seconds. Any input returns to the previous selection without launching a game. The manual L2 viewer keeps your place until you exit. Both use the same images as Home. Music follows the normal sound preferences.

In the play diary, move left or right by day and up or down by week. L1 and R1 change month, Cross selects today and Circle closes the diary. For days with more than four games, L2 and R2 turn the page. A star marks the day a game was added to Favorites. A game counts once for each day it was starred.

The diary starts empty. It stores daily totals, hashed identifiers and favorite events locally in `/data/mariachii/play-diary.txt`. It measures running time, including in-game menus and pauses. Sessions split at local midnight. The launcher records a session after the guest has displayed a frame and shuts down normally. A forced exit can lose that session. The diary never writes during gameplay.

## Profile

Mariachii includes 120 portraits in **Animals**, **Fiesta**, **Little Legends**, **Snack Friends** and **Space Buddies**. Each collection has 24 portraits. Switch collections with L1 and R1 to compare the same spot in each grid. Move with the D-pad, press Cross to keep a portrait or press Circle to cancel. The checkmark shows your saved choice.

Home automatically downloads the signed [Mariachii Events](https://github.com/mihawk-99/Mariachii-Events) pack in the background. **Settings → Graphics & Display → Download events** is on by default and works independently of game artwork downloads. **Offline mode** pauses updates. Downloaded portraits remain available offline.

Once the pack is installed, open **Profile** and switch to **Special Reward - Friends**. This permanent collection has no playtime requirement. The D-pad skips empty spots in the 24-slot grid.

Each profile that opens Home with the pack installed from December 1 through January 5 keeps the 24 **Christmas** portraits.

## First launch and language

When Home has no games, it displays setup instructions on a plain background. Put supported game files in `/data/mariachii/roms` and press Cross to refresh the library. The recommended format is `.nup`. Homebrew applications in `.nro` format are also supported. These formats require no separate system files.

Open **Settings → Language** or press Triangle on empty Home. Use the directional buttons to highlight a language. Cross applies it to menus and available game titles together. Circle cancels. English is the default. The grid follows the 20 most common gaming languages in the November 2026 [Steam survey](https://store.steampowered.com/hwsurvey/?l=english). Each language has a native name, an English label and a regional flag.

To play a game in another language, select it, press Square and choose **Game language**. The list shows **Automatic** and the languages the game declares. Cross saves the choice for that game and the current player. The game uses it the next time it starts. **Automatic** picks American English when the game offers it, then British English, then the game's first language.

The footers display GitHub and X credits. The QR code on the About screen is for GitHub. All credits are display-only on the console.

## Music and sounds

Open **Settings → Music & sounds → Song**. Move up or down to preview Window Seat, Star Quilt, Rainy Arcade or Tiny Tram. The bars follow the preview and the checkmark stays on your saved choice. Cross keeps the preview. Circle restores your previous song. Left and right on the Song row switch songs directly.

Music and menu sounds have separate switches and volume controls. Moving in opposite directions walks up and down five notes matched to the current song. The sound effects distinguish tile movement, switching tabs, opening a panel, going back, changing settings, confirming a choice, adding a favorite and unavailable actions. The mixer synthesizes these short stereo sounds before playback and crossfades between the four compressed, looping 48 kHz Opus songs. The launcher releases all menu audio before gameplay.

## Controllers

Select **Settings → Controllers → Explore controllers**. L1 and R1 switch models. Move the right stick to rotate, use L2 and R2 to zoom, and use left and right to change finish. Options resets the view.

- Press Cross to inspect individual controls. Choose one with the D-pad and hold Cross to press it.
- Press Triangle to test live buttons, triggers and sticks. The side panels show physical trigger travel and stick movement even after remapping. Hold Options to inspect it, then release it to end the test.
- Press Square to edit the 16 game bindings. Choose a row and press Cross, then press the physical button you want. The previous binding swaps places. Touchpad cancels a pending assignment. L2 and R2 cycle through choices and Square restores the default layout.
- Menu navigation and system shortcuts always use the physical buttons. The two guest models preview the game's bindings. Extra controls on those models can be inspected independently.

## Mariachii GameDB

The shared **Language** setting determines the displayed names in Home and Library, including sorting and search. Changing it preserves the selected game, artwork identity, in-game language and saves.

Home first checks the application's embedded names, including compressed language tables. For missing translations, it looks up the application ID in the bundled [Wikidata CC0 catalog](assets/GameDB.txt) (`gamedb.cc0`). An update can use its base application’s record. A cached Switchbrew entry can supply a public name when the package has only an internal label.

Home can also fill a missing translation when the full public name or package title matches exactly one work in the offline catalog. This comparison keeps edition words and never assigns an application ID. When a translation is unavailable, Home tries a related language variant, then the original or public name. A filename is only a last-resort display label. It never supplies a catalog query.

At the first online visit per profile, Home explains automatic downloads in the selected interface language. Press **L1/R1** to switch languages before any request, **Cross** to continue or **Circle** to stay offline for every profile. A pre-existing `/data/mariachii/offline.mode` file also keeps Home offline.

**Settings → Graphics & Display → Download names & artwork** is on by default for new profiles. Turn it off to use embedded names, the offline catalog and saved results. **Clear artwork cache** removes shared downloaded names and images after a separate Triangle confirmation. Use **Offline mode** first to keep Home from downloading them again. See [Downloads and local data](../DOWNLOADS.md).

Home stores the following indexes under `/data/mariachii/artwork/` when downloads are enabled.

| Local file | What Home retrieves |
|---|---|
| `applications.idx` | The public [Switchbrew application list](https://switchbrew.org/wiki/Switch_2%3A_Title_list/Games) for real application IDs. Typically one English description per unambiguous ID. |
| `catalog.idx` | The [LaunchBox Games Database](https://gamesdb.launchbox-app.com/) metadata archive, about 107 MiB when tested. The index provides artwork matches, studios, release years and genres. |

The worker rejects ambiguous matches and incomplete responses. Checksummed indexes refresh when needed after 30 days. A failed refresh leaves the previous valid index available. The worker removes temporary downloads after processing. Requests use fixed public lists and provider image names. They do not submit local paths, save data, application IDs or the names read from the library. The providers can see the requester’s IP address and requested files. A particular image file can identify a title. Check provider terms before sharing any downloaded material.

## Artwork

Home fills missing logos and backgrounds from LaunchBox. The separate **Home backgrounds** and **Game logos** switches control which images are shown and fetched. Existing local files and images inside the game take priority. The app package includes no game artwork.

Home shows a progress panel for a catalog download, game matching and saving images. The percentage comes from transfer and parsing totals. When the transfer size is unknown, the bar indicates activity. The final step shows how many files have been processed.

The line above Play shows the developer, release year and genres from the local index. The year corresponds to the matched edition. If no developer is available, Home can display the publisher. Missing fields are omitted. These details remain available with downloads off.

If an edition lacks a logo or background, Home fills each missing image independently from the matching original release. Only unambiguous catalog names and aliases qualify. The edition keeps its own artwork and release details wherever available. The first online refresh rebuilds older indexes automatically. If the download fails or downloads are disabled, Home can still use the old index and cached images.

The download worker checks the selected game first, skips ambiguous names and validates images before saving them. Downloads stop on rescan or launch. The cache uses the embedded application ID when available and still recognizes existing files keyed by a normalized metadata title.

Two workers decode the selected game, its immediate neighbors in both directions and the rest of the visible row. Home preloads up to thirteen logo and background pairs. It protects both ends of a fade and uses any spare slots for the next games in the direction you are moving. The menu thread publishes each pair together. When a game lacks an icon, Home can compose its tile from the same fanart and logo. A cold selection keeps the outgoing scene intact while its replacement loads. Titles with no usable artwork retain the normal cover and text fallback.

- A wide image fills the backdrop. If the game provides only an icon, Home frames that icon on the right with a fade behind the controls. If neither is available, the theme provides a plain backdrop.
- A separate logo or wheel takes the place of the title. When no usable logo is available, Home typesets the game’s name. It does not attempt to cut a logo out of a cover.
- The library reads the usual metadata icon and looks for conventionally named images in the package root, RomFS root and nearby artwork, control or menu directories. The NRO probe checks root files in its embedded RomFS. Discovery is bounded and does not scan internal game textures. Existing local library images remain readable.
- Supported image formats are PNG, JPEG, TGA and BMP up to 4096 pixels per side and 16 MiB per file. A damaged, missing or oversized image falls back to the local cover or title.

**VSync** enables the extra game frame pacing wait. Turning it off leaves the console’s display queue and guest synchronization in place. The panel leaves the configured texture filtering unchanged.

A dialog keeps the underlying scene at 1920 × 1080 until the renderer averages each 4 × 4 block. Horizontal and vertical Gaussian filters smooth the result. The panel, controls and type are then drawn at display resolution.

## Build and validation

`./tools/build.sh` copies the models, music, images, CA bundle and notices into the title's `ui/` directory. The [credits](../NOTICE.md) and `LICENSES/` also ship at the title root. Keep all of these files together. Open **About Mariachii** and press **Square** for **Licenses**. The model attribution is in [Controllers.txt](assets/Controllers.txt). The package includes notices for [Octicons](assets/LICENSE-octicons.txt), [flag-icons](assets/LICENSE-flag-icons.txt) and [Bootstrap Icons](assets/LICENSE-bootstrap-icons.txt).

The [in-app logo source](sources/launcher-logo.png) is the original artwork used for the header at revision `397dc3a`. It stays independent of the PS5 tile. Run `python3 -B tools/gen_ui_assets.py` with NumPy, Pillow, zstd and glslc to regenerate the logo, font atlas and UI shader arrays. In a standalone source archive this uses the included Noto Sans 2.015 weights. The developer checkout reads the same fonts from `/usr/share/fonts/noto/`.

The [interface glyphs](sources/glyphs.svg) include the GitHub mark under the [Octicons license](assets/LICENSE-octicons.txt). The reference rasterizer is librsvg 2.63.4. Run `rsvg-convert ui/sources/glyphs.svg -o ui/assets/glyphs.png` from the project root.

Run `tools/gen_locale_flags.sh /path/to/flag-icons-7.9.0.tgz` to regenerate the grid from the verified SVGs. The X mark is the [Bootstrap Icons 1.13.1 vector](https://github.com/twbs/icons/blob/v1.13.1/icons/twitter-x.svg) rendered at 96 × 96 in white for tinting by the UI.

Every build creates `dist/Mariachii-PS5.zip` from a fixed list of application files. The only bundled game records are CC0 labels and identifiers. Downloaded indexes, provider archives, game images and user files are excluded. Run `python3 -B tools/package_homebrew.py --check` to compare the ZIP with the staged release. The offline catalog's provenance and font licenses ship as [GameDB.txt](assets/GameDB.txt) and [LICENSE-GameDB.txt](assets/LICENSE-GameDB.txt).

To refresh the CC0 snapshot, use `python3 -B tools/gamedb_seed.py --candidate /tmp/gamedb-candidate.cc0`. Review the source, tag coverage, conflicting IDs and size before replacing `ui/assets/gamedb.cc0`. Update the retrieval date in the notice and the pinned SHA-256 in the generator. A normal build never downloads game records.

- The [standalone source package](../docs/releasing.md) builds Expat, MiniZip, FreeType, libpng and bzip2 from source. Developer builds reuse the shared SDK ports. `tools/build-artwork-http.sh` builds curl and mbedTLS in `build/artwork-http/` for the console. It reuses matching source archives and a CA bundle from local or sibling RetroArch download caches where available. Otherwise it fetches the pinned sources and bundle over HTTPS and checks their SHA-256 digests. Set `MARIACHII_CA_BUNDLE` to provide an updated PEM trust store.
- Regenerate the controller shaders with `python3 tools/gen_studio_shaders.py`. Use `python3 -c 'from tools.gen_ui_assets import build_shaders; build_shaders()'` for the shared UI shaders.
- The Linux test uses Vulkan, libpng, libopus, curl, Expat, MiniZip, FreeType and zlib. The artwork tests use generated metadata and a local transport. Run `ctest --test-dir build-host -R 'menu_native|gamedb_package' --output-on-failure`. To save full-resolution test images, run `./build-host/mariachii-menu-test /tmp/menu-preview` from the repository root after creating the output directory.
- For a console test, the existing `/data/mariachii/frontend_test.flag` accepts the single line `menu-only`. This runs a navigation and rotation sequence, captures `ui_export_*.ppm`, and exits without saving preferences or launching a game. Use `menu-art` to also exercise the real downloader, capture progress when available, inspect the first frame and settled artwork of up to thirteen selections, capture two follow-up frames and time a separate 30-move carousel run. It also renders the first-launch screen using an empty in-memory library, selects Japanese in a private configuration, captures the library after localization and restores the original language. The log reports first-frame misses separately from presentation timing. An empty flag still runs the launch test. Remove the test flag and retrieve and remove the captures afterwards.
- With games and artwork available, `menu-motion` exercises the intro, shelf, grid, gallery, wake input, favorite animation, diary, controller and launch cancellation using private settings. It exits without launching a title. The `ui_motion_move*.ppm` captures sample fourteen consecutive animation steps at 1/60 second intervals. Separate timing runs use the real console clock with no readback. Retrieve and remove the `ui_motion_*.ppm` files and the test flag afterwards.
- The `home-once` option opens Home even when a quick-launch file is present. The launcher removes this flag after presenting the first frame. The existing quick-launch file is unchanged. The standalone build keeps this shortcut and ignores the capture modes above. Only the developer build saves `ui_preview.ppm`. Retrieve and remove that preview after testing.
