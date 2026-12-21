<h1 align="center">
  <img src="docs/artwork/mariachii.webp" width="100%" alt="Mariachii">
</h1>

<p align="center">
  <a href="#getting-started"><img src="docs/artwork/badges/platform.svg" alt="Platform — PS5 and PS5 Pro"></a>
  <a href="docs/gpu-architecture.md"><img src="docs/artwork/badges/graphics.svg" alt="Graphics — Vulkan 1.3"></a>
  <a href="docs/kernel-and-threading.md"><img src="docs/artwork/badges/emulation.svg" alt="High-level emulation (HLE)"></a>
  <a href="LICENSE"><img src="docs/artwork/badges/license.svg" alt="License — GNU GPL v3"></a>
</p>

<p align="center">
  <strong>Open-source Switch 2 emulation for PlayStation 5 and PS5&nbsp;Pro</strong><br>
  Created by <a href="https://github.com/mihawk-99">mihawk-99</a> &nbsp;·&nbsp; <a href="https://x.com/Mihawk9_9">@Mihawk9_9 on X</a>
</p>

<p align="center">
  <a href="docs/releases/alpha-1.1.md">Alpha 1.1 notes</a> &nbsp;·&nbsp;
  <a href="README.fr.md" lang="fr">Français</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#compatibility">Compatibility</a> &nbsp;·&nbsp;
  <a href="#getting-started">Getting started</a> &nbsp;·&nbsp;
  <a href="#library-and-controls">Library and controls</a> &nbsp;·&nbsp;
  <a href="#contributing">Contributing</a> &nbsp;·&nbsp;
  <a href="#license-and-third-party-terms">License</a>
</p>

<p align="center">
  <img src="docs/artwork/important-warning.svg" width="100%" alt="Important warning about piracy and permitted software">
</p>

## Mariachii is an independent homebrew project, not a piracy project.

- **Piracy is not condoned.**
- **Use only software you’re authorized to run and copy.** This includes any updates, add-ons and local copies needed during play. An unencrypted file alone tells you nothing about those permissions.
- **No commercial games or guest system files are bundled.** Mariachii uses high-level emulation (HLE) to provide the system services that software calls. You don’t need a guest console firmware dump, guest BIOS or game decryption keys.
- **No game decryption.** Mariachii does not import game decryption keys, decrypt encrypted game packages or provide tools to bypass their copy protection.
- **Keep unauthorized copies and links out of this project.** Don’t request or share proprietary games, firmware, keys or instructions for bypassing access controls anywhere in this project.

---

Mariachii is an independent NX2 emulator for **PS5 and PS5 Pro**. It runs supported, unencrypted Switch 2 software directly on the console, with DualSense controls, audio and per-game saves. Once installed, you can play offline.

**We built the core runtime from the ground up for PS5.** Mariachii started as a separate project with its own CPU translator, kernel, memory manager and parallel renderer. It integrates open-source code from PS5_Lichii, Eden and the yuzu Emulator Project, including the shader compiler, texture helpers and graphics definitions. See the [component credits](NOTICE.md) and [per-file acknowledgments](LICENSES/Lichii-history.txt).

## Architecture

Mariachii translates the game’s ARM64 instructions for the PS5 processor. Its graphics engine groups drawing commands into batches that four workers can prepare in parallel. The engine preserves the order the game expects and can start reading the next frame’s commands while the workers finish the current one.

<a href="docs/artwork/architecture.svg">
  <img src="docs/artwork/architecture.svg" width="100%" alt="Mariachii architecture. The loader starts the game. The CPU and kernel run it using guest memory. The renderer decodes graphics commands, records work in parallel and submits the frame to the PS5 for display.">
</a>

<p align="center">
  <a href="docs/artwork/architecture.svg">Full-size diagram</a> &nbsp;·&nbsp;
  <a href="docs/architecture.md">Architecture guide</a> &nbsp;·&nbsp;
  <a href="docs/gpu-architecture.md">Graphics pipeline</a>
</p>

## Compatibility

**Mariachii is experimental.** Most testing has been on PS5 Pro. Some programs run well, while others have rendering errors, freeze during area changes or fail to start. Performance varies by software, scene and console model.

Sustained 60 FPS remains a goal. Current priorities include loading textures on time, reducing stutter during area changes and preventing memory exhaustion in long sessions.

## Getting started

You’ll need a PS5 or PS5 Pro already configured to run homebrew. Check the terms that apply to your console and software. Mariachii does not configure system software or provide platform authorization.

**The first time each player opens Home**, press **Cross** to continue with automatic downloads or **Circle** to use Home offline for everyone. Use **L1/R1** to read the notice in another language before any request. [What gets downloaded?](DOWNLOADS.md)

1. **Install Mariachii.** Extract `PPSA99021.zip` and copy the entire `PPSA99021` folder to `/data/homebrew/` on your console. To build the same version yourself, use the accompanying `Mariachii-Source.tar.gz` and [source build guide](docs/releasing.md).
2. **Add your software.** Place `.nro` homebrew applications or supported unencrypted `.nup` packages in `/data/mariachii/roms/` on the console or in `mariachii/roms/` at the root of a USB drive. Packages can combine base files, updates and additional content automatically. Mariachii cannot verify purchases or grant access rights.
3. **Launch a title.** Open Mariachii from your homebrew launcher. If the library is empty, choose **Refresh library**. Select a title with **Cross**. The default shortcut to return to the library is **Touchpad + L1**.

**Saves** stay on the console, even when software runs from USB. The first player’s saves live in `/data/mariachii/save/`. Other players use `/data/mariachii/profiles/<number>/save/`. Back up each player’s saves before testing a new build.

## Library and controls

- **Mariachii GameDB.** The library reads each game’s internal information and uses its application ID to look up missing titles. Choose from 20 languages under **Settings → Language**. Menus and available title translations follow your choice without changing the in-game language. To play a game in another language, press Square on the game and choose **Game language**.
- **DualSense.** Inspect the controller in 3D, test sticks and triggers, and remap buttons under **Settings → Controllers**. Remapping changes gameplay controls while menu navigation stays the same.
- **Display.** Adjust VSync under **Graphics & Display**. The **Performance Overlay** shows frame rate and live shader compilation in Full mode. You can simplify it or turn it off in Settings.

### Downloads and offline play

You can browse and play offline. **Settings → Graphics & Display → Offline mode** pauses name, artwork and event downloads for all players. The built-in catalog and previously saved content remain available. You can also create an empty `/data/mariachii/offline.mode` file before startup.

- **Download names & artwork** is on by default. Mariachii looks up missing names on Switchbrew and downloads metadata, logos and backgrounds from LaunchBox. You can turn this off for each player in **Settings → Graphics & Display**.
- **Download events** is on by default. Home checks GitHub Pages for updates. You can turn this off separately in the same menu.

These services can see your IP address and the files requested. Image requests can identify games you haven’t played. Home matches catalogs locally and does not upload your saves, library file or paths. **Clear artwork cache** in the same menu removes downloaded names and artwork for all players. To keep the cache from refilling, turn on Offline mode first. See the [English and French guide](DOWNLOADS.md).

## Contributing

Mariachii accepts contributions through [pull requests](https://github.com/mihawk-99/PS5_Mariachii/pulls) only. GitHub Issues are disabled.

Describe what changed and how you tested it. For performance improvements, include your console model and before-and-after measurements. Keep game files and private saves out of pull requests. The [developer guide](docs/README.md) covers the architecture, test suite and performance measurements.

For code or artwork from another project, link the original version, explain what you changed and include its license and credits. Share only material you have permission to contribute and redistribute.

## License and third-party terms

Mariachii is free software under the [GNU General Public License, version 3](LICENSE), provided without warranty to the extent permitted by law. You may modify and redistribute it under those terms. Individual files, third-party software and assets retain their [own notices and licenses](NOTICE.md).

**Mariachii uses code from [FFmpeg](https://ffmpeg.org/) under the [GNU LGPL version 2.1 or later](LICENSES/LGPL-2.1.txt).** The matching `Mariachii-Source.tar.gz` goes alongside each public PS5 ZIP. It includes source and [instructions for rebuilding and relinking](docs/releasing.md), including with modified media libraries.

See the [component origins](docs/component-origins.md), [controller credits](ui/assets/Controllers.txt), [fonts and data providers](ui/assets/LICENSE-GameDB.txt) and [offline catalog](ui/assets/GameDB.txt). Downloading content gives you no additional rights to publish it. For attribution or rights concerns, [contact Mihawk](https://x.com/Mihawk9_9) with the file name, version and relevant details.

All trademarks belong to their respective owners. Mariachii is independent of Sony Interactive Entertainment and Nintendo. Neither company sponsors or endorses the project.

This product includes software developed by the University of California, Berkeley and its contributors. This product includes software developed by the NetBSD Foundation, Inc. and its contributors. This product includes software developed by Chris Provenzano. This product includes software developed by HD Associates, Inc and Jukka Antero Ukkonen.

<p align="center"><img src="docs/artwork/tram-line.svg" width="100%" alt=""></p>

<p align="center">
  <a href="ui/README.md#using-the-launcher">Controls</a> &nbsp;·&nbsp;
  <a href="https://github.com/mihawk-99">GitHub</a> &nbsp;·&nbsp;
  <a href="https://x.com/Mihawk9_9">X</a> &nbsp;·&nbsp;
  <a href="LICENSE">GNU GPL v3</a>
</p>
