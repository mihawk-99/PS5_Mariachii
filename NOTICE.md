# Mariachii · Credits and licenses

Copyright © 2026 Mihawk and contributors. Mariachii is free software under the [GNU GPL version 3](https://www.gnu.org/licenses/gpl-3.0.html). You may use, study, change and redistribute the program under that license. It is provided without warranty to the extent permitted by law. The full terms are in `LICENSE` in the source tree and `ui/LICENSE-Mariachii.txt` in the PS5 package.

Files marked `SPDX-License-Identifier: MIT` carry the [MIT notice](LICENSES/MIT.txt). Other file-specific notices and the licenses of the components below remain in effect. The program license does not grant rights to third-party brands, games, artwork or online services.

## Source and relinking

Inside `Mariachii-Source.tar.gz`, see `docs/component-origins.md` for each component’s editable sources, upstream project and modification history.

For an official PS5 release, find the `contentVersion` in `sce_sys/param.json` and choose that exact tag on the [Mariachii releases page](https://github.com/mihawk-99/PS5_Mariachii/releases). Download **Mariachii-Source.tar.gz** alongside **PPSA99021.zip**, free of charge, and check the pair against `SHA256SUMS`. Other distributors must provide the source for their own builds. The source package includes build instructions in `docs/releasing.md`. From About Mariachii, press Square for Licenses. Keep the matching source available when redistributing binaries.

**Mariachii uses code from [FFmpeg](https://ffmpeg.org/), licensed under the [GNU LGPL version 2.1 or later](LICENSES/LGPL-2.1.txt).** Copyright © 2000–2026 the FFmpeg developers. The standalone build statically links libavcodec, libavutil and libswscale from FFmpeg 9.0.2, together with [dav1d](LICENSES/dav1d.txt) 1.5.4. It uses the LGPL configuration with GPL, version 3 and nonfree options disabled. You can modify the libraries and relink Mariachii. You may reverse engineer the linked work to debug those changes.

From the Mariachii directory in the source package, run `./tools/build-media.sh --prepare`. Edit the files in `build/media/ffmpeg/` or `build/media/dav1d/`, then run `./tools/build-media.sh --build` and `MARIACHII_PUBLIC_BUILD=1 ./tools/build.sh`. The media script records the configuration and leaves your edits in place. For another compatible build, set `MARIACHII_FFMPEG_PREFIX` to its installation directory.

## Graphics and system software

| Component | Credits and terms |
| --- | --- |
| PS5_Lichii, Eden and yuzu | Shader compiler, texture helpers, compression wrapper and adapted texture shaders. Copyright 2018–2023 yuzu Emulator Project and 2025–2026 Eden Emulator Project. GPL-3.0-or-later with earlier GPL-2.0-or-later contributions and the notices below. See the [per-file credits and origin](LICENSES/Lichii-history.txt) and the license identifiers in each source file. Mariachii restored historical credits on 20 December 2026. |
| Shared code in Lichii | Copyright 2005–2012 Gekko Emulator, 2012–2014 Dolphin Emulator Project, 2012 PPSSPP Project and 2014–2015 Citra Emulator Project. Additional contributions by Tony Wasserka under the [BSD terms](LICENSES/BSD-3-Clause.txt) and GPL, Daniel James and Austin Appleby under [Boost 1.0](LICENSES/BSL-1.0.txt), and Jannik Vogel under [CC0](LICENSES/CC0-1.0.txt). See the respective source headers. |
| ASTC | CPU texture decoding includes work copyright 2016 The University of North Carolina at Chapel Hill, [Apache 2.0](LICENSES/Apache-2.0.txt). Mariachii adapted the GPU decoder and BC encoder for batched atlas layers on 19 December 2026. The editable shaders carry the original notices. |
| sirit and SPIR-V | The standalone build takes sirit directly from [db1f1e8](https://github.com/eden-emulator/sirit/tree/db1f1e8ab5e5c0ffd720f6d18f253978c37fb225). Copyright © 2019, 2021 sirit. The 23 selected compiler inputs match those in v1.0.5. See [BSD 3-Clause](LICENSES/BSD-3-Clause.txt). [SPIRV-Headers](LICENSES/SPIRV-Headers.txt) are by The Khronos Group. Vulkan headers are copyright 2015–2026 The Khronos Group Inc., [Apache 2.0](LICENSES/Apache-2.0.txt). |
| PS5_Mesa and RADV | [Driver authors and terms](LICENSES/Mesa.txt) and [component notices](LICENSES/Mesa-components.txt) for Berkeley SoftFloat, Fuchsia radix sort, zlib, xxHash and BLAKE3. BLAKE3 uses the [CC0 option](LICENSES/CC0-1.0.txt). The NAK encoding reference is copyright 2022 Collabora, Ltd. under the MIT license. |
| PS5 Payload SDK | Copyright 2024–2026 John Törnblom, 2026 Aleksei Kulaev and other contributors. Platform layer copyright 2026 Mihawk. GPL-3.0-or-later except where individual files specify other terms. See the [platform, dlmalloc, musl and TRE credits](LICENSES/SDK-platform.txt) and [FreeBSD notices](LICENSES/FreeBSD.txt). |
| PS5_Vulkan | Startup code, generated companion module and its manifests copyright 2026 BlackBearReloaded. Integration code copyright 2026 Mihawk-99. GPL-3.0-or-later. |
| LLVM | libc++, libc++abi and libunwind 18.1.8 and the selected compiler-rt 23.1.5 builtins. See [Apache 2.0 with LLVM exceptions](LICENSES/LLVM.txt) and [C++ runtime terms and contributors](LICENSES/LLVM-runtimes.txt). |

This product includes software developed by the University of California, Berkeley and its contributors. This product includes software developed by the NetBSD Foundation, Inc. and its contributors. This product includes software developed by Chris Provenzano. This product includes software developed by HD Associates, Inc and Jukka Antero Ukkonen.

## Audio, compression and networking

See the [media notices](LICENSES/Media-components.txt) for individual dav1d, FFmpeg, x264, rav1e and Opus contributions, including assembly and film grain code. The [library notices](LICENSES/Library-components.txt) cover additional Expat, FreeType, curl, Boost, SPIR-V, Unicode and FreeBSD contributions. The grants and disclaimers apply to their respective components.

- The [Opus codec](LICENSES/Opus.txt) includes work by Xiph.Org, Skype, the credited authors and other contributors.
- DualSense haptics: `platform/hd_haptics.h` renders the guest's HD rumble values for the controller's actuators after the DualSense synthesizer of [RenHDrum](https://github.com/trzz1214/RenHDrum) v0.7.1, copyright 2026 Three-Dola, under the [MIT terms](LICENSES/RenHDrum.txt) (RenHDrum is MIT or Apache 2.0; it credits parts of its DSP to Ryujinx's Ryuhdr, MIT). `platform/ps5/pad_haptics.cpp` plays them on the pad's vibration audio port in its advanced mode, as ProsperoEden (BlackBearReloaded, GPL-3.0-or-later) drives the DualSense's haptics.
- Mariachii selects the [BSD terms](LICENSES/Zstandard.txt) for Zstandard code offered under that choice by Meta Platforms, Inc. and affiliates. The standalone build generates the format-specific copy from [hexkyz/zstd at 02a8f10](https://github.com/hexkyz/zstd/tree/02a8f10c6f4acfcfba2e31e034fbae9f07938f96). Its source and original notices are in `sources/hexkyz-zstd/`. The build uses the CC0 combining script by Carl Woffenden, Numfum GmbH. The separate C++ adapter is part of the credited Eden code.
- [fmt](LICENSES/fmt.txt), [Boost](LICENSES/BSL-1.0.txt), [stb_image and stb_image_resize](LICENSES/stb.txt) retain their respective terms.
- curl, Mbed TLS, Expat and minizip notices ship in `ui/LICENSE-artwork-tools.txt`. Mbed TLS uses the [Apache 2.0 option](LICENSES/Apache-2.0.txt). The build script selects threading and platform entropy settings and adds Mariachii’s entropy adapter. In the standalone source package, Expat 2.11.0, FreeType 2.14.3, bzip2 1.0.8, libpng 1.6.59 and minizip from zlib 1.3.2 build from their respective sources. The current libpng notice is included in the same file.
- `ui/ca-bundle.crt` is the editable PEM bundle derived from [Mozilla certificate data](https://curl.se/docs/caextract.html), under the [Mozilla Public License 2.0](LICENSES/MPL-2.0.txt). The standard package uses the [unmodified bundle](https://gitlab.com/es-de/emulationstation-de/-/raw/50e4b600ae533d772bae3ff880d11a09b05dbe84/resources/certificates/curl-ca-bundle.crt) dated 13 August 2026. The source package includes that same file.

## Interface, artwork and data

The following notices are in `ui/` in the PS5 package and `ui/assets/` in the source tree.

- The gamepad adapts [PS5 Controller](https://sketchfab.com/3d-models/ps5-controller-b7bb9c5102a04cb0b1966c6d02bad7d6) by [Taohid Animation](https://sketchfab.com/taohidanimation), under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). Mariachii changed the geometry, materials, controls and markings. See `Controllers.txt` for the complete credit and modifications.
- `LICENSE-GameDB.txt` covers the Noto typefaces, FreeType, bzip2 and libpng. The Noto Sans files in `sources/fonts/` retain the SIL Open Font License 1.1. The glyph atlas uses their Medium, Bold and Black weights. `LICENSE-bootstrap-icons.txt`, `LICENSE-flag-icons.txt` and `LICENSE-octicons.txt` credit the icon sets. Brand names and marks identify their respective owners.
- `GameDB.txt` identifies the structured Wikidata labels and identifiers in `gamedb.cc0`, released under [CC0 1.0](LICENSES/CC0-1.0.txt). Separate provider terms apply to downloaded names, images and other content. No grant to republish them is implied.

See [Downloads and local data](DOWNLOADS.md) for automatic requests, shared caches and offline controls.

## Changes to distributed components

- **19 December 2026** · Mariachii adapted the graphics shaders for batched processing and the platform and media build scripts for standalone source builds. Source files identify the relevant upstream projects.
- **20 December 2026** · Mariachii restored historical shader and texture credits, expanded component notices and adapted the open SDK’s C++ build recipe for offline relinking. Alpha 1.1 uses the direct sirit and Zstandard inputs above and newly drawn face-button labels. The source archive identifies revisions in `SOURCE-INPUTS.txt` and describes selection and verification in `docs/component-origins.md`.

Mariachii is independent of Sony Interactive Entertainment, Nintendo and the providers named above. No affiliation or endorsement is implied.
