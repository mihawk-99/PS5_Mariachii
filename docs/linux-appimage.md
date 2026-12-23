# Linux AppImage

One file that runs Mariachii on x86-64 Linux. It contains the program, its interface files and the MihawkGen weights.

**Needs:** glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36, SteamOS 3.5, Bazzite), an AMD Ryzen or 4th generation Intel Core processor or newer, a Vulkan driver, and X11 or XWayland.

**Not there yet:** controllers and the keyboard aren't read, and game videos aren't decoded. The window is fixed at 1920 × 1080.

## Build

| Where | How |
| --- | --- |
| Your computer | `tools/appimage/local.sh`. Uses Docker or Podman, or a chroot through `sudo`. |
| GitHub | Run the **Linux AppImage** workflow by hand, or push a tag such as `linux-01.000.004`. A tag prepares a draft prerelease for you to review and publish. |

Both run `tools/appimage/build.sh` in Ubuntu 22.04. Results go to `dist/linux`:

- `Mariachii-VERSION-x86_64.AppImage`
- `Mariachii-VERSION-Linux-Source.tar.gz`: publish it beside the AppImage, as [GPLv3 section 6](https://www.gnu.org/licenses/gpl-3.0.html#section6) requires.
- `Mariachii-VERSION-x86_64.debug`: symbols for crash reports. Keep it, no need to publish.
- `SHA256SUMS`

`tools/appimage/smoke.sh FILE` starts an AppImage on a virtual display with software rendering and checks that it draws frames. CI does this on Ubuntu 24.04.

## Files and settings

Games go in `~/.local/share/mariachii/roms`. Settings, saves and caches live beside that folder.

| Variable | Effect |
| --- | --- |
| `MARIACHII_DATA` | Use another data folder. |
| `MARIACHII_DM_MIB` | Emulated console memory in MiB. The default is 10240. |
| `MARIACHII_REFRESH_HZ` | Refresh rate of the screen, 30 to 240. The default is 60. |
| `MARIACHII_NO_AUDIO` | Run without sound. |
| `MARIACHII_DEBUG` | `1` opens the debug server to this computer, `lan` to the network. It has no password. Only in developer builds, made with `MARIACHII_PUBLIC_BUILD=0`. |

Without FUSE, start it with `--appimage-extract-and-run`.

## How it works

`host/linux/paths.cpp` redirects `/data/mariachii` and `/app0` at link time. A new kind of file call needs an entry there and in `host/linux/title.cmake`. Libraries are static, except glibc, libstdc++, X11 and the Vulkan loader, which must match the computer's graphics driver. Downloads are pinned by SHA-256 in `build.sh`.
