#!/usr/bin/env python3
"""Stage reviewed launcher and PS5 artwork and produce a reproducible homebrew ZIP."""
import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

from gamedb_seed import ROOT, SEED, check

TITLE = "PPSA99021"
ARCHIVE = ROOT / "dist/Mariachii-PS5.zip"
# Explicit list, so a stray file in LICENSES cannot enter a public release.
LICENSES = (
    "Apache-2.0", "BSD-3-Clause", "BSL-1.0", "CC-BY-4.0", "CC0-1.0", "FreeBSD",
    "LGPL-2.1", "LLVM", "LLVM-runtimes", "Library-components", "Lichii-history", "MIT", "MPL-2.0",
    "Media-components", "Mesa", "Mesa-components", "Opus", "RenHDrum",
    "SDK-platform", "SPIRV-Headers", "Zstandard", "dav1d", "fmt", "stb",
)
STATIC_UI = (
    "dual.m3d.zst", "joy.m3d.zst", "pro.m3d.zst", "Controllers.txt",
    "x-mark.png", "LICENSE-bootstrap-icons.txt",
    "glyphs.png", "rewards.png", "portraits.png", "mihawk.png", "flags.png", "LICENSE-flag-icons.txt",
    "portraits-fiesta.png", "portraits-legends.png", "portraits-snacks.png", "portraits-space.png",
    "window-seat.ogg", "star-quilt.ogg", "rainy-arcade.ogg", "tiny-tram.ogg",
    "LICENSE-octicons.txt", "gamedb.cc0", "GameDB.txt", "LICENSE-GameDB.txt",
    "titles-latin.zst", "titles-cjk.zst", "titles-thai.zst",
)
RUNTIME = (
    "eboot.bin", "sce_module/libc.prx",
    "ui/ca-bundle.crt", "ui/LICENSE-artwork-tools.txt",
)
# The PS5 reads these before Mariachii starts. Stage them even on builds
# where the executable hasn't changed and the linker doesn't run.
SOURCES = {
    "DOWNLOADS.md": "DOWNLOADS.md",
    "NOTICE.md": "NOTICE.md",
    **{f"LICENSES/{name}.txt": f"LICENSES/{name}.txt" for name in LICENSES},
    "sce_sys/param.json": "platform/ps5/sce_sys/param.json",
    "sce_sys/icon0.png": "platform/ps5/sce_sys/icon0.png",
    "sce_sys/pic0.dds": "platform/ps5/sce_sys/pic0.dds",
    "sce_sys/pic1.dds": "platform/ps5/sce_sys/pic1.dds",
    "ui/LICENSE-Mariachii.txt": "LICENSE",
    **{"ui/" + name: "ui/assets/" + name for name in STATIC_UI},
}
MEMBERS = tuple(sorted((*RUNTIME, *SOURCES)))


def check_title(data):
    param = json.loads(data)
    if not isinstance(param, dict) or param.get("titleId") != TITLE or \
            param.get("contentId") != f"IV0000-{TITLE}_00-PS5MARIACHII0000":
        raise ValueError(f"Expected the Mariachii title and content IDs for {TITLE}")
    version = param.get("contentVersion")
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]{2}\.[0-9]{3}\.[0-9]{3}", version):
        raise ValueError("Expected a PS5 contentVersion in NN.NNN.NNN format")


def read(root, relative):
    path = root / relative
    if path.is_symlink() or path.resolve() != root.resolve() / relative or not path.is_file():
        raise ValueError(f"Missing or linked release file {relative}")
    data = path.read_bytes()
    if not data:
        raise ValueError(f"Empty release file {relative}")
    if relative == "ui/gamedb.cc0":
        check(data)
    if relative == "sce_sys/param.json":
        check_title(data)
    return data


def stage(root):
    # Never derive the allowed files from the contents of dist or a user cache.
    check(SEED.read_bytes())
    if root.is_symlink():
        raise ValueError("Refusing to stage assets through a link")
    for name, source in SOURCES.items():
        file = root / name
        target = file.parent
        if target.is_symlink() or file.is_symlink():
            raise ValueError(f"Refusing linked release resource {name}")
        target.mkdir(exist_ok=True, parents=True)
        data = read(ROOT, source)
        if not file.is_file() or file.read_bytes() != data:
            with tempfile.NamedTemporaryFile(dir=target, delete=False) as temp:
                temp.write(data)
            os.chmod(temp.name, 0o644)
            os.replace(temp.name, file)


def verify(path, root):
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != [TITLE + "/" + key for key in MEMBERS]:
            raise ValueError("Missing, duplicate or unapproved file in homebrew ZIP")
        for key in MEMBERS:
            packed = z.read(TITLE + "/" + key)
            if key in SOURCES and read(ROOT, SOURCES[key]) != packed:
                raise ValueError(f"Stale or altered source asset {key}")
            if read(root, key) != packed:
                raise ValueError(f"Release content differs for {key}")


def package(root, output):
    if root.is_symlink():
        raise ValueError("Linked staging directory")
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        with zipfile.ZipFile(pending, "w") as z:
            for key in MEMBERS:
                data = read(root, key)
                info = zipfile.ZipInfo(TITLE + "/" + key)
                info.external_attr = (0o100755 if key == "eboot.bin" else 0o100644) << 16
                if not key.endswith((".ogg", ".zst", ".png", ".cc0")):
                    info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, data)
        verify(pending, root)
        pending.chmod(0o644)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="verify the existing archive without writing")
    modes.add_argument("--title-id", action="store_true", help="print the validated install folder name")
    args = parser.parse_args()
    check_title(read(ROOT, SOURCES["sce_sys/param.json"]))
    if args.title_id:
        print(TITLE)
        return
    root = ARCHIVE.parent / TITLE
    if args.check:
        verify(ARCHIVE, root)
    else:
        stage(root)
        package(root, ARCHIVE)
    print(f"Verified {ARCHIVE.name} ({len(MEMBERS)} files)  SHA256 {hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        sys.exit(f"Homebrew package error: {error}")
