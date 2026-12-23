#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mariachii contributors
# SPDX-License-Identifier: GPL-3.0-only
# Run build.sh in a clean Ubuntu 22.04, as CI does. Uses Docker or Podman, or a chroot through sudo.
# Results: dist/linux. Caches: build/appimage-local (safe to delete with sudo).
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cache="$root/build/appimage-local"
tree="$cache/tree"
mkdir -p "$tree" "$root/dist/linux"

version=$(sed -n 's/.*"contentVersion": "\([0-9.]*\)".*/\1/p' "$root/platform/ps5/sce_sys/param.json")
commit=$(git -C "$root" rev-parse --short=7 HEAD)
[[ -z $(git -C "$root" status --porcelain) ]] || commit+=-dirty
version=${MARIACHII_VERSION:-$version-$commit}
epoch=$(git -C "$root" log -1 --format=%ct)

# Copy tracked and new files only, so private captures and ignored files never reach the source archive.
list=$(mktemp)
trap 'rm -f "$list"' EXIT
(cd "$root" && git ls-files -z -co --exclude-standard | while IFS= read -r -d '' f; do
    if [[ -e $f ]]; then printf '%s\0' "$f"; fi; done) > "$list"
find "$tree" -mindepth 1 -maxdepth 1 ! -name build ! -name dist -exec rm -rf {} +
tar -C "$root" --null -T "$list" -cf - | tar -C "$tree" -xf -

run=(env MARIACHII_VERSION="$version" SOURCE_DATE_EPOCH="$epoch" JOBS="${JOBS:-$(nproc)}" OUT=/out \
    MARIACHII_PUBLIC_BUILD="${MARIACHII_PUBLIC_BUILD:-1}" bash /work/tools/appimage/build.sh)
engine=$(command -v podman || command -v docker || true)
if [[ -n $engine ]]; then
    "$engine" run --rm -v "$tree:/work" -v "$root/dist/linux:/out" ubuntu:22.04 "${run[@]}"
else
    base="$cache/ubuntu-22.04"
    if [[ ! -f $base/.ready ]]; then
        archive="$cache/ubuntu-base.tar.gz"
        curl --proto '=https' -fsSL -o "$archive" \
            https://cdimage.ubuntu.com/ubuntu-base/releases/22.04/release/ubuntu-base-22.04.5-base-amd64.tar.gz
        echo "242cd8898b33ea806ef5f13b1076ed7c76f9f989d18384452f7166692438ff1a  $archive" | sha256sum --check --status
        sudo mkdir -p "$base"
        sudo tar -xpf "$archive" --numeric-owner -C "$base"
        sudo mkdir -p "$base/work" "$base/out"
        sudo touch "$base/.ready"
    fi
    # The mounts live in a private namespace and disappear with it.
    sudo unshare --mount --pid --fork bash -c '
        set -e
        base=$1 tree=$2 out=$3
        shift 3
        mount --bind "$tree" "$base/work"
        mount --bind "$out" "$base/out"
        mount -t proc proc "$base/proc"
        mount -t tmpfs tmpfs "$base/tmp"
        for dev in null zero full random urandom; do
            touch "$base/dev/$dev"
            mount --bind "/dev/$dev" "$base/dev/$dev"
        done
        cat /etc/resolv.conf > "$base/etc/resolv.conf"
        exec chroot "$base" /usr/bin/env -i HOME=/root PATH=/usr/sbin:/usr/bin:/sbin:/bin "$@"
    ' bash "$base" "$tree" "$root/dist/linux" "${run[@]}"
    sudo chown -R "$(id -u):$(id -g)" "$root/dist/linux"
fi
