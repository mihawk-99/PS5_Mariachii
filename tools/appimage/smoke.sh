#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mariachii contributors
# SPDX-License-Identifier: GPL-3.0-only
# Start an AppImage on a virtual display with Mesa's software Vulkan driver and check that it presents frames.
# Needs xvfb, mesa-vulkan-drivers and libvulkan1. Usage: smoke.sh FILE.AppImage [SCREENSHOT.png]
set -euo pipefail
image=$(readlink -f "$1")
shot=${2:-}
work=$(mktemp -d)
trap 'kill $(jobs -p) 2> /dev/null || true; wait 2> /dev/null || true; rm -rf "$work"' EXIT

icd=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json | head -1)
exec 3> "$work/display"
Xvfb -displayfd 3 -screen 0 1920x1080x24 > "$work/xvfb.log" 2>&1 &
for _ in {1..50}; do [[ -s $work/display ]] && break; sleep .1; done
DISPLAY=":$(cat "$work/display")"
export DISPLAY

env -u MARIACHII_APP HOME="$work" XDG_DATA_HOME="$work/data" TMPDIR="$work" VK_DRIVER_FILES="$icd" VK_ICD_FILENAMES="$icd" \
    MARIACHII_NO_AUDIO=1 MARIACHII_DM_MIB=4096 APPIMAGE_EXTRACT_AND_RUN=1 "$image" > "$work/log" 2>&1 &
pid=$!
ok=0
for _ in {1..45}; do
    sleep 1
    kill -0 "$pid" 2> /dev/null || break
    if [[ $(grep -c 'present_meter: fps=' "$work/log") -ge 5 ]]; then ok=1; break; fi
done
if [[ -n $shot ]] && command -v import > /dev/null; then import -window root "$shot" || true; fi
if [[ $ok == 1 && ! -d $work/data/mariachii/roms ]]; then echo "smoke.sh: the data folder is missing" >&2; ok=0; fi
if [[ $ok == 1 ]] && grep -qi 'certificate bundle unavailable\|asset.*missing' "$work/log"; then echo "smoke.sh: missing assets" >&2; ok=0; fi
if [[ $ok != 1 ]]; then
    echo "smoke.sh: FAILED" >&2
    tail -60 "$work/log" >&2
    exit 1
fi
grep 'present_meter: fps=' "$work/log" | tail -2
echo "smoke.sh: OK"
