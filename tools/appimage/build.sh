#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mariachii contributors
# SPDX-License-Identifier: GPL-3.0-only
# Build the Linux AppImage. Run as root on Ubuntu 22.04: its glibc 2.35 is the oldest the result supports.
# CI does this in a container. On any other computer use local.sh.
#   MARIACHII_VERSION  version in the file names   OUT  destination   JOBS  parallel compilers
#   MARIACHII_PUBLIC_BUILD=0  developer build with the debug server
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
work="$root/build/appimage"
out=${OUT:-$root/dist/linux}
jobs=${JOBS:-$(nproc)}
version=${MARIACHII_VERSION:-$(sed -n 's/.*"contentVersion": "\([0-9.]*\)".*/\1/p' "$root/platform/ps5/sce_sys/param.json")}
[[ $version =~ ^[A-Za-z0-9._-]+$ ]] || { echo "build.sh: bad version '$version'" >&2; exit 1; }
name="Mariachii-$version-x86_64"
prefix="$work/deps"
mkdir -p "$work/downloads" "$work/src" "$prefix"/{include/minizip,lib/pkgconfig,share/licenses} "$out"

# Every download is pinned. Change a version and its checksum together.
fetch() { # file sha256 url
    local file="$work/downloads/$1"
    if [[ ! -f $file ]]; then
        curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 -o "$file.part" "$3"
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "$2" "$file" | sha256sum --check --status || { echo "build.sh: bad checksum for $1" >&2; exit 1; }
}
step() { printf '\n==> %s\n' "$*"; }
logged() { # log command...
    local log="$work/$1.log"
    shift
    "$@" > "$log" 2>&1 || { tail -40 "$log" >&2; exit 1; }
}

step "Build tools"
export DEBIAN_FRONTEND=noninteractive
packages=(ca-certificates curl xz-utils bzip2 file g++-12 make meson ninja-build pkg-config perl python3
    libx11-dev libvulkan-dev squashfs-tools)
if ! dpkg -s "${packages[@]}" > /dev/null 2>&1; then
    logged apt sh -c 'apt-get update && apt-get install -y --no-install-recommends "$@"' sh "${packages[@]}"
fi
fetch cmake.tar.gz 0dc2e9a6860f06bf10bd8fadc03e35d9eeb4df46e33763a7e480e987758f385c \
    https://github.com/Kitware/CMake/releases/download/v3.31.12/cmake-3.31.12-linux-x86_64.tar.gz
fetch runtime 2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d \
    https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64
[[ -d $work/cmake ]] || { mkdir "$work/cmake"; tar -xf "$work/downloads/cmake.tar.gz" --strip-components=1 -C "$work/cmake"; }
export PATH="$work/cmake/bin:$PATH" CC=gcc-12 CXX=g++-12
export PKG_CONFIG_PATH="$prefix/lib/pkgconfig" PKG_CONFIG_ARGN=--static

# The library sources of the official release. The Linux source archive carries them in sources/.
sources="$root/sources"
if [[ ! -d $sources ]]; then
    step "Library sources"
    fetch Mariachii-Source.tar.gz 3e6cc7b9ca66e273ccaaef7dd31de8a7d449631030ce5e108943f6e1d35f482e \
        https://github.com/mihawk-99/PS5_Mariachii/releases/download/01.000.004/Mariachii-Source.tar.gz
    sources="$work/sources"
    if [[ ! -d $sources ]]; then
        rm -rf "$sources.part"
        mkdir "$sources.part"
        tar -xf "$work/downloads/Mariachii-Source.tar.gz" --no-same-owner --strip-components=2 -C "$sources.part" \
            PS5_Mariachii/sources/{PS5_Lichii,PS5_Mesa/include/{vulkan,vk_video}} \
            PS5_Mariachii/sources/{bzip2-1.0.8.tar.gz,curl-8.22.0.tar.bz2,curl-ca-bundle-50e4b600ae53.crt} \
            PS5_Mariachii/sources/{expat-2.11.0,freetype-2.14.3,fribidi-1.0.18,libpng-1.6.59}.tar.xz \
            PS5_Mariachii/sources/{mbedtls-3.6.7.tar.bz2,zlib-1.3.2.tar.gz}
        mv "$sources.part" "$sources"
    fi
fi
cpm="$sources/PS5_Lichii/.cache/cpm"

# Everything the title uses is linked statically, except what must match the computer: glibc, libstdc++,
# X11 and the Vulkan loader. Bundled copies of zlib, zstd or expat would also be picked up by the driver.
flags="-O2 -DNDEBUG -fPIC -ffunction-sections -fdata-sections -ffile-prefix-map=$root=."
unpack() { # name archive
    [[ -d $work/src/$1 ]] && return
    rm -rf "$work/src/$1.part"
    mkdir "$work/src/$1.part"
    tar -xf "$sources/$2" --no-same-owner --strip-components=1 -C "$work/src/$1.part"
    mv "$work/src/$1.part" "$work/src/$1"
}
port() { # name source cmake-args...
    local name=$1 source=$2
    shift 2
    cmake -S "$source" -B "$work/obj/$name" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
        -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_C_FLAGS_RELEASE="$flags" \
        -DBUILD_SHARED_LIBS=OFF "$@"
    cmake --build "$work/obj/$name" -j "$jobs" --target install
}
build_mbedtls() {
    cd "$work/src/mbedtls"
    python3 scripts/config.py set MBEDTLS_THREADING_C
    python3 scripts/config.py set MBEDTLS_THREADING_PTHREAD
    make -C library -j"$jobs" CFLAGS="$flags" libmbedtls.a libmbedx509.a libmbedcrypto.a
    cp library/libmbed{tls,x509,crypto}.a "$prefix/lib/"
    cp -R include/mbedtls include/psa "$prefix/include/"
}
build_curl() {
    cd "$work/src/curl"
    CFLAGS="$flags" CPPFLAGS="-I$prefix/include" LDFLAGS="-L$prefix/lib" ./configure --prefix="$prefix" \
        --enable-static --disable-shared --with-mbedtls="$prefix" --without-ca-bundle --without-ca-path \
        --without-zlib --without-brotli --without-zstd --without-libpsl --without-libidn2 --without-nghttp2 \
        --without-nghttp3 --without-ngtcp2 --without-libssh2 --without-librtmp --disable-ldap --disable-ldaps \
        --disable-rtsp --disable-dict --disable-telnet --disable-tftp --disable-pop3 --disable-imap --disable-smtp \
        --disable-gopher --disable-mqtt --disable-file --disable-ftp --disable-smb --disable-ipfs --disable-manual \
        --disable-docs --disable-ntlm --disable-unix-sockets --disable-dependency-tracking
    make -j"$jobs" -C lib install
    make -C include install
    make install-pkgconfigDATA
}
build_deps() {
    port zlib "$work/src/zlib" -DZLIB_BUILD_SHARED=OFF -DZLIB_BUILD_TESTING=OFF
    port opus "$cpm/opus/a3f0ec02b3" -DOPUS_BUILD_TESTING=OFF -DOPUS_BUILD_PROGRAMS=OFF
    port expat "$work/src/expat" -DEXPAT_SHARED_LIBS=OFF -DEXPAT_BUILD_TESTS=OFF -DEXPAT_BUILD_TOOLS=OFF \
        -DEXPAT_BUILD_EXAMPLES=OFF -DEXPAT_BUILD_DOCS=OFF
    local zargs=(-DZLIB_LIBRARY="$prefix/lib/libz.a" -DZLIB_INCLUDE_DIR="$prefix/include")
    port png "$work/src/png" -DPNG_SHARED=OFF -DPNG_TESTS=OFF -DPNG_TOOLS=OFF "${zargs[@]}"
    port freetype "$work/src/freetype" -DFT_DISABLE_HARFBUZZ=ON -DFT_DISABLE_BROTLI=ON -DFT_DISABLE_BZIP2=ON \
        -DFT_REQUIRE_PNG=ON -DFT_REQUIRE_ZLIB=ON "${zargs[@]}" \
        -DPNG_LIBRARY="$prefix/lib/libpng16.a" -DPNG_PNG_INCLUDE_DIR="$prefix/include"
    rm -rf "$work/obj/fribidi"
    CFLAGS="$flags" meson setup "$work/obj/fribidi" "$work/src/fribidi" --prefix="$prefix" --libdir=lib \
        --buildtype=release --default-library=static -Ddocs=false -Dbin=false -Dtests=false --wrap-mode=nodownload
    ninja -j "$jobs" -C "$work/obj/fribidi" install

    # minizip has no usable build of its own.
    local mini="$work/src/zlib/contrib/minizip" file
    mkdir -p "$work/obj/minizip"
    for file in ioapi mztools unzip zip; do
        $CC $flags -DNOUNCRYPT -DNOCRYPT -I"$prefix/include" -c "$mini/$file.c" -o "$work/obj/minizip/$file.o"
    done
    ar rcs "$prefix/lib/libminizip.a" "$work"/obj/minizip/*.o
    cp "$mini"/{ioapi,ints,unzip,zip}.h "$prefix/include/minizip/"
    printf '%s\n' "Name: minizip" "Description: minizip" "Version: 1.3.2" "Requires: zlib" \
        "Libs: -L$prefix/lib -lminizip" "Cflags: -I$prefix/include/minizip -I$prefix/include" \
        > "$prefix/lib/pkgconfig/minizip.pc"

    (build_mbedtls)
    (build_curl)
    cp -R "$sources/PS5_Mesa/include/"{vulkan,vk_video} "$prefix/include/"
}
stamp=$(sha256sum "$0" | cut -d' ' -f1)
if [[ $(cat "$prefix/stamp" 2> /dev/null) != "$stamp" ]]; then
    step "Libraries"
    unpack expat expat-2.11.0.tar.xz
    unpack png libpng-1.6.59.tar.xz
    unpack freetype freetype-2.14.3.tar.xz
    unpack fribidi fribidi-1.0.18.tar.xz
    unpack zlib zlib-1.3.2.tar.gz
    unpack mbedtls mbedtls-3.6.7.tar.bz2
    unpack curl curl-8.22.0.tar.bz2
    set -E
    trap 'tail -40 "$work/libraries.log" >&2' ERR
    build_deps > "$work/libraries.log" 2>&1
    trap - ERR
    set +E
    echo "$stamp" > "$prefix/stamp"
fi

step "Mariachii $version"
cmake -S "$root/host" -B "$work/title" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMARIACHII_LINUX_TITLE_ONLY=ON \
    -DMARIACHII_PUBLIC_BUILD="${MARIACHII_PUBLIC_BUILD:-1}" \
    -DLICHII_DIR="$sources/PS5_Lichii" -DCMAKE_PREFIX_PATH="$prefix" \
    -DCMAKE_C_FLAGS="-I$prefix/include -ffile-prefix-map=$root=." \
    -DCMAKE_CXX_FLAGS="-I$prefix/include -ffile-prefix-map=$root=." \
    -DCMAKE_EXE_LINKER_FLAGS="-L$prefix/lib -Wl,--build-id" > "$work/configure.log" || { tail -40 "$work/configure.log" >&2; exit 1; }
cmake --build "$work/title" -j "$jobs" --target mariachii-linux

step "AppDir"
app="$work/AppDir"
share="$app/usr/share"
rm -rf "$app"
mkdir -p "$app/usr/bin" "$share"/{applications,icons/hicolor/512x512/apps,licenses/mariachii,mariachii/{ui,framegen}}
exe="$app/usr/bin/mariachii-linux"
objcopy --strip-all "$work/title/mariachii-linux" "$exe"
objcopy --only-keep-debug --compress-debug-sections "$work/title/mariachii-linux" "$out/$name.debug"

# Only libraries every desktop has may be needed from outside, at versions our oldest target provides.
allowed=' libX11.so.6 libvulkan.so.1 libstdc++.so.6 libgcc_s.so.1 libm.so.6 libc.so.6 ld-linux-x86-64.so.2 '
for lib in $(objdump -p "$exe" | awk '$1 == "NEEDED" {print $2}'); do
    [[ $allowed == *" $lib "* ]] || { echo "build.sh: unexpected shared library $lib" >&2; exit 1; }
done
glibc=$(objdump -T "$exe" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1)
[[ $(printf '%s\n' "$glibc" GLIBC_2.35 | sort -V | tail -1) == GLIBC_2.35 ]] || { echo "build.sh: needs $glibc" >&2; exit 1; }
echo "Needs $glibc and $(objdump -T "$exe" | grep -o 'GLIBCXX_[0-9.]*' | sort -uV | tail -1)"

cp "$root"/ui/assets/* "$share/mariachii/ui/"
cp "$root/LICENSE" "$share/mariachii/ui/LICENSE-Mariachii.txt"
cp "$sources/curl-ca-bundle-50e4b600ae53.crt" "$share/mariachii/ui/ca-bundle.crt"
cp "$root/gpu/framegen/models/network.fgw" "$share/mariachii/framegen/"
for item in curl:COPYING mbedtls:LICENSE expat:COPYING png:LICENSE zlib:LICENSE freetype:LICENSE.TXT freetype:docs/FTL.TXT fribidi:COPYING; do
    printf '\n===== %s =====\n\n' "${item%%:*}"
    cat "$work/src/${item%%:*}/${item#*:}"
done > "$share/mariachii/ui/LICENSE-artwork-tools.txt"
cp -R "$root/LICENSE" "$root/LICENSES" "$root/NOTICE.md" "$root/DOWNLOADS.md" "$share/licenses/mariachii/"
cp "$root/platform/ps5/sce_sys/icon0.png" "$share/icons/hicolor/512x512/apps/mariachii.png"
cp "$root/platform/ps5/sce_sys/icon0.png" "$app/mariachii.png"
ln -s mariachii.png "$app/.DirIcon"
cp "$root/tools/appimage/mariachii.desktop" "$share/applications/"
sed "s/^Terminal=.*/&\nX-AppImage-Version=$version/" "$root/tools/appimage/mariachii.desktop" > "$app/mariachii.desktop"
install -m755 "$root/tools/appimage/AppRun" "$app/AppRun"

step "Packages"
epoch=${SOURCE_DATE_EPOCH:-$(stat -c %Y "$root/platform/ps5/sce_sys/param.json")}
unset SOURCE_DATE_EPOCH
rm -f "$work/app.squashfs"
mksquashfs "$app" "$work/app.squashfs" -root-owned -noappend -comp zstd -Xcompression-level 19 -b 1M \
    -mkfs-time "$epoch" -all-time "$epoch" -quiet -no-progress
cat "$work/downloads/runtime" "$work/app.squashfs" > "$out/$name.AppImage"
chmod 755 "$out/$name.AppImage"

# GPLv3 section 6: publish this archive beside the AppImage. It builds offline apart from the tools above.
top="Mariachii-$version-Linux-Source"
tar -C "$root" --exclude=./build --exclude=./dist --exclude=./sources --exclude=./.git --exclude=./.deps \
    --transform="s,^\.,$top," --owner=0 --group=0 --numeric-owner --sort=name --mtime="@$epoch" -cf "$work/source.tar" .
tar -C "$sources/.." --transform="s,^sources,$top/sources," --owner=0 --group=0 --numeric-owner --sort=name \
    --mtime="@$epoch" -rf "$work/source.tar" sources
gzip -9n < "$work/source.tar" > "$out/$top.tar.gz"
rm "$work/source.tar"
(cd "$out" && sha256sum "$name.AppImage" "$name.debug" "$top.tar.gz" > "SHA256SUMS")
ls -lh "$out"
