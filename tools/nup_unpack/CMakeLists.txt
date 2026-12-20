cmake_minimum_required(VERSION 3.20)
project(nup_unpack CXX)

# Standalone desktop build of the console's NUP spill-cache writer (macOS, Linux, Windows).
#   cmake -S tools/nup_unpack -B build-nup -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-nup --config Release
# Windows/MSVC: install zstd + zlib with vcpkg and pass
#   -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake
# Windows/MSYS2: pacman -S mingw-w64-ucrt-x86_64-{gcc,cmake,zstd,zlib}

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

get_filename_component(MARIACHII_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(MINGW)
    set(ZLIB_USE_STATIC_LIBS ON)
endif()
find_package(ZLIB REQUIRED)
find_path(ZSTD_INCLUDE_DIR zstd.h HINTS /opt/homebrew/include /usr/local/include)
if(WIN32 AND MINGW)
    # Prefer the static archive so the .exe needs no zstd DLL beside it.
    find_library(ZSTD_LIBRARY NAMES libzstd.a zstd HINTS /opt/homebrew/lib /usr/local/lib)
else()
    find_library(ZSTD_LIBRARY NAMES zstd zstd_static libzstd HINTS /opt/homebrew/lib /usr/local/lib)
endif()
if(NOT ZSTD_INCLUDE_DIR OR NOT ZSTD_LIBRARY)
    message(FATAL_ERROR "zstd not found (macOS: brew install zstd | Debian/Ubuntu: apt install libzstd-dev | "
                        "MSYS2: pacman -S mingw-w64-ucrt-x86_64-zstd | MSVC: vcpkg install zstd)")
endif()
find_package(Threads REQUIRED)

add_executable(nup_unpack
    main.cpp
    "${MARIACHII_ROOT}/loader/nup_archive.cpp"
    "${MARIACHII_ROOT}/loader/npdm.cpp"
)
# stub/ must precede the project root: it shadows memory/guest_memory.h (see the stub).
target_include_directories(nup_unpack PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/stub" "${MARIACHII_ROOT}" "${ZSTD_INCLUDE_DIR}")
target_compile_definitions(nup_unpack PRIVATE MARIACHII_HOST_BUILD=1)
target_link_libraries(nup_unpack PRIVATE "${ZSTD_LIBRARY}" ZLIB::ZLIB Threads::Threads)

if(WIN32)
    # POSIX stand-ins (unistd.h, sys/statvfs.h) searched before the system headers.
    target_include_directories(nup_unpack BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/win")
endif()

if(MSVC)
    target_include_directories(nup_unpack BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/win/msvc")
    target_compile_definitions(nup_unpack PRIVATE _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_WARNINGS)
    # /wd4267 /wd4244: size_t -> unsigned int narrowing in CRT _write/_read calls (chunks <= 16 MiB).
    target_compile_options(nup_unpack PRIVATE /W3 /utf-8 /wd4267 /wd4244
                           "/FI${CMAKE_CURRENT_SOURCE_DIR}/msvc_prelude.h")
else()
    target_compile_options(nup_unpack PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

if(MINGW)
    # C99 printf (%zu etc.) instead of the legacy msvcrt one.
    target_compile_definitions(nup_unpack PRIVATE __USE_MINGW_ANSI_STDIO=1)
    # GCC checks log.h's format(printf) against legacy msvcrt rules (no %zu) even though the
    # C99 printf above is what runs: a false positive confined to the reader's log calls.
    set_source_files_properties("${MARIACHII_ROOT}/loader/nup_archive.cpp" PROPERTIES COMPILE_OPTIONS -Wno-format)
    # Self-contained .exe: no libstdc++ / libgcc / winpthread DLLs needed beside it.
    target_link_options(nup_unpack PRIVATE -static)
endif()
