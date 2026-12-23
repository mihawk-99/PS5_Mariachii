# SPDX-FileCopyrightText: Copyright 2026 Mariachii contributors
# SPDX-License-Identifier: GPL-3.0-only
# mariachii-linux: the complete PS5 title flow (library, loader, overlay) in an X11 window.
pkg_check_modules(TITLE_X11 REQUIRED IMPORTED_TARGET x11)
find_library(TITLE_MBEDCRYPTO mbedcrypto)
if(NOT TITLE_MBEDCRYPTO)
    if(MARIACHII_LINUX_TITLE_ONLY)
        message(FATAL_ERROR "mariachii-linux needs Mbed TLS 3 (libmbedtls-dev)")
    endif()
    message(STATUS "Mbed TLS not found: skipping mariachii-linux")
    return()
endif()
set(MARIACHII_LINUX_ARCH "x86-64-v3" CACHE STRING "-march of the Linux title. The BC250 build uses znver2.")
file(GLOB TITLE_UI "${MARIACHII_ROOT}/ui/*.cpp")
file(GLOB TITLE_GPU "${MARIACHII_ROOT}/gpu/*.cpp" "${MARIACHII_ROOT}/gpu/framegen/*.cpp")
file(GLOB TITLE_LOADER "${MARIACHII_ROOT}/loader/*.cpp")
file(GLOB TITLE_VIDEO "${MARIACHII_ROOT}/video/*.cpp")
file(GLOB TITLE_KERNEL "${MARIACHII_ROOT}/kernel/*.cpp" "${MARIACHII_ROOT}/cpu/*.cpp" "${MARIACHII_ROOT}/memory/*.cpp")
add_executable(mariachii-linux
    ${TITLE_UI} ${TITLE_GPU} ${TITLE_LOADER} ${TITLE_KERNEL}
    "${MARIACHII_ROOT}/audio/audren_mixer.cpp"
    ${TITLE_VIDEO}
    "${MARIACHII_ROOT}/platform/hot_loader.cpp"
    "${MARIACHII_ROOT}/platform/memory_account.cpp"
    "${MARIACHII_ROOT}/platform/ps5/log.cpp"
    "${MARIACHII_ROOT}/platform/ps5/audio_out.cpp"
    "${MARIACHII_ROOT}/shader/spirv_builder.cpp"
    "${MARIACHII_ROOT}/shader/nx2_sass_compiler.cpp"
    "${MARIACHII_ROOT}/shader/lichii_sass_bridge.cpp"
    "${MARIACHII_ROOT}/shader/pipeline_cache.cpp"
    "${MARIACHII_ROOT}/src/live_bringup.cpp"
    "${MARIACHII_ROOT}/src/main.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ps5_host_shim.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/video_out_stub.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/linux/paths.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/linux/platform.cpp")
target_include_directories(mariachii-linux PRIVATE
    "${MARIACHII_ROOT}" "${MARIACHII_ROOT}/platform/ps5" "${CMAKE_CURRENT_SOURCE_DIR}/shim"
    "${LICHII_DIR}/externals/stb" ${LIBPNG_INCLUDE_DIRS})
target_compile_definitions(mariachii-linux PRIVATE MARIACHII_HOST_BUILD=1 MARIACHII_LINUX_TITLE=1)
option(MARIACHII_PUBLIC_BUILD "Build with distribution defaults: no debug server, tracing or hot loading" OFF)
if(MARIACHII_PUBLIC_BUILD)
    target_compile_definitions(mariachii-linux PRIVATE MARIACHII_PUBLIC_BUILD=1)
endif()
target_compile_options(mariachii-linux PRIVATE -O3 -g1 -march=${MARIACHII_LINUX_ARCH} -mno-rdseed -fno-omit-frame-pointer
    -Wall -Wextra -Wno-unused-parameter)
set_property(SOURCE "${MARIACHII_ROOT}/loader/zstd_seek.cpp" APPEND PROPERTY INCLUDE_DIRECTORIES
    "${ZSTD_DIR}/lib" "${ZSTD_DIR}/lib/common" "${ZSTD_DIR}/lib/decompress")
set_property(SOURCE "${MARIACHII_ROOT}/shader/lichii_sass_bridge.cpp" APPEND PROPERTY COMPILE_OPTIONS "-fexceptions")
target_link_libraries(mariachii-linux PRIVATE lichii_shader_host PkgConfig::MENU_OPUS PkgConfig::MENU_ART
    PkgConfig::TITLE_X11 ${TITLE_MBEDCRYPTO} vulkan libzstd_static z ${LIBPNG_LIBRARIES} Threads::Threads dl)

# paths.cpp redirects the console paths. A new file call used by the title needs an entry in both places.
foreach(call open __open_2 fopen fopen64 stat stat64 access chmod mkdir rmdir unlink remove rename statvfs opendir)
    target_link_options(mariachii-linux PRIVATE "LINKER:--wrap=${call}")
endforeach()
# Symbols of the static libraries stay private, so the graphics driver uses the system's own copies.
target_link_options(mariachii-linux PRIVATE "LINKER:--exclude-libs,ALL" "LINKER:--as-needed")
