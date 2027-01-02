# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

cmake_minimum_required(VERSION 3.24)
project(mariachii_host LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(MARIACHII_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(_MARIACHII_DEV_DEPS "${MARIACHII_ROOT}/../PS5_Mariachii_deps" CACHE PATH "Path to local prebuilt dependency caches")

option(MARIACHII_HOST_FETCH_DEPS
    "Automatically fetch pinned third-party sources (zstd, hexkyz-zstd, SPIRV-Headers, stb) when not found locally"
    ON)
option(MARIACHII_HOST_BUILD_VULKAN_TESTS
    "Build Vulkan and SPIRV-Tools host targets when system libraries are available"
    ON)
option(MARIACHII_HOST_BUILD_UI_TESTS
    "Build native UI menu and tester host targets when optional system libraries are available"
    ON)

function(mariachii_fetch_archive name url expected_subdir out_dir_var)
    set(_deps_root "${CMAKE_CURRENT_BINARY_DIR}/_deps/${name}")
    set(_dest_dir "${_deps_root}/${expected_subdir}")
    if(NOT EXISTS "${_dest_dir}")
        if(NOT MARIACHII_HOST_FETCH_DEPS)
            message(FATAL_ERROR
                "Missing local dependency '${name}' and MARIACHII_HOST_FETCH_DEPS=OFF.\n"
                "  Provide -D_MARIACHII_DEV_DEPS=<path>, build from Mariachii-Source.tar.gz, or enable -DMARIACHII_HOST_FETCH_DEPS=ON.")
        endif()
        file(MAKE_DIRECTORY "${_deps_root}")
        set(_archive "${_deps_root}/${name}.tar.gz")
        if(NOT EXISTS "${_archive}")
            message(STATUS "Fetching pinned ${name} archive for standalone host build...")
            file(DOWNLOAD "${url}" "${_archive}"
                STATUS _dl_status
                SHOW_PROGRESS)
            list(GET _dl_status 0 _dl_code)
            list(GET _dl_status 1 _dl_msg)
            if(NOT _dl_code EQUAL 0)
                file(REMOVE "${_archive}")
                message(FATAL_ERROR "Failed to fetch ${name} from ${url}: ${_dl_msg}")
            endif()
        endif()
        file(ARCHIVE_EXTRACT INPUT "${_archive}" DESTINATION "${_deps_root}")
        if(NOT EXISTS "${_dest_dir}")
            message(FATAL_ERROR "Extracted ${name} archive did not contain expected directory '${expected_subdir}'")
        endif()
    endif()
    set(${out_dir_var} "${_dest_dir}" PARENT_SCOPE)
endfunction()

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBPNG libpng)
pkg_check_modules(LIBOPUS opus)
pkg_check_modules(HOST_VIDEO IMPORTED_TARGET libavcodec libavutil libswscale)
if(NOT HOST_VIDEO_FOUND)
    message(FATAL_ERROR
        "Missing required FFmpeg development headers (libavcodec, libavutil, libswscale).\n"
        "  Ubuntu/Debian: sudo apt install libavcodec-dev libavutil-dev libswscale-dev zlib1g-dev\n"
        "  Arch/CachyOS:  sudo pacman -S ffmpeg zlib")
endif()
pkg_check_modules(MENU_OPUS IMPORTED_TARGET opus)
pkg_check_modules(MENU_ART IMPORTED_TARGET libcurl expat minizip zlib freetype2 fribidi)
find_package(OpenSSL QUIET COMPONENTS Crypto)
find_library(MARIACHII_VULKAN_LIB NAMES vulkan vulkan-1 HINTS "$ENV{VULKAN_SDK}/lib")
find_path(MARIACHII_VULKAN_INC vulkan/vulkan.h HINTS "$ENV{VULKAN_SDK}/include")
find_library(MARIACHII_SPIRV_TOOLS_LIB NAMES SPIRV-Tools HINTS "$ENV{VULKAN_SDK}/lib")
find_path(MARIACHII_SPIRV_TOOLS_INC spirv-tools/libspirv.hpp HINTS "$ENV{VULKAN_SDK}/include")
if(MARIACHII_VULKAN_INC)
    include_directories(SYSTEM "${MARIACHII_VULKAN_INC}")
endif()
if(MARIACHII_SPIRV_TOOLS_INC)
    include_directories(SYSTEM "${MARIACHII_SPIRV_TOOLS_INC}")
endif()

set(MARIACHII_HAVE_VULKAN OFF)
if(MARIACHII_HOST_BUILD_VULKAN_TESTS AND MARIACHII_VULKAN_LIB AND MARIACHII_VULKAN_INC)
    set(MARIACHII_HAVE_VULKAN ON)
endif()
set(MARIACHII_HAVE_SPIRV_TOOLS OFF)
if(MARIACHII_HOST_BUILD_VULKAN_TESTS AND MARIACHII_SPIRV_TOOLS_LIB AND MARIACHII_SPIRV_TOOLS_INC)
    set(MARIACHII_HAVE_SPIRV_TOOLS ON)
endif()
set(MARIACHII_HAVE_RENDERER_DEPS OFF)
if(MARIACHII_HAVE_VULKAN AND MARIACHII_HAVE_SPIRV_TOOLS AND LIBPNG_FOUND)
    set(MARIACHII_HAVE_RENDERER_DEPS ON)
endif()
set(MARIACHII_HAVE_NRO_RUNTIME OFF)
if(MARIACHII_HAVE_RENDERER_DEPS AND MENU_ART_FOUND)
    set(MARIACHII_HAVE_NRO_RUNTIME ON)
endif()
set(MARIACHII_HAVE_UI_TEST_DEPS OFF)
if(MARIACHII_HOST_BUILD_UI_TESTS AND MARIACHII_HAVE_VULKAN AND LIBPNG_FOUND AND MENU_OPUS_FOUND AND MENU_ART_FOUND AND OpenSSL_FOUND)
    set(MARIACHII_HAVE_UI_TEST_DEPS ON)
endif()
set(MARIACHII_HAVE_MENU_ART_TESTS OFF)
if(MARIACHII_HOST_BUILD_UI_TESTS AND MENU_ART_FOUND)
    set(MARIACHII_HAVE_MENU_ART_TESTS ON)
endif()
set(MARIACHII_HAVE_TESTER_CLIENT_TESTS OFF)
if(MARIACHII_HOST_BUILD_UI_TESTS AND MENU_ART_FOUND AND OpenSSL_FOUND)
    set(MARIACHII_HAVE_TESTER_CLIENT_TESTS ON)
endif()

message(STATUS "Mariachii host features: vulkan=${MARIACHII_HAVE_VULKAN} spirv_tools=${MARIACHII_HAVE_SPIRV_TOOLS} renderer=${MARIACHII_HAVE_RENDERER_DEPS} nro_runtime=${MARIACHII_HAVE_NRO_RUNTIME} ui_tests=${MARIACHII_HAVE_UI_TEST_DEPS}")

if(EXISTS "${MARIACHII_ROOT}/sources/spirv-headers/include/spirv/unified1/spirv.hpp")
    set(SPIRV_HEADERS_INC "${MARIACHII_ROOT}/sources/spirv-headers/include")
elseif(EXISTS "${_MARIACHII_DEV_DEPS}/cpm/spirv-headers/vulkan-sdk-1.4.341.0/include/spirv/unified1/spirv.hpp")
    set(SPIRV_HEADERS_INC "${_MARIACHII_DEV_DEPS}/cpm/spirv-headers/vulkan-sdk-1.4.341.0/include")
else()
    find_path(_MARIACHII_SYS_SPIRV_HEADERS_INC spirv/unified1/spirv.hpp)
    if(_MARIACHII_SYS_SPIRV_HEADERS_INC)
        set(SPIRV_HEADERS_INC "${_MARIACHII_SYS_SPIRV_HEADERS_INC}")
    else()
        mariachii_fetch_archive(
            spirv-headers
            "https://github.com/KhronosGroup/SPIRV-Headers/archive/refs/tags/vulkan-sdk-1.4.341.0.tar.gz"
            "SPIRV-Headers-vulkan-sdk-1.4.341.0"
            _MARIACHII_FETCHED_SPIRV_HEADERS)
        set(SPIRV_HEADERS_INC "${_MARIACHII_FETCHED_SPIRV_HEADERS}/include")
    endif()
endif()
if(EXISTS "${MARIACHII_ROOT}/sources/zstd/build/cmake/CMakeLists.txt")
    set(ZSTD_DIR "${MARIACHII_ROOT}/sources/zstd")
elseif(EXISTS "${_MARIACHII_DEV_DEPS}/cpm/zstd/33618c8/build/cmake/CMakeLists.txt")
    set(ZSTD_DIR "${_MARIACHII_DEV_DEPS}/cpm/zstd/33618c8")
else()
    mariachii_fetch_archive(
        zstd
        "https://github.com/facebook/zstd/archive/33618c89e511637f8a6ef955b3501766d71feb53.tar.gz"
        "zstd-33618c89e511637f8a6ef955b3501766d71feb53"
        ZSTD_DIR)
endif()
if(EXISTS "${MARIACHII_ROOT}/sources/stb/stb_image.h")
    set(STB_INC "${MARIACHII_ROOT}/sources/stb")
elseif(EXISTS "${_MARIACHII_DEV_DEPS}/stb/stb_image.h")
    set(STB_INC "${_MARIACHII_DEV_DEPS}/stb")
else()
    find_path(_MARIACHII_SYS_STB_INC stb_image.h PATH_SUFFIXES stb)
    if(_MARIACHII_SYS_STB_INC)
        set(STB_INC "${_MARIACHII_SYS_STB_INC}")
    elseif(MARIACHII_HAVE_UI_TEST_DEPS OR MARIACHII_HAVE_NRO_RUNTIME)
        mariachii_fetch_archive(
            stb
            "https://github.com/nothings/stb/archive/21866938dc8288aec83f31bb02e655a0d3847cd7.tar.gz"
            "stb-21866938dc8288aec83f31bb02e655a0d3847cd7"
            STB_INC)
    else()
        set(STB_INC "")
    endif()
endif()
set(ZSTD_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory("${ZSTD_DIR}/build/cmake" zstd_host EXCLUDE_FROM_ALL)
# The upstream target includes all seven old decoders even at level 5.
# Compile precisely the formats selected by the library's dispatch table.
if(ZSTD_LEGACY_SUPPORT AND ZSTD_LEGACY_LEVEL MATCHES "^[2-7]$")
    get_target_property(zstd_sources libzstd_static SOURCES)
    math(EXPR legacy_end "${ZSTD_LEGACY_LEVEL} - 1")
    list(FILTER zstd_sources EXCLUDE REGEX "/legacy/zstd_v0[1-${legacy_end}][.]c$")
    set_property(TARGET libzstd_static PROPERTY SOURCES "${zstd_sources}")
endif()

# 1. Shared Mariachii host platform & core helpers
include("${MARIACHII_ROOT}/state/sources.cmake")
set(MARIACHII_NATIVE_SOURCES
    "${MARIACHII_ROOT}/shader/native/atomics.cpp"
    "${MARIACHII_ROOT}/shader/native/descriptor.cpp"
    "${MARIACHII_ROOT}/shader/native/exits.cpp"
    "${MARIACHII_ROOT}/shader/native/float.cpp"
    "${MARIACHII_ROOT}/shader/native/flow.cpp"
    "${MARIACHII_ROOT}/shader/native/graphics.cpp"
    "${MARIACHII_ROOT}/shader/native/images.cpp"
    "${MARIACHII_ROOT}/shader/native/index_set.cpp"
    "${MARIACHII_ROOT}/shader/native/integer.cpp"
    "${MARIACHII_ROOT}/shader/native/link.cpp"
    "${MARIACHII_ROOT}/shader/native/matrix.cpp"
    "${MARIACHII_ROOT}/shader/native/maxwell.cpp"
    "${MARIACHII_ROOT}/shader/native/maxwell_mem.cpp"
    "${MARIACHII_ROOT}/shader/native/maxwell_alu.cpp"
    "${MARIACHII_ROOT}/shader/native/memory.cpp"
    "${MARIACHII_ROOT}/shader/native/mesh.cpp"
    "${MARIACHII_ROOT}/shader/native/module.cpp"
    "${MARIACHII_ROOT}/shader/native/pairs.cpp"
    "${MARIACHII_ROOT}/shader/native/patch.cpp"
    "${MARIACHII_ROOT}/shader/native/primitive.cpp"
    "${MARIACHII_ROOT}/shader/native/program.cpp"
    "${MARIACHII_ROOT}/shader/native/warp.cpp"
)

set(MARIACHII_A64_JIT_SOURCES
    "${MARIACHII_ROOT}/cpu/a64_jit.cpp"
    "${MARIACHII_ROOT}/cpu/a64_jit_int.cpp"
    "${MARIACHII_ROOT}/cpu/a64_jit_mem_atomic.cpp"
    "${MARIACHII_ROOT}/cpu/a64_jit_fp_scalar.cpp"
    "${MARIACHII_ROOT}/cpu/a64_jit_simd_fp.cpp"
    "${MARIACHII_ROOT}/cpu/a64_jit_simd_int.cpp"
    "${MARIACHII_ROOT}/cpu/a64_jit_simd_shift.cpp"
    "${MARIACHII_ROOT}/cpu/a64_jit_simd_ldst.cpp"
    "${MARIACHII_ROOT}/cpu/a64_jit_tier2.cpp"
)

add_library(mariachii_host_core STATIC
    "${MARIACHII_ROOT}/gpu/texture_codec.cpp"
    ${state_sources}
    "${MARIACHII_ROOT}/platform/ps5/log.cpp"
    "${MARIACHII_ROOT}/platform/memory_account.cpp"
    "${MARIACHII_ROOT}/platform/ps5/audio_out.cpp"
    "${MARIACHII_ROOT}/audio/audren_mixer.cpp"
    "${MARIACHII_ROOT}/video/nx2_vdec.cpp"
    "${MARIACHII_ROOT}/video/host1x_cdma.cpp"
    "${MARIACHII_ROOT}/video/host1x_nvdec.cpp"
    "${MARIACHII_ROOT}/video/host1x_vic.cpp"
    "${MARIACHII_ROOT}/video/host1x_video.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/video_out_stub.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ps5_host_shim.cpp"
    "${MARIACHII_ROOT}/cpu/x64_emitter.cpp"
    "${MARIACHII_ROOT}/cpu/jit_memory.cpp"
    ${MARIACHII_A64_JIT_SOURCES}
    "${MARIACHII_ROOT}/gpu/mme64.cpp"
    "${MARIACHII_ROOT}/gpu/mme64_jit.cpp"
    "${MARIACHII_ROOT}/gpu/tegra_swizzle.cpp"
    "${MARIACHII_ROOT}/gpu/image_registry.cpp"
    "${MARIACHII_ROOT}/gpu/mframe.cpp"
    "${MARIACHII_ROOT}/kernel/mboot.cpp"
    "${MARIACHII_ROOT}/loader/npdm.cpp"
    "${MARIACHII_ROOT}/loader/nro_loader.cpp"
    "${MARIACHII_ROOT}/loader/zbic_decompress.cpp"
    "${MARIACHII_ROOT}/loader/pfs0_romfs.cpp"
    "${MARIACHII_ROOT}/loader/nup_archive.cpp"
    "${MARIACHII_ROOT}/loader/nup_archive_stream.cpp"
    "${MARIACHII_ROOT}/loader/zstd_seek.cpp"
    "${MARIACHII_ROOT}/loader/virtual_romfs.cpp"
    "${MARIACHII_ROOT}/loader/system_archive.cpp"
    "${MARIACHII_ROOT}/shader/spirv_builder.cpp"
    "${MARIACHII_ROOT}/shader/nx2_sass_compiler.cpp"
    "${MARIACHII_ROOT}/shader/spirv_cache.cpp"
    "${MARIACHII_ROOT}/shader/compiler_registry.cpp"
    "${MARIACHII_ROOT}/shader/heap_access.cpp"
    ${MARIACHII_NATIVE_SOURCES}
    "${MARIACHII_ROOT}/ui/config.cpp"
    "${MARIACHII_ROOT}/platform/hot_loader.cpp"
    "${MARIACHII_ROOT}/platform/mcrash.cpp"
    "${MARIACHII_ROOT}/memory/page_codec.cpp"
)
execute_process(COMMAND git -C "${MARIACHII_ROOT}" rev-parse --short=12 HEAD
                OUTPUT_VARIABLE MARIACHII_GIT_REV
                OUTPUT_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE _host_git_rev_rc
                ERROR_QUIET)
if(NOT _host_git_rev_rc EQUAL 0 OR NOT MARIACHII_GIT_REV)
    set(MARIACHII_GIT_REV "source")
endif()
set_source_files_properties("${MARIACHII_ROOT}/platform/mcrash.cpp" PROPERTIES
    COMPILE_DEFINITIONS "MARIACHII_GIT_REV=\"${MARIACHII_GIT_REV}\""
)
include("${MARIACHII_ROOT}/shader/compiler.cmake")
mariachii_compiler(mariachii_host_core TRUE)

target_include_directories(mariachii_host_core PUBLIC
    "${MARIACHII_ROOT}"
    "${MARIACHII_ROOT}/platform/ps5"
    "${CMAKE_CURRENT_SOURCE_DIR}/shim"
)
set_property(SOURCE "${MARIACHII_ROOT}/shader/heap_access.cpp" ${MARIACHII_NATIVE_SOURCES} APPEND PROPERTY
    INCLUDE_DIRECTORIES "${SPIRV_HEADERS_INC}"
)
target_compile_definitions(mariachii_host_core PUBLIC MARIACHII_HOST_BUILD=1)
if(LIBOPUS_FOUND)
    target_compile_definitions(mariachii_host_core PUBLIC MARIACHII_HAVE_OPUS=1)
    target_include_directories(mariachii_host_core PRIVATE ${LIBOPUS_INCLUDE_DIRS})
endif()
target_compile_options(mariachii_host_core PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
set_source_files_properties("${MARIACHII_ROOT}/loader/zstd_seek.cpp" PROPERTIES
    INCLUDE_DIRECTORIES "${ZSTD_DIR}/lib;${ZSTD_DIR}/lib/common;${ZSTD_DIR}/lib/decompress"
)
if(EXISTS "${MARIACHII_ROOT}/sources/hexkyz-zstd/lib")
    set(HOST_ZBIC_SRC "${MARIACHII_ROOT}/sources/hexkyz-zstd")
elseif(EXISTS "${_MARIACHII_DEV_DEPS}/cpm/zbic/11b08f2712264bbed731545085cbd9702096ceb7/src/zstd.c")
    set(HOST_ZBIC_SRC "")
else()
    mariachii_fetch_archive(
        hexkyz-zstd
        "https://github.com/hexkyz/zstd/archive/02a8f10c6f4acfcfba2e31e034fbae9f07938f96.tar.gz"
        "zstd-02a8f10c6f4acfcfba2e31e034fbae9f07938f96"
        HOST_ZBIC_SRC)
endif()
if(HOST_ZBIC_SRC)
    set(HOST_ZBIC_GEN "${CMAKE_CURRENT_BINARY_DIR}/hexkyz-zstd")
    set(HOST_ZBIC_SINGLE "${HOST_ZBIC_SRC}/build/single_file_libs")
    file(GLOB_RECURSE HOST_ZBIC_FILES CONFIGURE_DEPENDS "${HOST_ZBIC_SRC}/lib/*.c" "${HOST_ZBIC_SRC}/lib/*.h")
    add_custom_command(OUTPUT "${HOST_ZBIC_GEN}/zstd.c"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${HOST_ZBIC_GEN}"
        COMMAND python3 -I -B combine.py -r ../../lib -x legacy/zstd_legacy.h -o "${HOST_ZBIC_GEN}/zstd.c" zstd-in.c
        WORKING_DIRECTORY "${HOST_ZBIC_SINGLE}"
        DEPENDS "${HOST_ZBIC_SINGLE}/combine.py" "${HOST_ZBIC_SINGLE}/zstd-in.c" ${HOST_ZBIC_FILES}
        VERBATIM)
    set_source_files_properties("${MARIACHII_ROOT}/loader/zbic_decompress.cpp" PROPERTIES
        OBJECT_DEPENDS "${HOST_ZBIC_GEN}/zstd.c"
        INCLUDE_DIRECTORIES "${HOST_ZBIC_SRC}/lib;${HOST_ZBIC_GEN}"
    )
else()
    set(MARIACHII_ZBIC_ZSTD_DIR
        "${_MARIACHII_DEV_DEPS}/cpm/zbic/11b08f2712264bbed731545085cbd9702096ceb7/src"
        CACHE PATH "Path to hexkyz/zstd zstd.c for ZBIC decompression")
    set_source_files_properties("${MARIACHII_ROOT}/loader/zbic_decompress.cpp" PROPERTIES
        INCLUDE_DIRECTORIES "${MARIACHII_ZBIC_ZSTD_DIR}"
    )
endif()
# hexkyz/zstd FSE_readNCount_bic reads U32 bicCounter[] through short*; guard against TBAA miscompilation (e.g. under PGO).
set_property(SOURCE "${MARIACHII_ROOT}/loader/zbic_decompress.cpp" APPEND PROPERTY
    COMPILE_OPTIONS -fno-strict-aliasing
)
target_link_libraries(mariachii_host_core PUBLIC libzstd_static z Threads::Threads
    PkgConfig::HOST_VIDEO)
if(LIBOPUS_FOUND)
    target_link_libraries(mariachii_host_core PUBLIC ${LIBOPUS_LIBRARIES})
endif()

# 3. Target (A): Native Linux Unit & Shader Validation Harness (CTest + in-process SPIRV-Tools!)
enable_testing()

add_executable(mariachii-storage-writes storage_writes_test.cpp)
target_include_directories(mariachii-storage-writes PRIVATE "${MARIACHII_ROOT}")
target_compile_options(mariachii-storage-writes PRIVATE -O2 -Wall -Wextra -Werror)
add_test(NAME mariachii_storage_writes COMMAND mariachii-storage-writes)

if(MARIACHII_HAVE_SPIRV_TOOLS)
    add_executable(mariachii-phase1-regression-tests phase1_regression_tests.cpp)
    target_compile_definitions(mariachii-phase1-regression-tests PRIVATE MARIACHII_HOST_BUILD=1)
    target_compile_options(mariachii-phase1-regression-tests PRIVATE -O2 -Wall -Wextra -Werror -Wno-unused-parameter)
    target_link_libraries(mariachii-phase1-regression-tests PRIVATE mariachii_host_core ${MARIACHII_SPIRV_TOOLS_LIB})
    add_test(NAME mariachii_phase1_regression_tests COMMAND mariachii-phase1-regression-tests)
    set_tests_properties(mariachii_phase1_regression_tests PROPERTIES TIMEOUT 20)
endif()

if(MARIACHII_HAVE_VULKAN)
    add_executable(mariachii-texture-codec texture_codec_test.cpp)
    target_compile_options(mariachii-texture-codec PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(mariachii-texture-codec PRIVATE mariachii_host_core ${MARIACHII_VULKAN_LIB})
    add_test(NAME mariachii_texture_codec_cpu COMMAND mariachii-texture-codec --scalar)
    add_test(NAME mariachii_texture_codec_gpu COMMAND mariachii-texture-codec)
    set_tests_properties(mariachii_texture_codec_gpu PROPERTIES TIMEOUT 30 LABELS "gpu"
        ENVIRONMENT "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation")
endif()

if(MARIACHII_HAVE_VULKAN AND MARIACHII_HAVE_SPIRV_TOOLS)
    add_executable(mariachii-host-tests
        "${CMAKE_CURRENT_SOURCE_DIR}/tests_main.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests_core_swizzle.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests_loader_shader.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests_media_gpu.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests_perf_framegen.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/a64_jit_tests.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/a64_jit_tests_fp_simd.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/a64_jit_tests_tier2.cpp"
        # Count emitted borrow scopes and executed helpers only in this test binary.
        ${MARIACHII_A64_JIT_SOURCES}
        # Keep the parked engines testable without linking them into any player.
        "${MARIACHII_ROOT}/gpu/vk_context.cpp"
        "${MARIACHII_ROOT}/gpu/ubo_ring.cpp"
        "${MARIACHII_ROOT}/gpu/framegen/adaptive_scheduler.cpp"
        "${MARIACHII_ROOT}/gpu/framegen/lsfg4_loader.cpp"
        "${MARIACHII_ROOT}/gpu/framegen/dxbc_to_spirv.cpp"
        "${MARIACHII_ROOT}/gpu/framegen/mihawkgen_engine.cpp"
        "${MARIACHII_ROOT}/gpu/framegen/lsfg4_engine.cpp"
        "${MARIACHII_ROOT}/gpu/framegen/framegen_manager.cpp"
    )
    target_compile_definitions(mariachii-host-tests PRIVATE MARIACHII_HOST_BUILD=1 MARIACHII_JIT_TEST_HOOKS=1)
    target_compile_options(mariachii-host-tests PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(mariachii-host-tests PRIVATE mariachii_host_core ${MARIACHII_SPIRV_TOOLS_LIB} ${MARIACHII_VULKAN_LIB})
    add_test(NAME mariachii_unit_and_shader_tests COMMAND mariachii-host-tests)
endif()

add_executable(mariachii-jit-residency jit_residency_test.cpp)
target_link_libraries(mariachii-jit-residency PRIVATE mariachii_host_core)
target_compile_options(mariachii-jit-residency PRIVATE -O2 -Wall -Wextra)
add_test(NAME mariachii_jit_residency COMMAND mariachii-jit-residency)
set_tests_properties(mariachii_jit_residency PROPERTIES TIMEOUT 15)

if(MARIACHII_HAVE_VULKAN AND MARIACHII_HAVE_SPIRV_TOOLS)
    add_executable(mariachii-shader-sweep
        "${CMAKE_CURRENT_SOURCE_DIR}/shader_sweep_main.cpp"
    )
    target_compile_definitions(mariachii-shader-sweep PRIVATE MARIACHII_HOST_BUILD=1)
    target_compile_options(mariachii-shader-sweep PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(mariachii-shader-sweep PRIVATE mariachii_host_core ${MARIACHII_SPIRV_TOOLS_LIB} ${MARIACHII_VULKAN_LIB})
    add_test(NAME mariachii_shader_sweep_self COMMAND mariachii-shader-sweep --self-test)
    set_tests_properties(mariachii_shader_sweep_self PROPERTIES TIMEOUT 15)
    add_test(NAME mariachii_compiler_verify COMMAND mariachii-shader-sweep --compare-compute)
    set_tests_properties(mariachii_compiler_verify PROPERTIES TIMEOUT 20 LABELS "gpu"
        ENVIRONMENT "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation")

    # Layer 6C: Offline PS5_Mesa RADV/ACO (gfx1030) shader compiler & static GPU-hang gate.
    add_executable(mariachii-aco-check
        "${CMAKE_CURRENT_SOURCE_DIR}/aco_check_aoffi_test.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/mariachii_aco_check.cpp"
    )
    target_compile_definitions(mariachii-aco-check PRIVATE MARIACHII_HOST_BUILD=1)
    target_compile_options(mariachii-aco-check PRIVATE -O2 -Wall -Wextra -Werror -Wno-unused-parameter)
    target_link_libraries(mariachii-aco-check PRIVATE mariachii_host_core ${MARIACHII_SPIRV_TOOLS_LIB} ${MARIACHII_VULKAN_LIB})
    add_test(NAME mariachii_aco_check_unit COMMAND mariachii-aco-check --self-test)
    set_tests_properties(mariachii_aco_check_unit PROPERTIES TIMEOUT 20
        ENVIRONMENT "ACO_DEBUG=validateir,validatera")
endif()
set(MARIACHII_GUEST_MEMORY_SOURCES
    "${MARIACHII_ROOT}/memory/guest_memory.cpp"
    "${MARIACHII_ROOT}/memory/guest_memory_fault.cpp"
    "${MARIACHII_ROOT}/memory/guest_memory_residency.cpp"
    "${MARIACHII_ROOT}/memory/guest_memory_swap.cpp"
    "${MARIACHII_ROOT}/memory/guest_memory_burst.cpp"
    "${MARIACHII_ROOT}/memory/guest_memory_packer.cpp"
)

add_executable(mariachii-guest-residency guest_residency_test.cpp ${MARIACHII_GUEST_MEMORY_SOURCES})
target_link_libraries(mariachii-guest-residency PRIVATE mariachii_host_core)
target_compile_options(mariachii-guest-residency PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
add_test(NAME mariachii_guest_residency COMMAND mariachii-guest-residency)
set_tests_properties(mariachii_guest_residency PROPERTIES TIMEOUT 30)
add_test(NAME mariachii_guest_reserve_limits COMMAND mariachii-guest-residency --reserve-limits)
set_tests_properties(mariachii_guest_reserve_limits PROPERTIES TIMEOUT 45 RUN_SERIAL TRUE)
add_executable(mariachii-residency-tests residency_tests.cpp ${MARIACHII_GUEST_MEMORY_SOURCES})
target_link_libraries(mariachii-residency-tests PRIVATE mariachii_host_core)
target_compile_options(mariachii-residency-tests PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
add_test(NAME mariachii_prefetch_residency COMMAND mariachii-residency-tests prefetch)
set_tests_properties(mariachii_prefetch_residency PROPERTIES TIMEOUT 30)
add_test(NAME mariachii_residency_hysteresis COMMAND mariachii-residency-tests hysteresis)
set_tests_properties(mariachii_residency_hysteresis PROPERTIES TIMEOUT 15)
add_test(NAME mariachii_fat_slim_simulator COMMAND mariachii-residency-tests fatslim)
set_tests_properties(mariachii_fat_slim_simulator PROPERTIES TIMEOUT 15)
add_test(NAME mariachii_page_codec_residency COMMAND mariachii-residency-tests codec)
set_tests_properties(mariachii_page_codec_residency PROPERTIES TIMEOUT 30)
add_executable(mariachii-dm-fragmentation dm_fragmentation_test.cpp)
target_link_libraries(mariachii-dm-fragmentation PRIVATE mariachii_host_core)
add_test(NAME mariachii_dm_fragmentation COMMAND mariachii-dm-fragmentation)
if(MARIACHII_HAVE_VULKAN)
    add_executable(mariachii-sparse-backing sparse_backing_test.cpp
        "${MARIACHII_ROOT}/gpu/vk_context.cpp" "${MARIACHII_ROOT}/gpu/ubo_ring.cpp")
    target_link_libraries(mariachii-sparse-backing PRIVATE mariachii_host_core ${MARIACHII_VULKAN_LIB})
    target_compile_options(mariachii-sparse-backing PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    add_test(NAME mariachii_sparse_backing COMMAND mariachii-sparse-backing)
    set_tests_properties(mariachii_sparse_backing PROPERTIES LABELS "gpu")
endif()
add_executable(mariachii-transition-pressure transition_pressure_test.cpp)
target_link_libraries(mariachii-transition-pressure PRIVATE mariachii_host_core)
add_test(NAME mariachii_transition_pressure COMMAND mariachii-transition-pressure)
set_tests_properties(mariachii_transition_pressure PROPERTIES TIMEOUT 15)
add_executable(mariachii-dm-account dm_account_test.cpp)
target_link_libraries(mariachii-dm-account PRIVATE mariachii_host_core)
add_test(NAME mariachii_dm_account COMMAND mariachii-dm-account)

set(HOT_SAMPLE_SYNC_OBJ "${CMAKE_CURRENT_BINARY_DIR}/sample_sync_policy.o")
add_custom_command(
    OUTPUT "${HOT_SAMPLE_SYNC_OBJ}"
    COMMAND "${CMAKE_CXX_COMPILER}" -std=c++20 -O3 -fPIC
            -fno-exceptions -fno-rtti -fno-stack-protector
            -Wall -Wextra -Wno-unused-parameter
            "-I${MARIACHII_ROOT}"
            -c "${MARIACHII_ROOT}/hot_modules/sample_sync_policy.cpp"
            -o "${HOT_SAMPLE_SYNC_OBJ}"
    DEPENDS "${MARIACHII_ROOT}/hot_modules/sample_sync_policy.cpp"
            "${MARIACHII_ROOT}/platform/hot_abi.h"
    COMMENT "Building sample_sync_policy.o hot module"
    VERBATIM
)
add_custom_target(mariachii_sample_hot_module ALL DEPENDS "${HOT_SAMPLE_SYNC_OBJ}")

add_executable(mariachii-hot-loader-test "${CMAKE_CURRENT_SOURCE_DIR}/hot_loader_test.cpp")
add_dependencies(mariachii-hot-loader-test mariachii_sample_hot_module)
target_compile_definitions(mariachii-hot-loader-test PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-hot-loader-test PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter -fno-exceptions -fno-rtti)
target_link_libraries(mariachii-hot-loader-test PRIVATE mariachii_host_core)
add_test(NAME mariachii_hot_loader COMMAND mariachii-hot-loader-test "${HOT_SAMPLE_SYNC_OBJ}")
set_tests_properties(mariachii_hot_loader PROPERTIES TIMEOUT 30)
add_executable(mariachii-scheduler-tests "${CMAKE_CURRENT_SOURCE_DIR}/scheduler_tests.cpp")
target_include_directories(mariachii-scheduler-tests PRIVATE "${MARIACHII_ROOT}")
target_compile_definitions(mariachii-scheduler-tests PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-scheduler-tests PRIVATE -O2 -Wall -Wextra -Werror -Wno-unused-parameter -fno-exceptions -fno-rtti)
target_link_libraries(mariachii-scheduler-tests PRIVATE Threads::Threads)
add_test(NAME mariachii_scheduler_tests COMMAND mariachii-scheduler-tests)
set_tests_properties(mariachii_scheduler_tests PROPERTIES TIMEOUT 15)

add_executable(mariachii-zstd-seek-test
    "${CMAKE_CURRENT_SOURCE_DIR}/zstd_seek_test.cpp"
    "${MARIACHII_ROOT}/loader/nso_loader.cpp"
    ${MARIACHII_GUEST_MEMORY_SOURCES}
)
target_compile_definitions(mariachii-zstd-seek-test PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-zstd-seek-test PRIVATE -O2 -Wall -Wextra -Werror -Wno-unused-parameter)
target_link_libraries(mariachii-zstd-seek-test PRIVATE mariachii_host_core Threads::Threads)
add_test(NAME mariachii_zstd_seek COMMAND mariachii-zstd-seek-test)
set_tests_properties(mariachii_zstd_seek PROPERTIES TIMEOUT 30)

# 4. Target (B): Native Linux Single-Frame Vulkan Replay Tool (RTX 3070 / llvmpipe / RenderDoc!)
set(MARIACHII_FRAME_SOURCES
    "${MARIACHII_ROOT}/gpu/parallel_recorder_frame.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_frame_passes.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_frame_compute.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_frame_copies.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_frame_submit.cpp"
)

set(MARIACHII_STAGE1_SOURCES
    "${MARIACHII_ROOT}/gpu/stage1_front.cpp"
    "${MARIACHII_ROOT}/gpu/stage1_channel.cpp"
    "${MARIACHII_ROOT}/gpu/stage1_pass_emit.cpp"
    "${MARIACHII_ROOT}/gpu/stage1_vb_ranges.cpp"
    "${MARIACHII_ROOT}/gpu/stage1_compute_dma.cpp"
    "${MARIACHII_ROOT}/gpu/stage1_maxwell3d.cpp"
    "${MARIACHII_ROOT}/gpu/stage1_fermi2d_dma.cpp"
    "${MARIACHII_ROOT}/gpu/stage1_gpfifo.cpp"
)

# These four programs use the same host renderer ABI and optimization level.
# Keep standalone tests with different options and the tester ABI independent.
set(MARIACHII_RENDERER_SOURCES
    "${MARIACHII_ROOT}/gpu/vk_context.cpp"
    "${MARIACHII_ROOT}/gpu/ubo_ring.cpp"
    "${MARIACHII_ROOT}/gpu/texture_cache.cpp"
    "${MARIACHII_ROOT}/gpu/texture_cache_history.cpp"
    "${MARIACHII_ROOT}/gpu/texture_cache_astc.cpp"
    "${MARIACHII_ROOT}/gpu/texture_cache_upload.cpp"
    "${MARIACHII_ROOT}/gpu/texture_cache_sparse.cpp"
    "${MARIACHII_ROOT}/gpu/texture_cache_volume.cpp"
    "${MARIACHII_ROOT}/gpu/texture_cache_dirty.cpp"
    "${MARIACHII_ROOT}/gpu/texture_cache_sampler.cpp"
    ${MARIACHII_STAGE1_SOURCES}
    "${MARIACHII_ROOT}/gpu/lxtrace_stream.cpp"
    "${MARIACHII_ROOT}/gpu/debug_server.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_init.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_invalidation.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_present.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_pipeline_compile.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_bindless.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_rt.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_depth_volume.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_image_history.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_image_copies.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_ssbo.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_storage_ranges.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_storage_sync.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_storage_readback.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_resolve.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_resolve_buffers.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_resolve_completion.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_resolve_presync.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_resolve_tex.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_promotions.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_resolve_cs.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_compute_workers.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_compute_bindings.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_draws.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_workers.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_worker_bindings.cpp"
    ${MARIACHII_FRAME_SOURCES}
    "${MARIACHII_ROOT}/shader/pipeline_cache.cpp"
    "${MARIACHII_ROOT}/shader/pipeline_cache_compute.cpp"
    "${MARIACHII_ROOT}/shader/pipeline_cache_gpl.cpp"
)
if(MARIACHII_HAVE_RENDERER_DEPS)
    add_library(mariachii_host_renderer OBJECT ${MARIACHII_RENDERER_SOURCES})
    target_include_directories(mariachii_host_renderer PRIVATE ${LIBPNG_INCLUDE_DIRS})
    target_compile_definitions(mariachii_host_renderer PRIVATE MARIACHII_HOST_BUILD=1)
    target_compile_options(mariachii_host_renderer PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(mariachii_host_renderer PRIVATE mariachii_host_core ${MARIACHII_VULKAN_LIB} ${LIBPNG_LIBRARIES} ${MARIACHII_SPIRV_TOOLS_LIB})

    add_executable(mariachii-replay
        recorder_test_support.cpp
        $<TARGET_OBJECTS:mariachii_host_renderer>
        "${CMAKE_CURRENT_SOURCE_DIR}/mariachii_replay.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/replay_frame.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/replay_stage1.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/replay_sequence.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/replay_self_tests.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/replay_vk_tests.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/replay_vk_tests_part2.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/replay_vk_tests_part3.cpp"
    )
    target_include_directories(mariachii-replay PRIVATE ${LIBPNG_INCLUDE_DIRS})
    target_compile_definitions(mariachii-replay PRIVATE MARIACHII_HOST_BUILD=1)
    target_compile_options(mariachii-replay PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(mariachii-replay PRIVATE mariachii_host_core ${MARIACHII_VULKAN_LIB} ${LIBPNG_LIBRARIES} ${MARIACHII_SPIRV_TOOLS_LIB})

    # Stage 1 semaphore-ordered channel scheduling, occ spans, partial clears & GPU DMA (needs no GPU)
    add_test(NAME mariachii_stage1_channel_ordering COMMAND mariachii-replay --self-test)
endif()

# 3-frame headless Vulkan multi-frame visual, partial-scissor, and occlusion query regression suite
if(MARIACHII_HAVE_VULKAN)
    add_executable(mariachii-mesh-distribution mesh_distribution_test.cpp)
    target_include_directories(mariachii-mesh-distribution PRIVATE "${MARIACHII_ROOT}")
    target_link_libraries(mariachii-mesh-distribution PRIVATE ${MARIACHII_VULKAN_LIB})
    add_test(NAME mariachii_vk_mesh_distribution COMMAND mariachii-mesh-distribution)
    set_tests_properties(mariachii_vk_mesh_distribution PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30 LABELS "gpu")

    add_executable(mariachii-sparse-volume-test
        "${CMAKE_CURRENT_SOURCE_DIR}/sparse_volume_test.cpp"
        "${MARIACHII_ROOT}/gpu/vk_context.cpp"
        "${MARIACHII_ROOT}/gpu/ubo_ring.cpp"
        "${MARIACHII_ROOT}/gpu/texture_cache.cpp"
        "${MARIACHII_ROOT}/gpu/texture_cache_history.cpp"
        "${MARIACHII_ROOT}/gpu/texture_cache_astc.cpp"
        "${MARIACHII_ROOT}/gpu/texture_cache_upload.cpp"
        "${MARIACHII_ROOT}/gpu/texture_cache_sparse.cpp"
        "${MARIACHII_ROOT}/gpu/texture_cache_volume.cpp"
        "${MARIACHII_ROOT}/gpu/texture_cache_dirty.cpp"
        "${MARIACHII_ROOT}/gpu/texture_cache_sampler.cpp"
    )
    target_compile_definitions(mariachii-sparse-volume-test PRIVATE MARIACHII_HOST_BUILD=1)
    target_compile_options(mariachii-sparse-volume-test PRIVATE -O2 -Wall -Wextra -Werror -Wno-unused-parameter)
    target_link_libraries(mariachii-sparse-volume-test PRIVATE mariachii_host_core ${MARIACHII_VULKAN_LIB})
    add_test(NAME mariachii_vk_sparse_volume COMMAND mariachii-sparse-volume-test)
    set_tests_properties(mariachii_vk_sparse_volume PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30 LABELS "gpu")
endif()

if(MARIACHII_HAVE_RENDERER_DEPS)
    add_test(NAME mariachii_vk_multiframe_regression COMMAND mariachii-replay --vk-self-test)
    set_tests_properties(mariachii_vk_multiframe_regression PROPERTIES LABELS "gpu")
    foreach(phase begin end)
        add_test(NAME mariachii_secondary_${phase}_oom COMMAND mariachii-replay --vk-self-test)
        set_tests_properties(mariachii_secondary_${phase}_oom PROPERTIES
            LABELS "gpu"
            ENVIRONMENT "MARIACHII_TEST_SECONDARY_OOM=${phase}")
    endforeach()
    add_test(NAME mariachii_vk_image_history COMMAND mariachii-replay --history-self-test)
    add_test(NAME mariachii_cpu_dirty_tex COMMAND mariachii-replay --cpu-dirty-tex-self-test)
    add_test(NAME mariachii_cubemap_copy COMMAND mariachii-replay --cubemap-copy-self-test)
    add_test(NAME mariachii_fence_ownership COMMAND mariachii-replay --fence-self-test)
    set_tests_properties(mariachii_vk_image_history mariachii_cpu_dirty_tex mariachii_cubemap_copy
        PROPERTIES LABELS "gpu")
    set_tests_properties(mariachii_fence_ownership PROPERTIES TIMEOUT 5 LABELS "gpu")
endif()
if(MARIACHII_HAVE_VULKAN AND MARIACHII_HAVE_SPIRV_TOOLS)
    add_test(NAME mariachii_vk_framegen COMMAND mariachii-host-tests --framegen-vk-self-test)
    set_tests_properties(mariachii_vk_framegen PROPERTIES WORKING_DIRECTORY "${MARIACHII_ROOT}" TIMEOUT 30 LABELS "gpu")
endif()

# 5. Target (C): Headless Switch 2 (.nro) End-to-End A64Jit + Microkernel + IpcHle + Vulkan Runner
# Share the heavy runtime objects between mariachii-run-nro and mariachii-boot-trace (Layer 6A).
set(MARIACHII_MICROKERNEL_SOURCES
    "${MARIACHII_ROOT}/kernel/microkernel.cpp"
    "${MARIACHII_ROOT}/kernel/microkernel_sync.cpp"
    "${MARIACHII_ROOT}/kernel/microkernel_debug.cpp"
    "${MARIACHII_ROOT}/kernel/microkernel_mem.cpp"
    "${MARIACHII_ROOT}/kernel/microkernel_svc.cpp"
)

set(MARIACHII_IPC_HLE_SOURCES
    "${MARIACHII_ROOT}/kernel/ipc_hle.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_hid.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_gpu_va.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_save_fs.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_audio.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_nvdrv.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_nvdrv_nx2.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_vi.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_video.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_fs.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_am.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_sys.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_account_net.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_gpu_submit.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_hle_state.cpp"
)

set(OUNCE_ROMS_DIR "${CMAKE_CURRENT_BINARY_DIR}/ounce_roms")
set(_MARIACHII_SKIPPED_NRO_TESTS 0)

if(MARIACHII_HAVE_NRO_RUNTIME)
    add_library(mariachii_nro_runtime STATIC
        "${MARIACHII_ROOT}/src/live_state_backend.cpp"
        "${MARIACHII_ROOT}/ui/quick_store.cpp"
        "${MARIACHII_ROOT}/ui/save_store.cpp"
        ${MARIACHII_GUEST_MEMORY_SOURCES}
        ${MARIACHII_MICROKERNEL_SOURCES}
        "${MARIACHII_ROOT}/kernel/guest_pause.cpp"
        ${MARIACHII_IPC_HLE_SOURCES}
        "${MARIACHII_ROOT}/kernel/pad_features.cpp"
        "${MARIACHII_ROOT}/kernel/ipc_pad.cpp"
        "${MARIACHII_ROOT}/ui/quick_menu.cpp"
        "${MARIACHII_ROOT}/kernel/software_keyboard.cpp"
        "${MARIACHII_ROOT}/ui/jardin_keyboard.cpp"
        "${MARIACHII_ROOT}/kernel/ipc_hle_gpu.cpp"
        "${MARIACHII_ROOT}/kernel/ipc_hle_gpu_render.cpp"
        "${MARIACHII_ROOT}/kernel/vertex_preflight.cpp"
        $<TARGET_OBJECTS:mariachii_host_renderer>
    )
    target_include_directories(mariachii_nro_runtime PUBLIC ${LIBPNG_INCLUDE_DIRS})
    target_compile_definitions(mariachii_nro_runtime PUBLIC MARIACHII_HOST_BUILD=1)
    target_compile_options(mariachii_nro_runtime PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(mariachii_nro_runtime PUBLIC mariachii_host_core PkgConfig::MENU_ART ${MARIACHII_VULKAN_LIB} ${LIBPNG_LIBRARIES} ${MARIACHII_SPIRV_TOOLS_LIB})

    add_executable(mariachii-run-nro
        "${CMAKE_CURRENT_SOURCE_DIR}/core_sched_test.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/gpu_unmap_test.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/multipad_test.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/run_nro_main.cpp"
    )
    target_compile_definitions(mariachii-run-nro PRIVATE MARIACHII_HOST_BUILD=1)
    target_compile_options(mariachii-run-nro PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(mariachii-run-nro PRIVATE mariachii_nro_runtime)

    # Layer 6A: Offline deterministic .mboot choreography replayer (< 1 s for all titles).
    add_executable(mariachii-boot-trace
        "${CMAKE_CURRENT_SOURCE_DIR}/mariachii_boot_trace.cpp"
    )
    target_compile_definitions(mariachii-boot-trace PRIVATE MARIACHII_HOST_BUILD=1)
    target_compile_options(mariachii-boot-trace PRIVATE -O2 -Wall -Wextra -Werror -Wno-unused-parameter)
    target_link_libraries(mariachii-boot-trace PRIVATE mariachii_nro_runtime)
    add_test(NAME mariachii_boot_trace_unit COMMAND mariachii-boot-trace --self-test)
    set_tests_properties(mariachii_boot_trace_unit PROPERTIES TIMEOUT 15)
endif()

macro(mariachii_add_nro_test test_name nro_file)
    if(MARIACHII_HAVE_NRO_RUNTIME AND EXISTS "${OUNCE_ROMS_DIR}/${nro_file}")
        add_test(NAME ${test_name} ${ARGN})
        set_tests_properties(${test_name} PROPERTIES LABELS "gpu")
    else()
        math(EXPR _MARIACHII_SKIPPED_NRO_TESTS "${_MARIACHII_SKIPPED_NRO_TESTS} + 1")
    endif()
endmacro()

mariachii_add_nro_test(mariachii_nro_sol_state "sol_state.nro"
    COMMAND python3 -B "${CMAKE_CURRENT_SOURCE_DIR}/sol_state_test.py"
            "$<TARGET_FILE:mariachii-run-nro>" "${OUNCE_ROMS_DIR}/sol_state.nro")
if(TEST mariachii_nro_sol_state)
    set_tests_properties(mariachii_nro_sol_state PROPERTIES TIMEOUT 25
        ENVIRONMENT "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation")
endif()
mariachii_add_nro_test(mariachii_nro_sol_console_output "dm_scene_transition.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/dm_scene_transition.nro"
            --console-output --arg "dm_scene_transition.nro --report-frames" --frames 6
            --expect-rgb 960,540,224,172,224,0 --expect-exit --timeout-ms 4000)
if(TEST mariachii_nro_sol_console_output)
    set_tests_properties(mariachii_nro_sol_console_output PROPERTIES TIMEOUT 10
        ENVIRONMENT "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation"
        FAIL_REGULAR_EXPRESSION "Validation Error;VUID-")
endif()
mariachii_add_nro_test(mariachii_nro_sol_vulkan "dm_scene_transition.nro"
    COMMAND python3 -B "${CMAKE_CURRENT_SOURCE_DIR}/sol_vulkan_test.py"
            "$<TARGET_FILE:mariachii-run-nro>" "${OUNCE_ROMS_DIR}/dm_scene_transition.nro"
            "$<TARGET_FILE:mariachii-replay>")
if(TEST mariachii_nro_sol_vulkan)
    set_tests_properties(mariachii_nro_sol_vulkan PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE
        ENVIRONMENT "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation")
endif()
mariachii_add_nro_test(mariachii_nro_sol_input "sol_input.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/sol_input.nro" --sol-input --expect-exit --timeout-ms 4000)
if(TEST mariachii_nro_sol_input)
    set_tests_properties(mariachii_nro_sol_input PROPERTIES TIMEOUT 10
        ENVIRONMENT "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation"
        PASS_REGULAR_EXPRESSION "sol input PASS libounce"
        FAIL_REGULAR_EXPRESSION "sol input FAIL|run-nro: FAIL|VUID-|Validation Error")
endif()
mariachii_add_nro_test(mariachii_nro_keyboard "keyboard.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/keyboard.nro" --arg "keyboard.nro --ctest"
            --expect-exit --timeout-ms 4000)
if(TEST mariachii_nro_keyboard)
    set_tests_properties(mariachii_nro_keyboard PROPERTIES TIMEOUT 10
        ENVIRONMENT "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation"
        PASS_REGULAR_EXPRESSION "keyboard PASS libounce"
        FAIL_REGULAR_EXPRESSION "keyboard FAIL|run-nro: FAIL|VUID-|Validation Error")
endif()
mariachii_add_nro_test(mariachii_nro_keyboard_interactive "keyboard.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/keyboard.nro" --keyboard-playback
            --expect-exit --frames 30 --timeout-ms 6000)
if(TEST mariachii_nro_keyboard_interactive)
    set_tests_properties(mariachii_nro_keyboard_interactive PROPERTIES TIMEOUT 12
        ENVIRONMENT "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation"
        PASS_REGULAR_EXPRESSION "keyboard PASS interactive length=9 cursor=9 changes=4 checks=2"
        FAIL_REGULAR_EXPRESSION "keyboard FAIL|run-nro: FAIL|VUID-|Validation Error")
endif()
mariachii_add_nro_test(mariachii_nro_vulkan_clear "vulkan-clear.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/vulkan-clear.nro"
            --frames 6 --out "${OUNCE_ROMS_DIR}/vulkan-clear.png" --expect-nonblack)
mariachii_add_nro_test(mariachii_nro_gles_triangle "gles-triangle.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/gles-triangle.nro"
            --frames 6 --out "${OUNCE_ROMS_DIR}/gles-triangle.png"
            --expect-nonblack --expect-varies
            --expect-rgb 100,100,25,25,38,8
            --expect-rgb 960,540,143,107,107,32)
mariachii_add_nro_test(mariachii_nro_gpu_conformance "gpu_conformance.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/gpu_conformance.nro"
            --arg "gpu_conformance.nro --ctest"
            --frames 4 --expect-exit --out "${OUNCE_ROMS_DIR}/gpu_conformance.png"
            --expect-nonblack --expect-varies
            --expect-rgb 480,270,230,30,30,8
            --expect-rgb 1440,270,30,230,50,8
            --expect-rgb 480,810,30,70,235,8
            --expect-rgb 1440,810,235,200,30,8
            --expect-sdmc-file gpu_conformance.txt:GPU_CONFORMANCE_PASS)
mariachii_add_nro_test(mariachii_nro_dense_storage "gpu_sync_cts.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/gpu_sync_cts.nro"
            --arg "gpu_sync_cts.nro --dense"
            --frames 0 --expect-exit --expect-sdmc-file storage_dense.txt:DENSE_PASS)
if(TEST mariachii_nro_dense_storage)
    set_tests_properties(mariachii_nro_dense_storage PROPERTIES TIMEOUT 20
        ENVIRONMENT "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation")
endif()

mariachii_add_nro_test(mariachii_nro_gpu_sync_cts "gpu_sync_cts.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/gpu_sync_cts.nro"
            --arg "gpu_sync_cts.nro --ctest"
            --frames 5 --expect-exit --out "${OUNCE_ROMS_DIR}/gpu_sync_cts.png"
            --expect-nonblack --expect-varies
            --expect-rgb 10,10,114,18,22,8
            --expect-rgb 480,270,228,36,44,8
            --expect-rgb 1440,270,32,220,64,8
            --expect-rgb 480,810,36,84,232,8
            --expect-rgb 1440,810,236,196,28,8
            --expect-rgb 960,540,20,224,228,8
            --expect-sdmc-file gpu_sync_cts.txt:GPU_SYNC_CTS_PASS)
if(TEST mariachii_nro_gpu_sync_cts)
    set_tests_properties(mariachii_nro_gpu_sync_cts PROPERTIES TIMEOUT 30)
endif()
mariachii_add_nro_test(mariachii_nro_syncpoint_order "syncpoint_order.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/syncpoint_order.nro"
            --arg "syncpoint_order.nro --ctest"
            --frames 4 --expect-exit --timeout-ms 5000
            --out "${OUNCE_ROMS_DIR}/syncpoint_order.png"
            --expect-nonblack --expect-varies
            --expect-rgb 480,270,228,36,44,8
            --expect-rgb 1440,270,32,220,64,8
            --expect-rgb 480,810,36,84,232,8
            --expect-rgb 1440,810,236,196,28,8
            --expect-rgb 960,540,20,224,120,8
            --expect-sdmc-file syncpoint_order.txt:SYNCPOINT_ORDER_PASS)
mariachii_add_nro_test(mariachii_nro_msaa_resolve_cts "msaa_resolve_cts.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/msaa_resolve_cts.nro"
            --arg "msaa_resolve_cts.nro --ctest"
            --frames 4 --expect-exit --timeout-ms 5000
            --out "${OUNCE_ROMS_DIR}/msaa_resolve_cts.png"
            --expect-nonblack --expect-varies
            --expect-rgb 480,270,20,40,220,8
            --expect-rgb 1440,270,30,220,60,8
            --expect-rgb 480,810,220,200,20,8
            --expect-rgb 1440,810,230,30,30,8
            --expect-rgb 960,540,20,224,120,8
            --expect-sdmc-file msaa_resolve_cts.txt:MSAA_RESOLVE_CTS_PASS)
mariachii_add_nro_test(mariachii_nro_mem_alias_cts "mem_alias_cts.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/mem_alias_cts.nro"
            --arg "mem_alias_cts.nro --ctest"
            --frames 4 --expect-exit --timeout-ms 5000
            --out "${OUNCE_ROMS_DIR}/mem_alias_cts.png"
            --expect-nonblack --expect-varies
            --expect-rgb 120,100,20,180,190,8
            --expect-rgb 480,270,230,80,40,8
            --expect-rgb 1200,135,228,36,44,8
            --expect-rgb 1680,135,32,220,64,8
            --expect-rgb 1200,405,36,84,232,8
            --expect-rgb 1680,405,236,140,28,8
            --expect-rgb 480,810,80,70,230,8
            --expect-rgb 1440,810,235,195,30,8
            --expect-rgb 960,540,20,224,120,8
            --expect-sdmc-file mem_alias_cts.txt:MEM_ALIAS_CTS_PASS)
mariachii_add_nro_test(mariachii_nro_indirect_draw_cts "indirect_draw_cts.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/indirect_draw_cts.nro"
            --arg "indirect_draw_cts.nro --ctest"
            --frames 4 --expect-exit --timeout-ms 5000
            --out "${OUNCE_ROMS_DIR}/indirect_draw_cts.png"
            --expect-nonblack --expect-varies
            --expect-rgb 240,135,230,60,40,8
            --expect-rgb 480,270,40,220,70,8
            --expect-rgb 720,405,40,90,230,8
            --expect-rgb 1440,270,235,195,30,8
            --expect-rgb 480,810,30,210,220,8
            --expect-rgb 1440,810,215,50,210,8
            --expect-rgb 960,540,20,224,120,8
            --expect-sdmc-file indirect_draw_cts.txt:INDIRECT_DRAW_CTS_PASS)
mariachii_add_nro_test(mariachii_nro_audio_timing_cts "audio_timing_cts.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/audio_timing_cts.nro"
            --arg "audio_timing_cts.nro --ctest"
            --frames 4 --expect-exit --timeout-ms 5000
            --out "${OUNCE_ROMS_DIR}/audio_timing_cts.png"
            --expect-nonblack --expect-varies
            --expect-rgb 480,270,24,212,88,8
            --expect-rgb 1440,270,24,212,88,8
            --expect-rgb 480,810,24,212,88,8
            --expect-rgb 1440,810,24,212,88,8
            --expect-rgb 960,540,240,240,240,8
            --expect-sdmc-file audio_timing_cts.txt:AUDIO_TIMING_CTS_PASS)
foreach(_nro_cts IN ITEMS
    mariachii_nro_syncpoint_order
    mariachii_nro_msaa_resolve_cts
    mariachii_nro_mem_alias_cts
    mariachii_nro_indirect_draw_cts
    mariachii_nro_audio_timing_cts)
    if(TEST ${_nro_cts})
        set_tests_properties(${_nro_cts} PROPERTIES TIMEOUT 15
            ENVIRONMENT "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation")
    endif()
endforeach()
mariachii_add_nro_test(mariachii_nro_kernel_jit_torture "kernel_jit_torture.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/kernel_jit_torture.nro"
            --arg "kernel_jit_torture.nro --ctest"
            --frames 3 --expect-exit --out "${OUNCE_ROMS_DIR}/kernel_jit_torture.png"
            --expect-nonblack --expect-rgb 960,540,20,210,80,8
            --expect-sdmc-file torture_result.txt:PASS)
# Clean-room NX2 hardware oracle probes (PENDING_REAL_SWITCH2_HW_ORACLE).
foreach(probe IN ITEMS wait_cancel_probe hid_cmd109_probe audout_vol_probe)
    if(MARIACHII_HAVE_NRO_RUNTIME AND EXISTS "${OUNCE_ROMS_DIR}/${probe}.nro")
        add_test(NAME mariachii_nro_${probe}
            COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/${probe}.nro"
                    --frames 0 --expect-exit --timeout-ms 5000
                    --expect-sdmc-file ${probe}.txt:PROBE_COMPLETE)
        set_tests_properties(mariachii_nro_${probe} PROPERTIES TIMEOUT 15 LABELS "gpu")
    endif()
endforeach()
mariachii_add_nro_test(mariachii_nro_dm_page_probe "dm_scene_transition.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/dm_scene_transition.nro"
            --arg "dm_scene_transition.nro --page-probe"
            --heap-mib 384 --dm-mib 256 --expect-exit --expect-zero-swap
            --expect-min-unpacks 128 --expect-sdmc-file dm_page_probe.txt:PAGE_PROBE_OK)
mariachii_add_nro_test(mariachii_nro_dm_scene_transition "dm_scene_transition.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/dm_scene_transition.nro"
            --arg "dm_scene_transition.nro --ctest"
            --dm-mib 1024 --frames 63 --expect-exit --expect-scene-transition
            --out "${OUNCE_ROMS_DIR}/dm_scene_transition.png"
            --expect-nonblack --expect-rgb 960,540,25,175,235,10
            --expect-sdmc-file transition_result.txt:PASS)
mariachii_add_nro_test(mariachii_nro_dm_scene_transition_ui_load "dm_scene_transition.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/dm_scene_transition.nro"
            --arg "dm_scene_transition.nro --ctest --ui-load"
            --dm-mib 1024 --frames 63 --expect-exit --expect-scene-transition --expect-zero-swap
            --out "${OUNCE_ROMS_DIR}/dm_scene_transition_ui_load.png"
            --expect-nonblack --expect-rgb 960,540,25,175,235,10
            --expect-sdmc-file transition_result.txt:PASS)
mariachii_add_nro_test(mariachii_nro_dm_scene_transition_heavy_frag "dm_scene_transition.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/dm_scene_transition.nro"
            --arg "dm_scene_transition.nro --ctest --ui-load --heavy-frag"
            --heap-mib 768 --dm-mib 1024 --frames 69 --expect-exit --expect-scene-transition
            --expect-zero-swap --expect-min-compacted 4
            --out "${OUNCE_ROMS_DIR}/dm_scene_transition_heavy_frag.png"
            --expect-nonblack --expect-rgb 960,540,25,175,235,10
            --expect-sdmc-file transition_result.txt:PASS)
mariachii_add_nro_test(mariachii_nro_shared_dm "dm_scene_transition.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/dm_scene_transition.nro"
            --arg "dm_scene_transition.nro --ctest --ui-load --heavy-frag"
            --heap-mib 768 --dm-mib 4096 --shared-dm --dm-reserve-mib 1024 --frames 69 --expect-exit --expect-scene-transition
            --expect-zero-swap --expect-min-compacted 4
            --expect-nonblack --expect-rgb 960,540,25,175,235,10
            --expect-sdmc-file transition_result.txt:PASS)
foreach(_nro_dm IN ITEMS
    mariachii_nro_dm_page_probe
    mariachii_nro_dm_scene_transition
    mariachii_nro_dm_scene_transition_ui_load
    mariachii_nro_dm_scene_transition_heavy_frag
    mariachii_nro_shared_dm)
    if(TEST ${_nro_dm})
        set_tests_properties(${_nro_dm} PROPERTIES
            ENVIRONMENT "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation"
            FAIL_REGULAR_EXPRESSION "Validation Error:|Validation Warning:|VUID-")
    endif()
endforeach()
mariachii_add_nro_test(mariachii_nro_bench "MariachiiBench.nro"
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/MariachiiBench.nro"
            --arg "MariachiiBench.nro --ctest"
            --frames 8 --expect-exit --out "${OUNCE_ROMS_DIR}/MariachiiBench.png"
            --expect-nonblack --expect-varies
            --expect-sdmc-file mariachii_bench.txt:BENCH_PASS)

mariachii_add_nro_test(mariachii_capture_replay "gpu_conformance.nro"
    COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/test_capture_replay.py"
            "$<TARGET_FILE:mariachii-run-nro>" "$<TARGET_FILE:mariachii-replay>"
            "${OUNCE_ROMS_DIR}/gpu_conformance.nro")

foreach(mode IN ITEMS standard heavy)
    set(history_args "")
    if(mode STREQUAL "heavy")
        set(history_args --heavy)
    endif()
    mariachii_add_nro_test(mariachii_capture_history_${mode} "gpu_history.nro"
        COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/test_capture_replay.py"
                "$<TARGET_FILE:mariachii-run-nro>" "$<TARGET_FILE:mariachii-replay>"
                "${OUNCE_ROMS_DIR}/gpu_history.nro" ${history_args})
endforeach()
foreach(tool IN ITEMS debug_client frame_metrics cpu_profile dm_metrics compare_burst ps5_lock backup_saves boot_gate tester_ui qa_provenance)
    add_test(NAME mariachii_${tool}
        COMMAND python3 -B "${MARIACHII_ROOT}/tools/test_${tool}.py")
endforeach()

if(MARIACHII_HAVE_SPIRV_TOOLS)
    add_executable(mariachii-geometry-link geometry_link_test.cpp)
    target_link_libraries(mariachii-geometry-link PRIVATE mariachii_host_core ${MARIACHII_SPIRV_TOOLS_LIB})
    add_test(NAME mariachii_geometry_link COMMAND mariachii-geometry-link)

    add_executable(mariachii-tcs-invocation-output tcs_invocation_output_test.cpp)
    target_compile_definitions(mariachii-tcs-invocation-output PRIVATE MARIACHII_HOST_BUILD=1)
    target_compile_options(mariachii-tcs-invocation-output PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(mariachii-tcs-invocation-output PRIVATE mariachii_host_core ${MARIACHII_SPIRV_TOOLS_LIB})
    add_test(NAME mariachii_tcs_invocation_output COMMAND mariachii-tcs-invocation-output)
    set_tests_properties(mariachii_tcs_invocation_output PROPERTIES TIMEOUT 15)
endif()

add_executable(mariachii-packed-slab packed_slab_test.cpp)
target_include_directories(mariachii-packed-slab PRIVATE "${MARIACHII_ROOT}")
target_link_libraries(mariachii-packed-slab PRIVATE Threads::Threads libzstd_static)
add_test(NAME mariachii_packed_slab COMMAND mariachii-packed-slab)
set_tests_properties(mariachii_packed_slab PROPERTIES TIMEOUT 30)

add_executable(mariachii-page-codec-tests "${CMAKE_CURRENT_SOURCE_DIR}/page_codec_tests.cpp")
target_compile_definitions(mariachii-page-codec-tests PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-page-codec-tests PRIVATE -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
target_link_libraries(mariachii-page-codec-tests PRIVATE mariachii_host_core)
add_test(NAME mariachii_page_codec_tests COMMAND mariachii-page-codec-tests)
set_tests_properties(mariachii_page_codec_tests PROPERTIES TIMEOUT 15)

add_executable(mariachii-mme64-differential mme64_differential.cpp)
target_link_libraries(mariachii-mme64-differential PRIVATE mariachii_host_core)
target_compile_options(mariachii-mme64-differential PRIVATE -O2 -Wall -Wextra)
add_test(NAME mariachii_mme64_differential COMMAND mariachii-mme64-differential)
set_tests_properties(mariachii_mme64_differential PROPERTIES TIMEOUT 30)

add_executable(mariachii-memory-ownership-test memory_ownership_test.cpp)
target_include_directories(mariachii-memory-ownership-test PRIVATE "${MARIACHII_ROOT}")
target_link_libraries(mariachii-memory-ownership-test PRIVATE mariachii_host_core Threads::Threads)
target_compile_definitions(mariachii-memory-ownership-test PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-memory-ownership-test PRIVATE -O2 -Wall -Wextra)
add_test(NAME mariachii_memory_ownership COMMAND mariachii-memory-ownership-test)
set_tests_properties(mariachii_memory_ownership PROPERTIES TIMEOUT 30)

function(add_texture_case name)
    if(MARIACHII_HAVE_NRO_RUNTIME AND EXISTS "${OUNCE_ROMS_DIR}/texture_stream.nro")
        add_test(NAME mariachii_texture_${name}
            COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/test_texture_stream.py"
                    "$<TARGET_FILE:mariachii-run-nro>" "$<TARGET_FILE:mariachii-replay>"
                    "${OUNCE_ROMS_DIR}/texture_stream.nro" ${ARGN})
        set_tests_properties(mariachii_texture_${name} PROPERTIES TIMEOUT 180 LABELS "gpu")
    else()
        math(EXPR _MARIACHII_SKIPPED_NRO_TESTS "${_MARIACHII_SKIPPED_NRO_TESTS} + 1")
        set(_MARIACHII_SKIPPED_NRO_TESTS "${_MARIACHII_SKIPPED_NRO_TESTS}" PARENT_SCOPE)
    endif()
endfunction()
add_texture_case(array)
add_texture_case(wide_array --wide-array --grid 1x1)
add_texture_case(cold_pipeline --high-tic)
if(TEST mariachii_texture_cold_pipeline)
    set_tests_properties(mariachii_texture_cold_pipeline PROPERTIES ENVIRONMENT "MARIACHII_TEST_ASYNC=1")
endif()
add_texture_case(high_tic --high-tic)
add_texture_case(dynamic --dynamic-layer)
add_texture_case(square --grid 3x2)
add_texture_case(rect --grid 3x2 --rect)
add_texture_case(cube --cube)
add_texture_case(cube_view --cube-view)
add_texture_case(cube_mip --cube-mip)
add_texture_case(depth --grid 8x8 --rect)
add_texture_case(dense --dense)
add_texture_case(stream --stress --rect)
add_texture_case(combined --stress --dense --rect --shared-depth)
if(_MARIACHII_SKIPPED_NRO_TESTS GREATER 0)
    message(STATUS "Skipping ${_MARIACHII_SKIPPED_NRO_TESTS} ounce-devkit .nro tests (missing binaries in ${OUNCE_ROMS_DIR}; build via ./tools/build_ounce_roms.sh if OUNCE_DEVKIT_DIR is configured).")
endif()

if(MARIACHII_VULKAN_INC)
    add_executable(mariachii-stage1-inline stage1_inline_test.cpp stage1_inline_macro_test.cpp ${MARIACHII_STAGE1_SOURCES})
    target_include_directories(mariachii-stage1-inline PRIVATE "${MARIACHII_VULKAN_INC}")
    target_link_libraries(mariachii-stage1-inline PRIVATE mariachii_host_core)
    add_test(NAME mariachii_stage1_inline COMMAND mariachii-stage1-inline)
    add_executable(mariachii-stage1-state stage1_state_test.cpp ${MARIACHII_STAGE1_SOURCES})
    target_include_directories(mariachii-stage1-state PRIVATE "${MARIACHII_VULKAN_INC}")
    target_link_libraries(mariachii-stage1-state PRIVATE mariachii_host_core)
    add_test(NAME mariachii_stage1_state COMMAND mariachii-stage1-state)
endif()
add_executable(mariachii-image-registry image_registry_test.cpp)
target_link_libraries(mariachii-image-registry PRIVATE mariachii_host_core)
add_test(NAME mariachii_image_registry COMMAND mariachii-image-registry)
add_executable(mariachii-large-pass-split large_pass_split_test.cpp)
target_include_directories(mariachii-large-pass-split PRIVATE "${MARIACHII_ROOT}")
add_test(NAME mariachii_large_pass_split COMMAND mariachii-large-pass-split)
add_executable(mariachii-clock-domains clock_domain_test.cpp)
target_include_directories(mariachii-clock-domains PRIVATE "${MARIACHII_ROOT}")
add_test(NAME mariachii_clock_domains COMMAND mariachii-clock-domains)
add_executable(mariachii-ps5-winsys-poll ps5_winsys_poll_test.cpp)
target_link_libraries(mariachii-ps5-winsys-poll PRIVATE pthread)
add_test(NAME mariachii_ps5_winsys_poll_test COMMAND mariachii-ps5-winsys-poll)
add_executable(mariachii-shader-sign-mod shader_sign_mod_test.cpp)
target_include_directories(mariachii-shader-sign-mod PRIVATE "${MARIACHII_ROOT}")
target_link_libraries(mariachii-shader-sign-mod PRIVATE mariachii_host_core)
add_test(NAME mariachii_shader_sign_mod_test COMMAND mariachii-shader-sign-mod)
add_executable(mariachii-vertex-preflight vertex_preflight_test.cpp)
target_include_directories(mariachii-vertex-preflight PRIVATE "${MARIACHII_ROOT}")
add_test(NAME mariachii_vertex_preflight COMMAND mariachii-vertex-preflight)
if(LIBOPUS_FOUND)
    add_executable(mariachii-opus-state opus_state_test.cpp)
    target_include_directories(mariachii-opus-state PRIVATE ${LIBOPUS_INCLUDE_DIRS})
    target_link_libraries(mariachii-opus-state PRIVATE mariachii_host_core)
    add_test(NAME mariachii_opus_state COMMAND mariachii-opus-state)
endif()
add_executable(mariachii-index-bounds index_bounds_test.cpp)
target_link_libraries(mariachii-index-bounds PRIVATE mariachii_host_core)
add_test(NAME mariachii_index_bounds COMMAND mariachii-index-bounds)
add_executable(mariachii-geometry-residency geometry_residency_test.cpp)
target_link_libraries(mariachii-geometry-residency PRIVATE mariachii_host_core)
add_test(NAME mariachii_geometry_residency COMMAND mariachii-geometry-residency)

add_executable(mariachii-constant-plan constant_plan_test.cpp)
target_link_libraries(mariachii-constant-plan PRIVATE mariachii_host_core)
add_test(NAME mariachii_constant_plan COMMAND mariachii-constant-plan)
set_tests_properties(mariachii_constant_plan PROPERTIES TIMEOUT 5)

if(MARIACHII_HAVE_SPIRV_TOOLS)
    add_executable(mariachii-handle-footprint handle_footprint_test.cpp)
    target_link_libraries(mariachii-handle-footprint PRIVATE mariachii_host_core ${MARIACHII_SPIRV_TOOLS_LIB})
    add_test(NAME mariachii_handle_footprint COMMAND mariachii-handle-footprint)
endif()

if(MARIACHII_HAVE_NRO_RUNTIME)
    add_test(NAME mariachii_core_sched COMMAND mariachii-run-nro --core-sched-self-test)
    set_tests_properties(mariachii_core_sched PROPERTIES TIMEOUT 15)
    add_test(NAME mariachii_multipad_8p COMMAND mariachii-run-nro --multipad-self-test)
    add_test(NAME mariachii_keyboard_ipc COMMAND mariachii-run-nro --keyboard-self-test)
    set_tests_properties(mariachii_keyboard_ipc PROPERTIES TIMEOUT 10)
endif()
add_executable(mariachii-keyboard-test jardin_keyboard_test.cpp
    "${MARIACHII_ROOT}/kernel/software_keyboard.cpp"
    "${MARIACHII_ROOT}/ui/jardin_keyboard.cpp")
target_include_directories(mariachii-keyboard-test PRIVATE "${MARIACHII_ROOT}")
target_compile_options(mariachii-keyboard-test PRIVATE -Wall -Wextra)
target_link_libraries(mariachii-keyboard-test PRIVATE Threads::Threads)
add_test(NAME mariachii_keyboard_limits COMMAND mariachii-keyboard-test)
if(MARIACHII_HAVE_NRO_RUNTIME)
    add_test(NAME mariachii_local_content_status COMMAND mariachii-run-nro --local-content-self-test)
    add_test(NAME mariachii_game_language COMMAND mariachii-run-nro --game-language-self-test)
    add_test(NAME mariachii_batch_c_ipc COMMAND mariachii-run-nro --batch-c-ipc-self-test)
    add_test(NAME mariachii_gpu_unmap COMMAND mariachii-run-nro --gpu-unmap-self-test)
    set_tests_properties(mariachii_multipad_8p mariachii_local_content_status mariachii_game_language mariachii_batch_c_ipc mariachii_gpu_unmap PROPERTIES TIMEOUT 15)
endif()

# Exercise the native menu and controller pipelines without a WSI surface.
include("${MARIACHII_ROOT}/ui/overlay_version.cmake")
if(MARIACHII_HAVE_UI_TEST_DEPS)
    add_executable(mariachii-menu-test
        "${MARIACHII_ROOT}/ui/tests/menu_test.cpp"
        "${MARIACHII_ROOT}/ui/tests/artwork_test.cpp"
        "${MARIACHII_ROOT}/ui/quick_view.cpp"
        "${MARIACHII_ROOT}/ui/quick_store.cpp"
        "${MARIACHII_ROOT}/ui/quick_menu.cpp"
        "${MARIACHII_ROOT}/ui/ui_renderer.cpp"
        "${MARIACHII_ROOT}/ui/perf_overlay.cpp"
        "${MARIACHII_ROOT}/ui/jardin_keyboard.cpp"
        "${MARIACHII_ROOT}/ui/jardin_keyboard_view.cpp"
        "${MARIACHII_ROOT}/ui/studio.cpp"
        "${MARIACHII_ROOT}/ui/menu_audio.cpp"
        "${MARIACHII_ROOT}/ui/menu_sounds.cpp"
        "${MARIACHII_ROOT}/ui/players.cpp"
        "${MARIACHII_ROOT}/ui/menu_jobs.cpp"
        "${MARIACHII_ROOT}/ui/memories.cpp"
        "${MARIACHII_ROOT}/ui/menu_extras.cpp"
        "${MARIACHII_ROOT}/ui/play_diary.cpp"
        "${MARIACHII_ROOT}/ui/save_store.cpp"
        "${MARIACHII_ROOT}/ui/menu_motion.cpp"
        "${MARIACHII_ROOT}/ui/menu.cpp"
        "${MARIACHII_ROOT}/ui/menu_view.cpp"
        "${MARIACHII_ROOT}/ui/library.cpp"
        "${MARIACHII_ROOT}/ui/application_titles.cpp"
        "${MARIACHII_ROOT}/ui/game_db.cpp"
        "${MARIACHII_ROOT}/ui/interface_language.cpp"
        "${MARIACHII_ROOT}/ui/title_font.cpp"
        "${MARIACHII_ROOT}/ui/artwork.cpp"
        "${MARIACHII_ROOT}/ui/home_images.cpp"
        "${MARIACHII_ROOT}/ui/artwork_catalog.cpp"
        "${MARIACHII_ROOT}/ui/artwork_http.cpp"
        "${MARIACHII_ROOT}/ui/events.cpp"
        ${MARIACHII_GUEST_MEMORY_SOURCES}
        "${MARIACHII_ROOT}/gpu/vk_context.cpp"
        "${MARIACHII_ROOT}/gpu/ubo_ring.cpp")
    target_include_directories(mariachii-menu-test PRIVATE "${STB_INC}" ${LIBPNG_INCLUDE_DIRS})
    target_compile_options(mariachii-menu-test PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(mariachii-menu-test PRIVATE mariachii_host_core PkgConfig::MENU_OPUS PkgConfig::MENU_ART OpenSSL::Crypto ${MARIACHII_VULKAN_LIB} ${LIBPNG_LIBRARIES})
    add_test(NAME menu_native COMMAND mariachii-menu-test)
    set_tests_properties(menu_native PROPERTIES WORKING_DIRECTORY "${MARIACHII_ROOT}" TIMEOUT 60 LABELS "gpu")
endif()
if(MARIACHII_HAVE_MENU_ART_TESTS)
    add_executable(mariachii-save-test "${MARIACHII_ROOT}/ui/tests/save_store_test.cpp" "${MARIACHII_ROOT}/ui/save_store.cpp")
    target_include_directories(mariachii-save-test PRIVATE "${MARIACHII_ROOT}")
    target_link_libraries(mariachii-save-test PRIVATE PkgConfig::MENU_ART mariachii_host_core)
    target_compile_options(mariachii-save-test PRIVATE -Wall -Wextra)
    add_test(NAME saves_native COMMAND mariachii-save-test)
    add_executable(mariachii-state-archive state_archive_test.cpp "${MARIACHII_ROOT}/ui/save_store.cpp")
    target_link_libraries(mariachii-state-archive PRIVATE PkgConfig::MENU_ART mariachii_host_core)
    target_compile_options(mariachii-state-archive PRIVATE -Wall -Wextra -Werror)
    add_test(NAME state_archive COMMAND mariachii-state-archive)
endif()
if(MARIACHII_HOST_BUILD_UI_TESTS AND LIBPNG_FOUND)
    add_executable(mariachii-quick-menu-test "${MARIACHII_ROOT}/ui/tests/quick_menu_test.cpp"
        "${MARIACHII_ROOT}/ui/quick_menu.cpp" "${MARIACHII_ROOT}/ui/quick_store.cpp")
    target_include_directories(mariachii-quick-menu-test PRIVATE "${MARIACHII_ROOT}" ${LIBPNG_INCLUDE_DIRS})
    target_compile_definitions(mariachii-quick-menu-test PRIVATE MARIACHII_HOST_BUILD=1)
    target_link_libraries(mariachii-quick-menu-test PRIVATE mariachii_host_core ${LIBPNG_LIBRARIES})
    target_compile_options(mariachii-quick-menu-test PRIVATE -Wall -Wextra)
    add_test(NAME quick_menu COMMAND mariachii-quick-menu-test)

    # Exercise the same inputs and native renderer with the tester rows compiled in.
    add_executable(mariachii-tester-navigation "${MARIACHII_ROOT}/ui/tests/quick_menu_test.cpp"
        "${MARIACHII_ROOT}/ui/quick_menu.cpp" "${MARIACHII_ROOT}/ui/quick_store.cpp"
        "${MARIACHII_ROOT}/ui/jardin_keyboard.cpp")
    target_include_directories(mariachii-tester-navigation PRIVATE "${MARIACHII_ROOT}" ${LIBPNG_INCLUDE_DIRS})
    target_compile_definitions(mariachii-tester-navigation PRIVATE MARIACHII_HOST_BUILD=1 MARIACHII_TESTER_BUILD=1)
    target_link_libraries(mariachii-tester-navigation PRIVATE mariachii_host_core ${LIBPNG_LIBRARIES})
    target_compile_options(mariachii-tester-navigation PRIVATE -Wall -Wextra)
    add_test(NAME sol_tester_navigation COMMAND mariachii-tester-navigation)
endif()

if(MARIACHII_HAVE_UI_TEST_DEPS)
    get_target_property(SOL_MENU_SOURCES mariachii-menu-test SOURCES)
    add_executable(mariachii-tester-menu-render ${SOL_MENU_SOURCES} "${MARIACHII_ROOT}/platform/tester_client.cpp"
        "${MARIACHII_ROOT}/platform/tester_client_bundle.cpp"
        "${MARIACHII_ROOT}/platform/tester_client_upload.cpp")
    target_include_directories(mariachii-tester-menu-render PRIVATE "${STB_INC}" ${LIBPNG_INCLUDE_DIRS})
    target_compile_definitions(mariachii-tester-menu-render PRIVATE MARIACHII_TESTER_BUILD=1
        "MARIACHII_GIT_REV=\"${MARIACHII_GIT_REV}\"")
    target_compile_options(mariachii-tester-menu-render PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(mariachii-tester-menu-render PRIVATE mariachii_host_core PkgConfig::MENU_OPUS
        PkgConfig::MENU_ART OpenSSL::Crypto ${MARIACHII_VULKAN_LIB} ${LIBPNG_LIBRARIES} libzstd_static Threads::Threads)
    add_test(NAME sol_tester_native COMMAND mariachii-tester-menu-render --quick)
    set_tests_properties(sol_tester_native PROPERTIES WORKING_DIRECTORY "${MARIACHII_ROOT}" TIMEOUT 60 LABELS "gpu"
                         ENVIRONMENT "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation")
endif()
add_executable(mariachii-pad-features-test "${MARIACHII_ROOT}/host/pad_features_test.cpp"
    "${MARIACHII_ROOT}/kernel/pad_features.cpp")
target_include_directories(mariachii-pad-features-test PRIVATE "${MARIACHII_ROOT}")
target_compile_definitions(mariachii-pad-features-test PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-pad-features-test PRIVATE -Wall -Wextra)
add_test(NAME pad_features COMMAND mariachii-pad-features-test)
add_executable(mariachii-public-config-test
    "${MARIACHII_ROOT}/ui/tests/public_config_test.cpp"
    "${MARIACHII_ROOT}/ui/players.cpp"
    "${MARIACHII_ROOT}/ui/config.cpp")
target_include_directories(mariachii-public-config-test PRIVATE "${MARIACHII_ROOT}")
target_compile_definitions(mariachii-public-config-test PRIVATE MARIACHII_HOST_BUILD=1 MARIACHII_PUBLIC_BUILD=1)
target_compile_options(mariachii-public-config-test PRIVATE -Wall -Wextra)
add_test(NAME public_config COMMAND mariachii-public-config-test)
# Byte comparison is compiler-version sensitive. Always check the reference SDK for a release.
find_program(MARIACHII_GLSLANG glslangValidator)
find_program(MARIACHII_GLSLC glslc)
find_program(MARIACHII_SPIRV_VAL spirv-val)
if(MARIACHII_GLSLANG AND MARIACHII_GLSLC AND MARIACHII_SPIRV_VAL)
    execute_process(COMMAND "${MARIACHII_GLSLANG}" -v OUTPUT_VARIABLE glslang_version)
    execute_process(COMMAND "${MARIACHII_GLSLC}" --version OUTPUT_VARIABLE glslc_version)
    if(glslang_version MATCHES "16[.]6[.]0" AND glslc_version MATCHES "2026[.]4")
        add_test(NAME embedded_shader_sources COMMAND python3 -B "${MARIACHII_ROOT}/tools/build_gpu_shaders.py" --check)
    endif()
endif()
add_test(NAME gamedb_package COMMAND python3 -B "${MARIACHII_ROOT}/ui/tests/gamedb_package_test.py")
add_test(NAME source_package COMMAND python3 -B "${MARIACHII_ROOT}/tools/test_package_source.py")
add_test(NAME modularity_guardrail COMMAND python3 -B "${MARIACHII_ROOT}/tools/check_modularity.py")
add_test(NAME modularity_guardrail_tests COMMAND python3 -B "${MARIACHII_ROOT}/tools/test_check_modularity.py")
set(MARIACHII_EVENTS_DIR "${MARIACHII_ROOT}/../Mariachii-Events/docs/v1" CACHE PATH "Local signed event feed for tests")
if(MARIACHII_HAVE_UI_TEST_DEPS AND EXISTS "${MARIACHII_EVENTS_DIR}/manifest.txt")
    add_test(NAME events_native COMMAND mariachii-menu-test --events "${MARIACHII_EVENTS_DIR}")
    set_tests_properties(events_native PROPERTIES WORKING_DIRECTORY "${MARIACHII_ROOT}" TIMEOUT 60 LABELS "gpu")
endif()

add_executable(mariachii-host1x-video-test "${CMAKE_CURRENT_SOURCE_DIR}/host1x_video_test.cpp")
target_compile_definitions(mariachii-host1x-video-test PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-host1x-video-test PRIVATE -O2 -Wall -Wextra -Werror -Wno-unused-parameter -fno-exceptions -fno-rtti)
target_link_libraries(mariachii-host1x-video-test PRIVATE mariachii_host_core)
add_test(NAME mariachii_host1x_video COMMAND mariachii-host1x-video-test)

add_executable(mariachii-log-ring-test log_ring_test.cpp)
target_link_libraries(mariachii-log-ring-test PRIVATE mariachii_host_core)
target_compile_options(mariachii-log-ring-test PRIVATE -O2 -Wall -Wextra -Werror)
add_test(NAME mariachii_log_ring COMMAND mariachii-log-ring-test --quiet)
set_tests_properties(mariachii_log_ring PROPERTIES TIMEOUT 15)

add_executable(mariachii-mcrash-test "${CMAKE_CURRENT_SOURCE_DIR}/mcrash_test.cpp")
target_compile_definitions(mariachii-mcrash-test PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-mcrash-test PRIVATE -O2 -Wall -Wextra -Werror -Wno-unused-parameter -fno-exceptions -fno-rtti)
target_link_libraries(mariachii-mcrash-test PRIVATE mariachii_host_core)
add_test(NAME mariachii_mcrash COMMAND mariachii-mcrash-test)
set_tests_properties(mariachii_mcrash PROPERTIES TIMEOUT 10)
add_test(NAME mariachii_mcrash_triage
    COMMAND python3 -B "${MARIACHII_ROOT}/tools/test_mcrash_triage.py" "$<TARGET_FILE:mariachii-mcrash-test>")
set_tests_properties(mariachii_mcrash_triage PROPERTIES TIMEOUT 15)

if(MARIACHII_HAVE_TESTER_CLIENT_TESTS)
    add_executable(mariachii-tester-client-test
        "${CMAKE_CURRENT_SOURCE_DIR}/tester_client_test.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tester_client_bundle_test.cpp"
        "${MARIACHII_ROOT}/platform/tester_client.cpp"
        "${MARIACHII_ROOT}/platform/tester_client_bundle.cpp"
        "${MARIACHII_ROOT}/platform/tester_client_upload.cpp"
        "${MARIACHII_ROOT}/platform/mcrash.cpp"
    )
    target_compile_definitions(mariachii-tester-client-test PRIVATE
        MARIACHII_HOST_BUILD=1
        MARIACHII_TESTER_BUILD=1
        "MARIACHII_GIT_REV=\"${MARIACHII_GIT_REV}\""
    )
    target_compile_options(mariachii-tester-client-test PRIVATE -O2 -Wall -Wextra -Werror -Wno-unused-parameter)
    target_link_libraries(mariachii-tester-client-test PRIVATE
        mariachii_host_core
        PkgConfig::MENU_ART
        OpenSSL::Crypto
        libzstd_static
        Threads::Threads
    )
    add_test(NAME tester_client COMMAND mariachii-tester-client-test)
    set_tests_properties(tester_client PROPERTIES TIMEOUT 60)
endif()

add_executable(mariachii-tester-play-clock tester_play_clock_test.cpp)
add_executable(mariachii-audio-history-test audio_history_test.cpp
    "${MARIACHII_ROOT}/platform/ps5/audio_out.cpp")
foreach(check IN ITEMS mariachii-tester-play-clock mariachii-audio-history-test)
    target_compile_definitions(${check} PRIVATE MARIACHII_HOST_BUILD=1 MARIACHII_TESTER_BUILD=1)
    target_compile_options(${check} PRIVATE -O2 -Wall -Wextra -Werror -Wno-unused-parameter)
    target_link_libraries(${check} PRIVATE mariachii_host_core Threads::Threads)
endforeach()
add_test(NAME mariachii_sol_audio_history COMMAND mariachii-audio-history-test)
add_test(NAME mariachii_sol_play_clock COMMAND mariachii-tester-play-clock)

if(MARIACHII_HAVE_TESTER_CLIENT_TESTS AND LIBPNG_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/quick_menu_test.cpp")
    add_executable(mariachii-tester-quick-menu-test
        "${CMAKE_CURRENT_SOURCE_DIR}/quick_menu_test.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/sol_report_flow.cpp"
        "${MARIACHII_ROOT}/src/report_capture.cpp"
        "${MARIACHII_ROOT}/ui/jardin_keyboard.cpp"
        "${MARIACHII_ROOT}/ui/quick_menu.cpp"
        "${MARIACHII_ROOT}/ui/quick_store.cpp"
        "${MARIACHII_ROOT}/platform/tester_client.cpp"
        "${MARIACHII_ROOT}/platform/tester_client_bundle.cpp"
        "${MARIACHII_ROOT}/platform/tester_client_upload.cpp"
    )
    target_include_directories(mariachii-tester-quick-menu-test PRIVATE
        "${MARIACHII_ROOT}"
        ${LIBPNG_INCLUDE_DIRS}
    )
    target_compile_definitions(mariachii-tester-quick-menu-test PRIVATE
        MARIACHII_HOST_BUILD=1
        MARIACHII_TESTER_BUILD=1
        MARIACHII_TEST_LOOPBACK_TLS=1
        "MARIACHII_GIT_REV=\"${MARIACHII_GIT_REV}\""
    )
    target_compile_options(mariachii-tester-quick-menu-test PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(mariachii-tester-quick-menu-test PRIVATE MARIACHII_CAPTURE_IO_TEST=1)
        target_link_options(mariachii-tester-quick-menu-test PRIVATE -Wl,--wrap=write)
    endif()
    target_link_libraries(mariachii-tester-quick-menu-test PRIVATE
        mariachii_host_core
        PkgConfig::MENU_ART
        OpenSSL::Crypto
        ${LIBPNG_LIBRARIES}
        libzstd_static
        Threads::Threads
    )
    add_test(NAME tester_quick_menu COMMAND mariachii-tester-quick-menu-test)
    set_tests_properties(tester_quick_menu PROPERTIES TIMEOUT 60)
endif()

add_test(NAME mariachii_upstream_radar
    COMMAND python3 -B "${MARIACHII_ROOT}/tools/test_upstream_radar.py")
set_tests_properties(mariachii_upstream_radar PROPERTIES TIMEOUT 15)

add_executable(mariachii-a64-fuzz
    "${CMAKE_CURRENT_SOURCE_DIR}/a64_jit_fuzz.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/a64_jit_fuzz_oracle.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/a64_jit_fuzz_gen.cpp")
target_compile_definitions(mariachii-a64-fuzz PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-a64-fuzz PRIVATE -O2 -Wall -Wextra -Werror -Wno-unused-parameter -fno-exceptions -fno-rtti)
target_link_libraries(mariachii-a64-fuzz PRIVATE mariachii_host_core)
add_test(NAME mariachii_a64_fuzz COMMAND mariachii-a64-fuzz --iters 2500)
set_tests_properties(mariachii_a64_fuzz PROPERTIES TIMEOUT 20)
set_tests_properties(mariachii_host1x_video PROPERTIES TIMEOUT 15)

add_executable(mariachii-system-archive-test "${CMAKE_CURRENT_SOURCE_DIR}/system_archive_test.cpp")
target_compile_definitions(mariachii-system-archive-test PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-system-archive-test PRIVATE -O2 -Wall -Wextra -Werror -Wno-unused-parameter -fno-exceptions -fno-rtti)
target_link_libraries(mariachii-system-archive-test PRIVATE mariachii_host_core z)
add_test(NAME mariachii_system_archive COMMAND mariachii-system-archive-test)
set_tests_properties(mariachii_system_archive PROPERTIES TIMEOUT 15)

add_executable(mariachii-audren-oracle-test "${CMAKE_CURRENT_SOURCE_DIR}/audren_oracle_test.cpp")
target_compile_definitions(mariachii-audren-oracle-test PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-audren-oracle-test PRIVATE -O2 -Wall -Wextra -Werror -Wno-unused-parameter -fno-exceptions -fno-rtti)
target_link_libraries(mariachii-audren-oracle-test PRIVATE mariachii_host_core)
add_test(NAME mariachii_audren_oracle COMMAND mariachii-audren-oracle-test)
set_tests_properties(mariachii_audren_oracle PROPERTIES TIMEOUT 15)

add_executable(mariachii-loader-compat-test
    "${CMAKE_CURRENT_SOURCE_DIR}/loader_compat_test.cpp"
    "${MARIACHII_ROOT}/loader/nso_loader.cpp"
    "${MARIACHII_ROOT}/loader/multi_nso_loader.cpp"
    ${MARIACHII_GUEST_MEMORY_SOURCES}
)
target_compile_definitions(mariachii-loader-compat-test PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-loader-compat-test PRIVATE -O2 -Wall -Wextra -Werror -Wno-unused-parameter -fno-exceptions -fno-rtti)
target_link_libraries(mariachii-loader-compat-test PRIVATE mariachii_host_core z)
add_test(NAME mariachii_loader_compat COMMAND mariachii-loader-compat-test)
set_tests_properties(mariachii_loader_compat PROPERTIES TIMEOUT 15)

if(MARIACHII_HAVE_RENDERER_DEPS)
    add_executable(mariachii-hle-compat-test
        "${CMAKE_CURRENT_SOURCE_DIR}/hle_compat_test.cpp"
        ${MARIACHII_GUEST_MEMORY_SOURCES}
        ${MARIACHII_MICROKERNEL_SOURCES}
        "${MARIACHII_ROOT}/kernel/guest_pause.cpp"
        ${MARIACHII_IPC_HLE_SOURCES}
        "${MARIACHII_ROOT}/kernel/pad_features.cpp"
        "${MARIACHII_ROOT}/kernel/ipc_pad.cpp"
        "${MARIACHII_ROOT}/ui/quick_menu.cpp"
        "${MARIACHII_ROOT}/kernel/software_keyboard.cpp"
        "${MARIACHII_ROOT}/ui/jardin_keyboard.cpp"
        "${MARIACHII_ROOT}/kernel/ipc_hle_gpu.cpp"
        "${MARIACHII_ROOT}/kernel/ipc_hle_gpu_render.cpp"
        "${MARIACHII_ROOT}/kernel/vertex_preflight.cpp"
        $<TARGET_OBJECTS:mariachii_host_renderer>
    )
    target_include_directories(mariachii-hle-compat-test PRIVATE ${LIBPNG_INCLUDE_DIRS})
    target_compile_definitions(mariachii-hle-compat-test PRIVATE MARIACHII_HOST_BUILD=1)
    target_compile_options(mariachii-hle-compat-test PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/hle_compat_test.cpp" PROPERTIES COMPILE_OPTIONS "-Werror")
    target_link_libraries(mariachii-hle-compat-test PRIVATE mariachii_host_core ${MARIACHII_VULKAN_LIB} ${LIBPNG_LIBRARIES} ${MARIACHII_SPIRV_TOOLS_LIB})
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(mariachii-hle-compat-test PRIVATE TEST_SAVE_IO_FAULTS=1)
        target_link_options(mariachii-hle-compat-test PRIVATE -Wl,--wrap=pwrite -Wl,--wrap=fstat)
    endif()
    add_test(NAME mariachii_hle_compat COMMAND mariachii-hle-compat-test)
    set_tests_properties(mariachii_hle_compat PROPERTIES TIMEOUT 15)
endif()

if(MARIACHII_HAVE_NRO_RUNTIME)
    set(MARIACHII_SESSION_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/live_state_backend_test.cpp"
        "${MARIACHII_ROOT}/src/live_state_backend.cpp"
        "${MARIACHII_ROOT}/src/quick_session.cpp"
        "${MARIACHII_ROOT}/ui/quick_view.cpp"
        "${MARIACHII_ROOT}/ui/jardin_keyboard_view.cpp"
        "${MARIACHII_ROOT}/ui/interface_language.cpp"
        "${MARIACHII_ROOT}/ui/title_font.cpp"
        "${MARIACHII_ROOT}/ui/ui_renderer.cpp"
        "${MARIACHII_ROOT}/ui/perf_overlay.cpp"
        "${MARIACHII_ROOT}/ui/studio.cpp"
        "${MARIACHII_ROOT}/ui/memories.cpp"
        "${MARIACHII_ROOT}/ui/play_diary.cpp"
        "${MARIACHII_ROOT}/ui/menu_sounds.cpp"
        "${MARIACHII_ROOT}/ui/players.cpp"
        "${MARIACHII_ROOT}/ui/save_store.cpp"
        "${MARIACHII_ROOT}/ui/quick_store.cpp"
        ${MARIACHII_GUEST_MEMORY_SOURCES}
        ${MARIACHII_MICROKERNEL_SOURCES}
        "${MARIACHII_ROOT}/kernel/guest_pause.cpp"
        ${MARIACHII_IPC_HLE_SOURCES}
        "${MARIACHII_ROOT}/kernel/pad_features.cpp"
        "${MARIACHII_ROOT}/kernel/ipc_pad.cpp"
        "${MARIACHII_ROOT}/ui/quick_menu.cpp"
        "${MARIACHII_ROOT}/kernel/software_keyboard.cpp"
        "${MARIACHII_ROOT}/ui/jardin_keyboard.cpp"
        "${MARIACHII_ROOT}/kernel/ipc_hle_gpu.cpp"
        "${MARIACHII_ROOT}/kernel/ipc_hle_gpu_render.cpp"
        "${MARIACHII_ROOT}/kernel/vertex_preflight.cpp"
    )
    add_executable(mariachii-live-state-test
        ${MARIACHII_SESSION_SOURCES}
        $<TARGET_OBJECTS:mariachii_host_renderer>
    )
    target_include_directories(mariachii-live-state-test PRIVATE "${STB_INC}" ${LIBPNG_INCLUDE_DIRS})
    target_compile_definitions(mariachii-live-state-test PRIVATE MARIACHII_HOST_BUILD=1)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(mariachii-live-state-test PRIVATE MARIACHII_SAVE_FAULT_TEST=1)
        target_link_options(mariachii-live-state-test PRIVATE -Wl,--wrap=rename -Wl,--wrap=fsync -Wl,--wrap=write -Wl,--wrap=pwrite
                                                          -Wl,--wrap=pthread_create)
    endif()
    target_compile_options(mariachii-live-state-test PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/live_state_backend_test.cpp"
        "${MARIACHII_ROOT}/src/live_state_backend.cpp"
        "${MARIACHII_ROOT}/kernel/ipc_hle_state.cpp"
        PROPERTIES COMPILE_OPTIONS "-Werror"
    )
    target_link_libraries(mariachii-live-state-test PRIVATE mariachii_host_core PkgConfig::MENU_ART ${MARIACHII_VULKAN_LIB} ${LIBPNG_LIBRARIES} ${MARIACHII_SPIRV_TOOLS_LIB})
    add_test(NAME mariachii_live_state_backend COMMAND mariachii-live-state-test)
    set_tests_properties(mariachii_live_state_backend PROPERTIES TIMEOUT 30)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_test(NAME mariachii_sol_packed_restore COMMAND mariachii-live-state-test --packed)
        set_tests_properties(mariachii_sol_packed_restore PROPERTIES TIMEOUT 15)
    endif()
    add_test(NAME mariachii_sol_session COMMAND mariachii-live-state-test --quick-session)
    set_tests_properties(mariachii_sol_session PROPERTIES
        WORKING_DIRECTORY "${MARIACHII_ROOT}" RUN_SERIAL TRUE TIMEOUT 90 LABELS "gpu"
        ENVIRONMENT "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation")

    # Optional end-to-end reports. The whole ticker, input and native UI need a
    # consistent tester ABI. Only build this second copy for the loopback sweep.
    if(OpenSSL_FOUND)
        add_executable(mariachii-sol-tester-session EXCLUDE_FROM_ALL
            ${MARIACHII_SESSION_SOURCES}
            ${MARIACHII_RENDERER_SOURCES}
            "${CMAKE_CURRENT_SOURCE_DIR}/sol_report_flow.cpp"
            "${MARIACHII_ROOT}/src/report_capture.cpp"
            "${MARIACHII_ROOT}/platform/ps5/audio_out.cpp"
            "${MARIACHII_ROOT}/platform/tester_client.cpp"
            "${MARIACHII_ROOT}/platform/tester_client_bundle.cpp"
            "${MARIACHII_ROOT}/platform/tester_client_upload.cpp")
        target_include_directories(mariachii-sol-tester-session PRIVATE "${STB_INC}" ${LIBPNG_INCLUDE_DIRS})
        target_compile_definitions(mariachii-sol-tester-session PRIVATE
            MARIACHII_HOST_BUILD=1 MARIACHII_TESTER_BUILD=1 MARIACHII_TEST_LOOPBACK_TLS=1
            MARIACHII_SOL_SESSION_TEST=1 "MARIACHII_TESTER_REQUIRED_HOST=\"127.0.0.1\""
            "MARIACHII_GIT_REV=\"${MARIACHII_GIT_REV}\"")
        target_compile_options(mariachii-sol-tester-session PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
        target_link_libraries(mariachii-sol-tester-session PRIVATE mariachii_host_core PkgConfig::MENU_ART
            ${MARIACHII_VULKAN_LIB} ${LIBPNG_LIBRARIES} ${MARIACHII_SPIRV_TOOLS_LIB} OpenSSL::Crypto libzstd_static Threads::Threads)
    endif()

    # Use the real threaded decoder for the checkpoint harness only. The conformance
    # runner retains its existing host decoder and remains an independent control.
    target_sources(mariachii-live-state-test PRIVATE "${MARIACHII_ROOT}/video/nx2_vdec.cpp")
    target_compile_definitions(mariachii-live-state-test PRIVATE MARIACHII_SOL_VIDEO_TEST=1)
    add_test(NAME mariachii_sol_video COMMAND mariachii-live-state-test --sol-video)
    set_tests_properties(mariachii_sol_video PROPERTIES TIMEOUT 40 SKIP_RETURN_CODE 77)
endif()

# The validation layer can report an invalid operation even when Vulkan returns success.
get_property(host_tests DIRECTORY PROPERTY TESTS)
set_property(TEST ${host_tests} APPEND PROPERTY FAIL_REGULAR_EXPRESSION "Validation Error:|Validation Warning:|VUID-")

# The kernel workload exercises both HLE paths at the default logging level.
if(TEST mariachii_nro_kernel_jit_torture)
    set_property(TEST mariachii_nro_kernel_jit_torture APPEND PROPERTY FAIL_REGULAR_EXPRESSION
        [[ipc: \[CMIF|kernel\[core [0-9]+\]: SVC ]])
endif()
