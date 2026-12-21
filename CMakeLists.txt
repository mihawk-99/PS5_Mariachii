cmake_minimum_required(VERSION 3.24)
project(ps5_mariachii LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(MARIACHII_PUBLIC_BUILD "Build with distribution defaults and compile sibling libraries from source" OFF)
option(MARIACHII_PS5_SAMPLE "Keep frame pointers for PC sampling" OFF)
set(MARIACHII_PGO_MODE "off" CACHE STRING "PGO mode: off, gen, or use")
set(MARIACHII_PGO_PROFILE "" CACHE FILEPATH "Path to merged .profdata file when MARIACHII_PGO_MODE=use")

set(PS5_VULKAN_DIR "${CMAKE_SOURCE_DIR}/../PS5_Vulkan" CACHE PATH "Path to PS5_Vulkan repo")
set(PS5_PAYLOAD_SDK "$ENV{PS5_PAYLOAD_SDK}" CACHE PATH "Path to PS5 Payload SDK")
set(MARIACHII_RADV_DIR "" CACHE PATH "Path to RADV release directory (lib/libvulkan_radeon.ps5.a + include/)")

if(NOT MARIACHII_RADV_DIR)
    if(EXISTS "${CMAKE_SOURCE_DIR}/.deps/radv-release/lib/libvulkan_radeon.ps5.a")
        set(MARIACHII_RADV_DIR "${CMAKE_SOURCE_DIR}/.deps/radv-release")
    elseif(EXISTS "${CMAKE_SOURCE_DIR}/../PS5_Lichii/.deps/radv-release/lib/libvulkan_radeon.ps5.a")
        set(MARIACHII_RADV_DIR "${CMAKE_SOURCE_DIR}/../PS5_Lichii/.deps/radv-release")
    endif()
endif()

set(MARIACHII_RADV_ARCHIVE "${MARIACHII_RADV_DIR}/lib/libvulkan_radeon.ps5.a" CACHE FILEPATH "Path to RADV static archive")
set(MARIACHII_LICHII_DIR "${CMAKE_SOURCE_DIR}/../PS5_Lichii" CACHE PATH "Path to PS5_Lichii sources")
file(GLOB MARIACHII_BOOST_INCS "${MARIACHII_LICHII_DIR}/.cache/cpm/boost/1.92.0/libs/*/include")
set(MARIACHII_LICHII_BUILD "${MARIACHII_LICHII_DIR}/build/ps5")
set(MARIACHII_ZSTD_LIB "${MARIACHII_LICHII_BUILD}/_deps/zstd-build/lib/libzstd.a")
set(MARIACHII_PORTS_PREFIX "${MARIACHII_LICHII_DIR}/.deps/pacbrew/opt/ps5-payload-sdk/target/user/homebrew"
    CACHE PATH "Console image, font, compression and XML libraries")
set(MARIACHII_ZSTD_INC "${MARIACHII_PORTS_PREFIX}/include")
set(MARIACHII_FFMPEG_PREFIX "${MARIACHII_LICHII_DIR}/.deps/ps5-prefix" CACHE PATH "FFmpeg and dav1d prefix for relinking")
set(MARIACHII_RUNTIME_PREFIX "" CACHE PATH "Optional replacement LLVM runtime installation for relinking")
set(MARIACHII_PORTS_LIB "${MARIACHII_PORTS_PREFIX}/lib")
set(MARIACHII_CURL_DIR "${CMAKE_SOURCE_DIR}/build/artwork-http/install"
    CACHE PATH "Home curl + mbedTLS prefix")
set(MARIACHII_OPUS_LIB "${MARIACHII_LICHII_BUILD}/_deps/opus-build/libopus.a")
set(MARIACHII_OPUS_INC "${MARIACHII_LICHII_DIR}/.cache/cpm/opus/a3f0ec02b3/include")
set(MARIACHII_SHADER_RECOMPILER_LIB "${MARIACHII_LICHII_BUILD}/src/shader_recompiler/libshader_recompiler.a")
set(MARIACHII_SIRIT_LIB "${MARIACHII_LICHII_BUILD}/_deps/sirit-build/src/libsirit.a")
set(MARIACHII_FMT_LIB "${MARIACHII_LICHII_BUILD}/_deps/fmt-build/libfmt.a")

add_executable(mariachii-ps5
    platform/ps5/log.cpp
    platform/memory_account.cpp
    platform/ps5/clock.cpp
    platform/ps5/fast_mem.cpp
    platform/ps5/heap_fallback.cpp
    platform/ps5/video_out.cpp
    platform/ps5/flip_observer.cpp
    platform/ps5/audio_out.cpp
    platform/ps5/pad_haptics.cpp
    audio/audren_mixer.cpp
    video/nx2_vdec.cpp
    memory/guest_memory.cpp
    cpu/jit_memory.cpp
    cpu/x64_emitter.cpp
    cpu/a64_jit.cpp
    kernel/ipc_hle.cpp
    kernel/ipc_hle_gpu.cpp
    kernel/vertex_preflight.cpp
    kernel/microkernel.cpp
    loader/nro_loader.cpp
    loader/nso_loader.cpp
    loader/npdm.cpp
    loader/nup_archive.cpp
    loader/multi_nso_loader.cpp
    loader/pfs0_romfs.cpp
    loader/virtual_romfs.cpp
    gpu/vk_context.cpp
    gpu/ubo_ring.cpp
    gpu/mme64.cpp
    gpu/mme64_jit.cpp
    gpu/tegra_swizzle.cpp
    gpu/texture_cache.cpp
    gpu/nvn2_hle.cpp
    gpu/parallel_recorder_init.cpp
    gpu/parallel_recorder_rt.cpp
    gpu/image_registry.cpp
    gpu/parallel_recorder_ssbo.cpp
    gpu/parallel_recorder_resolve.cpp
    gpu/parallel_recorder_draws.cpp
    gpu/parallel_recorder_frame.cpp
    gpu/debug_server.cpp
    gpu/mframe.cpp
    gpu/stage1_front.cpp
    gpu/lxtrace_stream.cpp
    shader/spirv_builder.cpp
    shader/nx2_sass_compiler.cpp
    shader/lichii_sass_bridge.cpp
    shader/pipeline_cache.cpp
    ui/config.cpp
    ui/library.cpp
    ui/application_titles.cpp
    ui/game_db.cpp
    ui/interface_language.cpp
    ui/title_font.cpp
    ui/artwork.cpp
    ui/home_images.cpp
    ui/artwork_catalog.cpp
    ui/artwork_http.cpp
    ui/events.cpp
    ui/ui_renderer.cpp
    ui/perf_overlay.cpp
    ui/frontend.cpp
    ui/studio.cpp
    ui/menu_audio.cpp
    ui/menu_sounds.cpp
    ui/players.cpp
    ui/menu_jobs.cpp
    ui/memories.cpp
    ui/menu_extras.cpp
    ui/play_diary.cpp
    ui/save_store.cpp
    ui/menu_motion.cpp
    ui/menu.cpp
    ui/menu_view.cpp
    src/phase1_tests.cpp
    src/phase3_tests.cpp
    src/phase4_tests.cpp
    src/live_bringup.cpp
    src/main.cpp
)

target_include_directories(mariachii-ps5 PRIVATE
    "${CMAKE_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/platform/ps5"
    "${MARIACHII_RADV_DIR}/include"
    "${MARIACHII_FFMPEG_PREFIX}/include"
    "${MARIACHII_CURL_DIR}/include"
    "${MARIACHII_ZSTD_INC}"
    "${MARIACHII_OPUS_INC}"
    "${MARIACHII_LICHII_DIR}/externals/stb"
)

target_include_directories(mariachii-ps5 SYSTEM PRIVATE
    "${MARIACHII_ZSTD_INC}/freetype2")
set(LICHII_DIR "${MARIACHII_LICHII_DIR}")
include(shader/config/sources.cmake)
if(MARIACHII_PUBLIC_BUILD)
    target_compile_definitions(mariachii-ps5 PRIVATE MARIACHII_PUBLIC_BUILD=1)
    include(platform/ps5/cmake/source-libraries.cmake)
else()
    set(MARIACHII_TEXTURE_OBJECTS
        "${MARIACHII_LICHII_BUILD}/src/video_core/CMakeFiles/video_core.dir/textures/astc.cpp.o"
        "${MARIACHII_LICHII_BUILD}/src/video_core/CMakeFiles/video_core.dir/textures/workers.cpp.o"
        "${MARIACHII_LICHII_BUILD}/src/common/CMakeFiles/common.dir/zbic_compression.cpp.o")
endif()
target_link_libraries(mariachii-ps5 PRIVATE
    "${MARIACHII_SHADER_RECOMPILER_LIB}"
    "${MARIACHII_SIRIT_LIB}"
    ${MARIACHII_TEXTURE_OBJECTS}
    "${MARIACHII_FMT_LIB}"
    "${MARIACHII_ZSTD_LIB}"
    "${MARIACHII_FFMPEG_PREFIX}/lib/libavcodec.a"
    "${MARIACHII_FFMPEG_PREFIX}/lib/libswscale.a"
    "${MARIACHII_FFMPEG_PREFIX}/lib/libavutil.a"
    "${MARIACHII_FFMPEG_PREFIX}/lib/libdav1d.a"
    "${MARIACHII_OPUS_LIB}"
    "${MARIACHII_CURL_DIR}/lib/libcurl.a"
    "${MARIACHII_CURL_DIR}/lib/libmbedtls.a"
    "${MARIACHII_CURL_DIR}/lib/libmbedx509.a"
    "${MARIACHII_CURL_DIR}/lib/libmbedcrypto.a"
    "${MARIACHII_PORTS_LIB}/libfreetype.a"
    "${MARIACHII_PORTS_LIB}/libpng16.a"
    "${MARIACHII_PORTS_LIB}/libbz2.a"
    "${MARIACHII_PORTS_LIB}/libexpat.a"
    "${MARIACHII_PORTS_LIB}/libminizip.a"
)

target_sources(mariachii-ps5 PRIVATE host/lichii_common_shim.cpp ${shader_config_sources})
set_source_files_properties(${shader_config_sources} PROPERTIES COMPILE_DEFINITIONS "ARCHITECTURE_x86_64=1")
set_property(SOURCE shader/lichii_sass_bridge.cpp host/lichii_common_shim.cpp ${shader_config_sources} APPEND PROPERTY
    COMPILE_OPTIONS "-fexceptions;-Wno-shadow;-Wno-conversion;-Wno-missing-field-initializers"
)
set_property(SOURCE shader/lichii_sass_bridge.cpp host/lichii_common_shim.cpp ${shader_config_sources} APPEND PROPERTY
    INCLUDE_DIRECTORIES "${MARIACHII_LICHII_DIR}/src;${MARIACHII_LICHII_BUILD}/src;${MARIACHII_LICHII_DIR}/.cache/cpm/fmt/12.1.0/include;${MARIACHII_LICHII_DIR}/.cache/cpm/sirit/v1.0.5/include;${MARIACHII_LICHII_DIR}/.cache/cpm/spirv-headers/vulkan-sdk-1.4.341.0/include;${MARIACHII_BOOST_INCS}"
)

target_compile_options(mariachii-ps5 PRIVATE
    -O3
    -march=znver2
    -ffunction-sections
    -fdata-sections
    -Wall
    -Wextra
    -Wno-unused-parameter
    $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>
    $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti>
)

if(MARIACHII_PS5_SAMPLE)
    target_compile_options(mariachii-ps5 PRIVATE -fno-omit-frame-pointer)
endif()

if(MARIACHII_PGO_MODE STREQUAL "gen")
    target_compile_options(mariachii-ps5 PRIVATE -fprofile-generate)
    target_compile_definitions(mariachii-ps5 PRIVATE MARIACHII_PGO_GEN=1)
elseif(MARIACHII_PGO_MODE STREQUAL "use" AND EXISTS "${MARIACHII_PGO_PROFILE}")
    target_compile_options(mariachii-ps5 PRIVATE
        "-fprofile-use=${MARIACHII_PGO_PROFILE}"
        -Wno-profile-instr-unprofiled
        -Wno-profile-instr-out-of-date
        -Wno-backend-plugin
    )
endif()

set(runtime_args "")
if(MARIACHII_RUNTIME_PREFIX)
    foreach(runtime c++ c++abi unwind clang_rt.builtins-x86_64)
        set(library "${MARIACHII_RUNTIME_PREFIX}/lib/lib${runtime}.a")
        if(NOT EXISTS "${library}")
            message(FATAL_ERROR "Incomplete runtime prefix. Missing ${library}")
        endif()
        set_property(TARGET mariachii-ps5 APPEND PROPERTY LINK_DEPENDS "${library}")
    endforeach()
    set(runtime_args " --runtime-dir \"${MARIACHII_RUNTIME_PREFIX}/lib\"")
endif()
set_property(TARGET mariachii-ps5 APPEND PROPERTY LINK_DEPENDS "${CMAKE_SOURCE_DIR}/tools/link-title.sh")
set_target_properties(mariachii-ps5 PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    RULE_LAUNCH_LINK
        "${CMAKE_SOURCE_DIR}/tools/link-title.sh \"${PS5_VULKAN_DIR}\" \"${PS5_PAYLOAD_SDK}\" \"${MARIACHII_RADV_ARCHIVE}\"${runtime_args} --"
)
