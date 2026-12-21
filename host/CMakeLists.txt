cmake_minimum_required(VERSION 3.24)
project(mariachii_host LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(MARIACHII_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(LICHII_DIR "${MARIACHII_ROOT}/../PS5_Lichii" CACHE PATH "Path to companion PS5_Lichii repo")

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBPNG REQUIRED libpng)

file(GLOB BOOST_INCS "${LICHII_DIR}/.cache/cpm/boost/1.92.0/libs/*/include")
set(SIRIT_DIR "${LICHII_DIR}/.cache/cpm/sirit/v1.0.5")
set(SPIRV_HEADERS_INC "${LICHII_DIR}/.cache/cpm/spirv-headers/vulkan-sdk-1.4.341.0/include")
set(FMT_DIR "${LICHII_DIR}/.cache/cpm/fmt/12.1.0")

# 1. Host sirit + fmt + Lichii shader_recompiler + ASTC decompressor (zero downloads, zero libcommon.a!)
file(GLOB_RECURSE SIRIT_SRCS "${SIRIT_DIR}/src/*.cpp")
file(GLOB_RECURSE SR_ALL_SRCS "${LICHII_DIR}/src/shader_recompiler/*.cpp")
set(SR_SRCS "")
foreach(f ${SR_ALL_SRCS})
    if(NOT f MATCHES "/backend/glasm/" AND NOT f MATCHES "/backend/glsl/")
        list(APPEND SR_SRCS "${f}")
    endif()
endforeach()

include("${MARIACHII_ROOT}/shader/config/sources.cmake")
add_library(lichii_shader_host STATIC
    ${SIRIT_SRCS}
    ${SR_SRCS}
    "${FMT_DIR}/src/format.cc"
    "${FMT_DIR}/src/os.cc"
    "${LICHII_DIR}/src/video_core/textures/astc.cpp"
    "${LICHII_DIR}/src/video_core/textures/workers.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/lichii_common_shim.cpp"
)
set_source_files_properties(lichii_common_shim.cpp PROPERTIES COMPILE_DEFINITIONS MARIACHII_HOST_BUILD=1)
target_include_directories(lichii_shader_host PUBLIC
    "${LICHII_DIR}/src"
    "${SIRIT_DIR}/include"
    "${SIRIT_DIR}/src"
    "${SPIRV_HEADERS_INC}"
    "${FMT_DIR}/include"
    ${BOOST_INCS}
)
target_compile_options(lichii_shader_host PRIVATE
    -O2 -fexceptions -Wno-shadow -Wno-conversion -Wno-missing-field-initializers -Wno-unused-parameter
)
target_compile_definitions(lichii_shader_host PUBLIC
    ARCHITECTURE_x86_64=1
    FMT_HEADER_ONLY=0
)

# 2. Shared Mariachii host platform & core helpers
add_library(mariachii_host_core STATIC
    "${MARIACHII_ROOT}/platform/ps5/log.cpp"
    "${MARIACHII_ROOT}/platform/memory_account.cpp"
    "${MARIACHII_ROOT}/platform/ps5/audio_out.cpp"
    "${MARIACHII_ROOT}/platform/ps5/pad_haptics.cpp"
    "${MARIACHII_ROOT}/audio/audren_mixer.cpp"
    "${MARIACHII_ROOT}/video/nx2_vdec.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/video_out_stub.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ps5_host_shim.cpp"
    "${MARIACHII_ROOT}/cpu/x64_emitter.cpp"
    "${MARIACHII_ROOT}/cpu/jit_memory.cpp"
    "${MARIACHII_ROOT}/cpu/a64_jit.cpp"
    "${MARIACHII_ROOT}/gpu/mme64.cpp"
    "${MARIACHII_ROOT}/gpu/mme64_jit.cpp"
    "${MARIACHII_ROOT}/gpu/tegra_swizzle.cpp"
    "${MARIACHII_ROOT}/gpu/image_registry.cpp"
    "${MARIACHII_ROOT}/gpu/mframe.cpp"
    "${MARIACHII_ROOT}/loader/npdm.cpp"
    "${MARIACHII_ROOT}/loader/nro_loader.cpp"
    "${MARIACHII_ROOT}/loader/pfs0_romfs.cpp"
    "${MARIACHII_ROOT}/loader/nup_archive.cpp"
    "${MARIACHII_ROOT}/loader/virtual_romfs.cpp"
    "${MARIACHII_ROOT}/shader/spirv_builder.cpp"
    "${MARIACHII_ROOT}/shader/nx2_sass_compiler.cpp"
    "${MARIACHII_ROOT}/shader/lichii_sass_bridge.cpp"
    "${MARIACHII_ROOT}/ui/config.cpp"
)
target_include_directories(mariachii_host_core PUBLIC
    "${MARIACHII_ROOT}"
    "${MARIACHII_ROOT}/platform/ps5"
    "${CMAKE_CURRENT_SOURCE_DIR}/shim"
)
target_compile_definitions(mariachii_host_core PUBLIC MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii_host_core PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
set_source_files_properties("${MARIACHII_ROOT}/shader/lichii_sass_bridge.cpp" PROPERTIES
    COMPILE_OPTIONS "-fexceptions;-Wno-shadow;-Wno-conversion;-Wno-missing-field-initializers"
)
target_link_libraries(mariachii_host_core PUBLIC lichii_shader_host zstd z Threads::Threads)

# 3. Target (A): Native Linux Unit & Shader Validation Harness (CTest + in-process SPIRV-Tools!)
enable_testing()
add_executable(mariachii-host-tests
    "${CMAKE_CURRENT_SOURCE_DIR}/tests_main.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/a64_jit_tests.cpp"
)
target_compile_definitions(mariachii-host-tests PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-host-tests PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(mariachii-host-tests PRIVATE mariachii_host_core SPIRV-Tools)
add_test(NAME mariachii_unit_and_shader_tests COMMAND mariachii-host-tests)
add_executable(mariachii-guest-residency guest_residency_test.cpp "${MARIACHII_ROOT}/memory/guest_memory.cpp")
target_link_libraries(mariachii-guest-residency PRIVATE mariachii_host_core)
target_compile_options(mariachii-guest-residency PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
add_test(NAME mariachii_guest_residency COMMAND mariachii-guest-residency)
set_tests_properties(mariachii_guest_residency PROPERTIES TIMEOUT 30)
add_executable(mariachii-dm-fragmentation dm_fragmentation_test.cpp)
target_link_libraries(mariachii-dm-fragmentation PRIVATE mariachii_host_core)
add_test(NAME mariachii_dm_fragmentation COMMAND mariachii-dm-fragmentation)
add_executable(mariachii-transition-pressure transition_pressure_test.cpp)
target_link_libraries(mariachii-transition-pressure PRIVATE mariachii_host_core)
add_test(NAME mariachii_transition_pressure COMMAND mariachii-transition-pressure)
set_tests_properties(mariachii_transition_pressure PROPERTIES TIMEOUT 15)
add_executable(mariachii-dm-account dm_account_test.cpp)
target_link_libraries(mariachii-dm-account PRIVATE mariachii_host_core)
add_test(NAME mariachii_dm_account COMMAND mariachii-dm-account)

# 4. Target (B): Native Linux Single-Frame Vulkan Replay Tool (RTX 3070 / llvmpipe / RenderDoc!)
add_executable(mariachii-replay
    "${MARIACHII_ROOT}/gpu/vk_context.cpp"
    "${MARIACHII_ROOT}/gpu/ubo_ring.cpp"
    "${MARIACHII_ROOT}/gpu/texture_cache.cpp"
    "${MARIACHII_ROOT}/gpu/stage1_front.cpp"
    "${MARIACHII_ROOT}/gpu/lxtrace_stream.cpp"
    "${MARIACHII_ROOT}/gpu/debug_server.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_init.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_rt.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_ssbo.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_resolve.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_draws.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_frame.cpp"
    "${MARIACHII_ROOT}/shader/pipeline_cache.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mariachii_replay.cpp"
)
target_include_directories(mariachii-replay PRIVATE ${LIBPNG_INCLUDE_DIRS})
target_compile_definitions(mariachii-replay PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-replay PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(mariachii-replay PRIVATE mariachii_host_core vulkan ${LIBPNG_LIBRARIES} SPIRV-Tools)

# Stage 1 semaphore-ordered channel scheduling, occ spans, partial clears & GPU DMA (needs no GPU)
add_test(NAME mariachii_stage1_channel_ordering COMMAND mariachii-replay --self-test)

# 3-frame headless Vulkan multi-frame visual, partial-scissor, and occlusion query regression suite
add_test(NAME mariachii_vk_multiframe_regression COMMAND mariachii-replay --vk-self-test)
foreach(phase begin end)
    add_test(NAME mariachii_secondary_${phase}_oom COMMAND mariachii-replay --vk-self-test)
    set_tests_properties(mariachii_secondary_${phase}_oom PROPERTIES
        ENVIRONMENT "MARIACHII_TEST_SECONDARY_OOM=${phase}")
endforeach()
add_test(NAME mariachii_vk_image_history COMMAND mariachii-replay --history-self-test)
add_test(NAME mariachii_cpu_dirty_tex COMMAND mariachii-replay --cpu-dirty-tex-self-test)
add_test(NAME mariachii_fence_ownership COMMAND mariachii-replay --fence-self-test)
set_tests_properties(mariachii_fence_ownership PROPERTIES TIMEOUT 5)

# 5. Target (C): Headless Switch 2 (.nro) End-to-End A64Jit + Microkernel + IpcHle + Vulkan Runner
add_executable(mariachii-run-nro
    "${MARIACHII_ROOT}/memory/guest_memory.cpp"
    "${MARIACHII_ROOT}/kernel/microkernel.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_hle.cpp"
    "${MARIACHII_ROOT}/kernel/ipc_hle_gpu.cpp"
    "${MARIACHII_ROOT}/kernel/vertex_preflight.cpp"
    "${MARIACHII_ROOT}/gpu/vk_context.cpp"
    "${MARIACHII_ROOT}/gpu/ubo_ring.cpp"
    "${MARIACHII_ROOT}/gpu/texture_cache.cpp"
    "${MARIACHII_ROOT}/gpu/stage1_front.cpp"
    "${MARIACHII_ROOT}/gpu/lxtrace_stream.cpp"
    "${MARIACHII_ROOT}/gpu/debug_server.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_init.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_rt.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_ssbo.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_resolve.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_draws.cpp"
    "${MARIACHII_ROOT}/gpu/parallel_recorder_frame.cpp"
    "${MARIACHII_ROOT}/shader/pipeline_cache.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/core_sched_test.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/hd_haptics_test.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/multipad_test.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/run_nro_main.cpp"
)
target_include_directories(mariachii-run-nro PRIVATE ${LIBPNG_INCLUDE_DIRS})
target_compile_definitions(mariachii-run-nro PRIVATE MARIACHII_HOST_BUILD=1)
target_compile_options(mariachii-run-nro PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(mariachii-run-nro PRIVATE mariachii_host_core vulkan ${LIBPNG_LIBRARIES} SPIRV-Tools)

set(OUNCE_ROMS_DIR "${CMAKE_CURRENT_BINARY_DIR}/ounce_roms")
add_test(NAME mariachii_nro_vulkan_clear
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/vulkan-clear.nro"
            --frames 6 --out "${OUNCE_ROMS_DIR}/vulkan-clear.png" --expect-nonblack)
add_test(NAME mariachii_nro_gles_triangle
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/gles-triangle.nro"
            --frames 6 --out "${OUNCE_ROMS_DIR}/gles-triangle.png"
            --expect-nonblack --expect-varies
            --expect-rgb 100,100,25,25,38,8
            --expect-rgb 960,540,143,107,107,32)
add_test(NAME mariachii_nro_gpu_conformance
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/gpu_conformance.nro"
            --arg "gpu_conformance.nro --ctest"
            --frames 4 --expect-exit --out "${OUNCE_ROMS_DIR}/gpu_conformance.png"
            --expect-nonblack --expect-varies
            --expect-rgb 480,270,230,30,30,8
            --expect-rgb 1440,270,30,230,50,8
            --expect-rgb 480,810,30,70,235,8
            --expect-rgb 1440,810,235,200,30,8
            --expect-sdmc-file gpu_conformance.txt:GPU_CONFORMANCE_PASS)
add_test(NAME mariachii_nro_kernel_jit_torture
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/kernel_jit_torture.nro"
            --arg "kernel_jit_torture.nro --ctest"
            --frames 3 --expect-exit --out "${OUNCE_ROMS_DIR}/kernel_jit_torture.png"
            --expect-nonblack --expect-rgb 960,540,20,210,80,8
            --expect-sdmc-file torture_result.txt:PASS)
add_test(NAME mariachii_nro_dm_scene_transition
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/dm_scene_transition.nro"
            --arg "dm_scene_transition.nro --ctest"
            --dm-mib 1024 --frames 63 --expect-exit --expect-scene-transition
            --out "${OUNCE_ROMS_DIR}/dm_scene_transition.png"
            --expect-nonblack --expect-rgb 960,540,25,175,235,10
            --expect-sdmc-file transition_result.txt:PASS)
add_test(NAME mariachii_nro_dm_scene_transition_ui_load
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/dm_scene_transition.nro"
            --arg "dm_scene_transition.nro --ctest --ui-load"
            --dm-mib 1024 --frames 63 --expect-exit --expect-scene-transition --expect-zero-swap
            --out "${OUNCE_ROMS_DIR}/dm_scene_transition_ui_load.png"
            --expect-nonblack --expect-rgb 960,540,25,175,235,10
            --expect-sdmc-file transition_result.txt:PASS)
add_test(NAME mariachii_nro_dm_scene_transition_heavy_frag
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/dm_scene_transition.nro"
            --arg "dm_scene_transition.nro --ctest --ui-load --heavy-frag"
            --heap-mib 768 --dm-mib 1024 --frames 69 --expect-exit --expect-scene-transition
            --expect-zero-swap --expect-min-compacted 4
            --out "${OUNCE_ROMS_DIR}/dm_scene_transition_heavy_frag.png"
            --expect-nonblack --expect-rgb 960,540,25,175,235,10
            --expect-sdmc-file transition_result.txt:PASS)
add_test(NAME mariachii_nro_shared_dm
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/dm_scene_transition.nro"
            --arg "dm_scene_transition.nro --ctest --ui-load --heavy-frag"
            --heap-mib 768 --dm-mib 4096 --shared-dm --dm-reserve-mib 1024 --frames 69 --expect-exit --expect-scene-transition
            --expect-zero-swap --expect-min-compacted 4
            --expect-nonblack --expect-rgb 960,540,25,175,235,10
            --expect-sdmc-file transition_result.txt:PASS)
add_test(NAME mariachii_nro_bench
    COMMAND mariachii-run-nro "${OUNCE_ROMS_DIR}/MariachiiBench.nro"
            --arg "MariachiiBench.nro --ctest"
            --frames 8 --expect-exit --out "${OUNCE_ROMS_DIR}/MariachiiBench.png"
            --expect-nonblack --expect-varies
            --expect-sdmc-file mariachii_bench.txt:BENCH_PASS)

add_test(NAME mariachii_capture_replay
    COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/test_capture_replay.py"
            "$<TARGET_FILE:mariachii-run-nro>" "$<TARGET_FILE:mariachii-replay>"
            "${OUNCE_ROMS_DIR}/gpu_conformance.nro")

foreach(mode IN ITEMS standard heavy)
    set(history_args "")
    if(mode STREQUAL "heavy")
        set(history_args --heavy)
    endif()
    add_test(NAME mariachii_capture_history_${mode}
        COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/test_capture_replay.py"
                "$<TARGET_FILE:mariachii-run-nro>" "$<TARGET_FILE:mariachii-replay>"
                "${OUNCE_ROMS_DIR}/gpu_history.nro" ${history_args})
endforeach()
foreach(tool IN ITEMS debug_client frame_metrics dm_metrics compare_burst)
    add_test(NAME mariachii_${tool}
        COMMAND python3 -B "${MARIACHII_ROOT}/tools/test_${tool}.py")
endforeach()

add_executable(mariachii-geometry-link geometry_link_test.cpp)
target_link_libraries(mariachii-geometry-link PRIVATE mariachii_host_core SPIRV-Tools)
add_test(NAME mariachii_geometry_link COMMAND mariachii-geometry-link)

add_executable(mariachii-packed-slab packed_slab_test.cpp)
target_include_directories(mariachii-packed-slab PRIVATE "${MARIACHII_ROOT}")
target_link_libraries(mariachii-packed-slab PRIVATE pthread zstd)
add_test(NAME mariachii_packed_slab COMMAND mariachii-packed-slab)
set_tests_properties(mariachii_packed_slab PROPERTIES TIMEOUT 30)

add_executable(mariachii-mme64-differential mme64_differential.cpp)
target_link_libraries(mariachii-mme64-differential PRIVATE mariachii_host_core)
target_compile_options(mariachii-mme64-differential PRIVATE -O2 -Wall -Wextra)
add_test(NAME mariachii_mme64_differential COMMAND mariachii-mme64-differential)
set_tests_properties(mariachii_mme64_differential PROPERTIES TIMEOUT 30)

function(add_texture_case name)
    add_test(NAME mariachii_texture_${name}
        COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/test_texture_stream.py"
                "$<TARGET_FILE:mariachii-run-nro>" "$<TARGET_FILE:mariachii-replay>"
                "${OUNCE_ROMS_DIR}/texture_stream.nro" ${ARGN})
    set_tests_properties(mariachii_texture_${name} PROPERTIES TIMEOUT 180)
endfunction()
add_texture_case(array)
add_texture_case(wide_array --wide-array --grid 1x1)
add_texture_case(cold_pipeline --high-tic)
set_tests_properties(mariachii_texture_cold_pipeline PROPERTIES ENVIRONMENT "MARIACHII_TEST_ASYNC=1")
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

add_executable(mariachii-stage1-inline stage1_inline_test.cpp "${MARIACHII_ROOT}/gpu/stage1_front.cpp")
target_link_libraries(mariachii-stage1-inline PRIVATE mariachii_host_core)
add_test(NAME mariachii_stage1_inline COMMAND mariachii-stage1-inline)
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

add_executable(mariachii-handle-footprint handle_footprint_test.cpp)
target_link_libraries(mariachii-handle-footprint PRIVATE mariachii_host_core SPIRV-Tools)
add_test(NAME mariachii_handle_footprint COMMAND mariachii-handle-footprint)

add_test(NAME mariachii_core_sched COMMAND mariachii-run-nro --core-sched-self-test)
set_tests_properties(mariachii_core_sched PROPERTIES TIMEOUT 15)
add_test(NAME mariachii_hd_haptics COMMAND mariachii-run-nro --hd-haptics-self-test)
set_tests_properties(mariachii_hd_haptics PROPERTIES TIMEOUT 15)
add_test(NAME mariachii_multipad_8p COMMAND mariachii-run-nro --multipad-self-test)
add_test(NAME mariachii_local_content_status COMMAND mariachii-run-nro --local-content-self-test)
set_tests_properties(mariachii_multipad_8p mariachii_local_content_status PROPERTIES TIMEOUT 15)

# Exercise the native menu and controller pipelines without a WSI surface.
pkg_check_modules(MENU_OPUS REQUIRED IMPORTED_TARGET opus)
pkg_check_modules(MENU_ART REQUIRED IMPORTED_TARGET libcurl expat minizip zlib freetype2)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
add_executable(mariachii-menu-test
    "${MARIACHII_ROOT}/ui/tests/menu_test.cpp"
    "${MARIACHII_ROOT}/ui/tests/artwork_test.cpp"
    "${MARIACHII_ROOT}/ui/ui_renderer.cpp"
    "${MARIACHII_ROOT}/ui/perf_overlay.cpp"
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
    "${MARIACHII_ROOT}/memory/guest_memory.cpp"
    "${MARIACHII_ROOT}/gpu/vk_context.cpp"
    "${MARIACHII_ROOT}/gpu/ubo_ring.cpp")
target_include_directories(mariachii-menu-test PRIVATE "${LICHII_DIR}/externals/stb" ${LIBPNG_INCLUDE_DIRS})
target_compile_options(mariachii-menu-test PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(mariachii-menu-test PRIVATE mariachii_host_core PkgConfig::MENU_OPUS PkgConfig::MENU_ART OpenSSL::Crypto vulkan ${LIBPNG_LIBRARIES})
add_executable(mariachii-save-test "${MARIACHII_ROOT}/ui/tests/save_store_test.cpp" "${MARIACHII_ROOT}/ui/save_store.cpp")
target_include_directories(mariachii-save-test PRIVATE "${MARIACHII_ROOT}")
target_link_libraries(mariachii-save-test PRIVATE PkgConfig::MENU_ART)
target_compile_options(mariachii-save-test PRIVATE -Wall -Wextra)
add_test(NAME saves_native COMMAND mariachii-save-test)
add_test(NAME menu_native COMMAND mariachii-menu-test)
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
set_tests_properties(menu_native PROPERTIES WORKING_DIRECTORY "${MARIACHII_ROOT}" TIMEOUT 60)
set(MARIACHII_EVENTS_DIR "${MARIACHII_ROOT}/../Mariachii-Events/docs/v1" CACHE PATH "Local signed event feed for tests")
if(EXISTS "${MARIACHII_EVENTS_DIR}/manifest.txt")
    add_test(NAME events_native COMMAND mariachii-menu-test --events "${MARIACHII_EVENTS_DIR}")
    set_tests_properties(events_native PROPERTIES WORKING_DIRECTORY "${MARIACHII_ROOT}" TIMEOUT 60)
endif()

# The validation layer can report an invalid operation even when Vulkan returns success.
get_property(host_tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${host_tests} PROPERTIES FAIL_REGULAR_EXPRESSION "Validation Error:|Validation Warning:|VUID-")
