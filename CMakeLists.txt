cmake_minimum_required(VERSION 3.21)
project(ls2_lsfg4_mod VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT WIN32)
    message(FATAL_ERROR "ls2_lsfg4_mod targets Windows D3D11/DXGI.")
endif()

# Position-independent / standard Windows warnings cleanly isolated from system headers
add_library(ls2_lsfg4_core STATIC
    src/mod_hooks.cpp
    src/ls2_pipeline.cpp
    src/ls3_pipeline.cpp
    src/ls3_weights.cpp
    src/lsfg4_pipeline.cpp
    src/capture_opt.cpp
    src/telemetry.cpp
    src/shader_rewriter.cpp
)

target_include_directories(ls2_lsfg4_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_definitions(ls2_lsfg4_core PUBLIC
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    UNICODE
    _UNICODE
    LSMOD_DEFAULT_SHADER_DIR=L"${CMAKE_CURRENT_SOURCE_DIR}/shaders"
)

if(MSVC)
    target_compile_options(ls2_lsfg4_core PRIVATE /W4 /Zc:__cplusplus /permissive-)
else()
    target_compile_options(ls2_lsfg4_core PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Wno-unknown-pragmas
        -fms-extensions
    )
endif()

target_link_libraries(ls2_lsfg4_core PUBLIC
    d3d11
    dxgi
    dxguid
    d3dcompiler
    winmm
    pdh
    uuid
    shlwapi
)

add_library(ls2_lsfg4_mod SHARED
    src/dllmain.cpp
    src/ls2_lsfg4_mod.def
)

set_target_properties(ls2_lsfg4_mod PROPERTIES
    OUTPUT_NAME "ls2_lsfg4_mod"
    PREFIX ""
)

target_compile_definitions(ls2_lsfg4_mod PRIVATE LSMOD_BUILDING_DLL=1)
target_link_libraries(ls2_lsfg4_mod PRIVATE ls2_lsfg4_core)

if(NOT MSVC)
    # Keep runtime DLL 100% self-contained without libwinpthread/libstdc++/libgcc DLL dependencies
    target_link_options(ls2_lsfg4_mod PRIVATE -static)
endif()

# Copy shaders alongside build output and package ready-to-use dist/ drop-in bundle
add_custom_command(TARGET ls2_lsfg4_mod POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_CURRENT_SOURCE_DIR}/shaders
        $<TARGET_FILE_DIR:ls2_lsfg4_mod>/shaders
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/dist/shaders
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:ls2_lsfg4_mod>
        ${CMAKE_BINARY_DIR}/dist/ls2_lsfg4_mod.dll
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:ls2_lsfg4_mod>
        ${CMAKE_BINARY_DIR}/dist/Lossless.dll
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/ls2_lsfg4_mod.ini
        ${CMAKE_BINARY_DIR}/dist/ls2_lsfg4_mod.ini
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_CURRENT_SOURCE_DIR}/shaders
        ${CMAKE_BINARY_DIR}/dist/shaders
)

# GPU cost benchmark on every hardware adapter (real Lossless_ori.dll DXBC + mod HLSL).
add_executable(ls2_lsfg4_bench tools/bench/bench.cpp)
target_compile_definitions(ls2_lsfg4_bench PRIVATE UNICODE _UNICODE)
target_link_libraries(ls2_lsfg4_bench PRIVATE d3d11 dxgi d3dcompiler)
if(NOT MSVC)
    target_link_options(ls2_lsfg4_bench PRIVATE -static -municode)
endif()

# LS3 hardware GPU timer + headless --eval-dir sequence runner (real LS1 chain + mod pipelines).
add_executable(ls3_bench tools/bench/ls3_bench.cpp)
target_compile_definitions(ls3_bench PRIVATE UNICODE _UNICODE)
target_link_libraries(ls3_bench PRIVATE ls2_lsfg4_core d3d11 dxgi d3dcompiler)
if(NOT MSVC)
    target_link_options(ls3_bench PRIVATE -static -municode)
endif()

# Unit & D3D11 WARP headless verification suite
enable_testing()

add_library(fake_lossless_ori SHARED tests/fake_lossless_ori.cpp)
set_target_properties(fake_lossless_ori PROPERTIES PREFIX "" OUTPUT_NAME "fake_lossless_ori")
if(NOT MSVC)
    target_link_options(fake_lossless_ori PRIVATE -static)
endif()

add_executable(ls2_lsfg4_tests
    tests/test_mod_core.cpp
)
target_link_libraries(ls2_lsfg4_tests PRIVATE ls2_lsfg4_core)
add_dependencies(ls2_lsfg4_tests ls2_lsfg4_mod fake_lossless_ori)
target_compile_definitions(ls2_lsfg4_tests PRIVATE
    LSMOD_TEST_PROXY_DLL=L"$<TARGET_FILE:ls2_lsfg4_mod>"
    LSMOD_TEST_FAKE_ORI_DLL=L"$<TARGET_FILE:fake_lossless_ori>"
)
if(NOT MSVC)
    target_link_options(ls2_lsfg4_tests PRIVATE -static)
endif()

add_test(NAME ls2_lsfg4_core_tests COMMAND ls2_lsfg4_tests)

# LS3 suite in its own binary (spec Gate 2): test_mod_core.cpp stays untouched.
add_executable(ls3_tests tests/test_ls3.cpp)
target_link_libraries(ls3_tests PRIVATE ls2_lsfg4_core)
if(NOT MSVC)
    target_link_options(ls3_tests PRIVATE -static)
endif()
add_test(NAME ls3_tests COMMAND ls3_tests)

# ---- Managed UI startup hook (LS2 / LSFG 4 as separate, first-listed options) ----
find_program(DOTNET_EXE dotnet)
if(DOTNET_EXE)
    set(UI_HOOK_OUT ${CMAKE_BINARY_DIR}/ui_hook_out)
    set(UI_HARNESS_OUT ${CMAKE_BINARY_DIR}/ui_harness_out)
    add_custom_target(ls2_lsfg4_ui_hook ALL
        COMMAND ${DOTNET_EXE} build ${CMAKE_CURRENT_SOURCE_DIR}/ui_hook/LS2LSFG4.UiHook.csproj
                -c Release -o ${UI_HOOK_OUT} --nologo -v:q
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${UI_HOOK_OUT}/LS2LSFG4.UiHook.dll ${CMAKE_BINARY_DIR}/dist/LS2LSFG4.UiHook.dll
        COMMENT "Building LS2LSFG4.UiHook.dll (dotnet)"
        VERBATIM)
    add_dependencies(ls2_lsfg4_ui_hook ls2_lsfg4_mod)

    add_custom_target(ls2_lsfg4_ui_harness ALL
        COMMAND ${DOTNET_EXE} build ${CMAKE_CURRENT_SOURCE_DIR}/tests/ui_harness/UiHarness.csproj
                -c Release -o ${UI_HARNESS_OUT} --nologo -v:q
        COMMENT "Building UI end-to-end harness (dotnet)"
        VERBATIM)

    add_test(NAME ls2_lsfg4_ui_end_to_end
        COMMAND ${CMAKE_COMMAND}
            -DHARNESS_DIR=${UI_HARNESS_OUT}
            -DHOOK_DLL=${UI_HOOK_OUT}/LS2LSFG4.UiHook.dll
            -DPROXY_DLL=$<TARGET_FILE:ls2_lsfg4_mod>
            -DFAKE_DLL=$<TARGET_FILE:fake_lossless_ori>
            -DSTAGE_DIR=${CMAKE_BINARY_DIR}/ui_e2e
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_ui_harness.cmake)
else()
    message(WARNING "dotnet SDK not found: LS2LSFG4.UiHook.dll (separate UI options) will not be built.")
endif()
