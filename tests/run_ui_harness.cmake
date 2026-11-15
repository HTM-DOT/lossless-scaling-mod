# Stages the UI harness exactly like a real install and runs it:
#   UiHarness.exe + Lossless.dll (built proxy) + Lossless_ori.dll (fake original)
#   + LS2LSFG4.UiHook.dll loaded through runtimeconfig.json configProperties.STARTUP_HOOKS.
# Required -D variables: HARNESS_DIR, HOOK_DLL, PROXY_DLL, FAKE_DLL, STAGE_DIR
cmake_minimum_required(VERSION 3.21)

foreach(var HARNESS_DIR HOOK_DLL PROXY_DLL FAKE_DLL STAGE_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "run_ui_harness.cmake: ${var} not set")
    endif()
endforeach()

file(REMOVE_RECURSE "${STAGE_DIR}")
file(MAKE_DIRECTORY "${STAGE_DIR}/data")
file(COPY "${HARNESS_DIR}/" DESTINATION "${STAGE_DIR}")
file(COPY_FILE "${PROXY_DLL}" "${STAGE_DIR}/Lossless.dll")
file(COPY_FILE "${FAKE_DLL}" "${STAGE_DIR}/Lossless_ori.dll")
file(COPY_FILE "${HOOK_DLL}" "${STAGE_DIR}/LS2LSFG4.UiHook.dll")

set(rc_file "${STAGE_DIR}/UiHarness.runtimeconfig.json")
file(READ "${rc_file}" json)
string(JSON props ERROR_VARIABLE props_err GET "${json}" runtimeOptions configProperties)
if(props_err)
    string(JSON json SET "${json}" runtimeOptions configProperties "{}")
endif()
file(TO_NATIVE_PATH "${STAGE_DIR}/LS2LSFG4.UiHook.dll" hook_native)
string(REPLACE "\\" "\\\\" hook_json "${hook_native}")
string(JSON json SET "${json}" runtimeOptions configProperties STARTUP_HOOKS "\"${hook_json}\"")
file(WRITE "${rc_file}" "${json}")

execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "LS2LSFG4_DATA_DIR=${STAGE_DIR}/data" "${STAGE_DIR}/UiHarness.exe"
    RESULT_VARIABLE rc
    TIMEOUT 120)

if(EXISTS "${STAGE_DIR}/ui_harness_report.txt")
    file(READ "${STAGE_DIR}/ui_harness_report.txt" report)
    message("${report}")
endif()
if(EXISTS "${STAGE_DIR}/data/uihook.log")
    file(READ "${STAGE_DIR}/data/uihook.log" hooklog)
    message("---- uihook.log ----\n${hooklog}")
endif()
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "UI harness failed (exit code ${rc})")
endif()
message("UI harness passed.")
