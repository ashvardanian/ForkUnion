# WebAssembly 32-bit under WASI Preview 3 cooperative threads, from the SDK's experimental sysroot, run under Wasmtime.
#
# ~~~
#   curl https://wasmtime.dev/install.sh -sSf | bash
#   export WASI_SDK_PATH=~/wasi-sdk # unpacked from github.com/WebAssembly/wasi-sdk/releases
#   cmake --preset wasm32_wasip3_coop
#   cmake --build --preset wasm32_wasip3_coop
#   ctest --preset wasm32_wasip3_coop
# ~~~
#
# Cooperative threads share one memory without WebAssembly shared memory or `memory.atomic.wait`: the compiler defines
# `__wasm_libcall_thread_context__`, so `FORKUNION_WITH_SHARED_MEMORY` derives 1 and the wait path stays off.

if (DEFINED WASI_SDK_PATH)
    set(wasi_sdk_path_ "${WASI_SDK_PATH}")
elseif (DEFINED ENV{WASI_SDK_PATH})
    set(wasi_sdk_path_ "$ENV{WASI_SDK_PATH}")
elseif (EXISTS "$ENV{HOME}/wasi-sdk/bin")
    set(wasi_sdk_path_ "$ENV{HOME}/wasi-sdk")
else ()
    message(FATAL_ERROR "Set WASI_SDK_PATH to the WASI SDK installation path")
endif ()
file(TO_CMAKE_PATH "${wasi_sdk_path_}" wasi_sdk_path_)
set(ENV{WASI_SDK_PATH} "${wasi_sdk_path_}")

include("${wasi_sdk_path_}/share/cmake/wasi-sdk-p3.cmake")
set(CMAKE_SYSROOT "${wasi_sdk_path_}/share/wasi-sysroot/experimental-coop-threads")
if (NOT EXISTS "${CMAKE_SYSROOT}/include/wasm32-wasip3/pthread.h")
    message(FATAL_ERROR "The WASI SDK is missing the experimental cooperative threads sysroot")
endif ()
set(CMAKE_C_FLAGS_INIT "-pthread")
set(CMAKE_CXX_FLAGS_INIT "-pthread -fno-exceptions")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-Wl,-z,stack-size=1048576")

find_program(wasi_runner_ wasmtime PATHS "$ENV{HOME}/.wasmtime/bin")
if (wasi_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR
        "${wasi_runner_};run;-W;component-model-threading=y;-S;inherit-env=y;--dir;."
        CACHE STRING "Runs the cooperative WASI tests"
    )
endif ()
