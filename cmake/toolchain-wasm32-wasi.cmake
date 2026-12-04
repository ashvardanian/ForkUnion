# WebAssembly 32-bit under WASI Preview 1, single-threaded, compiled by the WASI SDK's Clang and run under Wasmtime.
#
# ~~~
#   curl https://wasmtime.dev/install.sh -sSf | bash
#   export WASI_SDK_PATH=~/wasi-sdk # unpacked from github.com/WebAssembly/wasi-sdk/releases
#   cmake --preset wasm32_wasi
#   cmake --build --preset wasm32_wasi
#   ctest --preset wasm32_wasi
# ~~~
#
# Builds without exceptions and with a 1 MiB stack; `toolchain-wasm32-wasi-threads.cmake` is the threaded variant.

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

include("${wasi_sdk_path_}/share/cmake/wasi-sdk-p1.cmake")
set(CMAKE_CXX_FLAGS_INIT "-fno-exceptions")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-Wl,-z,stack-size=1048576")

find_program(wasi_runner_ wasmtime PATHS "$ENV{HOME}/.wasmtime/bin")
if (wasi_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${wasi_runner_};run;-S;inherit-env=y;--dir;.")
endif ()
