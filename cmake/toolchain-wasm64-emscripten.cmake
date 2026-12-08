# WebAssembly 64-bit under Emscripten, with threads over one shared memory, run under Node.
#
# ~~~
#   git clone https://github.com/emscripten-core/emsdk && ./emsdk/emsdk install latest
#   ./emsdk/emsdk activate latest && source ./emsdk/emsdk_env.sh
#   cmake --preset wasm64_emscripten
#   cmake --build --preset wasm64_emscripten
#   ctest --preset wasm64_emscripten
# ~~~
#
# This file includes Emscripten's own toolchain file from `EMSDK`, which also names `node` from the `PATH` as the
# emulator, so plain `cmake` configures it. `emcmake` sees a toolchain file or an emulator of yours only as the single
# argument `-DCMAKE_TOOLCHAIN_FILE=…` or `-DCMAKE_CROSSCOMPILING_EMULATOR=…`; given a preset, or spelled with a space,
# its own wins.
#
# `-pthread` defines `__EMSCRIPTEN_PTHREADS__`, so `FORKUNION_WITH_SHARED_MEMORY` derives 1 and the pools are real. The
# width and the threads feature are whole-module choices, so both are fixed here: a page serves this module only when it
# is cross-origin isolated, and Node runs it from 24 on, where memory64 is on by default. The single-threaded module is
# the wasm32 file.
if (NOT DEFINED ENV{EMSDK})
    message(FATAL_ERROR "Set EMSDK to an Emscripten SDK installation")
endif ()
set(EMSCRIPTEN_SYSTEM_PROCESSOR wasm64)
# Emscripten's file reads the address width off CMAKE_C_FLAGS at each load, before CMake would seed it from `_INIT`.
set(CMAKE_C_FLAGS
    "$ENV{CFLAGS} -pthread --target=wasm64"
    CACHE STRING "Flags used by the C compiler during all build types."
)
# Emscripten's own file also names the runner: `node` from the `PATH`.
include("$ENV{EMSDK}/upstream/emscripten/cmake/Modules/Platform/Emscripten.cmake")
set(CMAKE_CXX_FLAGS_INIT "-pthread --target=wasm64")
set(CMAKE_EXE_LINKER_FLAGS_INIT
    "-pthread --target=wasm64 -sPROXY_TO_PTHREAD -sALLOW_MEMORY_GROWTH -sEXIT_RUNTIME=1 -sNODE_HOST_ENV"
)
