# WebAssembly 32-bit under Emscripten, single-threaded, run under Node.
#
# ~~~
#   git clone https://github.com/emscripten-core/emsdk && ./emsdk/emsdk install latest
#   ./emsdk/emsdk activate latest && source ./emsdk/emsdk_env.sh
#   cmake --preset wasm32_emscripten
#   cmake --build --preset wasm32_emscripten
#   ctest --preset wasm32_emscripten
# ~~~
#
# This file includes Emscripten's own toolchain file from `EMSDK`, which also names `node` from the `PATH` as the
# emulator, so plain `cmake` configures it. `emcmake` sees a toolchain file or an emulator of yours only as the single
# argument `-DCMAKE_TOOLCHAIN_FILE=…` or `-DCMAKE_CROSSCOMPILING_EMULATOR=…`; given a preset, or spelled with a space,
# its own wins.
#
# Without `-pthread` a module has one thread and no shared memory, so `FORKUNION_WITH_SHARED_MEMORY` derives 0: a
# consumer spawns one caller-inclusive thread and never constructs a `std::thread`, which Emscripten would abort on. The
# pool tests spawn more, so this shape compiles them without running them; the threaded module is the wasm64 file.
if (NOT DEFINED ENV{EMSDK})
    message(FATAL_ERROR "Set EMSDK to an Emscripten SDK installation")
endif ()
set(EMSCRIPTEN_SYSTEM_PROCESSOR wasm32)
# Emscripten's own file also names the runner: `node` from the `PATH`.
include("$ENV{EMSDK}/upstream/emscripten/cmake/Modules/Platform/Emscripten.cmake")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-sALLOW_MEMORY_GROWTH -sNODE_HOST_ENV")
