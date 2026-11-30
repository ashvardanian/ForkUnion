add_executable(forkunion_test main.cpp)
set_target_properties(
    forkunion_test
    PROPERTIES CXX_STANDARD 23
               CXX_STANDARD_REQUIRED ON
               CXX_EXTENSIONS OFF
)
add_test(NAME forkunion_test COMMAND forkunion_test)

# `check_atomic_ref` admits each reference through `runtime_capabilities()`, so the tests take every buildable rung.
target_link_libraries(forkunion_test PRIVATE forkunion_header forkunion_warnings forkunion::cpu_capabilities_compiled)

if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # This warning annoys us by reminding, that before GCC 4.6 the ABI for passing objects aligned to ≥32-bytes was
    # different... but that GCC version was released in 2014, over a decade ago.
    target_compile_options(forkunion_test PRIVATE -Wno-psabi)
endif ()

# main.cpp uses no GNU extensions, so -pedantic-errors rejects one that slips in - the conformance check, on the
# comprehensive source, not a separate lean TU. Only the C++ tests: the C tests use nested functions and blocks, and the
# benchmarks pull Taskflow.
target_compile_options(forkunion_test PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-pedantic-errors>)

# No `-latomic` here: `forkunion_header` carries it, probed, wherever the target needs it.

enable_language(C)

# Builds one `main.c` C-API test target, sharing the C11 wiring. Callers add the one flag that distinguishes their
# variant (GNU nested functions, Clang blocks).
function (forkunion_add_c_test target_ extensions_)
    add_executable(${target_} main.c)
    set_target_properties(
        ${target_}
        PROPERTIES C_STANDARD 11
                   C_STANDARD_REQUIRED ON
                   C_EXTENSIONS ${extensions_}
    )
    target_link_libraries(${target_} PRIVATE forkunion_static forkunion_warnings)
    # GCC's nested-function trampolines cannot execute from ASan's fake stack.
    if (CMAKE_C_COMPILER_ID STREQUAL "GNU" AND FORKUNION_BUILD_SANITIZERS STREQUAL "address")
        target_compile_options(${target_} PRIVATE --param=asan-use-after-return=0)
    endif ()
    add_test(NAME ${target_} COMMAND ${target_})
endfunction ()

if (CMAKE_C_COMPILER_ID STREQUAL "MSVC")
    message(STATUS "Skipping C11 C API tests on MSVC due to missing <stdatomic.h> support")
else ()
    forkunion_add_c_test(forkunion_test_c11 OFF)
endif ()

# GCC nested functions extension test
if (CMAKE_C_COMPILER_ID STREQUAL "GNU")
    forkunion_add_c_test(forkunion_test_c_gcc_nested ON)
endif ()

# Clang blocks extension test, where the toolchain ships the Blocks runtime header; Emscripten has none.
include(CheckIncludeFile)
check_include_file(Block.h forkunion_has_block_header_)
if ((CMAKE_C_COMPILER_ID STREQUAL "Clang" OR CMAKE_C_COMPILER_ID STREQUAL "AppleClang") AND forkunion_has_block_header_)
    forkunion_add_c_test(forkunion_test_c_clang_blocks ON)
    target_compile_options(forkunion_test_c_clang_blocks PRIVATE -fblocks)
    # Apple's `libSystem` ships the Blocks runtime; other UNIX needs it linked explicitly. The bare name resolves like
    # any library, rather than passing an opaque `-l` flag CMake cannot reason about.
    if (UNIX AND NOT APPLE)
        target_link_libraries(forkunion_test_c_clang_blocks PRIVATE BlocksRuntime)
    endif ()
endif ()
