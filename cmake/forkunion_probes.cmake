# cmake/forkunion_probes.cmake - which capabilities of `capabilities_t` the toolchain compiles
#
# One `forkunion_add_cpu_capability` row per instruction-level capability. Each probes `probes/<capability>.cpp`, the
# exact emission the header uses for it - inline assembly for the raw encodings, an assembler that takes
# `.arch_extension` for LSE and RCpc, the intrinsic where MSVC has one - into the cached
# `forkunion_target_<capability>_compiles`, caches `forkunion_target_<capability>_flags` empty, as no unit flag is
# needed, and defines its `FORKUNION_TARGET_<CAPABILITY>` macro on the target below. A probe fails off its own
# architecture, so every row runs everywhere. `-D FORKUNION_TARGET_<CAPABILITY>=0` leaves a capability out, and
# `forkunion_target_<capability>_enabled` caches the verdict after it. A monoversioned build also compiles
# `probes/implied.cpp` at the floor into the cached `forkunion_target_<capability>_implied`, and keeps only the
# capabilities `types.hpp` derives from the floor's predefined macros. MSVC's native build instead runs each enabled
# probe, caching whether this host runs the capability as `forkunion_target_<capability>_runs`, and a monoversioned one
# keeps those. `probes/README.md` has the table.
#
# A compiled capability is not one the unit's own flags enable, nor one the CPU runs. `forkunion_header` carries no
# macro, so its consumers read the compilation target's promise in `types.hpp`, and the runtime picks among the compiled
# ones.
include_guard(GLOBAL)

# Linked by the units that call CPU capability paths and pick them at runtime: each macro is 1 where the toolchain
# compiles the capability, else 0. Published as `forkunion::cpu_capabilities_compiled` for projects building ForkUnion
# in their own tree, like USearch, and never installed, as an installed header meets other toolchains.
add_library(forkunion_cpu_capabilities_compiled INTERFACE)
add_library(forkunion::cpu_capabilities_compiled ALIAS forkunion_cpu_capabilities_compiled)
# Each capability row's name as its verdict enables it, for the configure summary.
set_property(GLOBAL PROPERTY forkunion_capabilities_compiled)

# Probes one capability, named `capability_name_` in its probe and cache variable, and defines `capability_macro_` from
# the verdict. Tried as Release, without any target's flags, so a sanitized configuration does not fail the probes for
# want of its runtime. ThreadSanitizer sees no inline assembly, so a `thread` build leaves out the rows marked
# `HIDDEN_FROM_THREAD_SANITIZER`: the instruction-set atomics and the rungs above them.
function (forkunion_add_cpu_capability capability_name_ capability_macro_)
    cmake_parse_arguments(PARSE_ARGV 2 arg "HIDDEN_FROM_THREAD_SANITIZER" "" "")
    set(forkunion_target_${capability_name_}_flags
        ""
        CACHE INTERNAL "Flags enabling ${capability_macro_} across a unit"
    )
    set(CMAKE_TRY_COMPILE_CONFIGURATION "Release")
    if (NOT DEFINED forkunion_target_${capability_name_}_compiles)
        try_compile(
            forkunion_target_${capability_name_}_compiles ${CMAKE_BINARY_DIR}/forkunion_probes
            ${PROJECT_SOURCE_DIR}/probes/${capability_name_}.cpp
        )
    endif ()
    message(
        STATUS "Performing ISA probe ${capability_macro_} - compiles: ${forkunion_target_${capability_name_}_compiles}"
    )
    set(capability_enabled_ ${forkunion_target_${capability_name_}_compiles})
    if (DEFINED ${capability_macro_} AND NOT ${capability_macro_})
        set(capability_enabled_ FALSE)
    endif ()
    if (arg_HIDDEN_FROM_THREAD_SANITIZER AND FORKUNION_BUILD_SANITIZERS STREQUAL "thread")
        set(capability_enabled_ FALSE)
    endif ()
    # The host's exit code is cached per build folder, and a probe killed by a missing instruction never exits with 0.
    set(capability_runs_ FALSE)
    if (capability_enabled_
        AND MSVC
        AND FORKUNION_MARCH STREQUAL "native"
    )
        if (NOT DEFINED forkunion_target_${capability_name_}_exit_code)
            try_run(forkunion_target_${capability_name_}_exit_code forkunion_target_${capability_name_}_built
                    ${CMAKE_BINARY_DIR}/forkunion_probes ${PROJECT_SOURCE_DIR}/probes/${capability_name_}.cpp
            )
        endif ()
        if (forkunion_target_${capability_name_}_exit_code STREQUAL "0")
            set(capability_runs_ TRUE)
        endif ()
        set(capability_implied_ ${capability_runs_})
        message(STATUS "Performing ISA probe ${capability_macro_} - runs: ${capability_runs_}")
    elseif (capability_enabled_ AND NOT FORKUNION_MULTIVERSIONED)
        # A verdict holds for the flags and standard it was probed at, so a build tree where either changed probes again.
        set(probe_standard_ 23)
        set(probe_floor_ "${forkunion_unit_arch_flags_};${CMAKE_CXX_FLAGS};CXX_STANDARD=${probe_standard_}")
        if (NOT "${probe_floor_}" STREQUAL "${forkunion_target_${capability_name_}_implied_floor}")
            unset(forkunion_target_${capability_name_}_implied CACHE)
        endif ()
        if (NOT DEFINED forkunion_target_${capability_name_}_implied)
            # The probe holds no `main`, as it only asks the preprocessor.
            set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
            try_compile(
                forkunion_target_${capability_name_}_implied ${CMAKE_BINARY_DIR}/forkunion_probes
                ${PROJECT_SOURCE_DIR}/probes/implied.cpp CXX_STANDARD ${probe_standard_}
                CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${PROJECT_SOURCE_DIR}/c;${PROJECT_SOURCE_DIR}/include"
                COMPILE_DEFINITIONS ${forkunion_unit_arch_flags_} -DFORKUNION_PROBE_MACRO=${capability_macro_}
            )
        endif ()
        set(forkunion_target_${capability_name_}_implied_floor
            "${probe_floor_}"
            CACHE INTERNAL "The floor ${capability_macro_} was last probed at"
        )
        set(capability_implied_ ${forkunion_target_${capability_name_}_implied})
        message(STATUS "Performing ISA probe ${capability_macro_} - implied: ${capability_implied_}")
    endif ()
    # `-D FORKUNION_TARGET_<CAP>=1` vouches for what no compiler macro reports, like WFET or MSVC's AVX-512 subsets.
    if (NOT FORKUNION_MULTIVERSIONED
        AND NOT capability_implied_
        AND NOT ${capability_macro_}
    )
        set(capability_enabled_ FALSE)
    endif ()
    set(forkunion_target_${capability_name_}_compiled
        ${capability_enabled_}
        CACHE INTERNAL "Whether ${capability_macro_} compiles, is not switched off, and the build kind keeps it"
    )
    if (capability_enabled_)
        set_property(GLOBAL APPEND PROPERTY forkunion_capabilities_compiled ${capability_name_})
    endif ()
    set(forkunion_target_${capability_name_}_runs
        ${capability_runs_}
        CACHE INTERNAL "Whether ${capability_macro_} is enabled and this host runs it, for MSVC's native build"
    )
    target_compile_definitions(
        forkunion_cpu_capabilities_compiled INTERFACE "${capability_macro_}=$<BOOL:${capability_enabled_}>"
    )
endfunction ()

forkunion_add_cpu_capability(x86_pause FORKUNION_TARGET_X8664_PAUSE)
forkunion_add_cpu_capability(x86_tpause FORKUNION_TARGET_X8664_TPAUSE)
forkunion_add_cpu_capability(x86_cldemote FORKUNION_TARGET_X8664_CLDEMOTE)
forkunion_add_cpu_capability(x86_cmpccxadd FORKUNION_TARGET_X8664_CMPCCXADD HIDDEN_FROM_THREAD_SANITIZER)
forkunion_add_cpu_capability(x86_raoint FORKUNION_TARGET_X8664_RAOINT HIDDEN_FROM_THREAD_SANITIZER)
forkunion_add_cpu_capability(arm64_yield FORKUNION_TARGET_ARM64_YIELD)
forkunion_add_cpu_capability(arm64_wfet FORKUNION_TARGET_ARM64_WFET)
forkunion_add_cpu_capability(arm64_dc_cvac FORKUNION_TARGET_ARM64_DC_CVAC)
forkunion_add_cpu_capability(arm64_prfm FORKUNION_TARGET_ARM64_PRFM)
forkunion_add_cpu_capability(arm64_lse FORKUNION_TARGET_ARM64_LSE HIDDEN_FROM_THREAD_SANITIZER)
forkunion_add_cpu_capability(arm64_rcpc FORKUNION_TARGET_ARM64_RCPC HIDDEN_FROM_THREAD_SANITIZER)
forkunion_add_cpu_capability(riscv64_pause FORKUNION_TARGET_RISCV64_PAUSE)
forkunion_add_cpu_capability(riscv64_wrs FORKUNION_TARGET_RISCV64_WRS)
forkunion_add_cpu_capability(riscv64_zicbom FORKUNION_TARGET_RISCV64_ZICBOM)
forkunion_add_cpu_capability(riscv64_zicbop FORKUNION_TARGET_RISCV64_ZICBOP)
forkunion_add_cpu_capability(riscv64_atomic FORKUNION_TARGET_RISCV64_ATOMIC HIDDEN_FROM_THREAD_SANITIZER)
forkunion_add_cpu_capability(riscv64_zacas FORKUNION_TARGET_RISCV64_ZACAS HIDDEN_FROM_THREAD_SANITIZER)
forkunion_add_cpu_capability(riscv64_zabha FORKUNION_TARGET_RISCV64_ZABHA HIDDEN_FROM_THREAD_SANITIZER)
forkunion_add_cpu_capability(ppc64_yield FORKUNION_TARGET_PPC64_YIELD)
forkunion_add_cpu_capability(ppc64_pause FORKUNION_TARGET_PPC64_PAUSE)
forkunion_add_cpu_capability(ppc64_amo FORKUNION_TARGET_PPC64_AMO HIDDEN_FROM_THREAD_SANITIZER)
