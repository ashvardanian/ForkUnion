/**
 *  @file include/forkunion/types.hpp
 *  @author Ash Vardanian
 *  @date May 28, 2025
 *  @brief Vocabulary and utilities: task ranges, padded buffers, index splitting, claim cursors.
 *  @note Included by <tt>\<forkunion.hpp\></tt>, and alone by the SDK's
 *      <tt>\<forkunion/forkunion.hpp\></tt>.
 */
#pragma once
#if defined(_MSC_VER)
#pragma warning(disable : 4324) // structure was padded due to alignment specifier
/*  @c strncpy etc. flagged "unsafe"; a preceding CRT include may have already marked them
 *  deprecated, so the define below cannot undo it. */
#pragma warning(disable : 4996)
#pragma warning(disable : 4191) // `GetProcAddress` → typed function pointer is the documented idiom
#endif

/*  Must precede the first CRT header below: @c strncpy and friends are only "unsafe" to MSVC, and
 *  the suppression is inert once `<cstring>` has already been parsed. */
#if defined(_WIN32)
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#endif

#include <cassert> // `assert`
#include <cstddef> // `std::max_align_t`
#include <cstdio>  // `std::snprintf`
#include <cstdlib> // `std::strtoull`
#include <cstring> // `std::strlen`

#include <array>       // `std::array`
#include <atomic>      // `std::atomic`
#include <bit>         // `std::has_single_bit`
#include <concepts>    // `std::same_as`, `std::unsigned_integral`
#include <iterator>    // `std::default_sentinel_t`
#include <memory>      // `std::allocator`
#include <new>         // `std::hardware_destructive_interference_size`
#include <span>        // `std::span`
#include <thread>      // `std::thread`
#include <type_traits> // `std::is_nothrow_invocable_r_v`
#include <utility>     // `std::exchange`, `std::addressof`

#include "forkunion/forkunion.h" // `fu_status_t`, so the C++ mirror cannot drift from the ABI

#define FORKUNION_VERSION_MAJOR 4
#define FORKUNION_VERSION_MINOR 0
#define FORKUNION_VERSION_PATCH 0

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
#define FORKUNION_HAS_EXCEPTIONS_ 1
#else
#define FORKUNION_HAS_EXCEPTIONS_ 0
#endif

#if !defined(FORKUNION_ALLOW_UNSAFE)
#define FORKUNION_ALLOW_UNSAFE FORKUNION_HAS_EXCEPTIONS_
#endif

#pragma region Platform Identity

/** Identity comes from compiler predefines alone; a build sets a @c FORKUNION_WITH_* facility. */
#if defined(FORKUNION_OS_LINUX_) || defined(FORKUNION_OS_ANDROID_) || defined(FORKUNION_OS_APPLE_) || \
    defined(FORKUNION_OS_WINDOWS_) || defined(FORKUNION_OS_FREEBSD_) || defined(FORKUNION_OS_POSIX_)
#error "FORKUNION_OS_*_ are identity, derived from the compiler; set a FORKUNION_WITH_* facility instead"
#endif

/** Layer 1 is identity: where are we? Derived once, from compiler predefines, and used only to
 *  derive the capabilities below. Nothing else in the library may ask @c __linux__ again. Identity
 *  is the kernel ABI - pthreads, @c sched_setaffinity, @c gettid, @c /proc, @c /sys - which Android
 *  shares in full, and which is all the capabilities below now ask for. What Bionic lacks is GLibC,
 *  and that is the separate @c FORKUNION_HAS_GLIBC_ axis below; it gates no capability, because
 *  none is glibc's to grant. */
#if defined(__linux__)
#define FORKUNION_OS_LINUX_ 1
#else
#define FORKUNION_OS_LINUX_ 0
#endif

/** A Bionic sub-identity of Linux: Android shares the kernel ABI but not every GLibC extension, so
 *  the handful of capabilities that differ - affinity, whose @c pthread_setaffinity_np Bionic lacks
 *  before NDK 36 - key on this rather than re-asking @c __ANDROID__ at the use site. */
#if defined(__ANDROID__)
#define FORKUNION_OS_ANDROID_ 1
#else
#define FORKUNION_OS_ANDROID_ 0
#endif

#if defined(__APPLE__)
#define FORKUNION_OS_APPLE_ 1
#else
#define FORKUNION_OS_APPLE_ 0
#endif

#if defined(_WIN32)
#define FORKUNION_OS_WINDOWS_ 1
#else
#define FORKUNION_OS_WINDOWS_ 0
#endif

#if defined(__FreeBSD__)
#define FORKUNION_OS_FREEBSD_ 1
#else
#define FORKUNION_OS_FREEBSD_ 0
#endif

/**
 *  @brief A sandbox rather than a kernel: the module is compiled once and run by whichever runtime
 *      loads it, so there is no affinity, no @c /proc, and no memory domain to place onto.
 *
 *  What it does have depends on how it was built, which is @c FORKUNION_WITH_SHARED_MEMORY below
 *  rather than anything here.
 */
#if defined(__wasm__) || defined(__EMSCRIPTEN__)
#define FORKUNION_ARCH_WASM_ 1
#else
#define FORKUNION_ARCH_WASM_ 0
#endif

#define FORKUNION_OS_POSIX_ (FORKUNION_OS_LINUX_ || FORKUNION_OS_APPLE_ || FORKUNION_OS_FREEBSD_)

#if FORKUNION_OS_LINUX_ && __has_include(<features.h>)
#include <features.h> // `__GLIBC__`
#endif

/** Is-glibc, for facilities glibc provides that Bionic and musl do not - @c backtrace, say. Stays 0
 *  on Apple and FreeBSD, whose libc is not glibc. Gates no capability below: sysfs and the syscall
 *  table are the kernel's, and every libc on Linux shares them. */
#if defined(__GLIBC__)
#define FORKUNION_HAS_GLIBC_ 1
#else
#define FORKUNION_HAS_GLIBC_ 0
#endif

/** The kernel UAPI headers ship separately from libc - @c linux-headers on Alpine and other musl
 *  distributions - so <tt>\<linux/mman.h\></tt> must be probed, not assumed from the platform. */
#if FORKUNION_OS_LINUX_ && __has_include(<linux/mman.h>)
#define FORKUNION_HAS_LINUX_MMAN_ 1
#else
#define FORKUNION_HAS_LINUX_MMAN_ 0
#endif

/** Whether Darwin's address waits are declared; they need Clang's @c __builtin_available. */
#if FORKUNION_OS_APPLE_ && defined(__clang__) && __has_include(<os/os_sync_wait_on_address.h>)
#define FORKUNION_HAS_APPLE_OS_SYNC_ 1
#else
#define FORKUNION_HAS_APPLE_OS_SYNC_ 0
#endif

/** Android is a sub-identity of Linux, so it stays out of the sum. */
#if FORKUNION_OS_LINUX_ + FORKUNION_OS_APPLE_ + FORKUNION_OS_WINDOWS_ + FORKUNION_OS_FREEBSD_ > 1
#error "Two operating-system identities hold at once"
#endif
#pragma endregion Platform Identity

/*  Layer 2 is capabilities. Each answers exactly one question, and is named for the @b kernel @b
 *  facility rather than for the library that happens to provide it - so Windows'
 *  @c VirtualAllocExNuma satisfies @c FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN without a second macro.
 *
 *  Every one auto-derives from Layer 1, and from the capabilities it leans on - so switching one
 *  off cascades to everything downstream, and `-DFORKUNION_WITH_TOPOLOGY=0` alone yields a coherent
 *  build rather than an `#error` about the four capabilities it silently orphaned. The `#error`s
 *  below then only ever fire on a contradiction the caller wrote out by hand.
 *
 *  A build system may @b override, never re-derive: that keeps the default in exactly one place,
 *  not duplicated across CMake, `build.rs`, and `build.zig`, where three copies would drift. */
#pragma region Platform Capabilities

/**
 *  @brief Do several threads see one address space, so atomics and parks mean anything?
 *  @note Always true where a kernel schedules the threads. On WebAssembly it is a build-time
 *      choice: @c -pthread gives each worker its own Web Worker over shared memory; without it, one
 *      thread means @c std::atomic degenerates to plain loads, with nothing to contend.
 */
#if !defined(FORKUNION_WITH_SHARED_MEMORY)
#if !FORKUNION_ARCH_WASM_
#define FORKUNION_WITH_SHARED_MEMORY 1
#elif defined(__EMSCRIPTEN_PTHREADS__) || defined(_REENTRANT)
#define FORKUNION_WITH_SHARED_MEMORY 1
#else
#define FORKUNION_WITH_SHARED_MEMORY 0
#endif
#endif

/** Can we create operating-system threads directly, rather than through @c std::thread? */
#if !defined(FORKUNION_WITH_OS_THREADS)
#define FORKUNION_WITH_OS_THREADS \
    (FORKUNION_OS_POSIX_ || FORKUNION_OS_WINDOWS_ || (FORKUNION_ARCH_WASM_ && FORKUNION_WITH_SHARED_MEMORY))
#endif

/**
 *  @brief Can we enumerate this machine's cores, compute domains, and memory domains?
 *
 *  No platform needs a separate library for it. Windows reports NUMA nodes, cores, processor
 *  groups, and caches in one @c GetLogicalProcessorInformationEx call, shipped since Vista.
 *  FreeBSD's in-kernel @c cpuset/NUMA framework enumerates memory domains through both
 *  <tt>sysctl vm.ndomains</tt> and <tt>cpuset_getaffinity(CPU_WHICH_DOMAIN)</tt>. Linux reads
 *  @c /sys/devices/system/node, which the kernel mounts wherever there are domains to report, so
 *  neither libc nor @c libnuma-dev on the build host gates it.
 */
#if !defined(FORKUNION_WITH_TOPOLOGY)
#define FORKUNION_WITH_TOPOLOGY \
    (FORKUNION_OS_APPLE_ || FORKUNION_OS_WINDOWS_ || FORKUNION_OS_FREEBSD_ || FORKUNION_OS_LINUX_)
#endif

/**
 *  @brief Can we bind a thread to a set of cores, and have the kernel honour it?
 *  @note Deliberately independent of @c FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN.
 *      @c pthread_setaffinity_np needs no @c libnuma, and a Linux box without it could pin
 *      perfectly well - it simply never did, because a single NUMA macro guarded both.
 *  @note False on Apple Silicon, where <tt>thread_policy_set(THREAD_AFFINITY_POLICY)</tt> answers
 *      @c KERN_NOT_SUPPORTED. Its only placement lever is
 *      @c FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS.
 */
#if !defined(FORKUNION_WITH_PLACE_THREADS_BY_AFFINITY)
#define FORKUNION_WITH_PLACE_THREADS_BY_AFFINITY (FORKUNION_OS_LINUX_ || FORKUNION_OS_FREEBSD_ || FORKUNION_OS_WINDOWS_)
#endif

/** Can we hint which class of core a thread should run on, at creation time? */
#if !defined(FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS)
#define FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS FORKUNION_OS_APPLE_
#endif

/**
 *  @brief Can we change @b another thread's scheduling class, to sleep or wake it cheaply?
 *  @note Linux spells it <tt>sched_setscheduler(SCHED_IDLE)</tt>; FreeBSD rejects @c SCHED_IDLE but
 *      reaches the same idle class through <tt>rtprio_thread(RTP_SET, {RTP_PRIO_IDLE})</tt>.
 */
#if !defined(FORKUNION_WITH_RESCHEDULE_THREADS_BY_CLASS)
#define FORKUNION_WITH_RESCHEDULE_THREADS_BY_CLASS (FORKUNION_OS_LINUX_ || FORKUNION_OS_FREEBSD_)
#endif

/** Can we place pages on a chosen memory domain? */
#if !defined(FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN)

/** Linux places with @c mbind; Windows with @c VirtualAllocExNuma; FreeBSD sets the thread's
 *  @c domainset to a PREFER policy and first-touches. Same capability, named for the facility. */
#define FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN \
    ((FORKUNION_OS_LINUX_ || FORKUNION_OS_WINDOWS_ || FORKUNION_OS_FREEBSD_) && FORKUNION_WITH_TOPOLOGY)
#endif

/**
 *  @brief Can we request pages larger than the base page?
 *
 *  Linux calls them huge pages, requested with @c MAP_HUGETLB; Windows calls them large pages, via
 *  @c MEM_LARGE_PAGES and gated behind the @c SeLockMemoryPrivilege the caller must already hold;
 *  FreeBSD hints the alignment with @c MAP_ALIGNED_SUPER and lets transparent superpages promote.
 *
 *  On Linux the @c MAP_HUGE_2MB-family constants live in <tt>\<linux/mman.h\></tt>, and the kernel UAPI
 *  headers ship separately from libc - @c linux-headers on Alpine and other musl distributions
 *  - so the platform alone does not guarantee the header, and assuming it would fail at
 *  @c \#include, not at a check.
 */
#if !defined(FORKUNION_WITH_PLACE_HUGE_PAGES_ON_DOMAIN)
#define FORKUNION_WITH_PLACE_HUGE_PAGES_ON_DOMAIN                                                              \
    (((FORKUNION_OS_LINUX_ && FORKUNION_HAS_LINUX_MMAN_) || FORKUNION_OS_WINDOWS_ || FORKUNION_OS_FREEBSD_) && \
     FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN)
#endif

/*  Layer 3 is aggregates. Never hand-written, always implied, so they cannot drift.  */

/**
 *  @brief Whether the domain-aware @c colocated_pool and @c distributed_pool are compiled at all.
 *
 *  They need threads, and a topology to spawn onto. They do @b not need to be able to pin, or to
 *  place memory: a machine may report a rich compute topology and refuse both. Every Apple Silicon
 *  Mac is one, and conflating these erased both pools from every platform but Linux - including the
 *  ones whose topology we already harvest.
 */
#define FORKUNION_WITH_COLOCATE_POOLS_ON_DOMAIN (FORKUNION_WITH_OS_THREADS && FORKUNION_WITH_TOPOLOGY)

/*  A bad override should fail at the `#include`, not at link time - whether it is a contradiction
 *  the caller wrote by hand, or a retired spelling that would otherwise be silently ignored,
 *  handing a build system or a downstream a default build unlike the one it asked for. */
#if FORKUNION_WITH_PLACE_THREADS_BY_AFFINITY && FORKUNION_OS_APPLE_
#error \
    "FORKUNION_WITH_PLACE_THREADS_BY_AFFINITY: Apple answers KERN_NOT_SUPPORTED to thread_policy_set; pinning cannot be forced on"
#endif
#if FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN && !(FORKUNION_OS_LINUX_ || FORKUNION_OS_WINDOWS_ || FORKUNION_OS_FREEBSD_)
#error "FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN needs a kernel that can place pages on a node"
#endif
#if FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN && !FORKUNION_WITH_TOPOLOGY
#error "FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN places pages on domains we would not have discovered"
#endif
#if FORKUNION_WITH_PLACE_HUGE_PAGES_ON_DOMAIN && !FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN
#error \
    "FORKUNION_WITH_PLACE_HUGE_PAGES_ON_DOMAIN places huge pages on a domain; it needs FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN"
#endif

/** The @c alignas width that keeps two threads' words off one line: 256-byte lines on s390x, 64 on
 *  wasm, which has no coherence to protect, and 128 elsewhere - x86 pairs its 64-byte lines in the
 *  adjacent-line prefetcher, and Apple's cores carry 128 outright. Neoverse lands there too:
 *  @c aarch64-unknown-linux-gnu cannot be told from Asahi Linux on Apple silicon, and under-padding
 *  costs far more than the bytes over-padding wastes. */
#if !defined(FORKUNION_DEFAULT_ALIGNMENT)
#if defined(__s390x__)
#define FORKUNION_DEFAULT_ALIGNMENT 256
#elif FORKUNION_ARCH_WASM_
#define FORKUNION_DEFAULT_ALIGNMENT 64
#else
#define FORKUNION_DEFAULT_ALIGNMENT 128
#endif
#endif

#pragma endregion Platform Capabilities

#pragma region Platform Headers
#if FORKUNION_ALLOW_UNSAFE
#include <exception> // `std::exception_ptr`
#endif

/*  No `<numa.h>`, no `<numaif.h>`: sysfs needs no header, and @c mbind comes by syscall number. */
#if FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN && FORKUNION_OS_LINUX_
#include <sys/syscall.h> // `SYS_mbind`, the policy syscall no libc wraps
#include <unistd.h>      // `syscall`
#include <sys/mman.h>    // `mmap`, `MAP_PRIVATE`, `MAP_ANONYMOUS`
#if __has_include(<linux/mempolicy.h>)
#include <linux/mempolicy.h> // `MPOL_BIND`, `MPOL_F_STATIC_NODES` - checked against, never needed
#endif
#endif

#if FORKUNION_WITH_PLACE_HUGE_PAGES_ON_DOMAIN && FORKUNION_OS_LINUX_
#include <linux/mman.h> // `MAP_HUGE_2MB`, `MAP_HUGE_1GB`
#endif

/*  Both the huge-page inventory and the topology harvest walk sysfs directories - a Linux-only
 *  concern.
 *  Windows has no `<dirent.h>` under MSVC, and its large pages are probed by size, not path. */
#if (FORKUNION_WITH_PLACE_HUGE_PAGES_ON_DOMAIN || FORKUNION_WITH_TOPOLOGY) && FORKUNION_OS_LINUX_
#include <dirent.h> // `opendir`, `readdir`, `closedir`
#endif

#if FORKUNION_WITH_OS_THREADS && (FORKUNION_OS_POSIX_ || FORKUNION_ARCH_WASM_)
#include <pthread.h> // `pthread_create`, `pthread_setname_np`
#endif

/*  The kernel's wait on a word, behind @c os_wait_on_word. */
#if FORKUNION_WITH_OS_THREADS && FORKUNION_OS_LINUX_
#include <sys/syscall.h> // `SYS_futex`
#include <unistd.h>      // `syscall`
#elif FORKUNION_WITH_OS_THREADS && FORKUNION_OS_FREEBSD_
#include <ctime> // `timespec`
#include <sys/types.h>
#include <sys/umtx.h> // `_umtx_op`, `UMTX_OP_WAIT_UINT_PRIVATE`, `UMTX_OP_WAKE_PRIVATE`
#elif FORKUNION_WITH_OS_THREADS && FORKUNION_HAS_APPLE_OS_SYNC_
#include <os/clock.h>                   // `OS_CLOCK_MACH_ABSOLUTE_TIME`
#include <os/os_sync_wait_on_address.h> // `os_sync_wait_on_address`, `os_sync_wake_by_address_all`
#endif

#if FORKUNION_WITH_PLACE_THREADS_BY_AFFINITY && FORKUNION_OS_POSIX_
#include <cerrno>  // `errno`, `EINVAL` - the kernel's way of saying "your mask is too narrow"
#include <sched.h> // `cpu_set_t`, `sched_getaffinity`, `pthread_setaffinity_np`
#endif

#if FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS
#include <sys/qos.h> // `qos_class_t`, `pthread_attr_set_qos_class_np`
#endif

#if FORKUNION_OS_POSIX_ || FORKUNION_ARCH_WASM_
#include <unistd.h> // `gettid`, `sysconf`, `geteuid`
#endif

#if FORKUNION_WITH_RESCHEDULE_THREADS_BY_CLASS && FORKUNION_OS_LINUX_
#include <sys/resource.h> // `getrlimit`, `RLIMIT_NICE` - whether a worker may leave `SCHED_IDLE`
#endif

#if FORKUNION_OS_APPLE_
#include <sys/sysctl.h> // `sysctl`
#endif

/*  FreeBSD's placement facilities are all base-system, so - like `<windows.h>` on Windows and
 *  `<sys/sysctl.h>` on Apple - one identity-gated block pulls them once, rather than a
 *  per-capability block re-`#include`-ing `<sys/cpuset.h>` for pinning, topology, and memory
 *  placement in turn. */
#if FORKUNION_OS_FREEBSD_
#include <sys/param.h>     // ! Must precede `<sys/cpuset.h>`
#include <sys/cpuset.h>    // `cpuset_t`, `cpuset_getaffinity`, `cpuset_setdomain`, `CPU_WHICH_DOMAIN`
#include <pthread_np.h>    // `pthread_setaffinity_np`, `pthread_getthreadid_np` for the rtprio lwpid
#include <sys/domainset.h> // `domainset_t`, `DOMAINSET_SET`, `DOMAINSET_POLICY_PREFER` for memory placement
#include <sys/rtprio.h>    // `rtprio_thread`, `RTP_SET`, `RTP_PRIO_IDLE`, `RTP_PRIO_NORMAL` for reschedule
#include <sys/sysctl.h>    // `sysctlbyname` for `vm.ndomains`
#include <sys/mman.h>      // `mmap`, `MAP_PRIVATE`, `MAP_ANONYMOUS`, `MAP_ALIGNED_SUPER`
#endif

/*  The full `<windows.h>`, with no `NOMINMAX` or `WIN32_LEAN_AND_MEAN`, so a user including it
 *  before or after this header sees the same declarations; no name here is one of its macros.
 *  `<winsock2.h>` goes first, keeping Winsock 1.1 out for a later `<winsock2.h>`, unless an
 *  earlier `<windows.h>` already brought Winsock 1.1 in, which `<winsock2.h>` would clash with. */
#if FORKUNION_OS_WINDOWS_
#if !defined(_WINSOCKAPI_)
#include <winsock2.h>
#endif
#include <windows.h> // `GlobalMemoryStatusEx`, `GetLogicalProcessorInformationEx`, `VirtualAllocExNuma`
#include <io.h>      // `_isatty`, `_fileno`
#if defined(_MSC_VER)
#pragma comment(lib, "advapi32.lib")        // `OpenProcessToken`, `LookupPrivilegeValueW` for large pages
#pragma comment(lib, "Synchronization.lib") // `WaitOnAddress`, `WakeByAddressAll`
#endif
#endif
#pragma endregion Platform Headers

#pragma region Language and Architecture

/*  C++20 is the floor: concepts, @c std::span and `<bit>` have no fallback here. Say so once,
 *  rather than let an older build fail deeper in a cascade. MSVC pins @c __cplusplus at `199711L`
 *  unless given `/Zc:__cplusplus`, and reports the real standard through @c _MSVC_LANG instead. */
#if !(__cplusplus >= 202002L || (defined(_MSVC_LANG) && _MSVC_LANG >= 202002L))
#error "ForkUnion requires C++20 or later"
#endif

/** The target architecture - each in its 64-bit form: x86-64, AArch64, RV64, Power - which the
 *  inline assembly and the capability bits key on.
 *  A 32-bit RISC-V build lands on none of them and on the portable paths. */
#if defined(__arm64__) || defined(__aarch64__) || defined(_M_ARM64)
#define FORKUNION_ARCH_ARM64_ 1
#else
#define FORKUNION_ARCH_ARM64_ 0
#endif
#if defined(__x86_64__) || defined(__amd64__) || defined(_M_X64) || defined(_M_AMD64)
#define FORKUNION_ARCH_X8664_ 1
#else
#define FORKUNION_ARCH_X8664_ 0
#endif
#if defined(__riscv) && __riscv_xlen == 64
#define FORKUNION_ARCH_RISCV64_ 1
#else
#define FORKUNION_ARCH_RISCV64_ 0
#endif
#if defined(__powerpc64__) || defined(__ppc64__) || defined(_ARCH_PPC64)
#define FORKUNION_ARCH_PPC64_ 1
#else
#define FORKUNION_ARCH_PPC64_ 0
#endif

#pragma endregion Language and Architecture

#pragma region Compiler Intrinsics
#define fu_unused_(x) ((void)(x))

/**
 *  @brief GNU-style @c __asm__ inline assembly is available: GCC and Clang have it, MSVC does not
 *      on x86-64 or AArch64, and reaches the same instructions through intrinsics instead.
 *
 *  Gates only the paths that need inline asm: hand-encoded opcodes and MSR/register reads.
 */
#if defined(__GNUC__) || defined(__clang__)
#define FORKUNION_HAS_INLINE_ASM_ 1
#else
#define FORKUNION_HAS_INLINE_ASM_ 0
#endif

/** Whether MSVC's cache-hint intrinsics are available: @c _mm_cldemote and @c _m_prefetchw on
 *  x64, @c __prefetch2 on AArch64 - all encoded unconditionally, no @c /arch flag needed.
 *  1922 == VS 2019 16.2, the release that introduced @c _mm_cldemote. clang-cl takes the
 *  inline-asm path above. */
#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER >= 1922
#define FORKUNION_HAS_HINT_INTRINSICS_ 1
#else
#define FORKUNION_HAS_HINT_INTRINSICS_ 0
#endif

/** Whether MSVC's AArch64 atomic intrinsics are available and lower to LSE:
 *  @c __ldar, @c __stlr, @c __ldapr, @c __swp* and @c __cas* are encoded unconditionally, while the
 *  arithmetic tail rides @c _Interlocked*, which tail-calls the CRT unless <tt>/arch:armv8.1</tt> is given
 *  - reported as @c __ARM_FEATURE_ATOMICS, the macro GCC and Clang publish for @c +lse. clang-cl
 *  takes the inline-asm path above. */
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_ARM64) && defined(__ARM_FEATURE_ATOMICS)
#define FORKUNION_HAS_ARM64_ATOMIC_INTRINSICS_ 1
#else
#define FORKUNION_HAS_ARM64_ATOMIC_INTRINSICS_ 0
#endif

/** Set by a translation unit that admits rungs at runtime - the C library, a consumer's own
 *  dispatch unit built without the probes - so every path the toolchain builds is defined below. */
#if !defined(FORKUNION_RUNTIME_DISPATCH)
#define FORKUNION_RUNTIME_DISPATCH 0
#endif

/**
 *  @brief Whether this translation unit may use the bit's path - <tt>FORKUNION_TARGET_\<CAPABILITY\></tt>.
 *
 *  A unit with the build's probe verdicts or @c FORKUNION_RUNTIME_DISPATCH takes the toolchain's
 *  verdict, can it build the path: the architecture, plus inline assembly for a raw encoding or a
 *  mnemonic, or nothing more where MSVC reaches the instruction through an intrinsic. A unit
 *  without them derives the bits a compile-time default can pick from what the compilation target
 *  promises through the compiler's macro for the extension, since @c preferred_yield_t runs its
 *  pick unchecked. The trap-free hints - PAUSE, YIELD, WFE, PRFM, Zihintpause, the Zicbop
 *  prefetches, CLDEMOTE in reserved-NOP space, DC CVAC - stay on the architecture. Zicbom follows
 *  @c __riscv_zicbom, and WFET, which no compiler macro reports, stays off unless the build vouches
 *  for it with <tt>FORKUNION_TARGET_ARM64_WFET=1</tt>. The wasm wait and notify need the threads feature
 *  the module is built with, which @c __wasm_atomics__ reports. The Power priority hints are @c or
 *  no-ops on every core, while @c pause_short follows @c _ARCH_PWR10 and the ISA 3.0 atomic memory
 *  operations follow @c _ARCH_PWR9.
 *
 *  The LSE and RCpc mnemonics ride <tt>.arch_extension</tt>, MSVC reaches the two through intrinsics whose
 *  arithmetic tail asks for <tt>/arch:armv8.1</tt>, and the RISC-V A extension's mnemonics need the
 *  @c -march the compiler reports.
 */
#if !defined(FORKUNION_TARGET_X86_PAUSE)
#define FORKUNION_TARGET_X86_PAUSE FORKUNION_ARCH_X8664_
#endif
#if !defined(FORKUNION_TARGET_X86_TPAUSE)
#if FORKUNION_ARCH_X8664_ && (FORKUNION_RUNTIME_DISPATCH || defined(__WAITPKG__))
#define FORKUNION_TARGET_X86_TPAUSE 1
#else
#define FORKUNION_TARGET_X86_TPAUSE 0
#endif
#endif
#if !defined(FORKUNION_TARGET_X86_CLDEMOTE)
#define FORKUNION_TARGET_X86_CLDEMOTE \
    (FORKUNION_ARCH_X8664_ && (FORKUNION_HAS_INLINE_ASM_ || FORKUNION_HAS_HINT_INTRINSICS_))
#endif
#if !defined(FORKUNION_TARGET_X86_CMPCCXADD)
#if FORKUNION_ARCH_X8664_ && FORKUNION_HAS_INLINE_ASM_ && (FORKUNION_RUNTIME_DISPATCH || defined(__CMPCCXADD__))
#define FORKUNION_TARGET_X86_CMPCCXADD 1
#else
#define FORKUNION_TARGET_X86_CMPCCXADD 0
#endif
#endif
#if !defined(FORKUNION_TARGET_X86_RAOINT)
#if FORKUNION_ARCH_X8664_ && FORKUNION_HAS_INLINE_ASM_ && (FORKUNION_RUNTIME_DISPATCH || defined(__RAOINT__))
#define FORKUNION_TARGET_X86_RAOINT 1
#else
#define FORKUNION_TARGET_X86_RAOINT 0
#endif
#endif
#if !defined(FORKUNION_TARGET_ARM64_YIELD)
#define FORKUNION_TARGET_ARM64_YIELD FORKUNION_ARCH_ARM64_
#endif
#if !defined(FORKUNION_TARGET_ARM64_WFE)
#define FORKUNION_TARGET_ARM64_WFE (FORKUNION_ARCH_ARM64_ && FORKUNION_HAS_INLINE_ASM_)
#endif
#if !defined(FORKUNION_TARGET_ARM64_WFET)
#define FORKUNION_TARGET_ARM64_WFET (FORKUNION_ARCH_ARM64_ && FORKUNION_HAS_INLINE_ASM_ && FORKUNION_RUNTIME_DISPATCH)
#endif
#if !defined(FORKUNION_TARGET_ARM64_DC_CVAC)
#define FORKUNION_TARGET_ARM64_DC_CVAC (FORKUNION_ARCH_ARM64_ && FORKUNION_HAS_INLINE_ASM_)
#endif
#if !defined(FORKUNION_TARGET_ARM64_PRFM)
#define FORKUNION_TARGET_ARM64_PRFM \
    (FORKUNION_ARCH_ARM64_ && (FORKUNION_HAS_INLINE_ASM_ || FORKUNION_HAS_HINT_INTRINSICS_))
#endif
#if !defined(FORKUNION_TARGET_ARM64_LSE)
#if FORKUNION_ARCH_ARM64_ && (FORKUNION_HAS_INLINE_ASM_ || FORKUNION_HAS_ARM64_ATOMIC_INTRINSICS_) && \
    (FORKUNION_RUNTIME_DISPATCH || defined(__ARM_FEATURE_ATOMICS))
#define FORKUNION_TARGET_ARM64_LSE 1
#else
#define FORKUNION_TARGET_ARM64_LSE 0
#endif
#endif
#if !defined(FORKUNION_TARGET_ARM64_RCPC)
#if FORKUNION_ARCH_ARM64_ && (FORKUNION_HAS_INLINE_ASM_ || FORKUNION_HAS_ARM64_ATOMIC_INTRINSICS_) && \
    (FORKUNION_RUNTIME_DISPATCH || defined(__ARM_FEATURE_RCPC))
#define FORKUNION_TARGET_ARM64_RCPC 1
#else
#define FORKUNION_TARGET_ARM64_RCPC 0
#endif
#endif
#if !defined(FORKUNION_TARGET_RISCV64_PAUSE)
#define FORKUNION_TARGET_RISCV64_PAUSE (FORKUNION_ARCH_RISCV64_ && FORKUNION_HAS_INLINE_ASM_)
#endif
#if !defined(FORKUNION_TARGET_RISCV64_WRS)
#if FORKUNION_ARCH_RISCV64_ && FORKUNION_HAS_INLINE_ASM_ && (FORKUNION_RUNTIME_DISPATCH || defined(__riscv_zawrs))
#define FORKUNION_TARGET_RISCV64_WRS 1
#else
#define FORKUNION_TARGET_RISCV64_WRS 0
#endif
#endif
#if !defined(FORKUNION_TARGET_RISCV64_ZICBOM)
#if FORKUNION_ARCH_RISCV64_ && FORKUNION_HAS_INLINE_ASM_ && (FORKUNION_RUNTIME_DISPATCH || defined(__riscv_zicbom))
#define FORKUNION_TARGET_RISCV64_ZICBOM 1
#else
#define FORKUNION_TARGET_RISCV64_ZICBOM 0
#endif
#endif
#if !defined(FORKUNION_TARGET_RISCV64_ZICBOP)
#define FORKUNION_TARGET_RISCV64_ZICBOP (FORKUNION_ARCH_RISCV64_ && FORKUNION_HAS_INLINE_ASM_)
#endif
#if !defined(FORKUNION_TARGET_RISCV64_ATOMIC)
#if FORKUNION_ARCH_RISCV64_ && FORKUNION_HAS_INLINE_ASM_ && defined(__riscv_atomic)
#define FORKUNION_TARGET_RISCV64_ATOMIC 1
#else
#define FORKUNION_TARGET_RISCV64_ATOMIC 0
#endif
#endif
#if !defined(FORKUNION_TARGET_RISCV64_ZACAS)
#if FORKUNION_ARCH_RISCV64_ && FORKUNION_HAS_INLINE_ASM_ && (FORKUNION_RUNTIME_DISPATCH || defined(__riscv_zacas))
#define FORKUNION_TARGET_RISCV64_ZACAS 1
#else
#define FORKUNION_TARGET_RISCV64_ZACAS 0
#endif
#endif
#if !defined(FORKUNION_TARGET_RISCV64_ZABHA)
#if FORKUNION_ARCH_RISCV64_ && FORKUNION_HAS_INLINE_ASM_ && (FORKUNION_RUNTIME_DISPATCH || defined(__riscv_zabha))
#define FORKUNION_TARGET_RISCV64_ZABHA 1
#else
#define FORKUNION_TARGET_RISCV64_ZABHA 0
#endif
#endif
#if !defined(FORKUNION_TARGET_PPC64_YIELD)
#define FORKUNION_TARGET_PPC64_YIELD (FORKUNION_ARCH_PPC64_ && FORKUNION_HAS_INLINE_ASM_)
#endif
#if !defined(FORKUNION_TARGET_PPC64_PAUSE)
#if FORKUNION_ARCH_PPC64_ && FORKUNION_HAS_INLINE_ASM_ && (FORKUNION_RUNTIME_DISPATCH || defined(_ARCH_PWR10))
#define FORKUNION_TARGET_PPC64_PAUSE 1
#else
#define FORKUNION_TARGET_PPC64_PAUSE 0
#endif
#endif
#if !defined(FORKUNION_TARGET_PPC64_AMO)
#if FORKUNION_ARCH_PPC64_ && FORKUNION_HAS_INLINE_ASM_ && (FORKUNION_RUNTIME_DISPATCH || defined(_ARCH_PWR9))
#define FORKUNION_TARGET_PPC64_AMO 1
#else
#define FORKUNION_TARGET_PPC64_AMO 0
#endif
#endif
#if !defined(FORKUNION_TARGET_WASM_WAIT)
#if FORKUNION_ARCH_WASM_ && defined(__wasm_atomics__)
#define FORKUNION_TARGET_WASM_WAIT 1
#else
#define FORKUNION_TARGET_WASM_WAIT 0
#endif
#endif

/*  WFET extends WFE, RCpc extends LSE, RAO-INT extends CMPCCXADD, Zacas extends the A extension and
 *  Zabha extends Zacas, so a rung without its parent is demoted: every
 *  `#if FORKUNION_TARGET_<CAPABILITY>` region is then complete on its own and never repeats the bit
 *  of its parent. */
#if !FORKUNION_TARGET_ARM64_WFE
#undef FORKUNION_TARGET_ARM64_WFET
#define FORKUNION_TARGET_ARM64_WFET 0
#endif
#if !FORKUNION_TARGET_ARM64_LSE
#undef FORKUNION_TARGET_ARM64_RCPC
#define FORKUNION_TARGET_ARM64_RCPC 0
#endif
#if !FORKUNION_TARGET_X86_CMPCCXADD
#undef FORKUNION_TARGET_X86_RAOINT
#define FORKUNION_TARGET_X86_RAOINT 0
#endif
#if !FORKUNION_TARGET_RISCV64_ATOMIC
#undef FORKUNION_TARGET_RISCV64_ZACAS
#define FORKUNION_TARGET_RISCV64_ZACAS 0
#undef FORKUNION_TARGET_RISCV64_WRS
#define FORKUNION_TARGET_RISCV64_WRS 0
#endif
#if !FORKUNION_TARGET_RISCV64_ZACAS
#undef FORKUNION_TARGET_RISCV64_ZABHA
#define FORKUNION_TARGET_RISCV64_ZABHA 0
#endif

/**
 *  @brief Can we deterministically push a freshly-written cache line away from this core?
 *
 *  x86 @c CLDEMOTE moves it toward the LLC and retains it; AArch64 has no demote, only a clean by
 *  <tt>DC CVAC</tt>, legal at EL0 only where the kernel sets <tt>SCTLR_EL1.UCI</tt> - Linux does, and Windows
 *  traps it. RISC-V <tt>cbo.clean</tt> traps unless the kernel set <tt>senvcfg.CBCFE</tt>, which no compile-time
 *  macro can prove, so it is reached only through the runtime capability, never this gate. Derived
 *  from the two demote bits the toolchain can build.
 */
#if !defined(FORKUNION_WITH_DEMOTE_CACHE_LINES)
#define FORKUNION_WITH_DEMOTE_CACHE_LINES \
    (FORKUNION_TARGET_X86_CLDEMOTE || (FORKUNION_TARGET_ARM64_DC_CVAC && FORKUNION_OS_LINUX_))
#endif

/**
 *  @brief Can we pull a cache line toward this core with write intent, ahead of an atomic claim?
 *
 *  Every ISA here places its write-prefetch in hint space, so emission can never fault on any of
 *  them: x86 @c PREFETCHW, AArch64 <tt>PRFM PSTL1KEEP</tt>, RISC-V <tt>prefetch.w</tt>.
 */
#if !defined(FORKUNION_WITH_PROMOTE_CACHE_LINES)
#define FORKUNION_WITH_PROMOTE_CACHE_LINES \
    (FORKUNION_TARGET_X86_CLDEMOTE || FORKUNION_TARGET_ARM64_PRFM || FORKUNION_TARGET_RISCV64_ZICBOP)
#endif

#if FORKUNION_WITH_DEMOTE_CACHE_LINES && !(FORKUNION_TARGET_X86_CLDEMOTE || FORKUNION_TARGET_ARM64_DC_CVAC)
#error \
    "FORKUNION_WITH_DEMOTE_CACHE_LINES names no demote this toolchain can build - CLDEMOTE on x86-64, DC CVAC on AArch64"
#endif
#pragma endregion Compiler Intrinsics

namespace ashvardanian {
namespace forkunion {

#pragma region Domain Identifiers

/** The OS's NUMA node id - on Linux, an @c N for which @c /sys/devices/system/node/nodeN exists. */
enum memory_domain_id_t : int {};

/** Opaque logical-processor id; on Windows it packs a group and a bit. */
enum core_id_t : int {};

/** Physical CPU socket, or -1 where the OS will not say. */
enum socket_id_t : int {};

/*  The two @c mbind inputs `<numaif.h>` supplied. Syscall ABI, so naming them needs no header - and
 *  where `<linux/mempolicy.h>` is installed, the @c static_asserts match the kernel's spelling. */
#if FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN && FORKUNION_OS_LINUX_

/** @c MPOL_BIND - allocate strictly from the mask. */
inline constexpr int mpol_bind_k = 2;

/** @c MPOL_F_STATIC_NODES - literal ids, not cpuset-relative. */
inline constexpr int mpol_static_nodes_k = 1 << 15;

#if defined(MPOL_BIND)
static_assert(mpol_bind_k == MPOL_BIND, "MPOL_BIND is the kernel's; ours must match it");
static_assert(mpol_static_nodes_k == MPOL_F_STATIC_NODES, "MPOL_F_STATIC_NODES is the kernel's; ours must match it");
#endif

/**
 *  @brief One past the highest memory-domain id we will bind - the node mask's width.
 *  @note The kernel's own ceiling: @c MAX_NUMNODES is <tt>1 << CONFIG_NODES_SHIFT</tt>, which peaks at 10.
 *      An id at or past this is one the kernel cannot represent, so declining it declines nothing.
 *      Bounds @b domains, never cores - those are a @c core_mask, which grows.
 */
inline constexpr std::size_t max_memory_domains_k = 1024;

/** The node mask's width in <tt>unsigned long</tt> words, as the @c mbind syscall counts it. */
inline constexpr std::size_t nodemask_words_k = max_memory_domains_k / (sizeof(unsigned long) * 8);
#endif // FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN && FORKUNION_OS_LINUX_

/**
 *  @brief A position in @c machine_topology's array of @b compute domains, in [0,
 *      compute_domains_count).
 *  @sa memory_domain_index_t, which indexes a different array and must not be confused with this.
 *
 *  These are plain enums with a fixed underlying type, deliberately not <tt>enum class</tt>. The implicit
 *  widening to @c std::size_t survives, so comparisons and array subscripts work as on integers;
 *  what does @b not survive is passing one where the other is expected, because no conversion
 *  exists between two enumeration types. Minting one costs a @c static_cast, which is the point: it
 *  marks the spot where an untyped integer becomes a claim about @b which axis it indexes.
 *
 *  This is not hypothetical. @c RoundRobinVec handed a compute-domain index to an allocator
 *  expecting a memory-domain index, and <tt>nbody.cpp</tt> did the same to an array of per-node replicas.
 *  Both compiled, both ran on every machine where the two counts happened to match, and both broke
 *  on the first chip with three compute domains over one memory domain.
 *
 *  The OS IDs above - cores, memory domains and sockets - are plain enums for the same reason, and
 *  so is @c compute_level_t, so a QoS rank never passes for a domain position.
 *
 *  @note The implicit widening also means a raw <tt>array[compute_domain]</tt> still compiles. The enums
 *      stop the argument-passing mistake, not the subscript one. Rust's newtypes stop both.
 */
enum compute_domain_index_t : std::size_t {};

/** A position in @c machine_topology's array of @b memory domains, in [0, memory_domains_count). */
enum memory_domain_index_t : std::size_t {};

/** A rung of the dense QoS ladder, in [0, compute_levels_count), least performant first. */
enum compute_level_t : std::size_t {};

#pragma endregion Domain Identifiers

#pragma region Status Codes

/**
 *  @brief Why a call failed. Success is @c 0; every failure is negative.
 *
 *  Every enumerator takes its value from @c fu_status_t in <tt>forkunion/forkunion.h</tt>, so the C++
 *  mirror and the ABI cannot drift - there is nothing to keep in step and nothing to assert.
 *
 *  Causes are collapsed on purpose where the remedy is the same, and split where it differs.
 *
 *  Statuses fall into four categories, with no interruptions to report. Resources: @c bad_alloc_k,
 *  @c thread_refused_k, @c topology_unavailable_k, @c permission_denied_k, @c library_missing_k and
 *  @c symbol_missing_k. Input: @c invalid_argument_k. State: @c capacity_exhausted_k,
 *  @c config_mismatch_k, @c already_spawned_k, @c not_spawned_k, @c unsupported_k and
 *  @c contended_k. Defects: @c unknown_k. Any verb that allocates, binds a device or touches a file
 *  may also return a Resources status. A verb's own block lists only what its contract adds.
 *
 *  @note A refused affinity is not here. The pool still partitions work by domain when the kernel
 *      declines to pin; <tt>all_threads_pinned()</tt> is where that is reported.
 */
enum class [[nodiscard]] status_t : int {

    /** The call completed and any output holds a meaningful value. */
    success_k = fu_success_k,

    /** No reason was reported, or one this build does not name. */
    unknown_k = fu_unknown_k,

    /** An allocation or mapping failed; a smaller request may succeed. */
    bad_alloc_k = fu_bad_alloc_k,

    /** A fixed ceiling was reached, so unlike @c bad_alloc_k a smaller request will not help. */
    capacity_exhausted_k = fu_capacity_exhausted_k,

    /** Any argument fault - a zero count, an out-of-range index, a byte count that would wrap - as
     *  one code, because the remedy is the same. */
    invalid_argument_k = fu_invalid_argument_k,

    /** The handles or the pool kind cannot serve this call together. */
    config_mismatch_k = fu_config_mismatch_k,

    /** The pool is already spawned; terminate it first. */
    already_spawned_k = fu_already_spawned_k,

    /** The pool was never spawned; spawn it first. */
    not_spawned_k = fu_not_spawned_k,

    /** The OS declined to create a thread - a resource limit, or permissions. */
    thread_refused_k = fu_thread_refused_k,

    /** The machine could not be described; transient if its CPU set changed mid-probe. */
    topology_unavailable_k = fu_topology_unavailable_k,

    /** A privileged operation was declined. */
    permission_denied_k = fu_permission_denied_k,

    /** This build or this machine has no such facility. */
    unsupported_k = fu_unsupported_k,

    /** Binding-only: nothing to load, or a different major version. Never returned here. */
    library_missing_k = fu_library_missing_k,

    /** Binding-only: the loaded core is missing a symbol. Never returned here. */
    symbol_missing_k = fu_symbol_missing_k,

    /** The pool is running another dispatch: another caller's, or the one this call runs inside. */
    contended_k = fu_contended_k,
};

/** Whether @p status reports success. */
constexpr bool succeeded(status_t status) noexcept { return status == status_t::success_k; }

/** Whether @p status reports failure. */
constexpr bool failed(status_t status) noexcept { return status != status_t::success_k; }

/**
 *  @brief Static, English description of @p status. Never returns @c nullptr.
 *  @note The fall-through sits after the @c switch rather than in a <tt>default:</tt> label, so adding an
 *      enumerator without a text here is a @c -Wswitch warning instead of silent prose.
 */
constexpr char const *status_to_string(status_t status) noexcept {
    switch (status) {
    case status_t::success_k: return "success";
    case status_t::unknown_k: return "the core reported no reason";
    case status_t::bad_alloc_k: return "an allocation failed";
    case status_t::capacity_exhausted_k: return "a fixed capacity was exhausted";
    case status_t::invalid_argument_k: return "an argument was rejected";
    case status_t::config_mismatch_k: return "the handles cannot serve this call together";
    case status_t::already_spawned_k: return "the pool is already spawned";
    case status_t::not_spawned_k: return "the pool was never spawned";
    case status_t::thread_refused_k: return "the OS declined to create a thread";
    case status_t::topology_unavailable_k: return "the machine could not be described";
    case status_t::permission_denied_k: return "a privileged operation was declined";
    case status_t::unsupported_k: return "this build has no such facility";
    case status_t::library_missing_k: return "the core is not on the loader path";
    case status_t::symbol_missing_k: return "the loaded core is missing a symbol";
    case status_t::contended_k: return "the pool is running another dispatch";
    }
    return "an unrecognized status";
}

#pragma endregion Status Codes

#pragma region Enumerations

/**
 *  @brief Defines the in- and exclusivity of the calling thread in for the executing task.
 *  @sa caller_inclusive_k and @c caller_exclusive_k
 *
 *  This enum affects how the join is performed.
 *  If the caller is inclusive, 1/Nth of the call will be executed by the calling thread, as opposed
 *  to workers, and the join will happen inside of the calling scope.
 *  Each enumerator takes its value from the C enumerator of @c fu_caller_exclusivity_t it mirrors,
 *  as @c status_t does from @c fu_status_t.
 */
enum caller_exclusivity_t : unsigned int {
    caller_inclusive_k = fu_caller_inclusive_k,
    caller_exclusive_k = fu_caller_exclusive_k,
};

/** Defines the mood of the thread-pool, whether it is busy or about to die. */
enum class mood_t : unsigned int {

    /** That's our default ;) */
    grind_k = 0,

    /** Stays on the core, parked on this word by the waiter's monitor; no syscall to wake. */
    nap_k,

    /** Off the core, blocked in the kernel on this word; one syscall to wake. */
    sleep_k,

    /** The thread is about to die, we must exit the loop peacefully. */
    die_k,
};

/**
 *  @brief Describes all the special library features, both those compiled in and those found here.
 *  @sa comptime_capabilities and @c runtime_capabilities
 *
 *  One bit per facility, and two accessors ask two questions of the same bit.
 *  <tt>comptime_capabilities()</tt> reports whether the code for a facility was @b built:
 *  @c capability_place_huge_pages_on_domain_k there means we compiled the path that asks the kernel
 *  for them. <tt>runtime_capabilities()</tt> reports whether the facility is @b present on this machine:
 *  the same bit means the kernel is offering them now.
 *
 *  Neither implies the other.
 *  A binary that built @c capability_place_memory_on_domain_k runs well on a single-node box, where
 *  the runtime accessor never sets that bit; and a machine with four NUMA nodes reports none of
 *  them to a build that left the topology out.
 *  A facility is usable here only when both accessors agree:
 *  the honest set is <tt>comptime_capabilities() & runtime_capabilities()</tt>.
 */
enum capabilities_t : unsigned int {

    /** No facility at all. */
    capabilities_unknown_k = 0,

    /**
     *  @brief The @c PAUSE spin hint, on every x86 since the Pentium 4: a short pipeline stall that
     *      keeps a busy-wait from flooding the load ports and eases the sibling hardware thread.
     *  @sa x86_pause_t - the waiter emitting it.
     */
    capability_x86_pause_k = 1 << 0,

    /**
     *  @brief @c TPAUSE sleeps the core until a deadline rather than spinning - the
     *      @c WAITPKG feature, the CPUID leaf 7, subleaf 0, ECX bit 5, on Sapphire Rapids, Alder
     *      Lake and their successors.
     *  @sa x86_tpause_t - the waiter arming it; @c capability_x86_pause_k - the spin it replaces.
     */
    capability_x86_tpause_k = 1 << 1,

    /**
     *  @brief The @c YIELD hint, on every AArch64: releases the pipeline to a sibling hardware
     *      thread and costs nothing where there is none.
     *  @sa arm64_yield_t - the waiter emitting it.
     */
    capability_arm64_yield_k = 1 << 2,

    /**
     *  @brief @c WFET sleeps the core until a deadline or an event on the monitored line -
     *      @c FEAT_WFxT, Armv8.7, read from @c ID_AA64ISAR2_EL1 on Linux and
     *      <tt>hw.optional.arm.FEAT_WFxT</tt> on Apple.
     *  @sa arm64_wfet_t - the waiter arming it; @c capability_arm64_yield_k - the spin it replaces.
     */
    capability_arm64_wfet_k = 1 << 3,

    /**
     *  @brief The @c PAUSE spin hint of the @c Zihintpause extension - encoded as a @c FENCE every
     *      hart accepts, so it is reported on every RISC-V.
     *  @sa riscv64_pause_t - the waiter emitting it.
     */
    capability_riscv64_pause_k = 1 << 4,

    /**
     *  @brief <tt>WRS.STO</tt> sleeps the hart until a reservation breaks or a short timeout - the
     *      @c Zawrs extension, attested by the kernel's @c hwprobe.
     *  @sa riscv64_wrs_t - the waiter arming it; @c capability_riscv64_pause_k - the spin replaced.
     */
    capability_riscv64_wrs_k = 1 << 5,

    /**
     *  @brief Own the raw OS thread handle instead of a @c std::thread - the substrate every thread
     *      lever below stands on. Built: @c FORKUNION_WITH_OS_THREADS.
     *  @sa capability_place_threads_by_affinity_k, @c capability_place_threads_by_core_class_k
     *      and @c capability_reschedule_threads_by_class_k - the levers needing the handle.
     */
    capability_os_threads_k = 1 << 6,

    /**
     *  @brief Enumerate this machine's cores, compute domains, and memory domains - the root every
     *      placement needs. Built: @c FORKUNION_WITH_TOPOLOGY.
     *  @sa machine_topology - the harvest; @c capability_place_memory_on_domain_k and
     *      @c capability_colocate_pools_on_domain_k - the placements standing on it.
     */
    capability_topology_k = 1 << 7,

    /**
     *  @brief Bind a thread to a set of cores, choosing where it runs.
     *      Built: @c FORKUNION_WITH_PLACE_THREADS_BY_AFFINITY.
     *  @sa capability_os_threads_k - the owned handle this needs.
     */
    capability_place_threads_by_affinity_k = 1 << 8,

    /**
     *  @brief Steer a thread onto a class of core at creation, choosing where it runs.
     *      Built: @c FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS.
     *  @sa capability_os_threads_k - the owned handle this needs.
     */
    capability_place_threads_by_core_class_k = 1 << 9,

    /**
     *  @brief Reclass a thread's scheduler to sleep or wake it, choosing when it runs.
     *      Built: @c FORKUNION_WITH_RESCHEDULE_THREADS_BY_CLASS.
     *  @sa capability_os_threads_k - the owned handle this needs.
     */
    capability_reschedule_threads_by_class_k = 1 << 10,

    /**
     *  @brief Place a buffer's pages on a chosen memory domain.
     *      Built: @c FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN.
     *  @sa capability_topology_k - the enumerated domains this places onto.
     */
    capability_place_memory_on_domain_k = 1 << 11,

    /**
     *  @brief Place larger-than-base pages on a chosen memory domain. A narrower case of memory
     *      placement. Built: @c FORKUNION_WITH_PLACE_HUGE_PAGES_ON_DOMAIN.
     *  @sa capability_place_memory_on_domain_k - the placement this specializes.
     */
    capability_place_huge_pages_on_domain_k = 1 << 12,

    /**
     *  @brief The kernel promotes base pages to huge pages on its own.
     *      A passive, runtime-only observation.
     *  @sa capability_place_huge_pages_on_domain_k - the explicit request this automates.
     */
    capability_huge_transparent_pages_k = 1 << 13,

    /**
     *  @brief Compile the domain-aware @c colocated_pool and @c distributed_pool.
     *      Built: @c FORKUNION_WITH_COLOCATE_POOLS_ON_DOMAIN.
     *  @sa capability_os_threads_k, @c capability_topology_k - both needed, not memory placement.
     */
    capability_colocate_pools_on_domain_k = 1 << 14,

    /**
     *  @brief @c CLDEMOTE moves a just-written line from this core's private caches toward the
     *      shared LLC and retains it there.
     *
     *  Runtime-detected on Sapphire-Rapids-class parts; the emitting functor is chosen at compile
     *  time by @c FORKUNION_WITH_DEMOTE_CACHE_LINES, and the C ABI's cascade selects on this bit.
     *
     *  @sa x86_cache_hints_t - the functor emitting it.
     */
    capability_x86_cldemote_k = 1 << 15,

    /**
     *  @brief <tt>DC CVAC</tt> cleans a dirty line to the coherency point, AArch64's nearest thing to a
     *      demote: the next claimer's snoop finds a clean line, forcing no dirty intervention.
     *
     *  Set where EL0 execution is known-legal, i.e. Linux, which sets <tt>SCTLR_EL1.UCI</tt>.
     *
     *  @sa arm64_cache_hints_t - the functor emitting it.
     */
    capability_arm64_dc_cvac_k = 1 << 16,

    /**
     *  @brief The kernel enabled user-mode Zicbom cache-block management - <tt>senvcfg.CBCFE</tt> -
     *      attested through @c hwprobe, the only sound signal, since a compile-time @c +zicbom
     *      proves nothing about the kernel.
     *
     *  The C ABI's cascade selects <tt>cbo.clean</tt> on this bit.
     *
     *  @sa riscv64_cbo_cache_hints_t - the functor that would emit it.
     */
    capability_riscv64_zicbom_k = 1 << 17,

    /**
     *  @brief @c CMPCCXADD, the conditional atomic add - CPUID leaf 7, subleaf 1, EAX bit 7, on
     *      Sierra Forest, Diamond Rapids and their successors: a bounded claim as one instruction
     *      instead of a compare-exchange loop.
     *  @sa x86_cmpccxadd_atomic_ref - the reference this admits.
     */
    capability_x86_cmpccxadd_k = 1 << 18,

    /**
     *  @brief RAO-INT @c aadd, @c aand, @c aor and @c axor - CPUID leaf 7, subleaf 1, EAX bit 3,
     *      on Grand Ridge: no-return atomics executed at the shared cache rather than pulling the
     *      line; weakly ordered, so relaxed only.
     *  @sa x86_raoint_atomic_ref, the admitted reference; extends @c capability_x86_cmpccxadd_k.
     */
    capability_x86_raoint_k = 1 << 19,

    /**
     *  @brief Armv8.1 @c FEAT_LSE: @c swp, @c cas, @c ldadd and the no-return @c st* forms - one
     *      instruction per read-modify-write instead of a load-exclusive loop. Read from
     *      <tt>ID_AA64ISAR0_EL1.Atomic</tt> on Linux and <tt>hw.optional.arm.FEAT_LSE</tt> on Apple.
     *  @sa arm64_lse_atomic_ref - the reference this admits.
     */
    capability_arm64_lse_k = 1 << 20,

    /**
     *  @brief Armv8.3 @c FEAT_LRCPC: @c ldapr, the RCpc acquiring load that needn't wait for the
     *      core's earlier release stores the way RCsc @c ldar may. Read from
     *      <tt>ID_AA64ISAR1_EL1.LRCPC</tt> on Linux and <tt>hw.optional.arm.FEAT_LRCPC</tt> on Apple.
     *  @sa arm64_rcpc_atomic_ref, the admitted reference; extends @c capability_arm64_lse_k.
     */
    capability_arm64_rcpc_k = 1 << 21,

    /**
     *  @brief @c Zacas: @c amocas, compare-and-swap as one instruction instead of an @c lr and
     *      @c sc loop, attested by the kernel's @c hwprobe.
     *  @sa riscv64_zacas_atomic_ref - the reference this admits.
     */
    capability_riscv64_zacas_k = 1 << 22,

    /**
     *  @brief The A extension: @c lr, @c sc and the @c amo* read-modify-writes, the RISC-V baseline
     *      every Linux ABI guarantees, so the detector sets it unconditionally.
     *  @sa riscv64_atomic_ref, the admitted reference; extended by @c capability_riscv64_zacas_k.
     */
    capability_riscv64_atomic_k = 1 << 23,

    /**
     *  @brief The AArch64 @c PRFM prefetch hints, base ISA that can never fault, so the detector
     *      reports them on every AArch64 core.
     *  @sa arm64_prefetch_cache_hints_t - the hints emitting it.
     */
    capability_arm64_prfm_k = 1 << 24,

    /**
     *  @brief The @c Zicbop prefetches, @c prefetch.r and @c prefetch.w, encoded as @c ORI hints
     *      every hart accepts, so the detector reports them on every RISC-V core.
     *  @sa riscv64_cache_hints_t - the hints emitting it.
     */
    capability_riscv64_zicbop_k = 1 << 25,

    /**
     *  @brief @c Zabha: the byte and halfword @c amo forms, and with @c Zacas the byte and halfword
     *      @c amocas, attested by the kernel's @c hwprobe.
     *  @sa riscv64_zabha_atomic_ref, the admitted reference; extends @c capability_riscv64_zacas_k.
     */
    capability_riscv64_zabha_k = 1 << 26,

    /**
     *  @brief The Power thread-priority hints, <tt>or 1,1,1</tt> then <tt>or 2,2,2</tt>: the spinning
     *      hardware thread drops to low priority for a beat and returns to medium, as Linux's
     *      @c cpu_relax does before ISA 3.1. Encoded as @c or no-ops, so every Power has it.
     *  @sa ppc64_yield_t - the waiter emitting it.
     */
    capability_ppc64_yield_k = 1 << 27,

    /**
     *  @brief ISA 3.1 @c pause_short, <tt>wait 2,0</tt>: a timed pause like x86 @c PAUSE, on POWER10
     *      and later, read from @c PPC_FEATURE2_ARCH_3_1 in the Linux @c AT_HWCAP2 word.
     *  @sa ppc64_pause_t - its waiter; @c capability_ppc64_yield_k - the spin it replaces.
     */
    capability_ppc64_pause_k = 1 << 28,

    /**
     *  @brief ISA 3.0 atomic memory operations, @c stwat and @c stdat: no-return add, bitwise and
     *      extremum updates executed at the memory controller rather than pulling the line, on
     *      POWER9 and later, read from @c PPC_FEATURE2_ARCH_3_00 in the Linux @c AT_HWCAP2 word.
     *  @sa ppc64_amo_atomic_ref - the reference this admits.
     */
    capability_ppc64_amo_k = 1 << 29,

    /**
     *  @brief Composite mask of every busy-wait waiter bit above, to enumerate the ones a machine
     *      offers in one intersection with <tt>runtime_capabilities()</tt>.
     *  @sa capability_name - which names single bits only, never this composite.
     */
    capability_any_yield_k = capability_x86_pause_k | capability_x86_tpause_k | capability_arm64_yield_k |
                             capability_arm64_wfet_k | capability_riscv64_pause_k | capability_riscv64_wrs_k |
                             capability_ppc64_yield_k | capability_ppc64_pause_k,

};

/**
 *  @brief Which of the three pool shapes an instance is, independent of the waiter it uses.
 *
 *  This is the shape discriminator, not a capability: @c capability_colocate_pools_on_domain_k says
 *  the colocated and distributed shapes were @b compiled, while this says which one a pool @b is.
 */
enum class pool_kind_t : unsigned int {

    /** No pool constructed - the shape is undecided until a spawn builds one. */
    unknown_k = 0,

    /** No domain awareness - one worker set over all cores, as if the machine were uniform. */
    flat_k,

    /** Pinned to a single compute domain, so its workers share a cache and a memory domain. */
    colocated_k,

    /** Spans every compute domain, replicating hot state per memory domain. */
    distributed_k,
};

constexpr capabilities_t operator|(capabilities_t a, capabilities_t b) {
    return static_cast<capabilities_t>(static_cast<unsigned int>(a) | static_cast<unsigned int>(b));
}

inline capabilities_t &operator|=(capabilities_t &a, capabilities_t b) noexcept { return a = a | b; }

/**
 *  @brief Lower-case name of one capability bit, or @c nullptr for composite and unknown ones.
 *  @note The one source of truth for capability names:
 *      the string builders and the C ABI both defer here.
 *  @sa capability_named, its inverse.
 */
constexpr char const *capability_name(capabilities_t const capability) noexcept {
    switch (capability) {
    case capability_x86_pause_k: return "x86_pause";
    case capability_x86_tpause_k: return "x86_tpause";
    case capability_arm64_yield_k: return "arm64_yield";
    case capability_arm64_wfet_k: return "arm64_wfet";
    case capability_riscv64_pause_k: return "riscv64_pause";
    case capability_riscv64_wrs_k: return "riscv64_wrs";
    case capability_x86_cldemote_k: return "x86_cldemote";
    case capability_arm64_dc_cvac_k: return "arm64_dc_cvac";
    case capability_riscv64_zicbom_k: return "riscv64_zicbom";
    case capability_x86_cmpccxadd_k: return "x86_cmpccxadd";
    case capability_x86_raoint_k: return "x86_raoint";
    case capability_arm64_lse_k: return "arm64_lse";
    case capability_arm64_rcpc_k: return "arm64_rcpc";
    case capability_riscv64_zacas_k: return "riscv64_zacas";
    case capability_riscv64_atomic_k: return "riscv64_atomic";
    case capability_arm64_prfm_k: return "arm64_prfm";
    case capability_riscv64_zicbop_k: return "riscv64_zicbop";
    case capability_riscv64_zabha_k: return "riscv64_zabha";
    case capability_ppc64_yield_k: return "ppc64_yield";
    case capability_ppc64_pause_k: return "ppc64_pause";
    case capability_ppc64_amo_k: return "ppc64_amo";
    case capability_os_threads_k: return "os_threads";
    case capability_topology_k: return "topology";
    case capability_place_threads_by_affinity_k: return "place_threads_by_affinity";
    case capability_place_threads_by_core_class_k: return "place_threads_by_core_class";
    case capability_reschedule_threads_by_class_k: return "reschedule_threads_by_class";
    case capability_place_memory_on_domain_k: return "place_memory_on_domain";
    case capability_place_huge_pages_on_domain_k: return "place_huge_pages_on_domain";
    case capability_huge_transparent_pages_k: return "huge_transparent_pages";
    case capability_colocate_pools_on_domain_k: return "colocate_pools_on_domain";
    default: return nullptr;
    }
}

/**
 *  @brief The single capability bit named @p name, or @c capabilities_unknown_k if none matches.
 *  @note The inverse of @c capability_name; it defers to that one table, so the two cannot drift.
 */
inline capabilities_t capability_named(char const *name) noexcept {
    if (name == nullptr) return capabilities_unknown_k;
    for (unsigned int bit_index = 0; bit_index < sizeof(capabilities_t) * 8; ++bit_index) {
        capabilities_t const candidate = static_cast<capabilities_t>(1u << bit_index);
        char const *const candidate_name = capability_name(candidate);
        if (candidate_name != nullptr && std::strcmp(candidate_name, name) == 0) return candidate;
    }
    return capabilities_unknown_k;
}

#pragma endregion Enumerations

#pragma region Numeric Helpers

/**
 *  @brief Defines variable alignment to avoid false sharing.
 *  @see https://en.cppreference.com/w/cpp/thread/hardware_destructive_interference_size
 *  @see https://docs.rs/crossbeam-utils/latest/crossbeam_utils/struct.CachePadded.html
 *
 *  The C++ STL way to do it is to use @c std::hardware_destructive_interference_size if available:
 *
 *  @code{.cpp}
 *  #if defined(__cpp_lib_hardware_interference_size)
 *  static constexpr std::size_t default_alignment_k = std::hardware_destructive_interference_size;
 *  #else
 *  static constexpr std::size_t default_alignment_k = alignof(std::max_align_t);
 *  #endif
 *  @endcode
 *
 *  That however results into all kinds of ABI warnings with GCC, and suboptimal alignment choice,
 *  unless you hard-code <tt>--param hardware_destructive_interference_size=64</tt> or disable the warning
 *  with @c -Wno-interference-size.
 *
 *  So the width is @c FORKUNION_DEFAULT_ALIGNMENT, picked from the target. Only @c alignas
 *  rests on this guess; a per-thread stride takes <tt>destructive_interference_bytes()</tt>, which
 *  asks the machine.
 */
inline constexpr std::size_t default_alignment_k = FORKUNION_DEFAULT_ALIGNMENT;
static_assert(default_alignment_k >= 8 && std::has_single_bit(default_alignment_k),
              "FORKUNION_DEFAULT_ALIGNMENT must be a power of two, no narrower than a pointer pair");

/**
 *  @brief Bytes occupied by @p count elements of @p element_bytes each.
 *  @return 0 where the product would wrap, which every caller already refuses alongside a
 *      zero-element request - so the guard and the arithmetic cannot drift apart.
 */
constexpr std::size_t bytes_for_elements(std::size_t count, std::size_t element_bytes) noexcept {
    if (element_bytes != 0 && count > (std::numeric_limits<std::size_t>::max)() / element_bytes) return 0;
    return count * element_bytes;
}

/**
 *  @brief Byte-wise @c memcpy of @p from into @p to, written as an explicit loop.
 *
 *  Not @c std::memcpy: the wait monitors that call this - @c arm64_wfet_t and @c riscv64_wrs_t -
 *  are pinned to a narrower <tt>target(...)</tt> than @c -march=native, where the fortified
 *  @c always_inline @c memcpy cannot inline - "target specific option mismatch". Reading and
 *  writing through <tt>unsigned char</tt> keeps it well-defined.
 */
template <typename value_type_>
inline void copy_bytes(value_type_ const *from, value_type_ *to) noexcept {
    unsigned char const *from_bytes = reinterpret_cast<unsigned char const *>(from);
    unsigned char *to_bytes = reinterpret_cast<unsigned char *>(to);
    for (std::size_t byte_index = 0; byte_index < sizeof(value_type_); ++byte_index)
        to_bytes[byte_index] = from_bytes[byte_index];
}

/** The smaller of @p first and @p second, without <tt>\<algorithm\></tt> or the <tt>windows.h</tt> @c min
 *  macro. */
template <typename value_type_>
constexpr value_type_ min_of(value_type_ first, value_type_ second) noexcept {
    return second < first ? second : first;
}

/** The larger of @p first and @p second, the @c max twin of @ref min_of. */
template <typename value_type_>
constexpr value_type_ max_of(value_type_ first, value_type_ second) noexcept {
    return first < second ? second : first;
}

/**
 *  @brief Ceiling of @p value divided by @p divisor - how many buckets of that size a value needs.
 *  @note @p divisor must be non-zero; overflow of @p value near the type maximum is not guarded.
 */
constexpr std::size_t div_ceil(std::size_t value, std::size_t divisor) noexcept {
    return (value + divisor - 1) / divisor;
}

/**
 *  @brief Smallest multiple of @p multiple that is not less than @p value.
 *  @note @p multiple must be non-zero; overflow of @p value near the type maximum is not guarded.
 */
constexpr std::size_t round_up_to_multiple(std::size_t value, std::size_t multiple) noexcept {
    return div_ceil(value, multiple) * multiple;
}

/** Smallest power of two that is not less than @p value; one for zero. */
constexpr std::size_t round_up_to_pow2(std::size_t value) noexcept {
    std::size_t power = 1;
    while (power < value) power <<= 1;
    return power;
}

/**
 *  @brief The SplitMix64 avalanche - a well-mixed pure function of the @p counter.
 *
 *  A counter-based generator instead of a stateful one: every draw is independent, so parallel
 *  consumers need no shared state, and a sequence is reproducible from indices alone. The same
 *  constants drive the benchmark generators in @c bench/, ported bit-identically to Rust and Zig.
 */
constexpr std::uint64_t split_mix(std::uint64_t const counter) noexcept {
    std::uint64_t x = (counter + 1) * 0x9E37'79B9'7F4A'7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58'476D'1CE4'E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D0'49BB'1331'11EBull;
    return x ^ (x >> 31);
}

template <typename value_type_, typename comparator_type_ = std::less<value_type_>>
void bubble_sort(std::span<value_type_> values, comparator_type_ comp = {}) noexcept {
    if (values.size() < 2) return; // ? Already sorted; also guards the `size - 1` unsigned underflow
    for (std::size_t i = 0; i < values.size() - 1; ++i)
        for (std::size_t j = 0; j < values.size() - i - 1; ++j)
            if (comp(values[j + 1], values[j])) std::swap(values[j], values[j + 1]);
}

/**
 *  @brief Dense-ranks @p count items by an ascending integer key, writing each item's 0-based rank.
 *  @return The number of distinct keys, at least 1 when <tt>count > 0</tt>.
 *
 *  <tt>key(index)</tt> must read a @b stable source and <tt>assign(index, rank)</tt> write a @b different field,
 *  so ranking in place never corrupts a not-yet-ranked item whose key repeats. Used to turn raw CPU
 *  capacities into compute levels and raw memory tiers into memory levels.
 */
template <typename key_type_, typename assign_type_>
std::size_t dense_rank(std::size_t count, key_type_ const &key, assign_type_ const &assign) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        std::size_t rank = 0;
        for (std::size_t j = 0; j < count; ++j)
            if (key(j) < key(i)) {
                bool counted = false;
                for (std::size_t k = 0; k < j; ++k)
                    if (key(k) == key(j)) counted = true;
                if (!counted) rank += 1;
            }
        assign(i, rank);
    }
    std::size_t distinct = 0;
    for (std::size_t i = 0; i < count; ++i) {
        bool seen = false;
        for (std::size_t j = 0; j < i; ++j)
            if (key(j) == key(i)) seen = true;
        if (!seen) distinct += 1;
    }
    return distinct ? distinct : 1;
}

#pragma endregion Numeric Helpers

#pragma region Pool Vocabulary

/**
 *  @brief One thread, situated in one compute domain - the "where I am" every callback receives.
 *
 *  Every dispatch hands its callback two things: the work, and this. A callback that only needs the
 *  thread can take the implicit conversion to a bare index; one placing memory reads
 *  @c compute_domain to find the node it runs on.
 */
template <typename index_type_ = std::size_t>
struct thread_in_domain {

    /** The integer type both indices are counted in. */
    using index_t = index_type_;

    /** Core index, or thread ID, in [0, threads_count). */
    using thread_index_t = index_t;

    /** NUMA-specific, QoS-specific compute domain ID. */
    using compute_domain_index_t = index_t;

    /** The thread or core index, in [0, threads_count). */
    thread_index_t thread {0};

    /** The compute domain the thread is pinned to, in [0, compute_domains_count). */
    compute_domain_index_t compute_domain {0};

    constexpr thread_in_domain() noexcept = default;
    constexpr thread_in_domain(thread_in_domain &&) noexcept = default;
    constexpr thread_in_domain(thread_in_domain const &) noexcept = default;
    constexpr thread_in_domain &operator=(thread_in_domain const &) noexcept = default;
    constexpr thread_in_domain &operator=(thread_in_domain &&) noexcept = default;

    thread_in_domain(thread_index_t thread_index, compute_domain_index_t compute_domain_index = 0) noexcept
        : thread(thread_index), compute_domain(compute_domain_index) {}

    inline operator thread_index_t() const noexcept { return thread; }
};

/** Default locator type with @c std::size_t indices. */
using thread_in_domain_t = thread_in_domain<>;

/**
 *  @brief Back-ports the C++ 23 @c std::allocation_result. Unlike STL, also contains the page size.
 *  @see https://en.cppreference.com/w/cpp/memory/allocator/allocate_at_least
 */
template <typename pointer_type_ = char, typename size_type_ = std::size_t>
struct allocation_result {
    using pointer_type = pointer_type_;
    using size_type = size_type_;

    /** Pointer to the allocated memory, or nullptr if allocation failed. */
    pointer_type ptr {nullptr};

    /** Number of elements allocated, or 0 if allocation failed. */
    size_type count {0};

    /** Total volume of memory allocated, in bytes. */
    size_type bytes {0};

    /** Number of memory pages allocated. */
    size_type pages {0};

    constexpr allocation_result() noexcept = default;
    constexpr allocation_result(pointer_type ptr_address, size_type count_index, size_type bytes_index,
                                size_type pages_index) noexcept
        : ptr(ptr_address), count(count_index), bytes(bytes_index), pages(pages_index) {}

    explicit constexpr operator bool() const noexcept { return ptr != nullptr && count > 0; }

    size_type bytes_per_page() const noexcept { return bytes / pages; }

    /**
     *  @brief The standard gives @c std::allocation_result 2 template arguments, pointer and size
     *      type. Clang until version 19 disagrees and fails to compile, so we use some ugly SFINAE
     *      to detect which form is available.
     *
     *  @c _LIBCPP_VERSION is encoded as MAJOR × 10000 + MINOR × 100 + PATCH.
     *
     *  @see https://github.com/llvm/llvm-project/blob/main/libcxx/include/__config
     */
#if defined(__cpp_lib_allocate_at_least)
#if defined(_LIBCPP_VERSION) && _LIBCPP_VERSION < 190000
    operator std::allocation_result<pointer_type>() const noexcept {
        return std::allocation_result<pointer_type> {ptr, static_cast<std::size_t>(count)};
    }
#else
    operator std::allocation_result<pointer_type, size_type>() const noexcept {
        return std::allocation_result<pointer_type, size_type>(ptr, count);
    }
#endif
#endif
};

/**
 *  @brief Result of a @b symmetric allocation, one mapping with equal-stride slices per domain.
 *  @tparam value_type_ The element type; the base pointer is <tt>value_type_ *</tt>.
 *
 *  Slice @b d begins at the byte address <tt>ptr + d * stride_bytes</tt> - see @c slice - and holds
 *  @c count elements. Every slice is a uniform distance @c stride_bytes apart - the CPU analog of a
 *  GPU symmetric heap. The stride is in bytes, not elements, because it is page-aligned and a page
 *  rarely divides <tt>sizeof(value_type)</tt>.
 */
template <typename value_type_, typename size_type_ = std::size_t>
struct symmetric_allocation_result {
    using value_type = value_type_;
    using pointer_type = value_type_ *;
    using size_type = size_type_;

    /** Base of the mapping, or nullptr on failure. */
    pointer_type ptr {nullptr};

    /** Usable elements per domain slice - what was requested. */
    size_type count {0};

    /** Page-aligned @b byte distance between consecutive slice bases;
     *  <tt>>= count * sizeof(value_type)</tt>. */
    size_type stride_bytes {0};

    /** Number of domain slices. */
    size_type domains {0};

    /** Total mapped volume in bytes - <tt>domains * stride_bytes</tt>. */
    size_type bytes {0};

    /** Number of memory pages mapped across all slices. */
    size_type pages {0};

    explicit constexpr operator bool() const noexcept { return ptr != nullptr && count > 0; }
    size_type bytes_per_page() const noexcept { return pages ? bytes / pages : 0; }

    /** Base of slice on memory domain @p domain_index, at <tt>ptr + domain_index * stride_bytes</tt>. */
    pointer_type slice(size_type domain_index) const noexcept {
        return reinterpret_cast<pointer_type>(reinterpret_cast<char *>(ptr) + domain_index * stride_bytes);
    }
};

/**
 *  @brief Detects allocators whose @b sized @c allocate_at_least reports @c bytes and @c pages.
 *
 *  Deliberately keys on the @c bytes member rather than on the function name. C++ 23 gave
 *  @c std::allocator an @c allocate_at_least of its own, but its @c std::allocation_result carries
 *  only @c ptr and @c count, so a probe on the name alone would match it and then fail to compile
 *  on the absent @c bytes member.
 */
template <typename allocator_type_>
concept a_page_reporting_allocator =
    requires(allocator_type_ &allocator) { allocator.allocate_at_least(std::size_t {}).bytes; };

#pragma endregion Pool Vocabulary

#pragma region Containers

/**
 *  @brief A fixed-capacity array with inline storage, so it never allocates.
 *  @sa dynamic_array when the count is only known at runtime.
 *
 *  Sized for the small, bounded lists a machine hands us - the huge page sizes of a NUMA node, the
 *  processor groups of a Windows box. Refuses to grow past @c capacity_k rather than truncating in
 *  silence, because a list quietly cut short is a topology quietly misreported.
 */
template <typename value_type_, std::size_t capacity_>
class limited_array {
    static_assert(std::is_nothrow_default_constructible_v<value_type_>,
                  "limited_array requires noexcept-default-constructible values");

    using value_t = value_type_;

    /** Inline storage for up to @c capacity_ values. */
    std::array<value_t, capacity_> values_ {};

    /** Number of values currently stored, in [0, capacity_]. */
    std::size_t size_ {0};

  public:
    static constexpr std::size_t capacity_k = capacity_;

    constexpr limited_array() noexcept = default;

    /**
     *  @par Statuses:
     *  - @c capacity_exhausted_k Already at the fixed ceiling; the value is not stored.
     */
    status_t push_back(value_t const &value) noexcept {
        if (size_ == capacity_k) return status_t::capacity_exhausted_k;
        values_[size_++] = value;
        return status_t::success_k;
    }

    void clear() noexcept { size_ = 0; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    bool full() const noexcept { return size_ == capacity_k; }

    value_t &operator[](std::size_t i) noexcept { return values_[i]; }
    value_t const &operator[](std::size_t i) const noexcept { return values_[i]; }
    value_t *begin() noexcept { return values_.data(); }
    value_t *end() noexcept { return values_.data() + size_; }
    value_t const *begin() const noexcept { return values_.data(); }
    value_t const *end() const noexcept { return values_.data() + size_; }
    value_t *data() noexcept { return values_.data(); }
    value_t const *data() const noexcept { return values_.data(); }
};

/**
 *  @brief An owning, allocator-aware array whose size is fixed once, at @c resize.
 *  @sa limited_array for bounded counts, @c dynamic_padded_array when elements want their own line.
 */
template <typename value_type_, typename allocator_type_ = std::allocator<value_type_>>
class dynamic_array {
    static_assert(std::is_nothrow_default_constructible_v<value_type_>,
                  "dynamic_array requires noexcept-default-constructible values");
    static_assert(std::is_nothrow_destructible_v<value_type_>, "dynamic_array requires noexcept-destructible values");

    using value_t = value_type_;
    using allocator_t = typename std::allocator_traits<allocator_type_>::template rebind_alloc<value_t>;

    /** Allocator used to acquire and release the heap block. */
    [[no_unique_address]] allocator_t allocator_ {};

    /** Pointer to the heap block, or nullptr when empty. */
    value_t *data_ {nullptr};

    /** Number of live elements. */
    std::size_t size_ {0};

    /** Allocated element slots; <tt>>= size_</tt>, doubled by @c push_back when full. */
    std::size_t capacity_ {0};

    void destroy_all() noexcept {
        if constexpr (!std::is_trivially_destructible_v<value_t>)
            for (std::size_t i = 0; i < size_; ++i) data_[i].~value_t();
    }

  public:
    using value_type = value_t;

    constexpr dynamic_array() noexcept = default;
    explicit dynamic_array(allocator_type_ const &allocator) noexcept : allocator_(allocator) {}

    dynamic_array(dynamic_array &&other) noexcept
        : allocator_(std::move(other.allocator_)), data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0)), capacity_(std::exchange(other.capacity_, 0)) {}

    dynamic_array &operator=(dynamic_array &&other) noexcept {
        if (this != &other) {
            reset();
            allocator_ = std::move(other.allocator_);
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
            capacity_ = std::exchange(other.capacity_, 0);
        }
        return *this;
    }

    dynamic_array(dynamic_array const &) = delete;
    dynamic_array &operator=(dynamic_array const &) = delete;
    ~dynamic_array() noexcept { reset(); }

    void reset() noexcept {
        if (data_) {
            destroy_all();
            allocator_.deallocate(data_, capacity_);
            data_ = nullptr;
        }
        size_ = 0;
        capacity_ = 0;
    }

    /**
     *  @brief Reallocates to @p new_size value-initialized elements, discarding any prior contents.
     *  @return false on allocation failure, leaving the array empty rather than half-built.
     */
    status_t resize(std::size_t const new_size) noexcept {
        reset();
        if (new_size == 0) return status_t::success_k;
        value_t *fresh = allocator_.allocate(new_size);
        if (!fresh) return status_t::bad_alloc_k;
        // Value-initialization of a trivial type is a zero-fill; say so, rather than trusting the
        // optimizer to turn a placement-new loop back into one.
        if constexpr (std::is_trivially_default_constructible_v<value_t>)
            std::memset(fresh, 0, new_size * sizeof(value_t));
        else
            for (std::size_t i = 0; i < new_size; ++i) ::new (static_cast<void *>(fresh + i)) value_t();
        data_ = fresh;
        size_ = new_size;
        capacity_ = new_size;
        return status_t::success_k;
    }

    /**
     *  @brief Like @c resize, but skips the zero-fill so the caller controls the first touch.
     *  @note Trivial value types only - nothing is constructed, so every element must be written
     *      before it is read.
     *  @sa sharded_array::resize_uninitialized, the same contract.
     */
    status_t resize_uninitialized(std::size_t const new_size) noexcept {
        static_assert(std::is_trivially_default_constructible_v<value_t> && std::is_trivially_destructible_v<value_t>,
                      "Uninitialized storage is only safe for trivial value types");
        reset();
        if (new_size == 0) return status_t::success_k;
        value_t *fresh = allocator_.allocate(new_size);
        if (!fresh) return status_t::bad_alloc_k;
        data_ = fresh;
        size_ = new_size;
        capacity_ = new_size;
        return status_t::success_k;
    }

    /** Grows capacity to at least @p new_capacity, preserving the live elements. */
    status_t reserve(std::size_t const new_capacity) noexcept {
        static_assert(std::is_trivially_copyable_v<value_t> || std::is_nothrow_move_constructible_v<value_t>,
                      "reserve moves elements; the value type must be trivially copyable or nothrow-movable");
        if (new_capacity <= capacity_) return status_t::success_k;
        value_t *fresh = allocator_.allocate(new_capacity);
        if (!fresh) return status_t::bad_alloc_k; // ! Allocation failed; the array is untouched
        if (size_ != 0) {
            if constexpr (std::is_trivially_copyable_v<value_t>) { std::memcpy(fresh, data_, size_ * sizeof(value_t)); }
            else
                for (std::size_t i = 0; i < size_; ++i) {
                    ::new (static_cast<void *>(fresh + i)) value_t(std::move(data_[i]));
                    data_[i].~value_t();
                }
        }
        if (data_) allocator_.deallocate(data_, capacity_);
        data_ = fresh;
        capacity_ = new_capacity;
        return status_t::success_k;
    }

    /** Appends @p value, doubling capacity when full. */
    status_t push_back(value_t const &value) noexcept {
        static_assert(std::is_nothrow_copy_constructible_v<value_t>,
                      "push_back copies the value; the value type must be nothrow-copy-constructible");
        if (size_ == capacity_) {
            if (capacity_ > (std::numeric_limits<std::size_t>::max)() / 2) return status_t::invalid_argument_k;
            if (status_t const grown = reserve(capacity_ ? capacity_ * 2 : 4); failed(grown)) return grown;
        }
        ::new (static_cast<void *>(data_ + size_)) value_t(value);
        ++size_;
        return status_t::success_k;
    }

    std::size_t capacity() const noexcept { return capacity_; }

    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    value_t *data() noexcept { return data_; }
    value_t const *data() const noexcept { return data_; }
    value_t &operator[](std::size_t i) noexcept { return data_[i]; }
    value_t const &operator[](std::size_t i) const noexcept { return data_[i]; }
    value_t *begin() noexcept { return data_; }
    value_t *end() noexcept { return data_ + size_; }
    value_t const *begin() const noexcept { return data_; }
    value_t const *end() const noexcept { return data_ + size_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }
};

/**
 *  @brief A @c dynamic_array with elements at a caller-chosen stride, each on its own cache line.
 *  @sa dynamic_array for the packed counterpart at natural alignment.
 *
 *  Move-only and owning like <tt>std::unique_ptr<T[]></tt>, but it spaces objects by <tt>stride()</tt> bytes
 *  rather than <tt>sizeof(T)</tt> and honours over-alignment, so an <tt>alignas(128)</tt> pool cell never
 *  false-shares and never lands in under-aligned storage. It also accepts an @c allocate_at_least
 *  allocator, the way the NUMA backends hand back more bytes than asked.
 */
template <typename object_type_, typename allocator_type_>
class dynamic_padded_array {

    using object_t = object_type_;
    static_assert(std::is_nothrow_default_constructible_v<object_t>,
                  "dynamic_padded_array requires noexcept-default-constructible object type");

    using allocator_t = allocator_type_;
    using allocator_traits_t = std::allocator_traits<allocator_t>;
    using raw_allocator_t = typename allocator_traits_t::template rebind_alloc<char>;

    /** Aligned base the objects live at. */
    char *raw_ {nullptr};

    /** What the allocator actually handed us, and what we must give back. */
    char *raw_owned_ {nullptr};

    /** Number of objects currently held. */
    std::size_t objects_count_ {0};

    /** Stride between consecutive objects, in bytes; at least the size of @p object_t. */
    std::size_t bytes_per_object_ {sizeof(object_t)};

    /** Total bytes owned, and what we must free. */
    std::size_t bytes_total_ {0};

    /** Raw byte allocator that backs the buffer. */
    [[no_unique_address]] raw_allocator_t allocator_ {};

    object_t *ptr(std::size_t i) noexcept { return reinterpret_cast<object_t *>(raw_ + i * bytes_per_object_); }
    object_t const *ptr(std::size_t i) const noexcept {
        return reinterpret_cast<object_t const *>(raw_ + i * bytes_per_object_);
    }

    void destroy_all() noexcept {
        if constexpr (!std::is_trivially_destructible_v<object_t>)
            for (std::size_t i = 0; i < objects_count_; ++i) ptr(i)->~object_t();
    }

    void deallocate() noexcept {
        if (raw_owned_) {
            allocator_.deallocate(raw_owned_, bytes_total_);
            raw_owned_ = nullptr;
            raw_ = nullptr;
        }
        objects_count_ = bytes_total_ = 0;
    }

  public:
    dynamic_padded_array() noexcept = default;

    explicit dynamic_padded_array(allocator_t const &alloc, std::size_t bytes_per_object = sizeof(object_t)) noexcept
        : bytes_per_object_(bytes_per_object), allocator_(alloc) {
        assert(bytes_per_object >= sizeof(object_t) && bytes_per_object % alignof(object_t) == 0 &&
               "Every object needs a whole slot at its own alignment");
    }

    dynamic_padded_array(dynamic_padded_array &&o) noexcept
        : raw_(std::exchange(o.raw_, nullptr)), raw_owned_(std::exchange(o.raw_owned_, nullptr)),
          objects_count_(std::exchange(o.objects_count_, 0)), bytes_per_object_(o.bytes_per_object_),
          bytes_total_(std::exchange(o.bytes_total_, 0)), allocator_(std::move(o.allocator_)) {}

    dynamic_padded_array &operator=(dynamic_padded_array &&o) noexcept {
        if (this != &o) {
            destroy_all();
            deallocate();
            raw_ = std::exchange(o.raw_, nullptr);
            raw_owned_ = std::exchange(o.raw_owned_, nullptr);
            objects_count_ = std::exchange(o.objects_count_, 0);
            bytes_per_object_ = o.bytes_per_object_;
            bytes_total_ = std::exchange(o.bytes_total_, 0);
            allocator_ = std::move(o.allocator_);
        }
        return *this;
    }

    dynamic_padded_array(dynamic_padded_array const &) = delete;
    dynamic_padded_array &operator=(dynamic_padded_array const &) = delete;

    ~dynamic_padded_array() noexcept {
        destroy_all();
        deallocate();
    }

    status_t resize(std::size_t new_objects_count) noexcept {
        destroy_all();
        deallocate();

        if (new_objects_count == 0) return status_t::success_k;

        // An `alignas(128)` object placement-newed into 16-byte-aligned storage is undefined, and
        // it is exactly what happens when the object is a sub-pool and the allocator is
        // `std::allocator`. `linux_numa_allocator` hands back page-aligned memory and hides the
        // bug; Apple's does not.
        constexpr std::size_t object_alignment_k = alignof(object_t);
        constexpr bool over_aligned_k = object_alignment_k > alignof(std::max_align_t);
        std::size_t const slack = over_aligned_k ? object_alignment_k - 1 : 0;
        std::size_t const payload = bytes_for_elements(new_objects_count, bytes_per_object_);
        if (payload == 0 || payload + slack < payload) return status_t::bad_alloc_k;
        std::size_t const total = payload + slack;

        // NUMA-aware allocators can hand back more than we asked for, and tell us how much. Plain
        // `std::allocator` cannot, so take exactly `total` and remember that as the size to free.
        char *raw = nullptr;
        std::size_t bytes = 0;
        if constexpr (a_page_reporting_allocator<raw_allocator_t>) {
            auto new_result = allocator_.allocate_at_least(total);
            if (!new_result) return status_t::bad_alloc_k;
            raw = new_result.ptr;
            bytes = new_result.bytes;
        }
        else {
            raw = allocator_.allocate(total);
            if (!raw) return status_t::bad_alloc_k;
            bytes = total;
        }

        raw_owned_ = raw;
        if constexpr (over_aligned_k) {
            auto const address = reinterpret_cast<std::uintptr_t>(raw);
            auto const aligned = (address + object_alignment_k - 1) & ~(object_alignment_k - 1);
            raw = reinterpret_cast<char *>(aligned);
        }
        raw_ = raw;
        objects_count_ = new_objects_count;
        bytes_total_ = bytes;

        for (std::size_t i = 0; i < objects_count_; ++i) ::new (static_cast<void *>(ptr(i))) object_t();

        return status_t::success_k;
    }

    object_t &operator[](std::size_t i) noexcept { return *ptr(i); }
    object_t const &operator[](std::size_t i) const noexcept { return *ptr(i); }
    object_t *data() noexcept { return ptr(0); }
    object_t const *data() const noexcept { return ptr(0); }
    std::size_t size() const noexcept { return objects_count_; }
    std::size_t stride() const noexcept { return bytes_per_object_; }
    void set_stride(std::size_t b) noexcept {
        assert(objects_count_ == 0 && "Restriding live objects would move them under their owners");
        assert((!b || (b >= sizeof(object_t) && b % alignof(object_t) == 0)) && "Every object needs a whole slot");
        bytes_per_object_ = b ? b : sizeof(object_t);
    }
    explicit operator bool() const noexcept { return raw_ != nullptr && objects_count_ > 0; }
};

#pragma endregion Containers

#pragma region Wait Policies

/** Placeholder type for Parallel Algorithms. */
struct dummy_lambda_t {};

/**
 *  @brief Compile-time tag: a monitored wait bounded by a timeout, so it re-checks on its own.
 *  @sa wait_uncapped_t
 *
 *  For a loop guarding more than one word: the monitor arms a single line, so a store to another
 *  word goes unseen and the cap bounds how late it is noticed. Selects the timed instruction -
 *  @c WFET, <tt>WRS.STO</tt>. A spin waiter ignores the tag.
 */
struct wait_capped_t {};

/**
 *  @brief Compile-time tag: a monitored wait with no timeout, woken only by the store it watches.
 *  @sa wait_capped_t
 *
 *  For a loop guarding a single word: the monitor covers every wake source, so a timeout would only
 *  wake the core to learn nothing and waste power.
 *  Selects the untimed instruction - @c WFE, <tt>WRS.NTO</tt>.
 */
struct wait_uncapped_t {};

/** The canonical @c wait_capped_t value to pass as a wait tag. */
inline constexpr wait_capped_t wait_capped_k {};

/** The canonical @c wait_uncapped_t value to pass as a wait tag. */
inline constexpr wait_uncapped_t wait_uncapped_k {};

/** Whether this platform can block a thread on a word; @c sleep falls back to @c nap otherwise. */
inline constexpr bool os_waits_on_words_k =
    FORKUNION_WITH_OS_THREADS && (FORKUNION_OS_LINUX_ || FORKUNION_HAS_APPLE_OS_SYNC_ || FORKUNION_OS_WINDOWS_ ||
                                  FORKUNION_OS_FREEBSD_ || FORKUNION_TARGET_WASM_WAIT);

/**
 *  @brief Blocks the calling thread in the kernel while @p word holds @p observed.
 *  @param[in] word The 32-bit word to wait on.
 *  @param[in] observed The value last read, so a change before the wait arms ends it at once.
 *  @param[in] wake_up_periodicity_micros Longest wait in microseconds, or 0 to wait for the wake.
 *  @note May return early, so callers loop on their own condition.
 *  @sa os_wake_all_on_word
 */
template <typename word_type_>
inline void os_wait_on_word([[maybe_unused]] word_type_ const *word, [[maybe_unused]] word_type_ observed,
                            [[maybe_unused]] std::size_t const wake_up_periodicity_micros) noexcept {
    static_assert(sizeof(word_type_) == 4, "Kernel waits watch one 32-bit word");
#if !FORKUNION_WITH_OS_THREADS
#elif FORKUNION_OS_LINUX_
    constexpr int futex_wait_private_k = 128; // ? `FUTEX_WAIT_PRIVATE`, syscall ABI that needs no header
    // ? Two `long`s, not `timespec`: that is `SYS_futex`'s ABI even where `time_t` grew to 64 bits.
    struct {
        long seconds, nanoseconds;
    } const period {static_cast<long>(wake_up_periodicity_micros / 1'000'000),
                    static_cast<long>(wake_up_periodicity_micros % 1'000'000 * 1000)};
    ::syscall(SYS_futex, word, futex_wait_private_k, std::bit_cast<std::uint32_t>(observed),
              wake_up_periodicity_micros ? &period : nullptr, nullptr, 0);
#elif FORKUNION_OS_WINDOWS_
    ::WaitOnAddress(const_cast<word_type_ *>(word), &observed, sizeof(word_type_),
                    wake_up_periodicity_micros ? static_cast<DWORD>(min_of(div_ceil(wake_up_periodicity_micros, 1000),
                                                                           std::size_t {INFINITE - 1}))
                                               : INFINITE);
#elif FORKUNION_OS_FREEBSD_
    struct timespec period {static_cast<std::time_t>(wake_up_periodicity_micros / 1'000'000),
                            static_cast<long>(wake_up_periodicity_micros % 1'000'000 * 1000)};
    ::_umtx_op(const_cast<word_type_ *>(word), UMTX_OP_WAIT_UINT_PRIVATE, std::bit_cast<std::uint32_t>(observed),
               nullptr, wake_up_periodicity_micros ? &period : nullptr);
#elif FORKUNION_HAS_APPLE_OS_SYNC_
    if (__builtin_available(macOS 14.4, iOS 17.4, tvOS 17.4, watchOS 10.4, *)) {
        void *address = const_cast<word_type_ *>(word);
        std::uint64_t const value = std::bit_cast<std::uint32_t>(observed);
        if (wake_up_periodicity_micros)
            ::os_sync_wait_on_address_with_timeout(address, value, sizeof(word_type_), OS_SYNC_WAIT_ON_ADDRESS_NONE,
                                                   OS_CLOCK_MACH_ABSOLUTE_TIME,
                                                   static_cast<std::uint64_t>(wake_up_periodicity_micros) * 1000);
        else ::os_sync_wait_on_address(address, value, sizeof(word_type_), OS_SYNC_WAIT_ON_ADDRESS_NONE);
        return;
    }
    // ? Older kernels cannot be woken, so nap at most a millisecond; the caller re-reads the word.
    constexpr std::size_t nap_cap_micros_k = 1000;
    ::usleep(static_cast<useconds_t>(wake_up_periodicity_micros ? min_of(wake_up_periodicity_micros, nap_cap_micros_k)
                                                                : nap_cap_micros_k));
#elif FORKUNION_TARGET_WASM_WAIT
    __builtin_wasm_memory_atomic_wait32(
        reinterpret_cast<int *>(const_cast<word_type_ *>(word)), std::bit_cast<int>(observed),
        wake_up_periodicity_micros ? static_cast<long long>(wake_up_periodicity_micros) * 1000 : -1);
#endif
}

/**
 *  @brief Wakes every thread blocked on @p word by @c os_wait_on_word.
 *  @param[in] word The 32-bit word they wait on.
 */
template <typename word_type_>
inline void os_wake_all_on_word([[maybe_unused]] word_type_ const *word) noexcept {
#if !FORKUNION_WITH_OS_THREADS
#elif FORKUNION_OS_LINUX_
    constexpr int futex_wake_private_k = 129; // ? `FUTEX_WAKE_PRIVATE`, syscall ABI that needs no header
    ::syscall(SYS_futex, word, futex_wake_private_k, (std::numeric_limits<int>::max)(), nullptr, nullptr, 0);
#elif FORKUNION_OS_WINDOWS_
    ::WakeByAddressAll(const_cast<word_type_ *>(word));
#elif FORKUNION_OS_FREEBSD_
    ::_umtx_op(const_cast<word_type_ *>(word), UMTX_OP_WAKE_PRIVATE, (std::numeric_limits<int>::max)(), nullptr,
               nullptr);
#elif FORKUNION_HAS_APPLE_OS_SYNC_
    if (__builtin_available(macOS 14.4, iOS 17.4, tvOS 17.4, watchOS 10.4, *))
        ::os_sync_wake_by_address_all(const_cast<word_type_ *>(word), sizeof(word_type_), OS_SYNC_WAKE_BY_ADDRESS_NONE);
#elif FORKUNION_TARGET_WASM_WAIT
    __builtin_wasm_memory_atomic_notify(reinterpret_cast<int *>(const_cast<word_type_ *>(word)),
                                        (std::numeric_limits<unsigned>::max)());
#endif
}

/**
 *  @brief The portable busy-wait: hands the core back to the scheduler.
 *      Works everywhere, cheap nowhere.
 *
 *  A spin waiter ignores the watched word - the caller's loop already re-checks its own condition,
 *  so this only needs to emit one backoff hint per turn. The monitored waiters - @c arm64_wfet_t,
 *  @c x86_tpause_t, and @c riscv64_wrs_t - use the word to sleep the core until that line changes.
 */
struct standard_yield_t {
    static constexpr capabilities_t capability_k = capabilities_unknown_k;

    /** Any waited word - a @c std::atomic object or a bare address - the yield watches nothing. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_,
              typename bound_type_ = wait_capped_t>
    inline void operator()(watched_type_ const &, value_type_, thread_index_type_, bound_type_ = {}) const noexcept {
        std::this_thread::yield();
    }

    /** One hint while @p watched reads @p observed. Returns at once, so the caller loops on its own
     *  condition. */
    template <typename watched_type_, typename value_type_>
    inline void wait_until_changed(watched_type_ const &watched, value_type_ const observed) const noexcept {
        (*this)(watched, observed, std::size_t {0}, wait_uncapped_k);
    }

    /** Wakes nobody: no waiter sleeps on the word. */
    template <typename watched_type_>
    inline void notify_waiters(watched_type_ const &) const noexcept {}
};

/**
 *  @brief Whether @p yield_type_ is a valid waiter, callable as:
 *      <tt>yield(watched, observed, thread_index)</tt>.
 *
 *  Every waiter takes the atomic being watched, the value last seen, and the calling thread's
 *  index. A spin functor ignores the first two; a monitored functor arms a hardware address monitor
 *  on the watched line and sleeps the core until it changes. The thread index is carried for a
 *  future adaptive backoff, and dropped by every waiter today.
 */
template <typename yield_type_, typename value_type_, typename thread_index_type_>
struct is_wait_functor {
    static constexpr bool value =
        std::is_nothrow_invocable_v<yield_type_ &, std::atomic<value_type_> const &, value_type_, thread_index_type_>;
};

/** Tag for pushing a just-written line away, toward the LLC or the coherency point. */
struct demote_line_t {};

/** Tag for pulling a line toward this core with write intent, ahead of an atomic claim. */
struct promote_line_t {};

/** Tag for pulling a line into this core's L2 with read intent, a few loads ahead of its use. */
struct prefetch_line_t {};

/** Canonical @c demote_line_t value, mirroring the @c wait_capped_k tag convention. */
inline constexpr demote_line_t demote_line_k {};

/** Canonical @c promote_line_t value, mirroring the @c wait_uncapped_k tag convention. */
inline constexpr promote_line_t promote_line_k {};

/** Canonical @c prefetch_line_t value, beside @c demote_line_k and @c promote_line_k. */
inline constexpr prefetch_line_t prefetch_line_k {};

/**
 *  @brief The do-nothing cache-hints policy - the default, and the fallback for every ISA gap.
 *  @sa preferred_cache_hints_t in <tt>capabilities.hpp</tt>, which picks the per-ISA emitters where
 *      @c FORKUNION_WITH_DEMOTE_CACHE_LINES and @c FORKUNION_WITH_PROMOTE_CACHE_LINES hold.
 */
struct standard_cache_hints_t {
    static constexpr capabilities_t capability_k = capabilities_unknown_k;
    inline void operator()(void const *, demote_line_t) const noexcept {}
    inline void operator()(void const *, promote_line_t) const noexcept {}
    inline void operator()(void const *, prefetch_line_t) const noexcept {}
};

/**
 *  @brief Whether @p hints_type_ is a valid cache-hints policy: callable with every line tag.
 *
 *  Every policy takes the address of the line being handed away, claimed or read next, plus a tag
 *  choosing the direction. A policy for an ISA with no matching instruction implements the overload
 *  as a no-op, so callers never branch - the emptiness compiles away.
 */
template <typename hints_type_>
struct is_cache_hints_functor {
    static constexpr bool value = std::is_nothrow_invocable_v<hints_type_ &, void const *, demote_line_t> &&
                                  std::is_nothrow_invocable_v<hints_type_ &, void const *, promote_line_t> &&
                                  std::is_nothrow_invocable_v<hints_type_ &, void const *, prefetch_line_t>;
};

/**
 *  @brief A trivial minimalistic lock-free "mutex" implementation over a single
 *      @c std::atomic<bool>.
 *  @tparam micro_yield_type_ The type of the waiter to be used for busy-waiting.
 *  @tparam alignment_ The alignment of the mutex. Defaults to @c default_alignment_k.
 *
 *  The C++ standard would recommend using @c std::hardware_destructive_interference_size alignment,
 *  as well as @c std::atomic_flag::notify_one and @c std::this_thread::yield APIs, but our solution
 *  is better despite being more primitive.
 *
 *  A @c std::atomic<bool> is used rather than @c std::atomic_flag so the flag has an @b address a
 *  monitored waiter can arm: the lock loop is test-and-test-and-set, spinning on a plain load, so a
 *  monitored @c micro_yield sleeps the core until @c unlock's store to that line wakes it. On every
 *  platform we target @c std::atomic<bool> is lock-free, so the @c atomic_flag guarantee buys
 *  nothing. Compatible with STL unique locks.
 *
 *  @see Compatible with STL unique locks: https://en.cppreference.com/w/cpp/thread/unique_lock.html
 */
template <typename micro_yield_type_ = standard_yield_t, std::size_t alignment_ = default_alignment_k>
class spin_mutex {
    using micro_yield_t = micro_yield_type_;
    static constexpr std::size_t alignment_k = alignment_;
    alignas(alignment_k) std::atomic<bool> flag_ {false};

  public:
    void lock() noexcept {
        micro_yield_t micro_yield;
        while (true) {
            // Claim the lock with the only store in the loop, so a monitored waiter is woken once
            // per `unlock` rather than by every contender's attempt.
            if (!flag_.exchange(true, std::memory_order_acquire)) return;
            // Contended: spin on a non-writing load until the line looks free, sleeping meanwhile.
            while (flag_.load(std::memory_order_relaxed)) micro_yield(flag_, true, static_cast<std::size_t>(0));
        }
    }

    /** @return true when the lock was free and is now held; contention, never an error. */
    bool lock_if_free() noexcept { return !flag_.exchange(true, std::memory_order_acquire); }
    void unlock() noexcept { flag_.store(false, std::memory_order_release); }
};

using spin_mutex_t = spin_mutex<>;

#pragma endregion Wait Policies

#pragma region Task Ranges

/**
 *  @brief A half-open <tt>[first, first + count)</tt> run of task indices, the "what work" of a dispatch.
 *
 *  Iterable, so a callback reads <tt>for (auto task : range)</tt> rather than rebuilding the bounds. The
 *  exclusive end is <tt>first + count</tt>; an idle thread receives a range with <tt>count == 0</tt>.
 */
template <typename index_type_ = std::size_t>
struct [[nodiscard]] tasks_range {
    using index_t = index_type_;

    /** The first task index in the run. */
    index_t first {0};

    /** How many tasks the run covers; zero means an idle thread. */
    index_t count {0};

    /** Whether the run covers no tasks at all. */
    constexpr bool empty() const noexcept { return count == 0; }

    /** Walks the task indices one at a time, so a range-for reads them directly. */
    struct iterator {
        index_t task {0};

        constexpr index_t operator*() const noexcept { return task; }
        constexpr iterator &operator++() noexcept { return ++task, *this; }
        constexpr bool operator==(iterator const &) const noexcept = default;
    };

    constexpr iterator begin() const noexcept { return iterator {first}; }
    constexpr iterator end() const noexcept { return iterator {static_cast<index_t>(first + count)}; }
};

using tasks_range_t = tasks_range<>;

/**
 *  @brief Splits a range of tasks into fair-sized runs for each thread.
 *  @see https://lemire.me/blog/2025/05/22/dividing-an-array-into-fair-sized-chunks/
 *
 *  The first <tt>(tasks % threads)</tt> runs have size <tt>ceil(tasks / threads)</tt>.
 *  The remaining <tt>tasks - (tasks % threads)</tt> runs have size <tt>floor(tasks / threads)</tt>. Has the
 *  convenient added property that the difference between the largest and smallest run size is at
 *  most 1, which can be used in some ordering algorithms.
 */
template <typename index_type_ = std::size_t>
struct indexed_split {
    using index_t = index_type_;
    using tasks_range_t = tasks_range<index_t>;

  private:
    /** Floor of tasks divided by threads; the smaller run size. */
    index_t quotient_ {0};

    /** Tasks left over; the first @c remainder_ runs get one extra task. */
    index_t remainder_ {0};

  public:
    inline indexed_split() noexcept = default;

    /**
     *  @brief Constructs an indexed split for a given number of tasks and threads.
     *  @param[in] tasks_count The total number of tasks to split; can be any unsigned integer.
     *  @param[in] threads_count The number of threads to split the tasks into; can't be zero.
     */
    inline indexed_split(index_t const tasks_count, index_t const threads_count) noexcept
        : quotient_((assert(threads_count > 0 && "No threads to split between"), tasks_count / threads_count)),
          remainder_(tasks_count % threads_count) {}

    inline tasks_range_t operator[](index_t const i) const noexcept {
        index_t const begin = static_cast<index_t>(quotient_ * i + (i < remainder_ ? i : remainder_));
        index_t const count = static_cast<index_t>(quotient_ + (i < remainder_ ? 1 : 0));
        return {begin, count};
    }

    inline index_t smallest_size() const noexcept { return quotient_; }
    inline index_t largest_size() const noexcept { return quotient_ + (remainder_ > 0); }

    /**
     *  @brief The run owning task @p task - the inverse of <tt>operator[]</tt>, in closed form.
     *  @note The first @c remainder_ runs are one task larger, so the boundary between the two
     *      regimes sits at <tt>remainder_ * (quotient_ + 1)</tt>; a @c quotient_ of zero puts every valid
     *      task in the first regime, so the division by @c quotient_ below is never reached.
     */
    inline index_t index_of(index_t const task) const noexcept {
        index_t const larger_runs_end = static_cast<index_t>(remainder_ * (quotient_ + 1));
        if (task < larger_runs_end) return static_cast<index_t>(task / (quotient_ + 1));
        return static_cast<index_t>(remainder_ + (task - larger_runs_end) / quotient_);
    }
};

using indexed_split_t = indexed_split<>;

/**
 *  @brief Iterator range over integers using a stride that is co-prime with length.
 *
 *  - Constant-time dereference: two integer ops and a branchless wrap-around.
 *  - Every value appears exactly once before <tt>end()</tt>.
 *
 *  @code{.cpp}
 *  coprime_permutation_range<> perm(start, length, seed);
 *  for (auto v : perm) steal_from(v);
 *  @endcode
 */
template <typename index_type_ = std::size_t>
struct coprime_permutation_range {
    using index_t = index_type_;

  private:
    /** First value of the domain. */
    index_t start_ {0};

    /** Size of the domain being permuted. */
    index_t length_ {1};

    /** Co-prime step between consecutive values. */
    index_t stride_ {1};

    /** Where this seed's walk begins, in [0, length_). */
    index_t first_offset_ {0};

  public:
    struct iterator {
        using iterator_category = std::forward_iterator_tag;
        using value_type = index_t;
        using difference_type = std::ptrdiff_t;
        using pointer = void;
        using reference = value_type;

        inline value_type operator*() const noexcept { return static_cast<index_t>(start_ + offset_); }

        inline iterator &operator++() noexcept {
            assert(elements_left_ != 0 && "Attempting to increment an iterator beyond bounds");

            // Avoid modulo division by using wrap-around logic.
            // Both `offset_` and `stride_` are below `length_`, but their @b sum need not fit
            // `index_t` - on `std::uint8_t` with a length of 253, `200 + 100` truncates to 44
            // rather than wrapping to 47, and the walk stops being a permutation.
            // Subtracting first keeps every intermediate value inside the domain.
            index_t const room_left = static_cast<index_t>(length_ - offset_); // ? Always positive
            offset_ = stride_ < room_left ? static_cast<index_t>(offset_ + stride_)
                                          : static_cast<index_t>(stride_ - room_left);
            --elements_left_;
            return *this;
        }

        inline iterator operator++(int) noexcept {
            iterator tmp = *this;
            ++(*this);
            return tmp;
        }

        bool operator==(std::default_sentinel_t) const noexcept { return elements_left_ == 0; }

      private:
        friend struct coprime_permutation_range;

        inline iterator(index_t const start, index_t const length, index_t const stride, index_t const first_offset,
                        index_t const elements_left) noexcept
            : start_(start), length_(length), stride_(stride), offset_(first_offset), elements_left_(elements_left) {}

        /** First value of the domain. */
        index_t start_ {0};

        /** Size of the domain being permuted. */
        index_t length_ {1};

        /** Co-prime step between consecutive values. */
        index_t stride_ {1};

        /** Current offset into the domain, in [0, length_). */
        index_t offset_ {0};

        /** Countdown of values remaining until <tt>end()</tt>. */
        index_t elements_left_ {0};
    };

    coprime_permutation_range() noexcept = default;

    /**
     *  @param[in] start First element of the permutation.
     *  @param[in] length Size of the domain to permute; must be > 0.
     *  @param[in] seed Thread-specific value used to derive a unique stride.
     */
    coprime_permutation_range(index_t const start, index_t const length, index_t const seed) noexcept
        : start_(start), length_(length), stride_(pick_stride(seed, length_)),
          first_offset_((assert(length > 0 && "Nothing to permute"), static_cast<index_t>(seed % length))) {}

    /**
     *  @note The seed shifts where the walk @b starts, not only how it steps. Deriving the stride
     *      alone would leave every seed emitting the same first value, so a pool of drained threads
     *      would descend on that one victim together before their strides pulled them apart.
     */
    iterator begin() const noexcept { return iterator(start_, length_, stride_, first_offset_, length_); }
    std::default_sentinel_t end() const noexcept { return {}; }
    index_t size() const noexcept { return length_; }

  private:
    static constexpr index_t gcd(index_t a, index_t b) noexcept {
        while (b) {
            index_t const t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    static index_t pick_stride(index_t seed, index_t const length) noexcept {
        // Pick an odd stride derived from @p seed that is co-prime with @p length.
        if (length <= 1) return 0;                              // degenerate case
        seed = static_cast<index_t>((seed * 2u + 1u) % length); // force odd
        while (gcd(seed, length) != 1) {                        // insure co-prime
            seed += 2u;
            if (seed >= length) seed -= length;
        }
        return seed;
    }
};

using coprime_permutation_range_t = coprime_permutation_range<>;

#pragma endregion Task Ranges

#pragma region Broadcast Invokers

/** Wraps the metadata needed for @c for_slices APIs for @c broadcast_join compatibility. */
template <typename fork_type_, typename index_type_>
class invoke_for_slices {
    fork_type_ fork_;
    indexed_split<index_type_> split_;

  public:
    invoke_for_slices(index_type_ n, index_type_ threads, fork_type_ &&fork) noexcept
        : fork_(std::forward<fork_type_>(fork)), split_(n, threads) {}

    void operator()(thread_in_domain<index_type_> const at) const noexcept {
        tasks_range<index_type_> const range = split_[at.thread];
        fork_(range, at);
    }
};

/** Wraps the metadata needed for @c for_n APIs for @c broadcast_join compatibility. */
template <typename fork_type_, typename index_type_>
class invoke_for_n {
    fork_type_ fork_;
    indexed_split<index_type_> split_;

  public:
    invoke_for_n(index_type_ n, index_type_ threads, fork_type_ &&fork) noexcept
        : fork_(std::forward<fork_type_>(fork)), split_(n, threads) {}

    void operator()(thread_in_domain<index_type_> const at) const noexcept {
        tasks_range<index_type_> const range = split_[at.thread];
        for (index_type_ const task : range) fork_(task, at);
    }
};

/**
 *  @brief One thread's private cursor into its own slice of a @c for_n_dynamic dispatch.
 *  @sa invoke_for_n_dynamic hands each thread a slice; idle threads drain their neighbours'.
 *
 *  A single shared counter serializes an entire dispatch: only one core may own its cache line at a
 *  time, so no dispatch retires tasks faster than that line circulates. Handing every thread its
 *  own cursor turns the common claim into an @b uncontended read-modify-write on a line nobody else
 *  touches, which is roughly fifty times cheaper. The line is only shared once a thread runs dry
 *  and starts helping a neighbour, which is exactly when the extra cost is worth paying.
 *
 *  Pad these to a full cache line - two cursors sharing a line would reintroduce the very traffic
 *  the split exists to avoid.
 *
 *  @sa dynamic_padded_array, which spaces them by the pool's alignment.
 */
template <typename index_type_ = std::size_t>
struct dynamic_claim {

    /** Next task in this slice; only ever grows, and may overshoot @c end by @c threads. */
    std::atomic<index_type_> next {0};

    /** One past this slice's last task; written once before the dispatch, then read-only. */
    index_type_ end {0};
};

using dynamic_claim_t = dynamic_claim<>;

/**
 *  @brief Drains whatever is left of one thread's slice into @p fork - the shared core of both the
 *      flat and the distributed @c for_n_dynamic invokers, so its invariants live in one place.
 *
 *  A read-only probe first: a drained slice is skipped in Shared state - no dirtying add, no line
 *  migration - which is the entire cost of visiting an empty neighbour once a small dispatch runs
 *  dry. A live slice is promoted with write intent while the probe's branch resolves, claimed one
 *  task at a time - the makespan guarantee of greedy list scheduling - and demoted once our
 *  overshooting add has dirtied it, so the next visitor snoops the LLC instead of this core.
 */
template <typename index_type_, typename locator_type_, typename fork_type_, typename cache_hints_type_>
inline void drain_claim(dynamic_claim<index_type_> &claim, locator_type_ const &at, fork_type_ &fork,
                        cache_hints_type_ cache_hints) noexcept {
    if (claim.next.load(std::memory_order_relaxed) >= claim.end) return;
    cache_hints(&claim, promote_line_k); // ? Overlap the exclusive-ownership fetch with the branch
    while (true) {
        index_type_ const task = claim.next.fetch_add(1, std::memory_order_relaxed);
        if (task >= claim.end) [[unlikely]]
            break; // ? Overshoots by one, and only once per thread
        fork(task, at);
    }
    cache_hints(&claim, demote_line_k); // ? Our overshooting add left the line dirty; hand it away
}

/**
 *  @brief Drains what is left of the @p slice thread's claim in @p pool, whether or not we own it.
 *  @sa The @c dynamic_claim overload above, where the probe and the overshoot invariants live.
 */
template <typename pool_type_, typename index_type_, typename locator_type_, typename fork_type_>
inline void drain_claim(pool_type_ &pool, index_type_ const slice, locator_type_ const &at, fork_type_ &fork) noexcept {
    drain_claim(pool.unsafe_dynamic_claim_ref(slice), at, fork, typename pool_type_::cache_hints_t {});
}

/**
 *  @brief Wraps the metadata needed for @c for_n_dynamic APIs for @c broadcast_join compatibility.
 *
 *  @section tasks_range_scheduling Scheduling Logic
 *
 *  Tasks are split into one contiguous slice per thread. A thread first drains its own slice, then
 *  walks the others in a @c coprime_permutation_range order and drains theirs, one task per claim.
 *  Claiming one task at a time is what preserves the makespan guarantee of greedy list scheduling:
 *  a thread can never be handed a batch of tasks that turn out to be expensive, because it is never
 *  handed a batch. Claiming from a @b private cursor is what makes that guarantee affordable.
 *
 *  Probing the neighbours in a coprime order rather than linearly keeps two drained threads from
 *  descending on the same victim, which would serialize them on one line for no reason.
 *
 *  @sa invoke_distributed_for_n_dynamic, which applies the same trick one level up, across
 *      compute domains, so a thread exhausts local work before touching a remote node's memory.
 *
 *  @section tasks_range_overflow Overflow Considerations
 *
 *  If we run a default for-loop at 1 Billion times per second on a 64-bit machine, then every 585
 *  years of computational time we will wrap around the @c std::size_t capacity for the task index.
 *  In case we <tt>n + thread >= std::size_t(-1)</tt>, a simple condition won't be enough.
 *  Alternatively, we can make sure, that each thread can do at least one increment of a cursor
 *  without worrying about the overflow. The way to achieve that is to preprocess the trailing
 *  @c threads of elements externally, before entering this loop!
 *
 *  That trailing reservation also bounds the cursors. Every thread visits a given slice exactly
 *  once - each thread's coprime walk is a permutation of all the slices, beginning with its own -
 *  and a visit overshoots by at most one increment, since @c drain_claim leaves the moment it reads
 *  <tt>>= end</tt> and its read-only probe skips already-drained slices without any increment at all. A
 *  cursor therefore never passes <tt>end + threads</tt>.
 *
 *  Two regimes bound that. When <tt>n > threads</tt> the last slice ends at <tt>n - threads</tt>, so no cursor
 *  passes @c n. When <tt>n <= threads</tt> every slice is empty and <tt>end == 0</tt>, so no cursor passes
 *  @c threads, which may exceed @c n but must be representable anyway for the pool to have spawned.
 *  Either way <tt>max(cursor) == max(n, threads)</tt>, and no index type can wrap.
 *
 *  One exception: a dynamic fork thread 0 nests in its own slice drains every cursor first, so
 *  thread 0's next increment may store one past that bound. It still returns at most the bound,
 *  and nothing reads that cursor again before the next rewind.
 */
template <typename pool_type_, typename fork_type_, typename index_type_>
class invoke_for_n_dynamic {

    /** The pool, owning one padded @c dynamic_claim per thread; we never allocate. */
    pool_type_ &pool_;

    /** The per-task callback to invoke. */
    fork_type_ fork_;

    /** Total number of tasks to dispatch. */
    index_type_ n_;

    /** Number of worker threads sharing the dispatch. */
    index_type_ threads_;

    /** Number of tasks handed out dynamically; the trailing @p threads_ are static prongs. */
    index_type_ dynamic_count() const noexcept { return n_ > threads_ ? static_cast<index_type_>(n_ - threads_) : 0; }

  public:
    invoke_for_n_dynamic(pool_type_ &pool, index_type_ n, index_type_ threads, fork_type_ &&fork) noexcept
        : pool_(pool), fork_(std::forward<fork_type_>(fork)), n_(n), threads_(threads) {}

    /** Rewinds each thread's cursor to its slice, once this dispatch holds the pool. */
    void rewind() noexcept {
        typename pool_type_::cache_hints_t cache_hints;
        index_type_ const n_dynamic = dynamic_count();
        indexed_split<index_type_> const split(n_dynamic, threads_);
        for (index_type_ thread = 0; thread < threads_; ++thread) {
            tasks_range<index_type_> const range = split[thread];
            dynamic_claim<index_type_> &claim = pool_.unsafe_dynamic_claim_ref(thread);
            claim.end = static_cast<index_type_>(range.first + range.count);
            // ? Relaxed, since the dispatch's release on the epoch carries it
            claim.next.store(range.first, std::memory_order_relaxed);
            cache_hints(&claim, demote_line_k); // ? Publish away, so each owner's first claim skips this core
        }
    }

    void operator()(thread_in_domain<index_type_> const at) noexcept {
        index_type_ const thread = at.thread;

        // Run (up to) one static prong on the current thread
        index_type_ const n_dynamic = dynamic_count();
        index_type_ const one_static_task = static_cast<index_type_>(n_dynamic + thread);
        if (one_static_task < n_) fork_(one_static_task, at);

        // Help everyone, in a coprime order so drained threads don't collide on one victim.
        // The walk starts at our own slice:
        // `first_offset_ = seed % length` with `seed = thread < threads_` - so the uncontended line
        // drains first, needing no self-guard.
        coprime_permutation_range<index_type_> victims(0, threads_, thread);
        for (auto victim = victims.begin(); victim != std::default_sentinel; ++victim)
            drain_claim(pool_, *victim, at, fork_);
    }
};

/**
 *  @brief Whether @p fork_type_ is one of our @c for_n_dynamic invokers, whose cursors the pool
 *      rewinds right after admitting the dispatch.
 *
 *  The cursors live in the pool, shared by every dispatch, so a refused one must not touch them.
 *  Matched by type rather than by a member name, so no user fork is ever asked to rewind.
 */
template <typename fork_type_>
inline constexpr bool is_dynamic_invoker = false;

template <typename pool_type_, typename fork_type_, typename index_type_>
inline constexpr bool is_dynamic_invoker<invoke_for_n_dynamic<pool_type_, fork_type_, index_type_>> = true;

/**
 *  @brief A synchronization point that waits for all threads to finish the last fork.
 *  @note You don't have to explicitly call any of the APIs, it's like @c std::jthread ;)
 *
 *  The fork is dispatched at @b construction, so the workers start immediately and the caller may
 *  overlap its own work. The @c join call, or the destructor, waits for completion, and on
 *  @c caller_inclusive_k pools first runs the calling thread's own slice, so only
 *  @c caller_exclusive_k pools may poll @c is_complete before it.
 *
 *  The pool admits one dispatch at a time, so it refuses this one while another runs: another
 *  caller's, or the one whose fork this broadcast is created in. A refused broadcast runs nothing,
 *  joins nothing, keeps @c generation at zero, and is never retried, not even by the destructor.
 *
 *  You don't have to explicitly handle the return value and wait on it.
 *  According to the C++ standard, the destructor of the @c broadcast_join will be called in the end
 *  of the @c for_threads-calling expression.
 *
 *  The object is immovable: the pool holds a pointer to the @c fork_ member for the lifetime of the
 *  broadcast, so the object must never relocate.
 *  Guaranteed C++17 copy elision still allows returning it by value from @c for_threads.
 */
template <typename pool_type_, typename fork_type_>
struct broadcast_join {

    using pool_t = pool_type_;
    using fork_t = fork_type_;
    using generation_t = typename pool_t::generation_t;

  private:
    /** The pool this broadcast dispatches onto and joins. */
    pool_t &pool_ref_;

    /** The wrapped fork; held to extend the lifetime of the lambda object. */
    fork_t fork_;

    /** Generation token of this broadcast: odd once dispatched, zero once refused. */
    generation_t generation_;

  public:
    broadcast_join(pool_t &pool_ref, fork_t &&f) noexcept
        : pool_ref_(pool_ref), fork_(std::forward<fork_t>(f)), generation_(pool_ref_.unsafe_for_threads(fork_)) {}

    /** The wrapped fork; only read it after @c join. */
    fork_t &fork_ref() noexcept { return fork_; }

    /** The generation token of this broadcast; odd once dispatched, zero once refused. */
    generation_t generation() const noexcept { return generation_; }

    /** Non-blocking check; can only turn @c true before @c join on caller-exclusive pools. */
    bool is_complete() const noexcept { return generation_ != 0 && pool_ref_.is_complete(generation_); }

    void join() noexcept {
        if (generation_ != 0) pool_ref_.unsafe_join(generation_); // ? Idempotent for already-joined generations
    }

    ~broadcast_join() noexcept { join(); }
    broadcast_join(broadcast_join &&) = delete;
    broadcast_join(broadcast_join const &) = delete;
    broadcast_join &operator=(broadcast_join &&) = delete;
    broadcast_join &operator=(broadcast_join const &) = delete;
};

#pragma endregion Broadcast Invokers

#pragma region Callback Concepts

/** A @c for_threads fork: @c noexcept, and handed either a @c thread_in_domain or a bare index. */
template <typename fork_type_, typename index_type_ = std::size_t>
concept a_thread_callback = std::is_nothrow_invocable_r_v<void, fork_type_, thread_in_domain<index_type_>> ||
                            std::is_nothrow_invocable_r_v<void, fork_type_, index_type_>;

/** A @c for_n fork: @c noexcept, handed a task index and its @c thread_in_domain. */
template <typename fork_type_, typename index_type_ = std::size_t>
concept a_task_callback = std::is_nothrow_invocable_r_v<void, fork_type_, index_type_, thread_in_domain<index_type_>>;

/** A @c for_slices fork: @c noexcept, handed a @c tasks_range and its @c thread_in_domain. */
template <typename fork_type_, typename index_type_ = std::size_t>
concept a_slice_callback =
    std::is_nothrow_invocable_r_v<void, fork_type_, tasks_range<index_type_>, thread_in_domain<index_type_>>;
#pragma endregion Callback Concepts

#pragma region Dummy Pool

/**
 *  @brief A zero-setup thread-pool that runs every task on the calling thread.
 *
 *  A drop-in @b serial executor - it satisfies @c a_pool and @c an_unsafe_pool and offers the same
 *  scheduling surface as @c flat_pool, namely @c for_threads, @c for_n, @c for_n_dynamic and
 *  @c for_slices, but with one thread on one compute domain, no @c spawn, and no allocation.
 *  @c unsafe_for_threads runs the fork synchronously as thread 0; everything else composes through
 *  @c broadcast_join exactly as the real pools do. Useful as a serial baseline and as the default
 *  executor for the domain-aware containers.
 */
struct dummy_pool_t {
    using index_t = std::size_t;
    using thread_index_t = index_t;
    using compute_domain_index_t = index_t;
    using epoch_index_t = index_t;
    using generation_t = epoch_index_t;
    using thread_in_domain_t = thread_in_domain<index_t>;
    using indexed_split_t = indexed_split<index_t>;

    thread_index_t threads_count() const noexcept { return 1; }
    caller_exclusivity_t caller_exclusivity() const noexcept { return caller_inclusive_k; }
    index_t compute_domains_count() const noexcept { return 1; }
    thread_index_t threads_count([[maybe_unused]] index_t compute_domain) const noexcept { return 1; }
    index_t thread_compute_domain([[maybe_unused]] thread_index_t thread) const noexcept { return 0; }
    thread_index_t thread_local_index([[maybe_unused]] thread_index_t thread,
                                      [[maybe_unused]] index_t compute_domain) const noexcept {
        return 0;
    }

    template <a_thread_callback<index_t> fork_type_>
    generation_t unsafe_for_threads(fork_type_ &fork) noexcept {
        fork(thread_index_t {0});
        return 1; // ! Tokens are always odd; the work already ran
    }
    void unsafe_join([[maybe_unused]] generation_t generation) noexcept {}
    void unsafe_join() noexcept {}
    bool is_complete([[maybe_unused]] generation_t generation) const noexcept { return true; }

    template <a_thread_callback<index_t> fork_type_ = dummy_lambda_t>
    broadcast_join<dummy_pool_t, fork_type_> for_threads(fork_type_ &&fork) noexcept {
        return {*this, std::forward<fork_type_>(fork)};
    }
    template <a_slice_callback<index_t> fork_type_ = dummy_lambda_t>
    broadcast_join<dummy_pool_t, invoke_for_slices<fork_type_, index_t>> for_slices(index_t n,
                                                                                    fork_type_ &&fork) noexcept {
        return {*this, {n, threads_count(), std::forward<fork_type_>(fork)}};
    }
    template <a_task_callback<index_t> fork_type_ = dummy_lambda_t>
    broadcast_join<dummy_pool_t, invoke_for_n<fork_type_, index_t>> for_n(index_t n, fork_type_ &&fork) noexcept {
        return {*this, {n, threads_count(), std::forward<fork_type_>(fork)}};
    }
    template <a_task_callback<index_t> fork_type_ = dummy_lambda_t>
    broadcast_join<dummy_pool_t, invoke_for_n<fork_type_, index_t>> for_n_dynamic(index_t n,
                                                                                  fork_type_ &&fork) noexcept {
        return {*this, {n, threads_count(), std::forward<fork_type_>(fork)}};
    }
};

#pragma endregion Dummy Pool

} // namespace forkunion
} // namespace ashvardanian
