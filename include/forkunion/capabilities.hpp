/**
 *  @file include/forkunion/capabilities.hpp
 *  @author Ash Vardanian
 *  @date June 9, 2025
 *  @brief CPU/RAM capability probing and the hardware-friendly busy-wait yields.
 *  @note Included by <tt>\<forkunion.hpp\></tt>; not meant to be included on its own.
 *
 *  @section spin_and_atomic_costs Measured Cost of the Spin and Atomic Primitives
 *
 *  Reciprocal throughput in cycles, from uops.info. For @c PAUSE that is the whole cost of one spin
 *  iteration, and for the locked forms it is an uncontended line already owned by the issuing core.
 *
 *  @verbatim
 *      Instruction          Skylake-X   Ice Lake   Golden Cove   Raptor Cove   Zen 4   Zen 5
 *      PAUSE                  140.0       138.2       160.2          34.2       65.0    65.0
 *      XADD m64, r64           18.0        18.0        18.0          18.0        7.8    19.8
 *      CMPXCHG m64, r64        17.0        19.0        19.0          19.0        7.9    19.7
 *      XCHG m64, r64           18.0        18.0        17.0          17.0        7.9    20.0
 *      LFENCE                   4.0         5.2        12.0          12.0       10.0    11.0
 *      MFENCE                  33.0        36.2        38.0          38.0       58.7    82.2
 *      CLDEMOTE m8               -           -           -          128.1         -       -
 *  @endverbatim
 *
 *  @c PAUSE fell fourfold between the client and server cores above, which moves the crossover
 *  between @c x86_pause_t and @c x86_tpause_t by the same factor; Sapphire and Granite Rapids are
 *  unmeasured. @c CLDEMOTE is no cheaper than a store, so @c FORKUNION_WITH_DEMOTE_CACHE_LINES pays
 *  off at a phase boundary rather than per produced line. A locked @c XADD and a locked @c CMPXCHG
 *  cost the same everywhere, so a @c fetch_add cursor wins by never retrying, not by being a
 *  cheaper instruction; @c CMPccXADD on Lion Cove measures 33 cycles against 32 for the @c CMPXCHG
 *  it would replace, and removes only the retry.
 */
#pragma once
#include "types.hpp"

#if FORKUNION_ARCH_X8664_
#include <chrono> // `std::chrono::steady_clock` for the one-shot TSC calibration
#endif

/*  Where inline assembly is unavailable, as on MSVC, intrinsics reach the same instructions. */
#if !FORKUNION_HAS_INLINE_ASM_ && FORKUNION_ARCH_X8664_
#include <intrin.h>    // `__rdtsc`, `__cpuidex`
#include <immintrin.h> // `_mm_pause`, `_umonitor`, `_umwait`
#elif !FORKUNION_HAS_INLINE_ASM_ && FORKUNION_ARCH_ARM64_
#include <intrin.h> // `__yield`
#endif

/*  Runtime extension detection on Linux RISC-V goes through the @c riscv_hwprobe syscall. */
#if FORKUNION_ARCH_RISCV64_ && FORKUNION_OS_LINUX_
#include <unistd.h> // `syscall`
#endif

/*  Linux on Power reports the ISA level in the auxiliary vector's second capability word, and
 *  Linux and FreeBSD on Arm report in the first whether they emulate EL0 reads of ID registers. */
#if (FORKUNION_ARCH_PPC64_ && FORKUNION_OS_LINUX_) || \
    (FORKUNION_ARCH_ARM64_ && (FORKUNION_OS_LINUX_ || FORKUNION_OS_FREEBSD_))
#include <sys/auxv.h> // `getauxval`, `elf_aux_info`, `AT_HWCAP`, `AT_HWCAP2`
#endif

namespace ashvardanian {
namespace forkunion {

/** The address of a waited word, a @c std::atomic object or a bare @c std::atomic_ref-owned slot.
 *  A monitored waiter needs only the address and observed bit pattern, so both forms route here. */
template <typename value_type_>
inline void const *watched_address(std::atomic<value_type_> const &watched) noexcept {
    return &watched;
}
template <typename value_type_>
inline void const *watched_address(value_type_ const *watched) noexcept {
    return watched;
}

#if FORKUNION_ARCH_X8664_

/**
 *  @brief All four registers of one @c CPUID invocation.
 *  @sa cpuid, the one home of both toolchain idioms.
 */
struct [[nodiscard]] cpuid_registers_t {
    std::uint32_t eax, ebx, ecx, edx;
};

/**
 *  @brief Issues one @c CPUID for @p leaf and @p subleaf, by inline assembly or @c __cpuidex.
 *  @note Reports for the @b executing core; on hybrid parts, pin before asking per-core questions.
 */
inline cpuid_registers_t cpuid(std::uint32_t const leaf, std::uint32_t const subleaf) noexcept {
    cpuid_registers_t r;
#if FORKUNION_HAS_INLINE_ASM_
    __asm__ __volatile__("cpuid" : "=a"(r.eax), "=b"(r.ebx), "=c"(r.ecx), "=d"(r.edx) : "a"(leaf), "c"(subleaf));
#else
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    r = {static_cast<std::uint32_t>(regs[0]), static_cast<std::uint32_t>(regs[1]), static_cast<std::uint32_t>(regs[2]),
         static_cast<std::uint32_t>(regs[3])};
#endif
    return r;
}

/**
 *  @brief The TSC rate in cycles per microsecond, detected once from <tt>CPUID.15h</tt> or by calibration.
 *
 *  @c x86_tpause_t turns a microsecond into a TSC deadline, and the invariant TSC does @b not tick
 *  at the core's frequency - it tracks the nominal base clock, which differs from part to part.
 *  Leaf @c 0x15 reports it exactly as <tt>crystal_hz * numerator / denominator</tt>, but many CPUs leave
 *  the crystal field zero, so we then time a short @c RDTSC span against the steady clock.
 */
inline std::uint64_t x86_detect_tsc_cycles_per_micro() noexcept {
    // Ask leaf 0x15 for the TSC-to-crystal ratio: EAX holds the denominator, EBX the numerator,
    // and ECX the crystal frequency in Hz - the exact fields of libc's
    // `__get_cpuid(0x15, &denominator, &numerator, &crystal_hz, &unused)`. Only where the part
    // declares the leaf: Intel answers an out-of-range leaf with another leaf's registers.
    cpuid_registers_t const leaf15 = cpuid(0u, 0).eax >= 0x15u ? cpuid(0x15u, 0) : cpuid_registers_t {};
    std::uint32_t const denominator = leaf15.eax, numerator = leaf15.ebx, crystal_hz = leaf15.ecx;
    if (denominator != 0 && numerator != 0 && crystal_hz != 0) {
        std::uint64_t const tsc_hz = static_cast<std::uint64_t>(crystal_hz) * numerator / denominator;
        std::uint64_t const cycles_per_us = tsc_hz / 1'000'000ull;
        if (cycles_per_us != 0) return cycles_per_us;
    }

    // The leaf was blank, as on many parts: measure how many TSC cycles pass over a fixed wall span.
    auto const started_at = std::chrono::steady_clock::now();
#if FORKUNION_HAS_INLINE_ASM_
    std::uint32_t start_lo, start_hi, end_lo, end_hi;
    __asm__ __volatile__("rdtsc" : "=a"(start_lo), "=d"(start_hi));
    while (std::chrono::steady_clock::now() - started_at < std::chrono::milliseconds(2)) {}
    __asm__ __volatile__("rdtsc" : "=a"(end_lo), "=d"(end_hi));
    std::uint64_t const start_cycles = (static_cast<std::uint64_t>(start_hi) << 32) | start_lo;
    std::uint64_t const end_cycles = (static_cast<std::uint64_t>(end_hi) << 32) | end_lo;
#else
    std::uint64_t const start_cycles = __rdtsc();
    while (std::chrono::steady_clock::now() - started_at < std::chrono::milliseconds(2)) {}
    std::uint64_t const end_cycles = __rdtsc();
#endif
    std::uint64_t const elapsed_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started_at).count());

    // Guess 3 GHz only if the calibration itself degenerated - it never should.
    if (elapsed_ns == 0) return 3'000ull;
    std::uint64_t const cycles_per_us = (end_cycles - start_cycles) * 1'000ull / elapsed_ns;
    return cycles_per_us != 0 ? cycles_per_us : 3'000ull;
}

/** Memoizes @c x86_detect_tsc_cycles_per_micro; the rate is fixed for the life of the process. */
inline std::uint64_t x86_tsc_cycles_per_micro() noexcept {
    static std::uint64_t const cycles_per_us = x86_detect_tsc_cycles_per_micro();
    return cycles_per_us;
}

/** Reads the time-stamp counter, via inline assembly or MSVC's @c __rdtsc. */
inline std::uint64_t x86_now_tsc() noexcept {
#if FORKUNION_HAS_INLINE_ASM_
    std::uint32_t rdtsc_lo, rdtsc_hi;
    __asm__ __volatile__("rdtsc" : "=a"(rdtsc_lo), "=d"(rdtsc_hi));
    return (static_cast<std::uint64_t>(rdtsc_hi) << 32) | rdtsc_lo;
#else
    return __rdtsc();
#endif
}

#endif // FORKUNION_ARCH_X8664_

#if FORKUNION_TARGET_X8664_PAUSE

/** On x86, hints a spin-wait so the core neither burns issue slots nor trips memory-order
 *  speculation. */
struct x86_pause_t {
    static constexpr capabilities_t capability_k = capability_x86_pause_k;

    /** Any waited word - a @c std::atomic object or a bare address - the hint watches nothing. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_,
              typename bound_type_ = wait_capped_t>
    inline void operator()(watched_type_ const &, value_type_, thread_index_type_, bound_type_ = {}) const noexcept {
#if FORKUNION_HAS_INLINE_ASM_
        __asm__ __volatile__("pause");
#else
        _mm_pause();
#endif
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
#endif // FORKUNION_TARGET_X8664_PAUSE

#if FORKUNION_TARGET_X8664_TPAUSE

/** @c UMWAIT sleep-depth control: bit 0 = 1 selects the shallow, fast-waking C0.1 state. */
inline constexpr std::uint32_t x86_umwait_shallow_c01_k = 1;

/** @c UMWAIT sleep-depth control: bit 0 = 0 selects the deeper C0.2 state - slower to wake,
 *  but ceding more of the shared core's pipeline resources to the SMT sibling meanwhile. */
inline constexpr std::uint32_t x86_umwait_deeper_c02_k = 0;

/** Nanoseconds a capped C0.1 wait sleeps before its caller re-checks the other line it guards. A
 *  fork-join barrier resolves in tens of nanoseconds, so wake latency, not this deadline, decides
 *  how fast it ends. */
inline constexpr std::uint64_t x86_umwait_shallow_deadline_nanos_k = 1000;

/** Nanoseconds a capped C0.2 wait sleeps: a quarter of the shallow one, so the ~100 ns of extra
 *  wake latency C0.2 costs on a rare wake stays bounded while the SMT sibling has the pipeline. */
inline constexpr std::uint64_t x86_umwait_deeper_deadline_nanos_k = 250;
static_assert(1000 % x86_umwait_shallow_deadline_nanos_k == 0 && 1000 % x86_umwait_deeper_deadline_nanos_k == 0,
              "Deadlines divide a microsecond, so their spans fold to shifts of the per-microsecond rate");

/** A TSC deadline centuries away: the store that clears the monitor, or an interrupt, ends the wait
 *  long before it. */
inline constexpr std::uint64_t x86_umwait_uncapped_deadline_k = ~std::uint64_t {0};

/** Arms this core's address-range monitor on the line holding @p watched_address. Where inline
 *  assembly is available the @c UMONITOR opcode is hand-encoded so no header is pulled in; MSVC has
 *  no inline assembly and calls the @c _umonitor intrinsic from <tt>\<immintrin.h\></tt> instead. */
inline void x86_arm_address(void const *watched_address) noexcept {
#if FORKUNION_HAS_INLINE_ASM_
    // Hand-encoding UMONITOR r64 as `F3 0F AE /6` with the address in RAX:
    __asm__ __volatile__(".byte 0xf3, 0x0f, 0xae, 0xf0" : : "a"(watched_address) : "memory");
#else
    _umonitor(const_cast<void *>(watched_address));
#endif
}

/**
 *  @brief Arms this core's address-range monitor on @p watched, reporting whether to wait.
 *  @return true if the monitor is armed and @p watched still holds @p observed - proceed to wait,
 *      false if @p watched already moved and the caller must re-check.
 */
template <typename value_type_>
inline bool x86_arm_monitor(std::atomic<value_type_> const &watched, value_type_ const observed) noexcept {
    x86_arm_address(&watched);
    // A normal load does not disarm the monitor, so re-check: if the word already moved, don't wait.
    return watched.load(std::memory_order_acquire) == observed;
}

/** Same, for a word owned through @c std::atomic_ref rather than a @c std::atomic object. */
template <typename value_type_>
inline bool x86_arm_monitor(value_type_ const *watched, value_type_ const observed) noexcept {
    x86_arm_address(watched);
    // Acquire-load the bare word through `std::atomic_ref` where the library has it, else
    // through the compiler's own load: some C++20 libraries still lack it, and this waiter
    // needs GCC or Clang anyway.
#if defined(__cpp_lib_atomic_ref)
    value_type_ const current =
        std::atomic_ref<value_type_>(*const_cast<value_type_ *>(watched)).load(std::memory_order_acquire);
#elif defined(__GNUC__) || defined(__clang__)
    value_type_ const current = __atomic_load_n(watched, __ATOMIC_ACQUIRE);
#else
    value_type_ const current = *static_cast<value_type_ const volatile *>(watched);
    std::atomic_thread_fence(std::memory_order_acquire); // ? The monitor re-check tolerates a stale read
#endif
    return current == observed;
}

/** Sleeps in @p sleep_state until @p deadline as a TSC value, an interrupt, or a store to the
 *  monitored line. Inline assembly hand-encodes the opcode to avoid an include, while MSVC calls
 *  the @c _umwait intrinsic from <tt>\<immintrin.h\></tt> with @p sleep_state and @p deadline. */
inline void x86_umwait_until(std::uint64_t const deadline, std::uint32_t const sleep_state) noexcept {
#if FORKUNION_HAS_INLINE_ASM_
    // Hand-encoding UMWAIT r32 as `F2 0F AE /6`, with the control in ECX and the deadline in EDX:EAX:
    std::uint32_t const deadline_lo = static_cast<std::uint32_t>(deadline);
    std::uint32_t const deadline_hi = static_cast<std::uint32_t>(deadline >> 32);
    __asm__ __volatile__(".byte 0xf2, 0x0f, 0xae, 0xf1"
                         :
                         : "a"(deadline_lo), "d"(deadline_hi), "c"(sleep_state)
                         : "cc", "memory");
#else
    (void)_umwait(sleep_state, deadline);
#endif
}

/**
 *  @brief On x86 @c WAITPKG, a monitored wait built on @c UMONITOR and @c UMWAIT.
 *
 *  @c UMONITOR arms an address-range monitor on the watched line; @c UMWAIT drops the logical
 *  processor into an optimized sleep until @b any agent's store to that line, an interrupt, or the
 *  TSC deadline. The store @b pushes the waiter awake as an event, so a fork-join handoff is
 *  observed rather than polled, and on an SMT core the sibling reclaims the freed pipeline slots
 *  for the duration.
 *
 *  There are several older ways to wait on x86, but they may require different privileges:
 *  - @c MONITOR and @c MWAIT in SSE - used for power management, require ring 0 privilege.
 *  - @c MWAITX in @c MONITORX ISA on AMD - used for power management, requires ring 0 privilege.
 *  - @c TPAUSE in @c WAITPKG - a blind timed pause that watches @b no address, so a store never
 *    wakes it early. This waiter replaces it: @c UMWAIT is strictly better given a word to watch.
 *
 *  The @c UMWAIT control selects the sleep depth: bit 0 = 1 picks @b C0.1, shallow and fast-waking;
 *  bit 0 = 0 picks @b C0.2, deeper and slower. A fork-join barrier resolves in tens of nanoseconds,
 *  so we ask for C0.1. Neither state lowers voltage: like ARM's @c WFE, this clock-gates and saves
 *  dynamic power only, and never releases the core to the scheduler.
 *
 *  @warning The @c UMONITOR and @c UMWAIT opcodes are hand-encoded and, unlike the AArch64 path,
 *      untested on @c WAITPKG silicon in this tree; @c capability_x86_tpause_k gates them.
 */
struct x86_tpause_t {
    static constexpr capabilities_t capability_k = capability_x86_tpause_k;

    /** Waits until a deadline ~1 micro-second ahead, for a loop that also guards another line.
     *  Accepts a @c std::atomic object or a bare @c std::atomic_ref-owned word alike. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_>
    inline void operator()(watched_type_ const &watched, value_type_ const observed, thread_index_type_,
                           wait_capped_t = {}) const noexcept {
        if (!x86_arm_monitor(watched, observed)) return;
        std::uint64_t const span = x86_tsc_cycles_per_micro() / (1000 / x86_umwait_shallow_deadline_nanos_k);
        x86_umwait_until(x86_now_tsc() + span, x86_umwait_shallow_c01_k);
    }

    /** Waits for the store with no effective cap, for a single-word loop. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_>
    inline void operator()(watched_type_ const &watched, value_type_ const observed, thread_index_type_,
                           wait_uncapped_t) const noexcept {
        if (!x86_arm_monitor(watched, observed)) return;
        x86_umwait_until(x86_umwait_uncapped_deadline_k, x86_umwait_shallow_c01_k);
    }

    /** One uncapped monitored wait on @p watched while it reads @p observed. May return early, so
     *  the caller loops on its own condition. */
    template <typename watched_type_, typename value_type_>
    inline void wait_until_changed(watched_type_ const &watched, value_type_ const observed) const noexcept {
        (*this)(watched, observed, std::size_t {0}, wait_uncapped_k);
    }

    /** Wakes nobody: the store that changed the word already ended every monitored wait on it. */
    template <typename watched_type_>
    inline void notify_waiters(watched_type_ const &) const noexcept {}
};

/**
 *  @brief Sibling of @c x86_tpause_t for saturated hosts - every logical core busy, SMT siblings
 *      competing for pipeline slots.
 *
 *  The policy differs only in what each wait-bound tag selects. Capped two-word waits - lock and
 *  capacity gates whose wakes are rare - sleep in the deeper C0.2 state with a quarter-microsecond
 *  deadline, trading ~100 ns of extra wake latency for pipeline resources the sibling hyper-thread
 *  reclaims meanwhile. Uncapped single-word waits - serialized publication convoys where every
 *  nanosecond of wake latency lands on the critical chain - keep the shallow C0.1 state.
 *
 *  Motivated by a 128-thread convoy workload where the shallow-everywhere policy of @c x86_tpause_t
 *  measured 13-16% behind plain @c std::this_thread::yield at full occupancy, while leading at the
 *  7/8-occupancy operating point - the saturated sibling is the tool for the former regime.
 */
struct x86_tpause_saturated_t {
    static constexpr capabilities_t capability_k = capability_x86_tpause_k;

    /** Rare-wake wait: a quarter-microsecond deadline in the deeper C0.2 state. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_>
    inline void operator()(watched_type_ const &watched, value_type_ const observed, thread_index_type_,
                           wait_capped_t = {}) const noexcept {
        if (!x86_arm_monitor(watched, observed)) return;
        std::uint64_t const span = x86_tsc_cycles_per_micro() / (1000 / x86_umwait_deeper_deadline_nanos_k);
        x86_umwait_until(x86_now_tsc() + span, x86_umwait_deeper_c02_k);
    }

    /** Critical-chain wait: uncapped, but shallow - the waking store must land instantly. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_>
    inline void operator()(watched_type_ const &watched, value_type_ const observed, thread_index_type_,
                           wait_uncapped_t) const noexcept {
        if (!x86_arm_monitor(watched, observed)) return;
        x86_umwait_until(x86_umwait_uncapped_deadline_k, x86_umwait_shallow_c01_k);
    }

    /** One uncapped monitored wait on @p watched while it reads @p observed. May return early, so
     *  the caller loops on its own condition. */
    template <typename watched_type_, typename value_type_>
    inline void wait_until_changed(watched_type_ const &watched, value_type_ const observed) const noexcept {
        (*this)(watched, observed, std::size_t {0}, wait_uncapped_k);
    }

    /** Wakes nobody: the store that changed the word already ended every monitored wait on it. */
    template <typename watched_type_>
    inline void notify_waiters(watched_type_ const &) const noexcept {}
};
#endif // FORKUNION_TARGET_X8664_TPAUSE

#if FORKUNION_TARGET_ARM64_YIELD

/** On Arm, hints the core to release its pipeline slot to a sibling hardware thread. */
struct arm64_yield_t {
    static constexpr capabilities_t capability_k = capability_arm64_yield_k;

    /** Any waited word - a @c std::atomic object or a bare address - the hint watches nothing. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_,
              typename bound_type_ = wait_capped_t>
    inline void operator()(watched_type_ const &, value_type_, thread_index_type_, bound_type_ = {}) const noexcept {
#if FORKUNION_HAS_INLINE_ASM_
        __asm__ __volatile__("yield");
#else
        __yield();
#endif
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
#endif // FORKUNION_TARGET_ARM64_YIELD

/*  @c WFE, @c WFET and the exclusive-monitor @c LDAXR and @c CLREX they ride on have no MSVC
 *  intrinsic, so both monitored waiters are inline-assembly only; MSVC-ARM64 keeps the
 *  @c arm64_yield_t hint above. */
#if FORKUNION_TARGET_ARM64_WFE

/**
 *  @brief Arms this core's exclusive monitor on the word at @p watched_address and reports
 *      whether to enter the wait.
 *  @return true if the monitor is armed and the word still holds @p observed - proceed to wait,
 *      false if the word already moved, so the monitor is dropped and the caller must re-check.
 *
 *  It only ever needs the address and the bit pattern, so both @c std::atomic objects and
 *  in-place @c std::atomic_ref-owned words route here.
 */
template <typename value_type_>
inline bool arm64_arm_monitor(void const *watched_address, value_type_ const observed) noexcept {
    static_assert(sizeof(value_type_) <= 8, "The exclusive monitor watches at most a 64-bit word");

    // Compare bit patterns, so an enum or any trivially-copyable word works unchanged.
    std::uint64_t observed_bits = 0;
    copy_bytes(&observed, reinterpret_cast<value_type_ *>(&observed_bits));

    // Arm the monitor with a single-copy-atomic exclusive load of the matching width. A store from
    // any core clears the monitor, and that is what releases the wait below without a timeout. The
    // sub-word and word widths share one 32-bit destination, so only the mnemonic suffix differs.
    std::uint64_t current_bits;
    if constexpr (sizeof(value_type_) <= 4) {
        std::uint32_t narrow;
        if constexpr (sizeof(value_type_) == 1)
            __asm__ __volatile__("ldaxrb %w0, [%1]" : "=r"(narrow) : "r"(watched_address) : "memory");
        else if constexpr (sizeof(value_type_) == 2)
            __asm__ __volatile__("ldaxrh %w0, [%1]" : "=r"(narrow) : "r"(watched_address) : "memory");
        else //
            __asm__ __volatile__("ldaxr %w0, [%1]" : "=r"(narrow) : "r"(watched_address) : "memory");
        current_bits = narrow;
    }
    else __asm__ __volatile__("ldaxr %0, [%1]" : "=r"(current_bits) : "r"(watched_address) : "memory");

    // The word moved between the caller's check and our load: drop the monitor and re-check.
    if (current_bits != observed_bits) {
        __asm__ __volatile__("clrex" ::: "memory");
        return false;
    }
    return true;
}

/**
 *  @brief On AArch64 without @c FEAT_WFxT, a monitored wait for uncapped loops: @c LDAXR arms the
 *      exclusive monitor and @c WFE sleeps until a store to the line clears it.
 *
 *  Grace, Graviton 3 and 4 and the Neoverse N-series lack @c WFET, so this is their only way to
 *  sleep on a word. The store that clears the monitor also sets the event register, so a store
 *  landing between the re-check and the @c WFE ends the wait at once instead of being lost.
 *  Capped loops keep @c YIELD, since the kernel's event stream bounds a @c WFE only to about
 *  100 micro-seconds, far coarser than the cap.
 */
struct arm64_wfe_t {
    static constexpr capabilities_t capability_k = capability_arm64_yield_k;

    /** Spins on @c YIELD, for a loop that also guards another line. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_>
    inline void operator()(watched_type_ const &, value_type_, thread_index_type_, wait_capped_t = {}) const noexcept {
        __asm__ __volatile__("yield");
    }

    /** Sleeps until a store clears the monitor, for a single-word loop. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_>
    inline void operator()(watched_type_ const &watched, value_type_ const observed, thread_index_type_,
                           wait_uncapped_t) const noexcept {
        if (!arm64_arm_monitor(watched_address(watched), observed)) return;
        __asm__ __volatile__("wfe" ::: "memory");
    }

    /** One uncapped monitored wait on @p watched while it reads @p observed. May return early, so
     *  the caller loops on its own condition. */
    template <typename watched_type_, typename value_type_>
    inline void wait_until_changed(watched_type_ const &watched, value_type_ const observed) const noexcept {
        (*this)(watched, observed, std::size_t {0}, wait_uncapped_k);
    }

    /** Wakes nobody: the store that changed the word already ended every monitored wait on it. */
    template <typename watched_type_>
    inline void notify_waiters(watched_type_ const &) const noexcept {}
};
#endif // FORKUNION_TARGET_ARM64_WFE

#if FORKUNION_TARGET_ARM64_WFET

/**
 *  @brief On AArch64, a monitored wait built on the @c WFET "Wait For Event, Timed" instruction.
 *
 *  @c LDAXR arms this core's exclusive monitor on the watched word; @c WFET then places the core
 *  into light sleep until @b any core's store to that line clears the monitor as an event, or the
 *  timeout expires. The store @b pushes the waiter awake through the cache-coherence transaction,
 *  rather than the waiter polling for it - on an Apple M5 this wakes in ~42ns, faster than a bare
 *  @c YIELD spin, while the core is clock-gated. The timeout is the belt: a fork-join loop can
 *  watch two independent lines while the monitor arms only one, and the cap bounds how late a
 *  change to the @b other line is noticed.
 *
 *  @c WFET clock-gates the core to save @b dynamic power. It does @b not lower voltage, so it saves
 *  no @b static leakage power, and it does @b not release the core to the OS scheduler: the thread
 *  stays runnable and no sibling can be placed on it. A real retention or power-down C-state needs
 *  firmware - <tt>PSCI CPU_SUSPEND</tt> via @c SMC at EL3. This is a power hint for a busy core.
 *
 *  @note @c WFET is hand-encoded with <tt>.inst</tt> because <tt>target("arch=armv8-a+wfxt")</tt> breaks Apple
 *      Clang and neither compiler defines a @c WFxT feature macro. It is reached only when
 *      @c capability_arm64_wfet_k reports @c FEAT_WFxT at runtime.
 */
struct arm64_wfet_t {
    static constexpr capabilities_t capability_k = capability_arm64_wfet_k;

    /** Waits with a ~1 micro-second cap, for a loop that also guards another line. Accepts a
     *  @c std::atomic object or a bare @c std::atomic_ref-owned word alike. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_>
    inline void operator()(watched_type_ const &watched, value_type_ const observed, thread_index_type_,
                           wait_capped_t = {}) const noexcept {
        if (!arm64_arm_monitor(watched_address(watched), observed)) return;
        wfet_one_micro_();
    }

    /** Waits with no cap, for a single-word loop where the armed line is the only wake source. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_>
    inline void operator()(watched_type_ const &watched, value_type_ const observed, thread_index_type_,
                           wait_uncapped_t) const noexcept {
        if (!arm64_arm_monitor(watched_address(watched), observed)) return;
        // `WFE` returns on the monitor-clearing store; Apple's event stream is a periodic safety net.
        __asm__ __volatile__("wfe" ::: "memory");
    }

    /** One uncapped monitored wait on @p watched while it reads @p observed. May return early, so
     *  the caller loops on its own condition. */
    template <typename watched_type_, typename value_type_>
    inline void wait_until_changed(watched_type_ const &watched, value_type_ const observed) const noexcept {
        (*this)(watched, observed, std::size_t {0}, wait_uncapped_k);
    }

    /** Wakes nobody: the store that changed the word already ended every monitored wait on it. */
    template <typename watched_type_>
    inline void notify_waiters(watched_type_ const &) const noexcept {}

  private:
    /** Enters a timed wait with a deadline ~1 micro-second ahead of the generic timer. */
    static inline void wfet_one_micro_() noexcept {
        std::uint64_t cntfrq_el0, cntvct_el0;
        // Read the timer frequency (ticks per second)
        __asm__ __volatile__("mrs %0, CNTFRQ_EL0" : "=r"(cntfrq_el0));
        // Convert one micro-second to timer ticks
        std::uint64_t const ticks_per_us = cntfrq_el0 / 1'000'000;
        // Fetch current counter value and build the deadline
        __asm__ __volatile__("mrs %0, CNTVCT_EL0" : "=r"(cntvct_el0));
        std::uint64_t const deadline = cntvct_el0 + ticks_per_us;
        // We want to enter a timed wait as `WFET <Xt>`, but current compilers reject the mnemonic:
        //
        //      __asm__ __volatile__("wfet %x0\n\t" : : "r"(deadline) : "memory", "cc");
        //
        // So instead, we encode the instruction manually as `D50310XX`, where XX encodes the lower
        // bits of Xt - the deadline register number.
        __asm__ __volatile__(    //
            "mov x0, %0\n"       // move the deadline to x0
            ".inst 0xD5031000\n" // wfet x0
            :
            : "r"(deadline)
            : "x0", "memory", "cc");
    }
};

#endif // FORKUNION_TARGET_ARM64_WFET

#if FORKUNION_TARGET_RISCV64_PAUSE

/** On RISC-V, the @c Zihintpause spin-wait hint. */
struct riscv64_pause_t {
    static constexpr capabilities_t capability_k = capability_riscv64_pause_k;

    /** Any waited word - a @c std::atomic object or a bare address - the hint watches nothing. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_,
              typename bound_type_ = wait_capped_t>
    inline void operator()(watched_type_ const &, value_type_, thread_index_type_, bound_type_ = {}) const noexcept {
        // Zihintpause `PAUSE` is `FENCE W, 0`; the mnemonic needs `-march=...+zihintpause` to assemble,
        // so the fixed encoding is emitted directly - it decodes as a no-op fence on cores without it.
        __asm__ __volatile__(".4byte 0x0100000f");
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
#endif // FORKUNION_TARGET_RISCV64_PAUSE

#if FORKUNION_TARGET_RISCV64_WRS

/**
 *  @brief On RISC-V @c Zawrs, a monitored wait built on @c LR + <tt>WRS.STO</tt>.
 *
 *  <tt>LR.W</tt> / <tt>LR.D</tt> arms a reservation on the watched word - the same reservation an @c LR and @c SC
 *  pair would use - and reads its current value; <tt>WRS.STO</tt> "Wait-for-Reservation-Set, Short
 *  TimeOut" then parks the hart until @b any other hart's store breaks the reservation as an event,
 *  an interrupt arrives, or an implementation-bounded timeout elapses. The store @b pushes the
 *  waiter awake, exactly like AArch64's @c LDAXR and @c WFET, and the bounded timeout is the same
 *  belt for a loop that guards two words while the reservation covers one.
 *
 *  RISC-V has @c LR only at word and double-word width, so a 1- or 2-byte watch falls back to the
 *  @c Zihintpause spin - which the pool never needs, as its loops watch the 32-bit mood and the
 *  register-width epoch.
 *
 *  @note Like ARM's @c WFE, this clock-gates and saves dynamic power only; it never releases the
 *      hart to a scheduler. Its sibling <tt>WRS.NTO</tt> "No TimeOut" waits unbounded for one-word loops.
 *
 *  @note <tt>WRS.STO</tt> is @b manually encoded as <tt>.4byte 0x01d00073</tt> so the surrounding build needs no
 *      <tt>-march=...+zawrs</tt> assembler support; @c LR is plain @c A-extension, present on any core
 *      that would carry @c Zawrs.
 *
 *  @warning Hand-encoded and not exercised on @c Zawrs silicon in this tree;
 *      @c capability_riscv64_wrs_k, the kernel's @c hwprobe word, gates its selection at runtime.
 */
struct riscv64_wrs_t {
    static constexpr capabilities_t capability_k = capability_riscv64_wrs_k;

    /** Waits with the implementation-bounded short timeout, for a loop that also guards another
     *  line. Accepts a @c std::atomic object or a bare @c std::atomic_ref-owned word alike. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_>
    inline void operator()(watched_type_ const &watched, value_type_ const observed, thread_index_type_,
                           wait_capped_t = {}) const noexcept {
        if (!arm_reservation_(watched_address(watched), observed)) return;
        // WRS.STO: wait for the reservation set, short bounded timeout.
        __asm__ __volatile__(".4byte 0x01d00073" ::: "memory");
    }

    /** Waits unbounded, for a single-word loop where the reservation is the only wake source. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_>
    inline void operator()(watched_type_ const &watched, value_type_ const observed, thread_index_type_,
                           wait_uncapped_t) const noexcept {
        if (!arm_reservation_(watched_address(watched), observed)) return;
        // WRS.NTO: wait for the reservation set, no timeout.
        __asm__ __volatile__(".4byte 0x00d00073" ::: "memory");
    }

    /** One uncapped monitored wait on @p watched while it reads @p observed. May return early, so
     *  the caller loops on its own condition. */
    template <typename watched_type_, typename value_type_>
    inline void wait_until_changed(watched_type_ const &watched, value_type_ const observed) const noexcept {
        (*this)(watched, observed, std::size_t {0}, wait_uncapped_k);
    }

    /** Wakes nobody: the store that changed the word already ended every monitored wait on it. */
    template <typename watched_type_>
    inline void notify_waiters(watched_type_ const &) const noexcept {}

  private:
    /**
     *  @brief Arms a reservation on the word at @p watched_address, reporting whether to wait.
     *  @return true if the reservation is set and the word still holds @p observed - proceed to
     *      @c WRS, false if the word moved or the width lacks @c LR, then a @c pause spun instead.
     *
     *  It only ever needs the address and the bit pattern, so both @c std::atomic objects and
     *  in-place @c std::atomic_ref-owned words route here.
     */
    template <typename value_type_>
    static inline bool arm_reservation_(void const *watched_address, value_type_ const observed) noexcept {

        // Compare bit patterns, so an enum or any trivially-copyable word works unchanged.
        std::uint64_t observed_bits = 0;
        copy_bytes(&observed, reinterpret_cast<value_type_ *>(&observed_bits));

        if constexpr (sizeof(value_type_) == 8) {
            // Arm the reservation and read the double-word.
            std::uint64_t current_bits;
            __asm__ __volatile__("lr.d %0, (%1)" : "=r"(current_bits) : "r"(watched_address) : "memory");
            // The word moved between the caller's check and our load: return and let the caller re-check.
            return current_bits == observed_bits;
        }
        else if constexpr (sizeof(value_type_) == 4) {
            // LR.W sign-extends into the register, so mask to 32 bits before comparing.
            std::uint64_t current_bits;
            __asm__ __volatile__("lr.w %0, (%1)" : "=r"(current_bits) : "r"(watched_address) : "memory");
            return (current_bits & 0xffffffffull) == (observed_bits & 0xffffffffull);
        }
        else {
            // No sub-word LR exists, so fall back to the pause hint and skip the `WRS`. Same fixed
            // Zihintpause encoding as `riscv64_pause_t` - the mnemonic needs `+zihintpause`.
            __asm__ __volatile__(".4byte 0x0100000f");
            return false;
        }
    }
};
#endif // FORKUNION_TARGET_RISCV64_WRS

#if FORKUNION_TARGET_PPC64_YIELD

/** On Power, a beat at low hardware-thread priority and back to medium, which hands the core's
 *  issue slots to the SMT siblings, as Linux's @c cpu_relax does before ISA 3.1. */
struct ppc64_yield_t {
    static constexpr capabilities_t capability_k = capability_ppc64_yield_k;

    /** Any waited word - a @c std::atomic object or a bare address - the hint watches nothing. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_,
              typename bound_type_ = wait_capped_t>
    inline void operator()(watched_type_ const &, value_type_, thread_index_type_, bound_type_ = {}) const noexcept {
        __asm__ __volatile__("or 1,1,1\n\tor 2,2,2");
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
#endif // FORKUNION_TARGET_PPC64_YIELD

#if FORKUNION_TARGET_PPC64_PAUSE

/** On ISA 3.1 Power, @c pause_short: a timed pause like x86 @c PAUSE, which Linux's @c cpu_relax
 *  prefers there. Illegal before POWER10, so @c capability_ppc64_pause_k gates its selection. */
struct ppc64_pause_t {
    static constexpr capabilities_t capability_k = capability_ppc64_pause_k;

    /** Any waited word - a @c std::atomic object or a bare address - the hint watches nothing. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_,
              typename bound_type_ = wait_capped_t>
    inline void operator()(watched_type_ const &, value_type_, thread_index_type_, bound_type_ = {}) const noexcept {
        // `wait 2,0` is encoded directly, as Linux's `PPC_WAIT` does, so any assembler takes it.
        __asm__ __volatile__(".4byte 0x7c40003c");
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
#endif // FORKUNION_TARGET_PPC64_PAUSE

#if FORKUNION_TARGET_WASM_WAIT

/**
 *  @brief On WebAssembly threads, worker waits that sleep in @c memory.atomic.wait.
 *
 *  Unlike a cache-line monitor, @c memory.atomic.wait is not woken by a plain store, only by
 *  @c memory.atomic.notify on the same address, so a 32- or 64-bit wait ends on a releasing write
 *  through @c wasm_atomic_ref, which notifies, or on its 1 micro-second timeout, which bounds how
 *  late any other change is seen, so a pool over this waiter must take @c wasm_atomic_ref as its
 *  atomic reference, or its 32- and 64-bit waits end only on that timeout. Uncapped waits spin
 *  instead: the pool's caller waits uncapped, and in a browser that is the main thread, where
 *  @c memory.atomic.wait traps.
 *
 *  WebAssembly has @c memory.atomic.wait only at 32- and 64-bit width, so a watch of 1 or 2 bytes
 *  spins and never sleeps, whatever thread it runs on.
 *
 *  @warning Capped 32- and 64-bit waits trap on a browser's main thread, so only a 1- or 2-byte
 *      watch, like @c spin_mutex's @c bool flag, is safe to contend there.
 */
struct wasm_wait_t {
    static constexpr capabilities_t capability_k = capabilities_unknown_k;

    /** Sleeps a 32- or 64-bit watch until a @c wasm_atomic_ref releasing write or a 1 micro-second
     *  timeout, for a loop guarding another line too; a 1- or 2-byte watch returns at once, and its
     *  caller spins on it. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_>
    inline void operator()(watched_type_ const &watched, value_type_ const observed, thread_index_type_,
                           wait_capped_t = {}) const noexcept {
        static_assert(sizeof(value_type_) <= 8, "wasm waits on at most a 64-bit word");
        if constexpr (sizeof(value_type_) == 4) {
            void *const address = const_cast<void *>(watched_address(watched));
            int observed_bits = 0;
            copy_bytes(&observed, reinterpret_cast<value_type_ *>(&observed_bits));
            __builtin_wasm_memory_atomic_wait32(static_cast<int *>(address), observed_bits, 1000);
        }
        else if constexpr (sizeof(value_type_) == 8) {
            void *const address = const_cast<void *>(watched_address(watched));
            long long observed_bits = 0;
            copy_bytes(&observed, reinterpret_cast<value_type_ *>(&observed_bits));
            __builtin_wasm_memory_atomic_wait64(static_cast<long long *>(address), observed_bits, 1000);
        }
    }

    /** Spins, since the uncapped waiter may be a browser's main thread. */
    template <typename watched_type_, typename value_type_, typename thread_index_type_>
    inline void operator()(watched_type_ const &, value_type_, thread_index_type_, wait_uncapped_t) const noexcept {}

    /** One uncapped turn while @p watched reads @p observed, which spins. Returns at once, so the
     *  caller loops on its own condition. */
    template <typename watched_type_, typename value_type_>
    inline void wait_until_changed(watched_type_ const &watched, value_type_ const observed) const noexcept {
        (*this)(watched, observed, std::size_t {0}, wait_uncapped_k);
    }

    /** Wakes nobody: an uncapped wait never sleeps on the word. */
    template <typename watched_type_>
    inline void notify_waiters(watched_type_ const &) const noexcept {}
};
#endif // FORKUNION_TARGET_WASM_WAIT

/**
 *  @brief The fastest waiter this translation unit may use with @b no runtime feature probe.
 *
 *  Reads each rung's <tt>FORKUNION_TARGET_\<CAPABILITY\></tt> alone, which in a unit that dispatches
 *  nothing is the compilation target's promise, so the pick can never be illegal there. In a unit
 *  that dispatches at runtime - one with the probe verdicts or @c FORKUNION_RUNTIME_DISPATCH - the
 *  bit is what the toolchain builds and the alias resolves to the newest buildable rung, so such a
 *  unit names its waiter per CPU class instead. No compiler publishes a macro for @c WFxT, so the
 *  AArch64 monitored rung is reached only where the build vouches for it.
 */
#if FORKUNION_TARGET_X8664_TPAUSE
using preferred_yield_t = x86_tpause_t;
#elif FORKUNION_TARGET_X8664_PAUSE
using preferred_yield_t = x86_pause_t;
#elif FORKUNION_TARGET_ARM64_WFET
using preferred_yield_t = arm64_wfet_t;
#elif FORKUNION_TARGET_ARM64_WFE
using preferred_yield_t = arm64_wfe_t;
#elif FORKUNION_TARGET_ARM64_YIELD
using preferred_yield_t = arm64_yield_t;
#elif FORKUNION_TARGET_RISCV64_WRS
using preferred_yield_t = riscv64_wrs_t;
#elif FORKUNION_TARGET_RISCV64_PAUSE
using preferred_yield_t = riscv64_pause_t;
#elif FORKUNION_TARGET_PPC64_PAUSE
using preferred_yield_t = ppc64_pause_t;
#elif FORKUNION_TARGET_PPC64_YIELD
using preferred_yield_t = ppc64_yield_t;
#elif FORKUNION_TARGET_WASM_WAIT
using preferred_yield_t = wasm_wait_t;
#else
using preferred_yield_t = standard_yield_t;
#endif

#if FORKUNION_TARGET_X8664_CLDEMOTE

/**
 *  @brief x86 cache hints: @c CLDEMOTE toward the LLC, @c PREFETCHW for write-intent promotion,
 *      @c PREFETCHT1 for read-intent prefetching into L2.
 *  @note Both live in hint or reserved-NOP space, so neither can fault on any x86-64 part; whether
 *      @c CLDEMOTE actually bites is reported by @c capability_x86_cldemote_k - detected, never
 *      dispatched on. Hand-assembled so stock toolchains need no @c -mcldemote / @c -mprfchw;
 *      MSVC encodes the same bytes through @c _mm_cldemote and @c _m_prefetchw, no @c /arch needed.
 */
struct x86_cache_hints_t {
    static constexpr capabilities_t capability_k = capability_x86_cldemote_k;
    inline void operator()(void const *address, demote_line_t) const noexcept {
#if FORKUNION_HAS_INLINE_ASM_
        __asm__ __volatile__(".byte 0x0f, 0x1c, 0x00" ::"a"(address) : "memory"); // ? `cldemote (%rax)`
#else
        _mm_cldemote(address); // ? The same `0F 1C /0` hint; `<immintrin.h>`, VS 2019 16.2+
#endif
    }
    inline void operator()(void const *address, promote_line_t) const noexcept {
#if FORKUNION_HAS_INLINE_ASM_
        __asm__ __volatile__(".byte 0x0f, 0x0d, 0x08" ::"a"(address) : "memory"); // ? `prefetchw (%rax)`
#else
        _m_prefetchw(address); // ? `<intrin.h>`; PREFETCHW is a Windows 8.1 x64 install requirement
#endif
    }
    inline void operator()(void const *address, prefetch_line_t) const noexcept {
#if FORKUNION_HAS_INLINE_ASM_
        __asm__ __volatile__("prefetcht1 (%0)" ::"r"(address) : "memory");
#else
        _mm_prefetch(static_cast<char const *>(address), _MM_HINT_T1); // ? `prefetcht1 [rcx]`; `<intrin.h>`
#endif
    }
};
#endif // FORKUNION_TARGET_X8664_CLDEMOTE

#if FORKUNION_TARGET_ARM64_DC_CVAC

/**
 *  @brief AArch64 cache hints: <tt>DC CVAC</tt> cleans to the coherency point, <tt>PRFM PSTL1KEEP</tt> promotes,
 *      <tt>PRFM PLDL2KEEP</tt> prefetches into L2.
 *  @note There is no demote on Arm - the clean is the nearest thing: the next claimer's snoop finds
 *      a clean line instead of forcing a dirty intervention, at the price of a memory write. The
 *      clean is EL0-legal only where the kernel sets <tt>SCTLR_EL1.UCI</tt>; Linux does, and the
 *      @c FORKUNION_WITH_DEMOTE_CACHE_LINES gate requires @c FORKUNION_OS_LINUX_ on this
 *      architecture. The persistence-targeted <tt>DC CVAP</tt> and <tt>DC CVADP</tt> are deliberately absent:
 *      UNDEFINED without @c FEAT_DPB or @c FEAT_DPB2, and they buy a NUMA hand-off nothing.
 */
struct arm64_cache_hints_t {
    static constexpr capabilities_t capability_k = capability_arm64_dc_cvac_k;
    inline void operator()(void const *address, demote_line_t) const noexcept {
        __asm__ __volatile__("dc cvac, %0" ::"r"(address) : "memory");
    }
    inline void operator()(void const *address, promote_line_t) const noexcept {
        __asm__ __volatile__("prfm pstl1keep, [%0]" ::"r"(address) : "memory");
    }
    inline void operator()(void const *address, prefetch_line_t) const noexcept {
        __asm__ __volatile__("prfm pldl2keep, [%0]" ::"r"(address) : "memory");
    }
};
#endif // FORKUNION_TARGET_ARM64_DC_CVAC

#if FORKUNION_TARGET_ARM64_PRFM

/**
 *  @brief AArch64 promotion and prefetching only, for kernels that keep <tt>SCTLR_EL1.UCI</tt> clear -
 *      Windows and the BSDs do, so an EL0 <tt>DC CVAC</tt> traps there and the demote stays a no-op.
 *  @note Mirrors @c riscv64_cache_hints_t: both are @c PRFM hints that cannot fault anywhere.
 *
 *  MSVC reaches them through @c __prefetch2, whose prfop immediates @c 0b10000 and @c 0b00010
 *  spell PST-L1-KEEP and PLD-L2-KEEP - the same encodings the asm arm emits.
 */
struct arm64_prefetch_cache_hints_t {
    static constexpr capabilities_t capability_k = capabilities_unknown_k;
    inline void operator()(void const *, demote_line_t) const noexcept {}
    inline void operator()(void const *address, promote_line_t) const noexcept {
#if FORKUNION_HAS_INLINE_ASM_
        __asm__ __volatile__("prfm pstl1keep, [%0]" ::"r"(address) : "memory");
#else
        __prefetch2(address, 0x10); // ? `prfm pstl1keep, [x0]`; `<intrin.h>`, VS 2019 16.1+
#endif
    }
    inline void operator()(void const *address, prefetch_line_t) const noexcept {
#if FORKUNION_HAS_INLINE_ASM_
        __asm__ __volatile__("prfm pldl2keep, [%0]" ::"r"(address) : "memory");
#else
        __prefetch2(address, 0x02); // ? `prfm pldl2keep, [x0]`; `<intrin.h>`, VS 2019 16.1+
#endif
    }
};
#endif // FORKUNION_TARGET_ARM64_PRFM

#if FORKUNION_TARGET_RISCV64_ZICBOP

/**
 *  @brief RISC-V promotion and prefetching only: <tt>prefetch.w</tt> and <tt>prefetch.r</tt> are <tt>ORI x0, ...</tt>
 *      hints that cannot fault, with or without Zicbop silicon.
 *  @note The <tt>cbo.clean</tt> demote is deliberately a no-op here: it raises illegal-instruction unless
 *      the kernel set <tt>senvcfg.CBCFE</tt>, which only @c hwprobe can attest at runtime - so it belongs
 *      to a runtime-dispatch tier behind @c capability_riscv64_zicbom_k, not a compile-time policy.
 */
struct riscv64_cache_hints_t {
    static constexpr capabilities_t capability_k = capabilities_unknown_k;
    inline void operator()(void const *, demote_line_t) const noexcept {}
    inline void operator()(void const *address, promote_line_t) const noexcept {
        register void const *address_register __asm__("a0") = address;
        __asm__ __volatile__(".4byte 0x00356013" ::"r"(address_register) : "memory"); // ? `prefetch.w 0(a0)`
    }
    inline void operator()(void const *address, prefetch_line_t) const noexcept {
        register void const *address_register __asm__("a0") = address;
        __asm__ __volatile__(".4byte 0x00156013" ::"r"(address_register) : "memory"); // ? `prefetch.r 0(a0)`
    }
};
#endif // FORKUNION_TARGET_RISCV64_ZICBOP

#if FORKUNION_TARGET_RISCV64_ZICBOM

/**
 *  @brief RISC-V cache hints where @c hwprobe attested Zicbom: <tt>cbo.clean</tt> writes the dirty block
 *      back toward another cache or memory, and <tt>prefetch.w</tt> promotes with write intent.
 *  @note Never selected at compile time - <tt>cbo.clean</tt> raises illegal-instruction unless the kernel
 *      set <tt>senvcfg.CBCFE</tt>, which only the @c capability_riscv64_zicbom_k runtime bit can attest -
 *      so this functor is reachable exclusively through the C ABI's runtime cascade.
 */
struct riscv64_cbo_cache_hints_t {
    static constexpr capabilities_t capability_k = capability_riscv64_zicbom_k;
    inline void operator()(void const *address, demote_line_t) const noexcept {
        register void const *address_register __asm__("a0") = address;
        __asm__ __volatile__(".4byte 0x0015200f" ::"r"(address_register) : "memory"); // ? `cbo.clean (a0)`
    }
    inline void operator()(void const *address, promote_line_t) const noexcept {
        register void const *address_register __asm__("a0") = address;
        __asm__ __volatile__(".4byte 0x00356013" ::"r"(address_register) : "memory"); // ? `prefetch.w 0(a0)`
    }
    inline void operator()(void const *address, prefetch_line_t) const noexcept {
        register void const *address_register __asm__("a0") = address;
        __asm__ __volatile__(".4byte 0x00156013" ::"r"(address_register) : "memory"); // ? `prefetch.r 0(a0)`
    }
};
#endif // FORKUNION_TARGET_RISCV64_ZICBOM

/*  One deterministic cache-hints policy per build, mirroring @c preferred_yield_t: the gate is the
 *  Layer-2 tri-state, never runtime silicon - everything a selected functor emits is trap-free
 *  wherever its gate holds, so no dispatch and no reporting bit ever guards an emission.  */
#if FORKUNION_WITH_DEMOTE_CACHE_LINES && FORKUNION_TARGET_X8664_CLDEMOTE

/** Both directions: @c CLDEMOTE demotes, @c PREFETCHW promotes. */
using preferred_cache_hints_t = x86_cache_hints_t;
#elif FORKUNION_WITH_DEMOTE_CACHE_LINES && FORKUNION_TARGET_ARM64_DC_CVAC

/** Both directions: <tt>DC CVAC</tt> cleans, <tt>PRFM PSTL1KEEP</tt> promotes. */
using preferred_cache_hints_t = arm64_cache_hints_t;
#elif FORKUNION_WITH_PROMOTE_CACHE_LINES && FORKUNION_TARGET_ARM64_PRFM

/** Windows/BSD: the clean traps, the hint stays. */
using preferred_cache_hints_t = arm64_prefetch_cache_hints_t;
#elif FORKUNION_WITH_PROMOTE_CACHE_LINES && FORKUNION_TARGET_RISCV64_ZICBOP

/** RISC-V: <tt>cbo.clean</tt> needs a runtime probe, so only the Zicbop prefetches remain. */
using preferred_cache_hints_t = riscv64_cache_hints_t;
#else

/** Neither gate holds, or the ISA has no trap-free hint: both directions are no-ops. */
using preferred_cache_hints_t = standard_cache_hints_t;
#endif

#if FORKUNION_ARCH_X8664_

/**
 *  @brief The instruction-level bits this x86 offers, read from @c CPUID in leaf order: the spin
 *      hint, the monitored wait, the cache-line hint, then the atomics.
 *  @note A leaf is read only where the part declares it: Intel answers an out-of-range leaf with
 *      the highest basic leaf's registers, so a blind read of leaf 7 on a pre-Haswell part would
 *      flag features from unrelated bits.
 */
inline capabilities_t x86_cpu_capabilities() noexcept {
    capabilities_t caps = capability_x86_pause_k;
    if (cpuid(0u, 0).eax < 7u) return caps;
    // Leaf 7, sub-leaf 0, ECX: WAITPKG backing `TPAUSE` is bit 5; CLDEMOTE is bit 25, reported for
    // Sapphire-Rapids-class parts and never gating emission, which `preferred_cache_hints_t` decides.
    cpuid_registers_t const leaf7 = cpuid(7u, 0);
    if (leaf7.ecx & (1u << 5)) caps |= capability_x86_tpause_k;
    if (leaf7.ecx & (1u << 25)) caps |= capability_x86_cldemote_k;
    // Leaf 7, sub-leaf 1, EAX - declared by sub-leaf 0's EAX: CMPCCXADD is bit 7, RAO-INT is bit 3.
    if (leaf7.eax < 1u) return caps;
    cpuid_registers_t const leaf7_1 = cpuid(7u, 1);
    if (leaf7_1.eax & (1u << 7)) caps |= capability_x86_cmpccxadd_k;
    if (leaf7_1.eax & (1u << 3)) caps |= capability_x86_raoint_k;
    return caps;
}

#elif FORKUNION_ARCH_ARM64_

#if FORKUNION_OS_APPLE_

/** One boolean @c sysctl of the <tt>hw.optional.arm.FEAT_*</tt> family, @c false for an unknown key. */
inline bool apple_sysctl_flag(char const *name) noexcept {
    int value = 0;
    std::size_t size = sizeof(value);
    return ::sysctlbyname(name, &value, &size, nullptr, 0) == 0 && value != 0;
}
#elif (FORKUNION_OS_LINUX_ || FORKUNION_OS_FREEBSD_) && FORKUNION_HAS_INLINE_ASM_

/** A four-bit field of an @c ID_AA64* register, as the kernel's @c MRS emulation shows it to
 *  EL0. */
constexpr std::uint64_t arm64_id_field(std::uint64_t id_register, unsigned lsb) noexcept {
    return (id_register >> lsb) & 0xFu;
}
#endif

/**
 *  @brief The instruction-level bits this AArch64 offers: the spin hint, the monitored wait, the
 *      cache-line hint, then the atomics - each a kernel attestation, never a bare silicon probe.
 *
 *  Apple answers through @c sysctl. Linux and FreeBSD trap and emulate EL0 reads of the @c ID_AA64*
 *  registers, showing only the fields they enabled for user space; Windows answers through
 *  @c IsProcessorFeaturePresent, which names the two atomic rungs and nothing else; elsewhere
 *  nothing past the hint is claimed. The generic <tt>S\<op0\>_\<op1\>_\<Cn\>_\<Cm\>_\<op2\></tt> encodings assemble
 *  without any @c -march bump, unlike the registers' names.
 */
inline capabilities_t arm64_cpu_capabilities() noexcept {
    capabilities_t caps = capability_arm64_yield_k | capability_arm64_prfm_k;
#if FORKUNION_OS_APPLE_
    if (apple_sysctl_flag("hw.optional.arm.FEAT_WFxT")) caps |= capability_arm64_wfet_k;
    if (apple_sysctl_flag("hw.optional.arm.FEAT_LSE")) caps |= capability_arm64_lse_k;
    if (apple_sysctl_flag("hw.optional.arm.FEAT_LRCPC")) caps |= capability_arm64_rcpc_k;
#elif (FORKUNION_OS_LINUX_ || FORKUNION_OS_FREEBSD_) && FORKUNION_HAS_INLINE_ASM_
    constexpr unsigned long hwcap_cpuid_k = 1ul << 11; // `HWCAP_CPUID`
#if FORKUNION_OS_LINUX_
    caps |= capability_arm64_dc_cvac_k; // ? `DC CVAC` is base ISA; Linux sets `SCTLR_EL1.UCI`, so EL0 may issue it
    unsigned long const hwcap = ::getauxval(AT_HWCAP);
#else
    unsigned long hwcap = 0;
    ::elf_aux_info(AT_HWCAP, &hwcap, sizeof(hwcap));
#endif
    // ? Without `HWCAP_CPUID` the kernel does not emulate the `mrs` reads below, and they fault
    if (!(hwcap & hwcap_cpuid_k)) return caps;
    std::uint64_t isar0 = 0, isar1 = 0, isar2 = 0;
    __asm__ __volatile__("mrs %0, S3_0_C0_C6_0" : "=r"(isar0));          // `ID_AA64ISAR0_EL1`
    __asm__ __volatile__("mrs %0, S3_0_C0_C6_1" : "=r"(isar1));          // `ID_AA64ISAR1_EL1`
    __asm__ __volatile__("mrs %0, S3_0_C0_C6_2" : "=r"(isar2));          // `ID_AA64ISAR2_EL1`
    if (arm64_id_field(isar2, 0) >= 2) caps |= capability_arm64_wfet_k;  // `WFxT`
    if (arm64_id_field(isar0, 20) >= 2) caps |= capability_arm64_lse_k;  // `Atomic`
    if (arm64_id_field(isar1, 20) >= 1) caps |= capability_arm64_rcpc_k; // `LRCPC`
#elif FORKUNION_OS_WINDOWS_
    // A `PF_ARM_*` name this build's SDK predates is never asked for. There is no bit for `WFxT`.
#if defined(PF_ARM_V81_ATOMIC_INSTRUCTIONS_AVAILABLE)
    if (::IsProcessorFeaturePresent(PF_ARM_V81_ATOMIC_INSTRUCTIONS_AVAILABLE)) caps |= capability_arm64_lse_k;
#endif
#if defined(PF_ARM_V83_LRCPC_INSTRUCTIONS_AVAILABLE)
    if (::IsProcessorFeaturePresent(PF_ARM_V83_LRCPC_INSTRUCTIONS_AVAILABLE)) caps |= capability_arm64_rcpc_k;
#endif
#endif
    return caps;
}

#elif FORKUNION_ARCH_RISCV64_

#if FORKUNION_OS_LINUX_

/** One @c hwprobe answer for @p key, the AND across every online hart, or zero if the kernel
 *  refuses to answer. */
inline std::uint64_t riscv64_hwprobe(std::int64_t key) noexcept {
    constexpr long syscall_number_k = 258; // ? Syscall ABI, so no fresh uapi headers on the build host
    struct {
        std::int64_t key;
        std::uint64_t value;
    } probe {key, 0};
    long const result = ::syscall(syscall_number_k, &probe, static_cast<std::size_t>(1), static_cast<std::size_t>(0),
                                  static_cast<void *>(nullptr), 0u);
    return result == 0 ? probe.value : 0;
}
#endif

/**
 *  @brief The instruction-level bits this RISC-V offers: the spin hint and the A extension, which
 *      every Linux ABI guarantees, then the monitored wait, the cache-line hint and @c amocas from
 *      one @c hwprobe of the @c IMA_EXT_0 key.
 *  @note U-mode has no CSR listing the extensions, so the kernel's word is the only one. A
 *      @c -march flag only says what the compiler was promised, so it sets nothing here.
 */
inline capabilities_t riscv64_cpu_capabilities() noexcept {
    capabilities_t caps = capability_riscv64_pause_k | capability_riscv64_zicbop_k | capability_riscv64_atomic_k;
#if FORKUNION_OS_LINUX_
    constexpr std::int64_t extensions_key_k = 4; // ? `RISCV_HWPROBE_KEY_IMA_EXT_0`
    constexpr std::uint64_t zacas_k = 1ull << 34, zawrs_k = 1ull << 48, zicbom_k = 1ull << 55, zabha_k = 1ull << 58;
    std::uint64_t const extensions = riscv64_hwprobe(extensions_key_k);
    if (extensions & zawrs_k) caps |= capability_riscv64_wrs_k;
    if (extensions & zicbom_k) caps |= capability_riscv64_zicbom_k; // ? Only where `senvcfg.CBCFE` is set
    if (extensions & zacas_k) caps |= capability_riscv64_zacas_k;
    if (extensions & zabha_k) caps |= capability_riscv64_zabha_k;
#endif
    return caps;
}

#elif FORKUNION_ARCH_PPC64_

/** The instruction-level bits this Power offers: the priority hints every core accepts, then
 *  @c pause_short and the atomic memory operations from the ISA level the Linux kernel reports in
 *  @c AT_HWCAP2. Elsewhere nothing past the hints is claimed. */
inline capabilities_t ppc64_cpu_capabilities() noexcept {
    capabilities_t caps = capability_ppc64_yield_k;
#if FORKUNION_OS_LINUX_
    constexpr unsigned long ppc_feature2_arch_3_00_k = 0x00800000ul, ppc_feature2_arch_3_1_k = 0x00040000ul;
    unsigned long const levels = ::getauxval(AT_HWCAP2);
    if (levels & ppc_feature2_arch_3_1_k) caps |= capability_ppc64_pause_k;
    if (levels & ppc_feature2_arch_3_00_k) caps |= capability_ppc64_amo_k;
#endif
    return caps;
}

#endif

/**
 *  @brief The instruction-level bits this CPU and its kernel offer: the spin hint, the monitored
 *      wait, the cache-line hint and the atomics of the ISA in hand.
 *  @sa ram_capabilities for the memory side; together they form @c runtime_capabilities.
 */
inline capabilities_t cpu_capabilities() noexcept {
#if FORKUNION_ARCH_X8664_
    return x86_cpu_capabilities();
#elif FORKUNION_ARCH_ARM64_
    return arm64_cpu_capabilities();
#elif FORKUNION_ARCH_RISCV64_
    return riscv64_cpu_capabilities();
#elif FORKUNION_ARCH_PPC64_
    return ppc64_cpu_capabilities();
#else
    return capabilities_unknown_k;
#endif
}

#if FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN && FORKUNION_OS_LINUX_

/**
 *  @brief Binds @p size_bytes starting at @p ptr to the single memory domain @p memory_domain_id.
 *  @param[in] mode An @c MPOL_* policy, already OR-ed with whatever mode flags the caller wants.
 *  @note Lives here, not beside its allocator callers, because this is the last header both
 *      <tt>topology.hpp</tt> and <tt>allocators.hpp</tt> see - so the @c maxnode quirk below is spelled once.
 */
inline status_t linux_bind_range_to_domain(void *ptr, std::size_t size_bytes, memory_domain_id_t memory_domain_id,
                                           int mode) noexcept {
    if (memory_domain_id < 0 || static_cast<std::size_t>(memory_domain_id) >= max_memory_domains_k)
        return status_t::invalid_argument_k;
    std::size_t const bit = static_cast<std::size_t>(memory_domain_id);
    std::size_t const bits_per_word = sizeof(unsigned long) * 8;
    unsigned long node_mask[nodemask_words_k] {};
    node_mask[bit / bits_per_word] = 1ul << (bit % bits_per_word);
    // ! `+ 1`: the manual says the mask holds "up to `maxnode`" bits, but the kernel decrements it
    // ! before sizing, so the exact width masks the top bit back off and the bind silently fails.
    return ::syscall(SYS_mbind, ptr, size_bytes, mode, node_mask, max_memory_domains_k + 1, 0) == 0
               ? status_t::success_k
               : status_t::permission_denied_k;
}

/** Probes whether this process may actually place memory - a kernel that offers @c mbind still
 *  lets seccomp or a cgroup <tt>cpuset.mems</tt> refuse it, and only the call itself can say. */
inline bool linux_can_place_memory_on_domain() noexcept {
    std::size_t const page_bytes = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    void *probe = ::mmap(nullptr, page_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (probe == MAP_FAILED) return false;
    // ? Node 0, always present where a topology exists. Bare `MPOL_BIND` - this asks only whether the
    // ? kernel will place at all, not about a mode flag no caller requested.
    bool const bound = succeeded(linux_bind_range_to_domain(probe, page_bytes, memory_domain_id_t {0}, mpol_bind_k));
    ::munmap(probe, page_bytes);
    return bound;
}
#endif

/**
 *  @brief The memory-placement facilities this machine offers - NUMA and huge/large pages.
 *  @sa cpu_capabilities for the busy-wait side; together they form @c runtime_capabilities.
 */
inline capabilities_t ram_capabilities() noexcept {
    capabilities_t caps = capabilities_unknown_k;

#if FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN && FORKUNION_OS_WINDOWS_
    // Windows always exposes the NUMA placement API (`VirtualAllocExNuma`); a single-node box simply
    // reports one node. Large-page availability hinges on a privilege the caller may not hold, so it
    // is probed by its minimum page size rather than a directory.
    caps |= capability_place_memory_on_domain_k;
    if (::GetLargePageMinimum() != 0) caps |= capability_place_huge_pages_on_domain_k;

#elif FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN && FORKUNION_OS_LINUX_
    // NUMA placement is claimed only when a real one-page `mbind` succeeds - which subsumes every
    // weaker question, including the one `numa_available` used to be asked here.
    if (linux_can_place_memory_on_domain()) caps |= capability_place_memory_on_domain_k;

    // Huge pages are placed *on a domain*, so this capability cannot outlast memory placement itself -
    // the prerequisite the compile-time layer spells with an `#error`. A host that mounts the hugepages
    // sysfs but refuses `mbind` - a seccomp sandbox, a restricted container, qemu-user - must not report
    // the impossible pair, or a caller that trusts the runtime set walks into a placement that cannot work.
    if (caps & capability_place_memory_on_domain_k) {
        DIR *hugepages_dir = ::opendir("/sys/kernel/mm/hugepages");
        if (hugepages_dir) {
            caps |= capability_place_huge_pages_on_domain_k;
            ::closedir(hugepages_dir);
        }
    }

    // Check for transparent huge pages
    {
        FILE *thp_enabled = ::fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
        if (thp_enabled) {
            char thp_status[64];
            if (::fgets(thp_status, sizeof(thp_status), thp_enabled))
                // THP is enabled if we see "[always]" or "[madvise]" in the output
                if (::strstr(thp_status, "[always]") || ::strstr(thp_status, "[madvise]"))
                    // THP is available and enabled - huge pages capability confirmed
                    caps |= capability_huge_transparent_pages_k;
            ::fclose(thp_enabled);
        }
    }

#elif FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN && FORKUNION_OS_FREEBSD_
    // The domainset syscalls always ship with the kernel; `vm.ndomains` answers whether it reports
    // any memory domains to place on. Superpages ride along: `MAP_ALIGNED_SUPER` is an alignment
    // hint with a base-page fallback, so claiming it can never promise more than the kernel honours.
    {
        int domains = 0;
        std::size_t domains_size = sizeof(domains);
        if (::sysctlbyname("vm.ndomains", &domains, &domains_size, nullptr, 0) == 0 && domains >= 1)
            caps |= capability_place_memory_on_domain_k | capability_place_huge_pages_on_domain_k;
    }

#endif // FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN

    return caps;
}

/**
 *  @brief Which features this machine turned out to offer, probing the CPU and the memory system.
 *  @sa comptime_capabilities for what this build is able to ask for in the first place.
 */
inline capabilities_t runtime_capabilities() noexcept { return cpu_capabilities() | ram_capabilities(); }

/**
 *  @brief Which kernel facilities this unit was built to use, one bit per @c FORKUNION_WITH_*.
 *  @sa runtime_capabilities for what the machine underneath turned out to offer.
 *
 *  Consult it before reaching for a domain-aware API. Without
 *  @c capability_colocate_pools_on_domain_k there is no @c colocated_pool to spawn and no
 *  @c linux_numa_allocator to construct, and a caller has no other way to tell that apart from a
 *  machine that merely has one compute domain.
 *
 *  These are the @b same facility bits @c runtime_capabilities reports, asked the other way: this
 *  says the code was compiled, that says the machine offers it, and a facility is usable only
 *  where both agree.
 */
constexpr capabilities_t comptime_capabilities() noexcept {
    // Both arms of each `?:` are `capabilities_t`, so there is no enumerator-versus-`0` mismatch for
    // `-Wextra` to object to, and `operator|` folds them into the result.
    return                                                                               //
        (FORKUNION_WITH_OS_THREADS ? capability_os_threads_k : capabilities_unknown_k) | //
        (FORKUNION_WITH_TOPOLOGY ? capability_topology_k : capabilities_unknown_k) |     //
        (FORKUNION_WITH_PLACE_THREADS_BY_AFFINITY ? capability_place_threads_by_affinity_k : capabilities_unknown_k) |
        (FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS ? capability_place_threads_by_core_class_k
                                                    : capabilities_unknown_k) |
        (FORKUNION_WITH_RESCHEDULE_THREADS_BY_CLASS ? capability_reschedule_threads_by_class_k
                                                    : capabilities_unknown_k) |
        (FORKUNION_WITH_PLACE_MEMORY_ON_DOMAIN ? capability_place_memory_on_domain_k : capabilities_unknown_k) | //
        (FORKUNION_WITH_PLACE_HUGE_PAGES_ON_DOMAIN ? capability_place_huge_pages_on_domain_k : capabilities_unknown_k) |
        (FORKUNION_WITH_COLOCATE_POOLS_ON_DOMAIN ? capability_colocate_pools_on_domain_k : capabilities_unknown_k);
}

} // namespace forkunion
} // namespace ashvardanian
