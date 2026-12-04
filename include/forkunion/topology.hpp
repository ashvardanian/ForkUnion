/**
 *  @file include/forkunion/topology.hpp
 *  @author Ash Vardanian
 *  @date June 6, 2025
 *  @brief The hardware description: memory domains, compute domains, and the topology holding them.
 *  @note Included by <tt>\<forkunion.hpp\></tt>; not meant to be included on its own.
 */
#pragma once
#include "capabilities.hpp"
#if FORKUNION_OS_LINUX_
#include <sys/syscall.h> // `SYS_gettid`, `SYS_sched_getaffinity`
#include <unistd.h>      // `syscall`
#endif

namespace ashvardanian {
namespace forkunion {

#pragma region Thread Identity

/**
 *  @brief The calling thread's identifier, or 1 for the sole thread of a threadless build.
 *  @sa pinned_thread_t::id, which caches it so other threads can read it.
 *
 *  Linux calls it a @c pid_t and hands it out through @c gettid. Darwin has no @c gettid at all,
 *  and spells the same idea @c pthread_threadid_np, returning 64 bits. Both are the number a
 *  scheduler or a profiler will show you; neither is a @c pthread_t.
 */
inline std::uint64_t current_thread_id() noexcept {
#if FORKUNION_OS_LINUX_ && FORKUNION_WITH_OS_THREADS
    // The `gettid()` wrapper only appeared in glibc 2.30; the syscall reaches every libc.
    return static_cast<std::uint64_t>(::syscall(SYS_gettid));
#elif FORKUNION_OS_APPLE_
    std::uint64_t thread_id = 0;
    ::pthread_threadid_np(nullptr, &thread_id);
    return thread_id;
#elif FORKUNION_OS_WINDOWS_ && FORKUNION_WITH_OS_THREADS
    // A `DWORD` that a debugger or Task Manager will show you; distinct from the `HANDLE`.
    return static_cast<std::uint64_t>(::GetCurrentThreadId());
#elif FORKUNION_OS_FREEBSD_
    // The kernel's lwpid, which is what `rtprio_thread` addresses; distinct from the `pthread_t`.
    return static_cast<std::uint64_t>(::pthread_getthreadid_np());
#elif FORKUNION_ARCH_WASM_ && FORKUNION_WITH_OS_THREADS
    // WebAssembly threads have no kernel id, but each `pthread_t` still names one thread.
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(::pthread_self()));
#else
    return 1;
#endif
}

/**
 *  @brief Names the @b calling thread, which is the only thread every platform lets us name.
 *
 *  Linux's @c pthread_setname_np takes a thread and a name, so a spawner can name its workers.
 *  Apple's takes only a name and always renames the caller. Rather than branch on that at every
 *  call, the worker names itself once it is running - the one shape both kernels agree on.
 */
inline void set_current_thread_name([[maybe_unused]] char const *thread_name) noexcept {
#if FORKUNION_OS_LINUX_ && FORKUNION_WITH_OS_THREADS
    (void)::pthread_setname_np(::pthread_self(), thread_name);
#elif FORKUNION_OS_APPLE_
    (void)::pthread_setname_np(thread_name);
#elif FORKUNION_OS_WINDOWS_ && FORKUNION_WITH_OS_THREADS
    // `SetThreadDescription` wants UTF-16 and only exists on Windows 10 1607+. Resolve it at
    // runtime so a binary keeps loading on older Windows, where the name is simply not applied -
    // the same "best effort, never fatal" contract the POSIX paths keep.
    using set_thread_description_t = HRESULT(WINAPI *)(HANDLE, PCWSTR);
    HMODULE const kernel32 = ::GetModuleHandleW(L"kernel32.dll");
    if (!kernel32) return;
    // The `FARPROC`-to-typed-pointer cast is the documented `GetProcAddress` idiom; MSVC's C4191
    // for it is suppressed with the other Windows pragmas up top, and it is clean under
    // `-Wextra`/clang-tidy.
    auto const set_thread_description =
        reinterpret_cast<set_thread_description_t>(::GetProcAddress(kernel32, "SetThreadDescription"));
    if (!set_thread_description) return;

    // POSIX thread names cap at 16 bytes; the same buffer never needs more than 16 wide chars.
    wchar_t wide_name[16] = {};
    int const written =
        ::MultiByteToWideChar(CP_UTF8, 0, thread_name, -1, wide_name, static_cast<int>(std::size(wide_name)));
    if (written <= 0) return; // ? Nothing usable to hand over
    wide_name[std::size(wide_name) - 1] = L'\0';
    (void)set_thread_description(::GetCurrentThread(), wide_name);
#endif
}

/**
 *  @brief Hands every <tt>[low, high]</tt> range in a Linux id list - "0", "0-3", "0,2-4" - to @p visit.
 *  @note One parser for every list the kernel publishes: @c shared_cpu_list, a domain's @c cpulist,
 *      and @c node/online. Ranges arrive inclusive on both ends, as written.
 */
template <typename visitor_type_>
inline void for_each_id_list_range(char const *line, visitor_type_ &&visit) noexcept {
    for (char const *cursor = line; *cursor;) {
        char *next = nullptr;
        long const low = ::strtol(cursor, &next, 10);
        if (next == cursor) break; // ? No number left to parse
        long high = low;
        cursor = next;
        if (*cursor == '-') high = ::strtol(cursor + 1, &next, 10), cursor = next;
        visit(low, high);
        while (*cursor == ',' || *cursor == ' ' || *cursor == '\n') ++cursor;
    }
}

#if FORKUNION_OS_POSIX_

/**
 *  @brief Reads the first line of a @c /sys or @c /proc file into @p line, newline and all.
 *  @return false where the file is absent, empty, or its first line did not fit.
 *  @note Truncation is a failure, not a prefix: a clipped cpulist names fewer cores than the kernel
 *      does, and would read like a complete answer.
 */
inline status_t read_line_at_path(char const *path, std::span<char> line) noexcept {
    FILE *file = ::fopen(path, "r");
    if (!file) return status_t::topology_unavailable_k;
    bool complete = ::fgets(line.data(), static_cast<int>(line.size()), file) != nullptr;
    ::fclose(file);
    if (!complete) return status_t::topology_unavailable_k;
    // Truncation is a failure, not a prefix: a clipped cpulist would read like a complete answer.
    std::size_t const length = std::strlen(line.data());
    if (length == line.size() - 1 && line[line.size() - 2] != '\n') return status_t::topology_unavailable_k;
    return status_t::success_k;
}

#endif // FORKUNION_OS_POSIX_

/**
 *  @brief Upper bound on core IDs this machine may ever report, for sizing masks and names.
 *
 *  Not the same as <tt>hardware_concurrency()</tt> on Linux, where cores can be hot-plugged and the kernel
 *  reserves IDs for cores that are offline right now. Elsewhere the distinction does not exist.
 */
inline std::size_t possible_cores() noexcept {
#if FORKUNION_OS_WINDOWS_
    DWORD const configured = ::GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (configured > 0) return static_cast<std::size_t>(configured);
#elif FORKUNION_OS_POSIX_
    // musl's `_SC_NPROCESSORS_CONF` counts the affinity mask, so Linux reads the reserved IDs.
    char line[1024];
    if (FORKUNION_OS_LINUX_ && succeeded(read_line_at_path("/sys/devices/system/cpu/possible", line))) {
        long highest = -1;
        for_each_id_list_range(line, [&](long, long const high) noexcept { highest = max_of(highest, high); });
        if (highest >= 0) return static_cast<std::size_t>(highest) + 1;
    }
    // ! Not `_SC_NPROCESSORS_ONLN`: a core that is offline right now still owns an ID, and a mask
    // ! sized to the online count would refuse to name it.
    long const configured = ::sysconf(_SC_NPROCESSORS_CONF);
    if (configured > 0) return static_cast<std::size_t>(configured);
#endif
    return std::thread::hardware_concurrency();
}

#pragma endregion Thread Identity

#pragma region Core Masks
/*  Windows addresses a logical processor by (processor group, bit within the group's 64-bit
 *  @c KAFFINITY mask), not by a flat global id. A @c core_id_t therefore packs both, so the free
 *  function @c try_pin_thread_to_cores can rebuild a @c GROUP_AFFINITY from an id alone - no side
 *  table threaded through its signature. The low 6 bits hold the in-group index (a mask is 64 bits,
 *  so the index is 0..63); the remaining bits hold the group number. Everywhere else a @c core_id_t
 *  is still just an opaque, comparable id - only the pinning path decodes it. */
#if FORKUNION_OS_WINDOWS_
inline constexpr int win_core_group_shift_k = 6;
inline constexpr int win_core_index_mask_k = (1 << win_core_group_shift_k) - 1;

/** Logical processors per Windows processor group - the @c KAFFINITY bit-width, a hard ABI cap of
 *  64 @b per @b group, never a cap on total cores - a machine with more uses several groups. */
inline constexpr unsigned win_processors_per_group_k = 1u << win_core_group_shift_k;

inline core_id_t win_encode_core_id(WORD group, unsigned bit) noexcept {
    return static_cast<core_id_t>((static_cast<int>(group) << win_core_group_shift_k) |
                                  (static_cast<int>(bit) & win_core_index_mask_k));
}
inline WORD win_core_group(core_id_t id) noexcept { return static_cast<WORD>(id >> win_core_group_shift_k); }
inline unsigned win_core_index(core_id_t id) noexcept { return static_cast<unsigned>(id & win_core_index_mask_k); }
#endif // FORKUNION_OS_WINDOWS_

/*  The unit each kernel writes its affinity mask in. Deliberately not @c std::uint64_t everywhere:
 *  a glibc @c cpu_set_t is an array of @c __cpu_mask, a FreeBSD @c cpuset_t an array of @c long,
 *  and a Windows @c GROUP_AFFINITY carries one 64-bit @c KAFFINITY. Matching the word keeps the
 *  aliasing below honest on 32-bit and big-endian targets alike. */
#if FORKUNION_OS_WINDOWS_
using core_mask_word_t = KAFFINITY;
#elif FORKUNION_OS_FREEBSD_
using core_mask_word_t = long;
#elif FORKUNION_OS_POSIX_
using core_mask_word_t = unsigned long;
#else
using core_mask_word_t = std::uint64_t;
#endif

/**
 *  @brief A dense bitset over @c core_id_t: the cores a thread may run on, or is confined to.
 *
 *  A machine is not the same thing as the slice of it we were handed. @c taskset, a cgroup
 *  @c cpuset, and a batch scheduler all narrow this set, and @c hardware_concurrency sees none of
 *  them. Sizing a pool from the machine and pinning to cores outside the set either escapes the
 *  restriction or, where the kernel enforces it, crowds every spinning worker onto the few cores
 *  left inside it.
 *
 *  Every platform hands out a dense core id, so one bitset covers them all: Linux and FreeBSD
 *  number logical processors from zero, and Windows packs <tt>(group << 6) | bit</tt> into one integer.
 *
 *  @note Not @c CPU_ALLOC, a @c malloc behind a name, which would both bypass this allocator and
 *      contradict what the library promises.
 *
 *  glibc's @c __sched_cpualloc rounds the count up and tail-calls @c malloc. A @c dynamic_array
 *  sized from <tt>possible_cores()</tt> costs one cold-path allocation and, unlike a fixed @c cpu_set_t,
 *  never stops at glibc's 1024-core @c CPU_SETSIZE.
 */
template <typename allocator_type_ = std::allocator<core_mask_word_t>>
class core_mask {
    static constexpr std::size_t bits_per_word_k = sizeof(core_mask_word_t) * 8;

    /** Backing words of the bitset, one bit per @c core_id_t. */
    dynamic_array<core_mask_word_t, allocator_type_> words_;

  public:
    core_mask() noexcept = default;
    explicit core_mask(allocator_type_ const &allocator) noexcept : words_(allocator) {}

    /**
     *  @brief Upper bound on @c core_id_t values this machine can produce, the width a mask covers.
     *  @note Not <tt>possible_cores()</tt>; Windows ids are <tt>(group << 6) | bit</tt>, so a two-group machine
     *      with 80 processors still emits ids up to 103, and sizing by core count would drop them.
     */
    static std::size_t id_space() noexcept {
#if FORKUNION_OS_WINDOWS_
        WORD const groups = ::GetActiveProcessorGroupCount();
        return static_cast<std::size_t>(groups ? groups : 1) * win_processors_per_group_k;
#elif FORKUNION_OS_LINUX_
        // The raw call returns the bytes of the kernel's cpumask it copied, which libc turns
        // into 0, so ids stay covered where `/sys/devices/system/cpu/possible` is hidden; 8192
        // bits is the largest `CONFIG_NR_CPUS` mainline Linux builds
        core_mask_word_t widest[8192 / bits_per_word_k];
        long const copied = ::syscall(SYS_sched_getaffinity, 0, sizeof(widest), widest);
        return max_of(possible_cores(), copied > 0 ? static_cast<std::size_t>(copied) * 8 : std::size_t(0));
#else
        return possible_cores();
#endif
    }

    /** Sizes the mask to hold every id this machine can produce, per @ref id_space. */
    status_t resize() noexcept { return words_.resize(div_ceil(id_space(), bits_per_word_k)); }

    void reset() noexcept { words_.reset(); }
    void clear() noexcept { std::memset(words_.data(), 0, bytes()); }

    bool valid() const noexcept { return !words_.empty(); }
    std::size_t capacity() const noexcept { return words_.size() * bits_per_word_k; }
    std::size_t bytes() const noexcept { return words_.size() * sizeof(core_mask_word_t); }
    void *data() noexcept { return static_cast<void *>(words_.data()); }
    void const *data() const noexcept { return static_cast<void const *>(words_.data()); }

    void add(core_id_t const core) noexcept {
        if (core < 0 || static_cast<std::size_t>(core) >= capacity()) return;
        std::size_t const bit = static_cast<std::size_t>(core);
        words_[bit / bits_per_word_k] |= core_mask_word_t {1} << (bit % bits_per_word_k);
    }

    bool contains(core_id_t const core) const noexcept {
        if (core < 0 || static_cast<std::size_t>(core) >= capacity()) return false;
        std::size_t const bit = static_cast<std::size_t>(core);
        return ((words_[bit / bits_per_word_k] >> (bit % bits_per_word_k)) & core_mask_word_t {1}) != 0;
    }

    std::size_t count() const noexcept {
        std::size_t total = 0;
        for (std::size_t i = 0; i < words_.size(); ++i)
            total += static_cast<std::size_t>(std::popcount(static_cast<std::uint64_t>(words_[i])));
        return total;
    }
};

using core_mask_t = core_mask<>;

#pragma endregion Core Masks

#pragma region Allowed Cores

/**
 *  @brief Reads the cores the calling thread may run on into @p cores.
 *  @return false where the platform exposes no such mask, which is @b not an error.
 */
inline status_t capture_thread_cores([[maybe_unused]] core_mask_t &cores) noexcept {
#if FORKUNION_OS_LINUX_
    // A `cpu_set_t` is an array of `__cpu_mask`, exactly `core_mask_word_t` here, and `id_space()`
    // already spans the kernel's cpumask, so one call suffices.
    if (status_t const grew = cores.resize(); failed(grew)) return grew;
    if (::sched_getaffinity(0, cores.bytes(), static_cast<cpu_set_t *>(cores.data())) == 0) return status_t::success_k;
    cores.reset();
    return status_t::unsupported_k;

#elif FORKUNION_OS_WINDOWS_
    // A thread lives in one processor group at a time, so that group's mask is its allowed set.
    if (status_t const grew = cores.resize(); failed(grew)) return grew;
    GROUP_AFFINITY affinity = {};
    if (!::GetThreadGroupAffinity(::GetCurrentThread(), &affinity)) return status_t::unknown_k;
    for (unsigned bit = 0; bit < win_processors_per_group_k; ++bit)
        if (affinity.Mask & (static_cast<KAFFINITY>(1) << bit)) cores.add(win_encode_core_id(affinity.Group, bit));
    return status_t::success_k;

#elif FORKUNION_OS_FREEBSD_
    // ! FreeBSD spells `sched_getaffinity` as `cpuset_getaffinity`; `-1` means "this thread".
    if (status_t const grew = cores.resize(); failed(grew)) return grew;
    if (::cpuset_getaffinity(CPU_LEVEL_WHICH, CPU_WHICH_TID, -1, cores.bytes(),
                             static_cast<cpuset_t *>(cores.data())) == 0)
        return status_t::success_k;
    cores.reset();
    return status_t::unknown_k;

#else
    // Darwin exposes no CPU mask at all. `thread_policy_set(THREAD_AFFINITY_POLICY)` sets an
    // affinity @b tag - a hint that threads want to share an L2 - not a set of cores, and Apple
    // Silicon answers `KERN_NOT_SUPPORTED`. A pool there partitions the work by domain and lets the
    // scheduler place it.
    return status_t::unsupported_k;
#endif
}

/**
 *  @brief Number of cores the calling thread may run on, or <tt>possible_cores()</tt> where unknowable.
 *  @note Prefer this to @c std::thread::hardware_concurrency when sizing a pool: the latter counts
 *      the machine's cores, not the ones this process was given.
 */
inline std::size_t allowed_cores_count() noexcept {
    core_mask_t allowed;
    if (succeeded(capture_thread_cores(allowed))) {
        std::size_t const allowed_count = allowed.count();
        if (allowed_count > 0) return allowed_count;
    }
    return possible_cores();
}

#pragma endregion Allowed Cores

#pragma region Thread Placement

/** The OS thread handle a @c colocated_pool stores, joins, and pins - one per worker. */
#if FORKUNION_OS_WINDOWS_

/** From @c CreateThread; identity is tracked by thread id, not this. */
using native_thread_t = HANDLE;
#else

/** From @c pthread_create; doubles as the thread's identity, via @c pthread_equal. */
using native_thread_t = pthread_t;
#endif

/**
 *  @brief Confines @p thread to the cores held by @p cores. The one place placement happens.
 *  @return false when the platform exposes no thread placement, which is @b not an error.
 *
 *  Linux hands out a @c cpu_set_t and honours it. FreeBSD spells the same idea @c cpuset_t. Windows
 *  addresses a core by processor group and bit, packed into each @c core_id_t; a thread lives in
 *  exactly one group, so a mask spanning two is a caller error. Apple Silicon answers
 *  @c KERN_NOT_SUPPORTED to @c thread_policy_set - measured, not assumed - and offers only a
 *  Quality-of-Service class, chosen at creation. So a pool there partitions the @b work by domain
 *  and lets the scheduler place the @b threads.
 *
 *  @sa try_pin_thread_to_cores, the adaptor that builds a mask from a core list.
 */
inline status_t apply_thread_cores([[maybe_unused]] native_thread_t thread,
                                   [[maybe_unused]] core_mask_t const &cores) noexcept {
#if FORKUNION_OS_WINDOWS_
    // Every core in a compute domain shares a processor group, so one `GROUP_AFFINITY` covers them,
    // and a thread cannot span groups. Cores from another group are a caller error, not a mask.
    GROUP_AFFINITY affinity = {};
    bool group_chosen = false;
    for (std::size_t core = 0; core < cores.capacity(); ++core) {
        core_id_t const id = static_cast<core_id_t>(core);
        if (!cores.contains(id)) continue;
        WORD const group = win_core_group(id);
        if (!group_chosen) affinity.Group = group, group_chosen = true;
        else if (group != affinity.Group) return status_t::invalid_argument_k; // ! A thread lives in exactly one group
        affinity.Mask |= static_cast<KAFFINITY>(1) << win_core_index(id);
    }
    if (!group_chosen) return status_t::invalid_argument_k;
    return ::SetThreadGroupAffinity(thread, &affinity, nullptr) != 0 ? status_t::success_k
                                                                     : status_t::permission_denied_k;

#elif FORKUNION_OS_FREEBSD_
    if (!cores.valid()) return status_t::invalid_argument_k;
    return ::pthread_setaffinity_np(thread, cores.bytes(), static_cast<cpuset_t const *>(cores.data())) == 0
               ? status_t::success_k
               : status_t::permission_denied_k;

#elif FORKUNION_OS_ANDROID_
    // Bionic gained `pthread_setaffinity_np` only at NDK API 36, so pin through `sched_setaffinity`
    // on the thread's tid instead - it works at every level, with `pthread_gettid_np` from API 21
    // mapping the handle to that tid.
    if (!cores.valid()) return status_t::invalid_argument_k;
    return ::sched_setaffinity(::pthread_gettid_np(thread), cores.bytes(),
                               static_cast<cpu_set_t const *>(cores.data())) == 0
               ? status_t::success_k
               : status_t::permission_denied_k;

#elif FORKUNION_WITH_PLACE_THREADS_BY_AFFINITY
    if (!cores.valid()) return status_t::invalid_argument_k;
    return ::pthread_setaffinity_np(thread, cores.bytes(), static_cast<cpu_set_t const *>(cores.data())) == 0
               ? status_t::success_k
               : status_t::permission_denied_k;

#else
    return status_t::unsupported_k; // ? No placement here; the harvest still reports the domains
#endif
}

/**
 *  @brief Confines @p thread to the @p count cores listed in @p cores.
 *  @return false when the platform exposes no thread placement, which is @b not an error.
 *  @note A thin adaptor: it builds a @c core_mask and defers to @c try_apply_thread_cores, which is
 *      where the per-platform placement lives. It owns no platform logic of its own.
 */
#if FORKUNION_WITH_PLACE_THREADS_BY_AFFINITY
inline status_t pin_thread_to_cores(native_thread_t thread, std::span<core_id_t const> cores) noexcept {
    if (cores.empty()) return status_t::invalid_argument_k;
    core_mask_t mask;
    if (status_t const grew = mask.resize(); failed(grew)) return grew;
    for (core_id_t const core : cores) {
        assert(core >= 0 && "Invalid CPU core ID");
        mask.add(core);
    }
    return apply_thread_cores(thread, mask);
}
#else
inline status_t pin_thread_to_cores(native_thread_t, std::span<core_id_t const>) noexcept {
    return status_t::unsupported_k; // ? No placement here; the harvest still reports the domains
}
#endif

/**
 *  @brief Puts the calling thread back on the cores @p saved recorded before it was pinned.
 *  @note A no-op where nothing was ever narrowed, or where @p saved was never captured.
 *
 *  A pool that narrows the caller owes it the mask it had, not the mask of the whole machine. The
 *  two differ under @c taskset, a cgroup @c cpuset, or any batch scheduler, and widening to the
 *  machine would hand the caller cores this process was never granted.
 *
 *  Note that no NUMA run-node policy is reset here: the pool never sets one. Memory placement goes
 *  through @c mbind on the allocation, not through the calling thread's policy, and
 *  @c numa_run_on_node would rewrite the very CPU mask we just restored.
 */
inline status_t restore_thread_cores([[maybe_unused]] core_mask_t const &saved) noexcept {
#if FORKUNION_WITH_PLACE_THREADS_BY_AFFINITY
    if (!saved.valid()) return status_t::invalid_argument_k;
#if FORKUNION_OS_WINDOWS_
    return apply_thread_cores(::GetCurrentThread(), saved);
#else
    return apply_thread_cores(::pthread_self(), saved);
#endif
#else
    return status_t::unsupported_k;
#endif
}

#pragma endregion Thread Placement

#pragma region Sysfs Readers
#if FORKUNION_OS_LINUX_

/**
 *  @brief Reads one unsigned integer out of a @c /sys or @c /proc file.
 *  @return false where the file is absent or holds no number - @p value is then untouched.
 */
inline status_t read_uint_at_path(char const *path, std::size_t &value) noexcept {
    FILE *file = ::fopen(path, "r");
    if (!file) return status_t::topology_unavailable_k;
    unsigned long long parsed = 0;
    bool const parsed_one = ::fscanf(file, "%llu", &parsed) == 1;
    ::fclose(file);
    if (!parsed_one) return status_t::topology_unavailable_k;
    value = static_cast<std::size_t>(parsed);
    return status_t::success_k;
}

#endif // FORKUNION_OS_LINUX_
#pragma endregion Sysfs Readers

#pragma region Memory Inventory

/**
 *  @brief One page size the kernel offers, and how many pages of it exist.
 *
 *  A machine reports several: the base page every allocation uses by default, and whichever huge
 *  page sizes the hardware and kernel agree on. @c available_pages counts what was reserved, and
 *  @c free_pages what nobody took yet, letting an allocator tell "unsupported" from "exhausted".
 *
 *  @sa ram_capabilities
 */
struct ram_page_setting_t {

    /** Huge page size in bytes, e.g. 4 KB, 2 MB, or 1 GB. */
    std::size_t bytes_per_page {0};

    /** Number of pages available for this size, 0 if not available. */
    std::size_t available_pages {0};

    /** Number of pages available and unused, 0 if not available. */
    std::size_t free_pages {0};
};

inline constexpr std::size_t page_size_2m_k = 2ull * 1024ull * 1024ull;           // 2 MB
inline constexpr std::size_t page_size_1g_k = 1ull * 1024ull * 1024ull * 1024ull; // 1 GB

/**
 *  @brief Whether a block of @p size_bytes is worth Huge Pages of @p page_bytes each.
 *  @return True from two pages up, where rounding the tail up to a whole page wastes under a third.
 */
inline constexpr bool huge_pages_worth(std::size_t size_bytes, std::size_t page_bytes) noexcept {
    return size_bytes >= 2u * page_bytes;
}

/**
 *  @brief Fetches the RAM page size in bytes.
 *  @return The size of a memory page in bytes, typically 4096 on most systems.
 *  @note On Linux, this is the system page size, which may differ from Huge Pages sizes.
 */
inline std::size_t ram_page_size() noexcept {
#if FORKUNION_OS_POSIX_
    return static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
#elif FORKUNION_OS_WINDOWS_
    SYSTEM_INFO system_info;
    ::GetSystemInfo(&system_info);
    return static_cast<std::size_t>(system_info.dwPageSize);
#else
    return 4096;
#endif
}

/**
 *  @brief Fetches the total RAM amount available on the system in bytes.
 *  @return Total system RAM in bytes, or 0 if detection fails.
 *  @note This function provides cross-platform detection of total physical memory.
 */
inline std::size_t volume_ram() noexcept {
#if FORKUNION_OS_LINUX_
    // On Linux, read from /proc/meminfo
    FILE *meminfo_file = ::fopen("/proc/meminfo", "r");
    if (!meminfo_file) return 0;

    char line[256];
    while (::fgets(line, sizeof(line), meminfo_file)) {
        if (::strncmp(line, "MemTotal:", 9) == 0) {
            std::size_t memory_kb = 0;
            if (::sscanf(line, "MemTotal: %zu kB", &memory_kb) == 1) {
                ::fclose(meminfo_file);
                return memory_kb * 1024; // Convert kB to bytes
            }
        }
    }
    ::fclose(meminfo_file);
    return 0;
#elif FORKUNION_OS_APPLE_
    // On macOS, use sysctl
    int mb[2] = {CTL_HW, HW_MEMSIZE};
    std::uint64_t memory_bytes = 0;
    std::size_t size = sizeof(memory_bytes);
    if (::sysctl(mb, 2, &memory_bytes, &size, nullptr, 0) == 0) return static_cast<std::size_t>(memory_bytes);
    return 0;
#elif FORKUNION_OS_WINDOWS_
    // On Windows, use GlobalMemoryStatusEx
    MEMORYSTATUSEX mem_status;
    mem_status.dwLength = sizeof(mem_status);
    if (::GlobalMemoryStatusEx(&mem_status)) return static_cast<std::size_t>(mem_status.ullTotalPhys);
    return 0;
#elif FORKUNION_OS_POSIX_
    // On other Unix systems, try sysconf
    long pages = ::sysconf(_SC_PHYS_PAGES);
    long page_size = ::sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) return static_cast<std::size_t>(pages) * static_cast<std::size_t>(page_size);
    return 0;
#else
    // Fallback: return 0 if platform is not supported
    return 0;
#endif
}

#pragma endregion Memory Inventory

#pragma region Huge Page Settings

/**
 *  @brief Describes the memory pages sizes configured & supported by the OS & CPU.
 *
 *  This class avoids HugeTLBfs in favor of a direct access to the @b /sys filesystem.
 *  Aside from fetching the stats, it also allows us to change settings if admin privileges
 *  are granted to running process.
 *
 *  @section topology_huge_pages Huge Pages and Transparent Huge Pages
 *
 *  Virtual Address Space, or VAS, is divided into pages, typically 4 KB in size. Converting a
 *  virtual address to a physical address requires a page table lookup. Think of it as a hash
 *  table... and as everyone knows, hash table lookups and updates aren't free, so most chips have a
 *  "Translation Lookaside Buffer" @b TLB cache as part of the "Memory Management Unit" @b MMU to
 *  speed up the process.
 *
 *  To keep it fast, in Big Data applications, one would like to use larger pages, to reduce the
 *  number of distinct entries in the TLB cache. Going from 4 KB to 2 MB or 1 GB "Huge Pages"
 *  @b HPs, reduces the table size by 512 or 262K times, respectively.
 *
 *  To benefit from those, some applications rely on "Transparent Huge Pages" @b THP, which are
 *  automatically allocated by the kernel. Such implicit behaviour isn't great for
 *  performance-oriented applications, so this inventory exposes @b largest_free, which the
 *  @c linux_numa_allocator consults before falling back to the base page size.
 *
 *  @see https://docs.kernel.org/admin-guide/mm/hugetlbpage.html
 */
template <std::size_t max_page_sizes_ = 4>
class ram_page_settings {
    static constexpr std::size_t max_page_sizes_k = max_page_sizes_;

    /** Huge page sizes in bytes; a machine offers a handful, so the storage is inline. */
    limited_array<ram_page_setting_t, max_page_sizes_k> sizes_ {};

    /** Total memory available on this memory domain. */
    std::size_t total_memory_bytes_ {0};

  public:
    /** Finds the largest Huge Pages size available for the given NUMA node. */
    ram_page_setting_t largest_free() const noexcept {
        if (sizes_.empty()) return {};
        ram_page_setting_t largest = sizes_[0];
        for (std::size_t i = 1; i < sizes_.size(); ++i)
            if (sizes_[i].free_pages > largest.free_pages) largest = sizes_[i];
        return largest;
    }

    std::size_t size() const noexcept { return sizes_.size(); }
    std::size_t total_memory_bytes() const noexcept { return total_memory_bytes_; }
    ram_page_setting_t const *begin() const noexcept { return sizes_.data(); }
    ram_page_setting_t const *end() const noexcept { return sizes_.data() + sizes_.size(); }
    ram_page_setting_t const &operator[](std::size_t const index) const noexcept {
        assert(index < sizes_.size() && "Index is out of bounds");
        return sizes_[index];
    }

    /**
     *  @brief Fetches all available huge page sizes for the given NUMA node.
     *  @note Kernel support doesn't mean that pages of that size have a valid mount point.
     */
    status_t harvest([[maybe_unused]] memory_domain_id_t memory_domain_id) noexcept {
        assert(memory_domain_id >= 0 && "NUMA node ID must be non-negative");

#if FORKUNION_WITH_PLACE_HUGE_PAGES_ON_DOMAIN && FORKUNION_OS_LINUX_

        sizes_.clear();

        // Build path to NUMA node's hugepages directory
        char hugepages_path[256];
        int path_result = std::snprintf(            //
            hugepages_path, sizeof(hugepages_path), //
            "/sys/devices/system/node/node%d/hugepages", memory_domain_id);
        if (path_result < 0 || static_cast<std::size_t>(path_result) >= sizeof(hugepages_path))
            return status_t::topology_unavailable_k; // ? Path too long

        DIR *hugepages_dir = ::opendir(hugepages_path);
        if (!hugepages_dir) return status_t::topology_unavailable_k; // ? No hugepages directory

        struct dirent *entry;
        while ((entry = ::readdir(hugepages_dir)) != nullptr && !sizes_.full()) {
            // Look for directories named "hugepages-*kB"
            if (entry->d_type != DT_DIR) continue;
            if (::strncmp(entry->d_name, "hugepages-", 10) != 0) continue;

            // Extract size from directory name (e.g., "hugepages-2048kB" -> 2048)
            char const *size_start = entry->d_name + 10; // ? Skip "hugepages-"
            char *size_end = nullptr;
            std::size_t bytes_per_page_kb = static_cast<std::size_t>(::strtoull(size_start, &size_end, 10));

            // Verify the suffix is "kB"
            if (!size_end || std::strcmp(size_end, "kB") != 0) continue;
            if (bytes_per_page_kb == 0) continue; // ? Invalid size

            std::size_t const bytes_per_page = bytes_per_page_kb * 1024;

            // Read NUMA-node-specific huge page statistics
            char nr_hugepages_path[512];
            char free_hugepages_path[512];

            path_result = std::snprintf(                      //
                nr_hugepages_path, sizeof(nr_hugepages_path), //
                "%s/%s/nr_hugepages", hugepages_path, entry->d_name);
            if (path_result < 0 || static_cast<std::size_t>(path_result) >= sizeof(nr_hugepages_path))
                continue; // ? Path too long

            path_result = std::snprintf(                          //
                free_hugepages_path, sizeof(free_hugepages_path), //
                "%s/%s/free_hugepages", hugepages_path, entry->d_name);
            if (path_result < 0 || static_cast<std::size_t>(path_result) >= sizeof(free_hugepages_path))
                continue; // ? Path too long

            // Read allocated huge pages count
            FILE *nr_file = ::fopen(nr_hugepages_path, "r");
            if (!nr_file) continue; // ? Can't read allocation count

            std::size_t allocated_pages = 0;
            std::size_t free_pages = 0;
            if (::fscanf(nr_file, "%zu", &allocated_pages) != 1) {
                ::fclose(nr_file);
                continue; // ? Failed to parse allocated count
            }
            ::fclose(nr_file);

            // Read free huge pages count
            FILE *free_file = ::fopen(free_hugepages_path, "r");
            if (free_file) {
                if (::fscanf(free_file, "%zu", &free_pages) != 1) {
                    free_pages = 0; // ? Assume none are free if parsing fails
                }
                ::fclose(free_file);
            }

            // Add to our list with NUMA node information
            ram_page_setting_t setting {};
            setting.bytes_per_page = bytes_per_page;
            setting.available_pages = allocated_pages;
            setting.free_pages = free_pages;
            [[maybe_unused]] status_t const added = sizes_.push_back(setting); // ? `!full()` above
        }
        ::closedir(hugepages_dir);

        // Read total memory for this NUMA node from meminfo
        char meminfo_path[256];
        path_result = std::snprintf(meminfo_path, sizeof(meminfo_path), "/sys/devices/system/node/node%d/meminfo",
                                    memory_domain_id);
        if (path_result > 0 && static_cast<std::size_t>(path_result) < sizeof(meminfo_path)) {
            FILE *meminfo_file = ::fopen(meminfo_path, "r");
            if (meminfo_file) {
                char line[256];
                while (::fgets(line, sizeof(line), meminfo_file)) {
                    if (::strncmp(line, "Node ", 5) == 0 && ::strstr(line, " MemTotal:")) {
                        // Parse line like "Node 0 MemTotal:    32768000 kB"
                        std::size_t memory_kb = 0;
                        if (::sscanf(line, "Node %*d MemTotal: %zu kB", &memory_kb) == 1) {
                            total_memory_bytes_ = memory_kb * 1024; // Convert kB to bytes
                            break;
                        }
                    }
                }
                ::fclose(meminfo_file);
            }
        }

        return status_t::success_k;

#elif FORKUNION_WITH_PLACE_HUGE_PAGES_ON_DOMAIN && FORKUNION_OS_WINDOWS_
        // Windows exposes exactly one large-page size, and only when the caller holds the
        // `SeLockMemoryPrivilege`; there is no per-node pool to enumerate or reserve.
        fu_unused_(memory_domain_id);
        SIZE_T const large_page_bytes = ::GetLargePageMinimum();
        if (large_page_bytes == 0) return status_t::unsupported_k; // ? Large pages unavailable here
        // ? Windows commits large pages on demand, with no reserved pool to report
        ram_page_setting_t only {};
        only.bytes_per_page = static_cast<std::size_t>(large_page_bytes);
        only.available_pages = 0;
        only.free_pages = 0;
        sizes_.clear();
        [[maybe_unused]] status_t const added = sizes_.push_back(only);
        total_memory_bytes_ = 0;
        return status_t::success_k;
#else
        fu_unused_(memory_domain_id);
        return status_t::unsupported_k;
#endif
    }

    /**
     *  @brief Attempts to reserve huge pages of a specific size on the current NUMA node.
     *  @param[in] memory_domain_id The NUMA node to reserve the pages on.
     *  @param[in] page_size_bytes The size of huge pages to reserve - must match an available size
     *  @param[in] num_pages Number of pages to reserve
     *  @return true if reservation was successful, false otherwise
     *  @note Requires root privileges or appropriate capabilities
     */
    status_t change(memory_domain_id_t memory_domain_id, std::size_t page_size_bytes, std::size_t num_pages) noexcept {
        assert(memory_domain_id >= 0 && "NUMA node ID must be non-negative");

        // Find the matching page size entry
        std::size_t page_index = sizes_.size();
        for (std::size_t i = 0; i < sizes_.size(); ++i) {
            if (sizes_[i].bytes_per_page == page_size_bytes) {
                page_index = i;
                break;
            }
        }
        if (page_index >= sizes_.size()) return status_t::invalid_argument_k; // ? Page size not found

        // Calculate the page size in kB for the directory name
        std::size_t const page_size_kb = page_size_bytes / 1024;

        // Build path to the nr_hugepages file
        char nr_hugepages_path[512];
        int const path_result = std::snprintf(                                        //
            nr_hugepages_path, sizeof(nr_hugepages_path),                             //
            "/sys/devices/system/node/node%d/hugepages/hugepages-%zukB/nr_hugepages", //
            memory_domain_id, page_size_kb);

        if (path_result < 0 || static_cast<std::size_t>(path_result) >= sizeof(nr_hugepages_path))
            return status_t::topology_unavailable_k; // ? Path too long

        // Write the new reservation count
        FILE *nr_file = ::fopen(nr_hugepages_path, "w");
        if (!nr_file) return status_t::permission_denied_k;

        bool const update_success = (::fprintf(nr_file, "%zu", num_pages) > 0);
        ::fclose(nr_file);
        if (!update_success) return status_t::permission_denied_k; // ? The write was refused

        // Refresh our internal state if write was successful
        return harvest(memory_domain_id);
    }
};

using ram_page_settings_t = ram_page_settings<>;

#pragma endregion Huge Page Settings

#pragma region Domain Descriptors

/**
 *  @brief Describes a NUMA node, containing its ID, memory size, and core IDs.
 *  @sa Views different slices of the @c machine_topology structure.
 */
template <std::size_t max_page_sizes_ = 4>
struct memory_domain {
    static constexpr std::size_t max_page_sizes_k = max_page_sizes_;

    /** The OS's id for this memory domain: a NUMA node number, in [0, numa_max_node()]. */
    memory_domain_id_t memory_domain_id {-1};

    /** Physical CPU socket ID. */
    socket_id_t socket_id {-1};

    /** RAM volume in bytes. */
    std::size_t volume_ram {0};

    /** This node's logical cores, a slice of the topology's core array. */
    std::span<core_id_t const> core_ids {};

    /** Huge page sizes available on this memory domain. */
    ram_page_settings<max_page_sizes_k> page_sizes {};
};

using memory_domain_t = memory_domain<>;

#if FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS

/**
 *  @brief Apple's <tt>hw.perflevelN.name</tt> as an @b absolute ladder; higher is more performant.
 *  @note Absolute, unlike @c compute_level: "Performance" is the same class on an M1, its top tier,
 *      and an M5 Pro, its bottom. Apple has shipped exactly these three names.
 */
enum class apple_core_quality_t : int {
    unknown_k = -1,    // No `hw.perflevelN.name` read for these cores
    efficiency_k = 0,  // "Efficiency" - the only tier that is physically E-cores
    performance_k = 1, // "Performance"
    super_k = 2,       // "Super" - the M5-era top tier, still a big core
};

#endif // FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS

/**
 *  @brief One bindable cluster of cores sharing a QoS class and locality - the compute axis.
 *  @sa memory_domain is the memory axis; a @c machine_topology exposes both plus their affinity.
 *
 *  A compute domain is a contiguous run of same-capacity cores within a single NUMA node. It is
 *  what a pool binds to and the index a worker callback receives. Several compute domains may map
 *  to one memory domain - performance and efficiency cores sharing a memory controller - which is
 *  why compute and memory are separate axes rather than a single "colocation" cell.
 */
struct compute_domain_t {

    /** The OS's id for the memory domain these cores live on. */
    memory_domain_id_t memory_domain_id {-1};

    /** Our dense index for that same memory domain, into <tt>machine topology</tt>'s array. */
    memory_domain_index_t memory_domain_index {};

    /** QoS ordinal, sorted least-to-most performant. */
    compute_level_t compute_level {};
#if FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS

    /**
     *  @brief Apple's absolute class for these cores, from <tt>hw.perflevelN.name</tt>.
     *  @sa colocated_pool's @c qos_for_domain_, for why the relative rank above cannot replace it.
     *
     *  Spawn-path plumbing, not a second caller-facing rank: like @c core_ids, it is the raw
     *  material the platform's placement call consumes - an affinity mask there, a QoS class here.
     */
    apple_core_quality_t apple_core_quality {apple_core_quality_t::unknown_k};
#endif

    /**
     *  @brief Relative throughput of @b one core here; 0 when the platform exposes no rating.
     *  @sa compute_level is a dense ordinal for grouping - never divide by it.
     *
     *  Unlike @c compute_level, this is a magnitude, so it may be summed and divided. Where the
     *  kernel publishes a per-core rating - such as the Linux scheduler's @c cpu_capacity, scaled
     *  so the fastest core present reads 1024 - it lands here. Platforms that rank cores without
     *  quantifying them leave it unknown; callers instead weigh domains by their cores' count.
     */
    std::size_t capacity {0};

    /**
     *  @brief Bytes of one L2 instance serving this domain, divided among the logical cores sharing
     *      it; 0 when unknown.
     *
     *  Sizes a cache-resident chunk, which is a different question from how many chunks a domain
     *  should receive - cores of equal throughput may back onto very differently sized caches, so
     *  neither number can be derived from the other.
     */
    std::size_t cache_bytes_per_core {0};

    /** This domain's logical cores, a slice of the topology's core array. */
    std::span<core_id_t const> core_ids {};
};

#pragma endregion Domain Descriptors

#pragma region Core Attributes

/**
 *  @brief Whether every core in a Linux cpulist line - "0", "0-3", "0,2-4" - belongs to @p cores.
 *  @note Pass only complete lines: a truncated tail could name cores the verdict never saw.
 */
inline bool cpu_list_within(char const *line, std::span<core_id_t const> cores) noexcept {
    bool within = true;
    for_each_id_list_range(line, [&](long const low, long const high) noexcept {
        for (long listed = low; listed <= high && within; ++listed) {
            bool found = false;
            for (core_id_t const core : cores) found = found || core == listed;
            if (!found) within = false;
        }
    });
    return within;
}

/** One core's place in its node's compute split, read by the harvest's sorts. */
struct core_order_t {

    /** Scheduler capacity; 0 where the kernel publishes none or rates every core alike. */
    std::uint32_t capacity {0};

    /** Highest @c cpuinfo_max_freq among its core PMU's cores, set only when capacities tie. */
    std::uint32_t class_max_frequency_khz {0};

    /** Lowest core of the cluster cache it sits under; -1 when its whole class is one cluster. */
    core_id_t cluster_core_id {-1};

    /** 0 for a physical core's first hardware thread, 1 for its sibling. */
    std::uint32_t sibling_rank {0};
};

#pragma endregion Core Attributes

#pragma region Cache Hierarchy

/** One instance of a cache: its bytes and the logical cores sharing it. */
struct [[nodiscard]] cache_instance_t {

    /** 0 when no platform source names the cache. */
    std::size_t bytes {0};

    /** Logical cores listed in its @c shared_cpu_list, or CPUID's sharing width. */
    std::uint32_t sharing_cores {0};

    /** Lowest core sharing it; -1 where only CPUID answered. */
    core_id_t first_core_id {-1};

    /** One instance's bytes divided among the logical cores sharing it. */
    std::size_t bytes_per_core() const noexcept { return sharing_cores ? bytes / sharing_cores : 0; }
};

/**
 *  @brief The deepest data or unified cache serving @p core_id, confined to @p domain_cores, at
 *      level @p max_level or below.
 *  @return The cache instance, with zero bytes when no platform source can name it.
 *
 *  Two exact sources, no measurement: Linux's per-core cacheinfo sysfs, counting a level only if
 *  its @c shared_cpu_list stays within the domain - a socket-wide L3 is not one QoS class's to
 *  claim; elsewhere x86 CPUID leaf 0x4 / 0x8000001D, with the sharing width standing in for that
 *  containment. Arm has no userspace cache-geometry registers - @c CCSIDR_EL1 is EL1-only - so
 *  sysfs is the only Arm source and other Arm hosts honestly report 0.
 */
inline cache_instance_t deepest_cache_of_core([[maybe_unused]] core_id_t core_id,
                                              [[maybe_unused]] std::span<core_id_t const> domain_cores,
                                              [[maybe_unused]] std::uint32_t max_level) noexcept {
#if FORKUNION_OS_LINUX_
    cache_instance_t deepest;
    for (int index = 0; index < 16; ++index) {
        char path[256];
        int written = std::snprintf(path, sizeof(path), //
                                    "/sys/devices/system/cpu/cpu%d/cache/index%d/type", core_id, index);
        if (written < 0 || static_cast<std::size_t>(written) >= sizeof(path)) break; // ? Path too long

        FILE *type_file = ::fopen(path, "r");
        if (!type_file) break; // ? Indices are contiguous, the first gap ends the hierarchy
        char type_name[16] = {0};
        bool const parsed_type = ::fscanf(type_file, "%15s", type_name) == 1;
        ::fclose(type_file);
        if (!parsed_type || type_name[0] == 'I') continue; // ? Instruction caches hold no chase list

        char line[256];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/level", core_id, index);
        if (failed(read_line_at_path(path, line)) || ::strtoul(line, nullptr, 10) > max_level) continue;

        // A level only counts if every core it serves belongs to this domain - a cache shared with
        // a sibling QoS class is not the domain's to size chunks by.
        // ? A truncated list fails to read - its dropped tail could name cores outside the domain
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/shared_cpu_list", core_id,
                      index);
        if (failed(read_line_at_path(path, line)) || !cpu_list_within(line, domain_cores)) continue;

        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/size", core_id, index);
        FILE *size_file = ::fopen(path, "r");
        if (!size_file) continue;
        unsigned long long parsed = 0;
        char suffix = 0;
        int const fields = ::fscanf(size_file, "%llu%c", &parsed, &suffix);
        ::fclose(size_file);
        if (fields < 1) continue;
        std::size_t bytes = static_cast<std::size_t>(parsed);
        if (fields == 2 && (suffix == 'K' || suffix == 'k')) bytes <<= 10;
        if (fields == 2 && (suffix == 'M' || suffix == 'm')) bytes <<= 20;
        if (fields == 2 && (suffix == 'G' || suffix == 'g')) bytes <<= 30;
        if (bytes <= deepest.bytes) continue;
        deepest = {bytes, 0, core_id_t {-1}};
        for_each_id_list_range(line, [&](long const low, long const high) noexcept {
            deepest.sharing_cores += static_cast<std::uint32_t>(high - low + 1);
            if (deepest.first_core_id < 0) deepest.first_core_id = static_cast<core_id_t>(low);
        });
    }
    if (deepest.bytes) return deepest;
#endif

#if FORKUNION_ARCH_X8664_
    // CPUID reports the executing core's caches: exact on homogeneous parts, and only a fallback
    // where the per-core sysfs above is absent, so hybrid mislabeling never reaches Linux.
    // ? AMD mirrors Intel's deterministic leaf 0x4 at 0x8000001D
    std::uint32_t const deterministic_leaf = 0x8000'001Du;
    std::uint32_t const max_extended = cpuid(0x8000'0000u, 0).eax;
    if (max_extended < deterministic_leaf && cpuid(0, 0).eax < 0x4u) {
        // ? A pre-leaf-4 part answers an unsupported leaf with its highest leaf's data - never
        // ? decode that. Old AMD still names its L2 in KB through the legacy leaf 0x80000006.
        // ? The legacy leaf names no sharing width, so the cache counts as the executing core's own
        if (max_extended < 0x8000'0006u) return {};
        return {static_cast<std::size_t>(cpuid(0x8000'0006u, 0).ecx >> 16) << 10, 1, core_id_t {-1}};
    }
    std::uint32_t const leaf = max_extended >= deterministic_leaf ? deterministic_leaf : 0x4u;

    cache_instance_t deepest_cpuid;
    for (std::uint32_t subleaf = 0; subleaf < 16; ++subleaf) {
        cpuid_registers_t const r = cpuid(leaf, subleaf);
        // ? A type of 0 ends the list, and 2 is an instruction cache
        std::uint32_t const cache_type = r.eax & 0x1Fu;
        if (cache_type == 0) break;
        if (cache_type == 2) continue;
        if (((r.eax >> 5) & 0x7u) > max_level) continue; // ? Leaf 4's level field
        // A level shared by more logical cores than this domain holds reaches beyond the domain -
        // the register-only stand-in for the sysfs `shared_cpu_list` containment above.
        std::uint32_t const sharing_cores = ((r.eax >> 14) & 0xFFFu) + 1;
        if (sharing_cores > domain_cores.size()) continue;
        std::size_t const line_bytes = (r.ebx & 0xFFFu) + 1;
        std::size_t const partitions = ((r.ebx >> 12) & 0x3FFu) + 1;
        std::size_t const ways = ((r.ebx >> 22) & 0x3FFu) + 1;
        std::size_t const sets = static_cast<std::size_t>(r.ecx) + 1;
        std::size_t const bytes = line_bytes * partitions * ways * sets;
        if (bytes > deepest_cpuid.bytes) deepest_cpuid = {bytes, sharing_cores, core_id_t {-1}};
    }
    return deepest_cpuid;
#else
    return {};
#endif
}

/** The cache that clusters @p core_id within @p class_cores: the deepest confined there, a Zen
 *  CCX's L3 included. */
inline cache_instance_t cluster_cache_of_core(core_id_t core_id, std::span<core_id_t const> class_cores) noexcept {
    return deepest_cache_of_core(core_id, class_cores, ~0u);
}

/** The L2 serving @p core_id, or its L1 where the L2 reaches beyond @p domain_cores. */
inline cache_instance_t l2_cache_of_core(core_id_t core_id, std::span<core_id_t const> domain_cores) noexcept {
    return deepest_cache_of_core(core_id, domain_cores, 2);
}

/**
 *  @brief Bytes in one cache line - what a single access transfers.
 *  @return The line size, or 0 when no platform source names it.
 *
 *  Exact sources only, no measurement: Linux's @c coherency_line_size - the only source on Arm,
 *  where @c CCSIDR_EL1 is EL1-only - Apple's <tt>hw.cachelinesize</tt>, Windows' @c CACHE_RELATIONSHIP,
 *  and x86 CPUID leaf 0x4, whose line field @c deepest_cache_of_core above already decodes for its
 *  size arithmetic. Every source is gated to a power of two in [16, 1024], so a bogus reading falls
 *  through to the caller's compiled default rather than sizing an arena.
 */
inline std::size_t cache_line_bytes() noexcept {
#if FORKUNION_OS_LINUX_
    if (FILE *file = ::fopen("/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size", "r")) {
        unsigned long long parsed = 0;
        bool const parsed_one = ::fscanf(file, "%llu", &parsed) == 1;
        ::fclose(file);
        if (parsed_one && parsed >= 16 && parsed <= 1024 && std::has_single_bit(parsed))
            return static_cast<std::size_t>(parsed);
    }
#endif
#if FORKUNION_OS_APPLE_
    // The widest line across both core tiers, so a P-core's 128 is never rounded down to an
    // E-core's 64. Spelled out rather than routed through `apple_sysctl_uint`, which the Platform
    // Probes region below defines only after this one.
    unsigned long long apple_line = 0;
    std::size_t apple_length = sizeof(apple_line);
    if (::sysctlbyname("hw.cachelinesize", &apple_line, &apple_length, nullptr, 0) == 0 && //
        apple_line >= 16 && apple_line <= 1024 && std::has_single_bit(apple_line))
        return static_cast<std::size_t>(apple_line);
#endif
#if FORKUNION_OS_WINDOWS_
    DWORD windows_length = 0;
    ::GetLogicalProcessorInformationEx(RelationCache, nullptr, &windows_length);
    if (windows_length)
        if (BYTE *buffer = static_cast<BYTE *>(std::malloc(windows_length))) {
            std::size_t widest = 0;
            if (::GetLogicalProcessorInformationEx(RelationCache,
                                                   reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buffer),
                                                   &windows_length))
                for (DWORD offset = 0; offset < windows_length;) {
                    auto *record = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buffer + offset);
                    if (record->Relationship == RelationCache && record->Cache.LineSize > widest)
                        widest = record->Cache.LineSize;
                    if (record->Size == 0) break;
                    offset += record->Size;
                }
            std::free(buffer);
            if (widest >= 16 && widest <= 1024 && std::has_single_bit(widest)) return widest;
        }
#endif
#if FORKUNION_ARCH_X8664_
    // EBX[11:0] of the deterministic leaf holds the line size less one; AMD mirrors leaf 0x4 at
    // 0x8000001D. Subleaf 0 is L1D, whose line every other level shares on every x86 part.
    std::uint32_t const line_deterministic_leaf = 0x8000'001Du;
    std::uint32_t const line_max_extended = cpuid(0x8000'0000u, 0).eax;
    bool const line_has_deterministic = line_max_extended >= line_deterministic_leaf;
    if (line_has_deterministic || cpuid(0, 0).eax >= 0x4u) {
        std::uint32_t const leaf = line_has_deterministic ? line_deterministic_leaf : 0x4u;
        std::size_t const bytes = (cpuid(leaf, 0).ebx & 0xFFFu) + 1;
        if (bytes >= 16 && bytes <= 1024 && std::has_single_bit(bytes)) return bytes;
    }
#endif
    return 0;
}

/**
 *  @brief Bytes two cores can invalidate for each other - what padding must span.
 *  @return The destructive-interference width, or 0 where the line size is unknown.
 *
 *  Not the same question as @c cache_line_bytes: x86's adjacent-line prefetcher pulls lines in
 *  pairs, so two 64-byte lines behave as one 128-byte unit of coherence traffic and padding must
 *  cover both. Everywhere else the line is the unit. This is the quantity @c default_alignment_k
 *  guesses from the target when no probe can run.
 */
inline std::size_t destructive_interference_bytes() noexcept {
    std::size_t const line = cache_line_bytes();
    if (line == 0) return 0;
    return FORKUNION_ARCH_X8664_ ? line * 2 : line;
}

#pragma endregion Cache Hierarchy

#pragma region Platform Probes

#pragma region Linux Memory Domains
/*  Everything @c libnuma was asked for, asked of `/sys/devices/system/node` instead - which is
 *  where @c libnuma read it from too. */
#if FORKUNION_WITH_TOPOLOGY && FORKUNION_OS_LINUX_

inline constexpr char const *sysfs_node_root_k = "/sys/devices/system/node";

/**
 *  @brief Whether this kernel enumerates memory domains at all - what @c numa_available answered.
 *  @note A kernel built without @c CONFIG_NUMA mounts no such directory.
 */
inline bool linux_has_memory_domains() noexcept {
    DIR *node_dir = ::opendir(sysfs_node_root_k);
    if (!node_dir) return false;
    ::closedir(node_dir);
    return true;
}

/**
 *  @brief Highest online memory-domain id, or -1 if none can be read - what @c numa_max_node gives.
 *  @note @c node/online is a gappy id list after hot-unplug, e.g. "0,2", so this is a ceiling only.
 */
inline memory_domain_id_t max_memory_domain_id() noexcept {
    char path[256], line[256];
    int const path_result = std::snprintf(path, sizeof(path), "%s/online", sysfs_node_root_k);
    if (path_result < 0 || static_cast<std::size_t>(path_result) >= sizeof(path))
        return memory_domain_id_t {-1}; // ? Path too long
    if (failed(read_line_at_path(path, line))) return memory_domain_id_t {-1};

    long highest = -1;
    for_each_id_list_range(line, [&](long, long const high) noexcept {
        if (high > highest) highest = high;
    });
    return static_cast<memory_domain_id_t>(highest);
}

/**
 *  @brief Reads one memory domain's total RAM into @p bytes - what @c numa_node_size64 returned.
 *  @note Fallible rather than 0-sentinel because the distinction is load-bearing: a failure is that
 *      function's negative, while success with zero @p bytes is a memoryless domain, still real.
 *      Its @c free out-parameter is not mirrored - the only caller wrote it and never read it.
 */
inline status_t read_ram_bytes_of_memory_domain(memory_domain_id_t const id, std::size_t &bytes) noexcept {
    char path[256], line[256];
    int const path_result = std::snprintf(path, sizeof(path), "%s/node%d/meminfo", sysfs_node_root_k, id);
    if (path_result < 0 || static_cast<std::size_t>(path_result) >= sizeof(path))
        return status_t::topology_unavailable_k; // ? Path too long

    FILE *meminfo_file = ::fopen(path, "r");
    if (!meminfo_file) return status_t::topology_unavailable_k; // ? Offline, or undescribed
    bytes = 0;
    while (::fgets(line, sizeof(line), meminfo_file)) {
        // ? "Node 0 MemTotal:       32768000 kB" - the id repeats on every line, so it is skipped
        std::size_t memory_kb = 0;
        if (::strncmp(line, "Node ", 5) == 0 && ::strstr(line, " MemTotal:") &&
            ::sscanf(line, "Node %*d MemTotal: %zu kB", &memory_kb) == 1) {
            bytes = memory_kb * 1024;
            break;
        }
    }
    ::fclose(meminfo_file);
    return status_t::success_k;
}

/**
 *  @brief Reads the cores of one memory domain into @p cores - what @c numa_node_to_cpus filled.
 *  @note A @c core_mask, so the harvest's own allocator owns it - @c numa_allocate_cpumask malloc'd
 *      behind its back, the very thing @c core_mask refuses @c CPU_ALLOC over.
 */
inline status_t capture_memory_domain_cores(memory_domain_id_t const id, core_mask_t &cores) noexcept {
    char path[256], line[1024];
    int const path_result = std::snprintf(path, sizeof(path), "%s/node%d/cpulist", sysfs_node_root_k, id);
    if (path_result < 0 || static_cast<std::size_t>(path_result) >= sizeof(path))
        return status_t::topology_unavailable_k; // ? Path too long
    if (status_t const probed = read_line_at_path(path, line); failed(probed)) return probed;
    if (status_t const grew = cores.resize(); failed(grew)) return grew; // ! Allocation failed
    cores.clear();

    for_each_id_list_range(line, [&](long const low, long const high) noexcept {
        for (long listed = low; listed <= high; ++listed) cores.add(static_cast<core_id_t>(listed));
    });
    return status_t::success_k;
}
#endif // FORKUNION_WITH_TOPOLOGY && FORKUNION_OS_LINUX_

/**
 *  @brief Reads the memory domain nearest a PCI device from its @c numa_node file in sysfs.
 *  @param[in] pci_bus_id The device's @c domain:bus:device.function ID in hexadecimal, as drivers
 *      spell it, in either case and any domain width.
 *  @param[out] memory_domain_id Receives the OS memory-domain id; untouched on failure.
 *
 *  @par Statuses:
 *  - @c invalid_argument_k An ID that does not parse.
 *  - @c topology_unavailable_k No such device, a device the kernel ties to no memory domain, or any
 *    system but Linux.
 */
inline status_t memory_domain_id_of_pci([[maybe_unused]] char const *pci_bus_id,
                                        [[maybe_unused]] memory_domain_id_t &memory_domain_id) noexcept {
#if FORKUNION_WITH_TOPOLOGY && FORKUNION_OS_LINUX_
    unsigned domain = 0, bus = 0, device = 0, function = 0;
    if (::sscanf(pci_bus_id, "%x:%x:%x.%x", &domain, &bus, &device, &function) != 4)
        return status_t::invalid_argument_k;
    // Drivers differ in case and in the domain's width, while sysfs spells one form.
    char path[256];
    int const path_result = std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%04x:%02x:%02x.%x/numa_node",
                                          domain, bus, device, function);
    if (path_result < 0 || static_cast<std::size_t>(path_result) >= sizeof(path))
        return status_t::invalid_argument_k; // ? Path too long
    FILE *node_file = ::fopen(path, "r");
    if (!node_file) return status_t::topology_unavailable_k; // ? No such device
    int id = -1;
    if (::fscanf(node_file, "%d", &id) != 1) id = -1; // ? Failed to parse
    ::fclose(node_file);
    if (id < 0) return status_t::topology_unavailable_k; // ? The kernel ties it to no node
    memory_domain_id = static_cast<memory_domain_id_t>(id);
    return status_t::success_k;
#else
    return status_t::topology_unavailable_k;
#endif
}
#pragma endregion Linux Memory Domains

#pragma region Linux Core Classes
/*  The per-core facts the Linux harvest splits compute domains by - all read from @c sysfs, where
 *  the kernel publishes them exactly: sockets, capacities, clocks, core PMUs and SMT siblings. */
#if FORKUNION_WITH_TOPOLOGY && FORKUNION_OS_LINUX_

/**
 *  @brief Fetches the socket ID for a given CPU core.
 *  @param[in] core_id The CPU core ID to query.
 *  @return Socket ID >= 0 if successful, or -1 if failed.
 */
inline socket_id_t socket_id_of_core(core_id_t core_id) noexcept {
    char socket_path[256];
    int path_result = std::snprintf(      //
        socket_path, sizeof(socket_path), //
        "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", core_id);
    if (path_result < 0 || static_cast<std::size_t>(path_result) >= sizeof(socket_path))
        return socket_id_t {-1}; // ? Path too long

    FILE *socket_file = ::fopen(socket_path, "r");
    if (!socket_file) return socket_id_t {-1}; // ? Can't read socket info

    int socket_id = -1;
    if (::fscanf(socket_file, "%d", &socket_id) != 1) socket_id = -1; // ? Failed to parse
    ::fclose(socket_file);
    return static_cast<socket_id_t>(socket_id);
}

/**
 *  @brief Fetches the scheduler capacity of a CPU core, used to separate QoS classes.
 *  @return A capacity value where larger means more performant, or 0 if unavailable.
 *
 *  Reads @c /sys/devices/system/cpu/cpuN/cpu_capacity, which the kernel populates from the Energy
 *  Model on ARM @b big.LITTLE/DynamIQ and from ITMT/Thread-Director on Intel @b hybrid chips -
 *  performance cores report ~1024, efficiency cores less. A return of 0 means the core is
 *  homogeneous or the kernel does not expose capacities - the whole node is then one class.
 */
inline std::size_t capacity_of_core(core_id_t core_id) noexcept {
    char capacity_path[256];
    int path_result = std::snprintf(          //
        capacity_path, sizeof(capacity_path), //
        "/sys/devices/system/cpu/cpu%d/cpu_capacity", core_id);
    if (path_result < 0 || static_cast<std::size_t>(path_result) >= sizeof(capacity_path)) return 0; // ? Path too long

    FILE *capacity_file = ::fopen(capacity_path, "r");
    if (!capacity_file) return 0; // ? Homogeneous cores or unsupported kernel

    std::size_t capacity = 0;
    unsigned long long parsed = 0;
    if (::fscanf(capacity_file, "%llu", &parsed) == 1) capacity = static_cast<std::size_t>(parsed);
    ::fclose(capacity_file);
    return capacity;
}

/**
 *  @brief The highest clock @p core_id may reach, in kHz, or 0 without a cpufreq driver.
 *  @note Ranks classes, never forms them: favored cores out-clock the rest of their own class.
 */
inline std::uint32_t max_frequency_of_core(core_id_t core_id) noexcept {
    char frequency_path[256], line[64];
    int const path_result = std::snprintf(      //
        frequency_path, sizeof(frequency_path), //
        "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", core_id);
    if (path_result < 0 || static_cast<std::size_t>(path_result) >= sizeof(frequency_path)) return 0; // ? Path too long
    if (failed(read_line_at_path(frequency_path, line))) return 0; // ? No cpufreq driver, as in most VMs
    return static_cast<std::uint32_t>(::strtoul(line, nullptr, 10));
}

/**
 *  @brief Fills every core's @c class_max_frequency_khz from the core PMU listing it.
 *
 *  A hybrid kernel registers one core PMU per microarchitecture - @c cpu_core and @c cpu_atom on
 *  Intel, one Armv8 PMU per core type on Arm - each listing its cores in @c cpus. A homogeneous x86
 *  kernel registers one @c cpu PMU without that file, and every core stays in one class.
 */
inline void rank_classes_by_core_pmus(std::span<core_order_t> core_orders) noexcept {
    DIR *pmus = ::opendir("/sys/bus/event_source/devices");
    if (!pmus) return;
    while (dirent const *pmu = ::readdir(pmus)) {
        if (pmu->d_name[0] == '.') continue;
        char path[512], line[256];
        int const path_result = std::snprintf(path, sizeof(path), "/sys/bus/event_source/devices/%s/cpus", pmu->d_name);
        if (path_result < 0 || static_cast<std::size_t>(path_result) >= sizeof(path)) continue; // ? Path too long
        if (failed(read_line_at_path(path, line))) continue; // ? Uncore or software PMU
        std::uint32_t highest = 0;
        for_each_id_list_range(line, [&](long const low, long const high) noexcept {
            for (long core = low; core <= high; ++core)
                highest = max_of(highest, max_frequency_of_core(static_cast<core_id_t>(core)));
        });
        for_each_id_list_range(line, [&](long const low, long const high) noexcept {
            for (long core = low; core <= high && static_cast<std::size_t>(core) < core_orders.size(); ++core)
                core_orders[static_cast<std::size_t>(core)].class_max_frequency_khz = highest;
        });
    }
    ::closedir(pmus);
}

/** A core's hardware threads: how many share its physical core, and its position among them. */
struct [[nodiscard]] core_siblings_t {
    std::uint32_t count {1};
    std::uint32_t rank {0};
};

/** Reads @c topology/thread_siblings_list; one sibling at rank 0 where the kernel names none. */
inline core_siblings_t siblings_of_core(core_id_t core_id) noexcept {
    core_siblings_t siblings;
    char path[256], line[256];
    int const path_result = std::snprintf(path, sizeof(path), //
                                          "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", core_id);
    if (path_result < 0 || static_cast<std::size_t>(path_result) >= sizeof(path)) return siblings; // ? Path too long
    if (failed(read_line_at_path(path, line))) return siblings;
    siblings.count = 0;
    for_each_id_list_range(line, [&](long const low, long const high) noexcept {
        siblings.count += static_cast<std::uint32_t>(high - low + 1);
        for (long listed = low; listed <= high; ++listed) siblings.rank += listed < core_id;
    });
    return siblings;
}

#endif // FORKUNION_WITH_TOPOLOGY && FORKUNION_OS_LINUX_
#pragma endregion Linux Core Classes

#pragma region Windows Processor Groups
#if FORKUNION_OS_WINDOWS_

/**
 *  @brief One accumulator per processor group and efficiency class: the union of that class's core
 *      masks within the group, and the largest private cache seen for it.
 *  @sa try_harvest_windows builds these from the processor-core and cache relationships, then reads
 *      them back per NUMA node - so it never keeps a per-processor scratch table.
 */
struct win_group_class_cell_t {

    /** OR of every core of this class in this group. */
    KAFFINITY mask {0};

    /** Largest per-core share of an L1/L2 cache seen for those cores. */
    std::size_t cache_bytes_per_core {0};
};

/**
 *  @brief Detects whether the SDK's @c NUMA_NODE_RELATIONSHIP exposes multi-group <tt>GroupMasks[]</tt>.
 *  @note Version macros are unreliable here - MinGW reports Windows 7 yet defines the member - so
 *      we probe the member itself. Older SDKs model a node as a single group, read by the fallback.
 */
template <typename numa_relationship_type_>
concept a_multi_group_numa_relationship = requires(numa_relationship_type_ &node) { node.GroupMasks; };

/**
 *  @brief Invokes @p visitor with @b (group,mask) for every processor group a NUMA @p node owns.
 *  @note Templated on the node type so the discarded <tt>if constexpr</tt> branch is dependent and only
 *      the supported member is ever compiled. A node spanning several groups, the largest servers,
 *      is thus enumerated in full on new SDKs, and read through its single group on old ones.
 */
template <typename numa_relationship_type_, typename visitor_type_>
inline void win_numa_for_each_group(numa_relationship_type_ const &node, visitor_type_ &&visitor) noexcept {
    if constexpr (a_multi_group_numa_relationship<numa_relationship_type_>) {
        if (node.GroupCount == 0) return visitor(node.GroupMask.Group, node.GroupMask.Mask);
        for (WORD g = 0; g < node.GroupCount; ++g) visitor(node.GroupMasks[g].Group, node.GroupMasks[g].Mask);
    }
    else { visitor(node.GroupMask.Group, node.GroupMask.Mask); }
}

/**
 *  @brief Best-effort socket id for a NUMA @p node: the processor package that owns its cores.
 *  @return @p fallback when package data is unavailable or no package matches.
 *  @note Packages and nodes are both few, so scanning the package buffer per node needs no scratch.
 */
inline socket_id_t win_socket_for_node( //
    BYTE const *package_buffer, DWORD package_len, NUMA_NODE_RELATIONSHIP const &node, socket_id_t fallback) noexcept {
    if (!package_buffer) return fallback;
    int socket_index = 0;
    for (DWORD offset = 0; offset < package_len;) {
        auto const *record = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX const *>(package_buffer + offset);
        if (record->Relationship == RelationProcessorPackage) {
            bool intersects = false;
            PROCESSOR_RELATIONSHIP const &package = record->Processor;
            for (WORD g = 0; g < package.GroupCount; ++g) {
                GROUP_AFFINITY const package_affinity = package.GroupMask[g];
                win_numa_for_each_group(node, [&](WORD node_group, KAFFINITY node_mask) noexcept {
                    if (node_group == package_affinity.Group && (node_mask & package_affinity.Mask)) intersects = true;
                });
            }
            if (intersects) return static_cast<socket_id_t>(socket_index);
            socket_index += 1;
        }
        if (record->Size == 0) break;
        offset += record->Size;
    }
    return fallback;
}
#endif // FORKUNION_OS_WINDOWS_
#pragma endregion Windows Processor Groups

#pragma region Apple Performance Levels
#if FORKUNION_OS_APPLE_

/**
 *  @brief Reads an unsigned integer @c sysctl by name, like "hw.nperflevels", or 0 if unavailable.
 *  @sa Used to harvest the Apple Silicon performance-level topology.
 */
inline std::size_t apple_sysctl_uint(char const *name) noexcept {
    unsigned long long value = 0;
    std::size_t length = sizeof(value);
    if (::sysctlbyname(name, &value, &length, nullptr, 0) != 0) return 0;
    return static_cast<std::size_t>(value);
}
#endif // FORKUNION_OS_APPLE_

/*  The core-quality kit exists for one consumer, the QoS class a @c colocated_pool assigns at
 *  spawn, so that capability gates it: disabling it drops producer, field, and consumer alike. */
#if FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS

/** Reads a string @c sysctl by name into @p out, NUL-terminated, and empty where it is missing. */
inline void apple_sysctl_string(char const *name, char *out, std::size_t cap) noexcept {
    if (cap == 0) return;
    std::size_t length = cap;
    if (::sysctlbyname(name, out, &length, nullptr, 0) != 0) {
        out[0] = '\0';
        return;
    }
    // ? A value that exactly filled the buffer arrives unterminated
    out[cap - 1] = '\0';
}

/**
 *  @brief The name Apple gives an absolute core class, or @c nullptr for an unknown one.
 *  @note The one source of truth for the names; @c apple_core_quality_from_name inverts it.
 */
inline char const *apple_core_quality_name(apple_core_quality_t const quality) noexcept {
    switch (quality) {
    case apple_core_quality_t::efficiency_k: return "Efficiency";
    case apple_core_quality_t::performance_k: return "Performance";
    case apple_core_quality_t::super_k: return "Super";
    default: return nullptr;
    }
}

/**
 *  @brief Maps a <tt>hw.perflevelN.name</tt> to its absolute class; inverts @c apple_core_quality_name.
 *  @return performance_k for a null or unrecognised name, so @c UTILITY is never guessed.
 */
inline apple_core_quality_t apple_core_quality_from_name(char const *name) noexcept {
    if (name == nullptr) return apple_core_quality_t::performance_k;
    for (apple_core_quality_t const quality :
         {apple_core_quality_t::efficiency_k, apple_core_quality_t::performance_k, apple_core_quality_t::super_k}) {
        char const *const candidate = apple_core_quality_name(quality);
        if (candidate != nullptr && std::strcmp(candidate, name) == 0) return quality;
    }
    return apple_core_quality_t::performance_k;
}
#endif // FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS
#pragma endregion Apple Performance Levels

#pragma endregion Platform Probes

#pragma region Machine Topology

/**
 *  @brief NUMA topology descriptor: describing memory pools and core counts next to them.
 *
 *  Uses dynamic memory to store the NUMA nodes and their cores. Assuming we may soon have Intel
 *  "Sierra Forest"-like CPUs with 288 cores with up to 8 sockets per node, this structure can
 *  easily grow to 10 KB.
 */
template <std::size_t max_page_sizes_ = 4, typename allocator_type_ = std::allocator<char>>
struct machine_topology {

    using allocator_t = allocator_type_;
    using cores_allocator_t = typename std::allocator_traits<allocator_t>::template rebind_alloc<core_id_t>;
    using memory_domains_allocator_t =
        typename std::allocator_traits<allocator_t>::template rebind_alloc<memory_domain_t>;
    using domains_allocator_t = typename std::allocator_traits<allocator_t>::template rebind_alloc<compute_domain_t>;
    using core_orders_allocator_t = typename std::allocator_traits<allocator_t>::template rebind_alloc<core_order_t>;
    static constexpr std::size_t max_page_sizes_k = max_page_sizes_;

  private:
    /** Allocator that backs every heap array below. */
    [[no_unique_address]] allocator_t allocator_ {};

    /** Memory domains, one per NUMA node. */
    dynamic_array<memory_domain_t, memory_domains_allocator_t> memory_domains_;

    /** Core IDs grouped by node then QoS; the nodes and domains below slice into this. */
    dynamic_array<core_id_t, cores_allocator_t> domain_core_ids_;

    /** Compute domains, one per same-QoS core run within a node; sized for the worst case. */
    dynamic_array<compute_domain_t, domains_allocator_t> compute_domains_;

    /** Number of memory domains, one per NUMA node. */
    std::size_t memory_domains_count_ {0};

    /** Total number of cores in all nodes. */
    std::size_t logical_cores_count_ {0};

    /** Number of compute domains actually written, never more than <tt>compute_domains_.size()</tt>. */
    std::size_t compute_domains_count_ {0};

    /** Number of distinct QoS classes, at least 1. */
    std::size_t compute_levels_count_ {1};

  public:
#pragma region Lifetime

    constexpr machine_topology() noexcept = default;

    // ! The arrays move their heap pointers, so the `core_ids` slices the nodes and domains hold
    // ! into `domain_core_ids_` survive a move untouched.
    machine_topology(machine_topology &&o) noexcept
        : allocator_(std::move(o.allocator_)), memory_domains_(std::move(o.memory_domains_)),
          domain_core_ids_(std::move(o.domain_core_ids_)), compute_domains_(std::move(o.compute_domains_)),
          memory_domains_count_(std::exchange(o.memory_domains_count_, 0)),
          logical_cores_count_(std::exchange(o.logical_cores_count_, 0)),
          compute_domains_count_(std::exchange(o.compute_domains_count_, 0)),
          compute_levels_count_(std::exchange(o.compute_levels_count_, 1)) {}

    machine_topology &operator=(machine_topology &&other) noexcept {
        if (this != &other) {
            allocator_ = std::move(other.allocator_);
            memory_domains_ = std::move(other.memory_domains_);
            domain_core_ids_ = std::move(other.domain_core_ids_);
            compute_domains_ = std::move(other.compute_domains_);
            memory_domains_count_ = std::exchange(other.memory_domains_count_, 0);
            logical_cores_count_ = std::exchange(other.logical_cores_count_, 0);
            compute_domains_count_ = std::exchange(other.compute_domains_count_, 0);
            compute_levels_count_ = std::exchange(other.compute_levels_count_, 1);
        }
        return *this;
    }

    machine_topology(machine_topology const &) = delete;
    machine_topology &operator=(machine_topology const &) = delete;

    ~machine_topology() noexcept { reset(); }

    void reset() noexcept {
        memory_domains_.reset();
        domain_core_ids_.reset();
        compute_domains_.reset();
        memory_domains_count_ = logical_cores_count_ = compute_domains_count_ = 0;
        compute_levels_count_ = 1;
    }

    /**
     *  @brief Copy-assigns the topology from @p other.
     *
     *  Instead of a copy-constructor we expose an explicit operation that can fail - returning
     *  @c false if *any* intermediate allocation fails. On success the current instance owns a deep
     *  copy, and on failure the current instance is unchanged.
     *
     *  @param[in] other The topology to deep-copy from, left unchanged.
     */
    status_t assign(machine_topology const &other) noexcept {
        if (this == &other) return status_t::success_k; // ? Self-assignment is a no-op

        // Prepare scratch. Any `resize` that fails frees whatever the others took, on the way out.
        dynamic_array<memory_domain_t, memory_domains_allocator_t> scratch_nodes {
            memory_domains_allocator_t {allocator_}};
        dynamic_array<core_id_t, cores_allocator_t> scratch_core_ids {cores_allocator_t {allocator_}};
        dynamic_array<compute_domain_t, domains_allocator_t> scratch_domains {domains_allocator_t {allocator_}};
        if (status_t const grew = scratch_nodes.resize(other.memory_domains_count_); failed(grew)) return grew; // ! OOM
        if (status_t const grew = scratch_core_ids.resize(other.logical_cores_count_); failed(grew))
            return grew; // ! OOM
        if (status_t const grew = scratch_domains.resize(other.logical_cores_count_); failed(grew))
            return grew; // ! OOM

        // Deep copy, re-basing every `core_ids` slice into our own block of core IDs
        core_id_t const *const other_cores = other.domain_core_ids_.data();
        if (other.logical_cores_count_ > 0)
            std::memcpy(scratch_core_ids.data(), other_cores, other.logical_cores_count_ * sizeof(core_id_t));
        auto const rebase = [&](std::span<core_id_t const> const cores) noexcept {
            if (cores.empty()) return std::span<core_id_t const> {}; // ? Cpuless nodes slice nothing
            return std::span<core_id_t const>(scratch_core_ids)
                .subspan(static_cast<std::size_t>(cores.data() - other_cores), cores.size());
        };
        for (std::size_t i = 0; i < other.memory_domains_count_; ++i) {
            scratch_nodes[i] = other.memory_domains_[i];
            scratch_nodes[i].core_ids = rebase(other.memory_domains_[i].core_ids);
        }
        for (std::size_t i = 0; i < other.compute_domains_count_; ++i) {
            scratch_domains[i] = other.compute_domains_[i];
            scratch_domains[i].core_ids = rebase(other.compute_domains_[i].core_ids);
        }

        memory_domains_ = std::move(scratch_nodes); // ? Assignment frees the old buffers
        domain_core_ids_ = std::move(scratch_core_ids);
        compute_domains_ = std::move(scratch_domains);
        memory_domains_count_ = other.memory_domains_count_;
        logical_cores_count_ = other.logical_cores_count_;
        compute_domains_count_ = other.compute_domains_count_;
        compute_levels_count_ = other.compute_levels_count_;
        return status_t::success_k;
    }

#pragma endregion Lifetime

#pragma region Core API

    /** Number of memory domains, one per NUMA node; see also @ref compute_domains_count. */
    std::size_t memory_domains_count() const noexcept { return memory_domains_count_; }
    std::size_t logical_cores_count() const noexcept { return logical_cores_count_; }

    /** The memory domain at @p memory_domain_index, in [0, <tt>memory_domains_count()</tt>). */
    memory_domain_t const &memory_domain_at(memory_domain_index_t const memory_domain_index) const noexcept {
        assert(memory_domain_index < memory_domains_count_ && "Memory domain index is out of bounds");
        return memory_domains_[memory_domain_index];
    }

    /** Number of compute domains - one per same-QoS core run within a node. */
    std::size_t compute_domains_count() const noexcept { return compute_domains_count_; }

    /** Number of distinct QoS classes across all compute domains, at least 1. */
    std::size_t compute_levels_count() const noexcept { return compute_levels_count_; }

    /** The compute domain at @p compute_domain_index, in [0, <tt>compute_domains_count()</tt>). */
    compute_domain_t const &compute_domain_at(compute_domain_index_t const compute_domain_index) const noexcept {
        assert(compute_domain_index < compute_domains_count_ && "Compute domain ID is out of bounds");
        return compute_domains_[compute_domain_index];
    }

    /** The memory domain nearest a compute domain - its NUMA node; 0 if out of range. */
    memory_domain_index_t local_memory_of(compute_domain_index_t const compute_domain_index) const noexcept {
        if (compute_domain_index >= compute_domains_count_) return memory_domain_index_t {};
        return compute_domains_[compute_domain_index].memory_domain_index;
    }

#pragma endregion Core API

#pragma region Portable Harvest

    /**
     *  @brief Fills a single memory domain and compute domain covering every allowed core.
     *  @return false only if the core count is zero or an allocation fails.
     *
     *  The uniform view used when no richer topology source exists - a build without
     *  @c FORKUNION_WITH_TOPOLOGY, or a machine the kernel reports no NUMA for. Every query then
     *  returns a sensible whole-machine answer and a @c distributed_pool degenerates to one domain,
     *  so @c fu_topology_t is usable anywhere.
     */
    status_t harvest_portable() noexcept {
        reset();

        // Name the allowed cores, never just count them: a dense `0..n-1` iota over the count would
        // report ids 0-7 under `taskset -c 8-15` - eight cores we may not run on. Where no mask
        // exists the platform numbers them densely anyway, and the iota is then the honest answer.
        core_mask_t allowed;
        bool const allowed_known = succeeded(capture_thread_cores(allowed)) && allowed.count() != 0;
        std::size_t const cores = allowed_known ? allowed.count() : possible_cores();
        if (cores == 0) return status_t::topology_unavailable_k;

        dynamic_array<memory_domain_t, memory_domains_allocator_t> nodes {memory_domains_allocator_t {allocator_}};
        dynamic_array<core_id_t, cores_allocator_t> core_ids {cores_allocator_t {allocator_}};
        dynamic_array<compute_domain_t, domains_allocator_t> domains {domains_allocator_t {allocator_}};
        if (status_t const grew = nodes.resize(1); failed(grew)) return grew;
        if (status_t const grew = core_ids.resize(cores); failed(grew)) return grew;
        if (status_t const grew = domains.resize(1); failed(grew)) return grew;

        core_id_t *const core_ids_ptr = core_ids.data();
        if (allowed_known) {
            std::size_t written = 0;
            std::size_t const id_space = allowed.capacity();
            for (std::size_t bit = 0; bit < id_space && written < cores; ++bit)
                if (allowed.contains(static_cast<core_id_t>(bit)))
                    core_ids_ptr[written++] = static_cast<core_id_t>(bit);
        }
        else {
            for (std::size_t i = 0; i < cores; ++i) core_ids_ptr[i] = static_cast<core_id_t>(i);
        }

        memory_domain_t &node = nodes.data()[0];
        node.memory_domain_id = memory_domain_id_t {0};
        node.socket_id = socket_id_t {0};
        node.volume_ram = volume_ram();
        node.core_ids = std::span(core_ids);

        compute_domain_t &domain = domains.data()[0];
        domain.memory_domain_id = memory_domain_id_t {0};
        domain.memory_domain_index = memory_domain_index_t {0};
        domain.compute_level = compute_level_t {0};
        domain.capacity = 0;
        domain.cache_bytes_per_core = l2_cache_of_core(core_ids_ptr[0], node.core_ids).bytes_per_core();
        domain.core_ids = node.core_ids;

        // Moving an array keeps its heap pointer, so every `core_ids` slice above stays valid.
        memory_domains_ = std::move(nodes);
        domain_core_ids_ = std::move(core_ids);
        compute_domains_ = std::move(domains);
        memory_domains_count_ = 1;
        logical_cores_count_ = cores;
        compute_domains_count_ = 1;
        compute_levels_count_ = 1;
        return status_t::success_k;
    }

#pragma endregion Portable Harvest

#pragma region FreeBSD Harvest
#if FORKUNION_OS_FREEBSD_

    /**
     *  @brief Harvests memory domains and cores through the in-kernel @c cpuset/NUMA framework.
     *  @sa harvest dispatches here; @c try_harvest_portable is the fallback when NUMA is absent.
     *
     *  FreeBSD ships no @c libnuma. <tt>sysctl vm.ndomains</tt> counts the NUMA memory domains, and
     *  <tt>cpuset_getaffinity(CPU_WHICH_DOMAIN)</tt> reports the cores each one owns. Every domain's cores
     *  are intersected with the set this process may actually run on, exactly as the Linux harvest
     *  does, so a jailed or @c cpuset-narrowed process never sizes a pool from cores it will never
     *  be scheduled on. Cores are not ranked by class here - FreeBSD publishes no per-core capacity
     *  - so each memory domain yields exactly one compute domain.
     */
    status_t harvest_freebsd() noexcept {
        reset();

        core_mask_t allowed;
        bool const allowed_known = succeeded(capture_thread_cores(allowed)) && allowed.count() != 0;

        int domain_count = 0;
        std::size_t domain_count_size = sizeof(domain_count);
        if (::sysctlbyname("vm.ndomains", &domain_count, &domain_count_size, nullptr, 0) != 0 || domain_count < 1)
            return harvest_portable(); // ? No NUMA report - one uniform domain

        // A scratch mask reused for each domain's core set. `try_capture_thread_cores` already
        // proved a `cpuset_t`-sized buffer round-trips through the kernel; the domain query fills
        // the same shape.
        core_mask_t domain_mask;
        if (status_t const grew = domain_mask.resize(); failed(grew)) return grew;

        // First pass - measure. Only a domain that owns at least one runnable core becomes a memory
        // domain; one masked away entirely offers nothing to size the pool from.
        std::size_t fetched_memory_domains = 0, fetched_cores = 0;
        for (int domain_id = 0; domain_id < domain_count; ++domain_id) {
            domain_mask.clear();
            if (::cpuset_getaffinity(CPU_LEVEL_WHICH, CPU_WHICH_DOMAIN, static_cast<id_t>(domain_id),
                                     domain_mask.bytes(), static_cast<cpuset_t *>(domain_mask.data())) != 0)
                continue; // ! A domain the kernel would not describe
            std::size_t node_cores = 0;
            std::size_t const id_space = domain_mask.capacity();
            for (std::size_t bit = 0; bit < id_space; ++bit) {
                core_id_t const core = static_cast<core_id_t>(bit);
                if (!domain_mask.contains(core)) continue;
                if (allowed_known && !allowed.contains(core)) continue;
                ++node_cores;
            }
            if (node_cores == 0) continue;
            fetched_memory_domains += 1;
            fetched_cores += node_cores;
        }
        if (fetched_memory_domains == 0) return harvest_portable(); // ? Every domain masked away

        // Second pass: allocate one compute domain per memory domain; cores are unranked here.
        dynamic_array<memory_domain_t, memory_domains_allocator_t> nodes {memory_domains_allocator_t {allocator_}};
        dynamic_array<core_id_t, cores_allocator_t> core_ids {cores_allocator_t {allocator_}};
        dynamic_array<compute_domain_t, domains_allocator_t> domains {domains_allocator_t {allocator_}};
        if (status_t const grew = nodes.resize(fetched_memory_domains); failed(grew)) return grew;
        if (status_t const grew = core_ids.resize(fetched_cores); failed(grew)) return grew;
        if (status_t const grew = domains.resize(fetched_memory_domains); failed(grew)) return grew;
        memory_domain_t *const nodes_ptr = nodes.data();
        core_id_t *const core_ids_ptr = core_ids.data();
        compute_domain_t *const domains_ptr = domains.data();

        // FreeBSD publishes no stable per-domain memory size, so split the machine total evenly - a
        // weight for domain selection, not an accounting figure.
        std::size_t const ram_per_domain = volume_ram() / fetched_memory_domains;

        std::size_t core_index = 0, node_index = 0;
        for (int domain_id = 0; domain_id < domain_count; ++domain_id) {
            domain_mask.clear();
            if (::cpuset_getaffinity(CPU_LEVEL_WHICH, CPU_WHICH_DOMAIN, static_cast<id_t>(domain_id),
                                     domain_mask.bytes(), static_cast<cpuset_t *>(domain_mask.data())) != 0)
                continue;
            std::size_t const core_begin = core_index;
            std::size_t const id_space = domain_mask.capacity();
            for (std::size_t bit = 0; bit < id_space; ++bit) {
                core_id_t const core = static_cast<core_id_t>(bit);
                if (!domain_mask.contains(core)) continue;
                if (allowed_known && !allowed.contains(core)) continue;
                core_ids_ptr[core_index++] = core;
            }
            std::size_t const node_cores = core_index - core_begin;
            if (node_cores == 0) continue;

            memory_domain_t &node = nodes_ptr[node_index];
            node.memory_domain_id = static_cast<memory_domain_id_t>(domain_id);
            // ? No socket map through this path; leave it as elsewhere non-Linux
            node.socket_id = socket_id_t {-1};
            node.volume_ram = ram_per_domain;
            node.core_ids = std::span(core_ids).subspan(core_begin, node_cores);
            [[maybe_unused]] status_t const pages = // ! Optional - huge pages are not required
                node.page_sizes.harvest(static_cast<memory_domain_id_t>(domain_id));

            compute_domain_t &domain = domains_ptr[node_index];
            domain.memory_domain_id = static_cast<memory_domain_id_t>(domain_id);
            domain.memory_domain_index = static_cast<memory_domain_index_t>(node_index);
            domain.compute_level = compute_level_t {0};
            domain.capacity = 0;
            domain.cache_bytes_per_core = l2_cache_of_core(core_ids_ptr[core_begin], node.core_ids).bytes_per_core();
            domain.core_ids = node.core_ids;
            ++node_index;
        }

        // Moving an array keeps its heap pointer, so every `core_ids` slice above stays valid.
        memory_domains_ = std::move(nodes);
        domain_core_ids_ = std::move(core_ids);
        compute_domains_ = std::move(domains);
        memory_domains_count_ = fetched_memory_domains;
        logical_cores_count_ = fetched_cores;
        compute_domains_count_ = fetched_memory_domains;
        compute_levels_count_ = 1;
        return status_t::success_k;
    }
#endif // FORKUNION_OS_FREEBSD_
#pragma endregion FreeBSD Harvest

#pragma region Linux Harvest and Dispatch

    /**
     *  @brief Harvests CPU-memory topology - Linux NUMA nodes, or Apple Silicon performance levels.
     *  @return true if the harvest was successful and the topology is ready to use, or false if the
     *      platform lacks topology support or the harvest failed.
     *
     *  Falls back to @c try_harvest_portable whenever no richer source is available, so a spawned
     *  pool always sees at least one compute and one memory domain.
     */
    status_t harvest() noexcept {
#if FORKUNION_WITH_TOPOLOGY && FORKUNION_OS_LINUX_
        reset();

        // The cores this process may actually run on. A cgroup `cpuset` or a `taskset` narrows it,
        // and a domain's CPU list must be intersected with it - otherwise we would size the pool
        // from the machine and pin workers onto cores the kernel will never schedule us on.
        core_mask_t allowed;
        bool const allowed_known = succeeded(capture_thread_cores(allowed)) && allowed.count() != 0;

        if (!linux_has_memory_domains()) return harvest_portable(); // ? No NUMA - one uniform domain

        // A scratch mask reused for each domain's core set - sized once, refilled per domain, and
        // owned by this harvest's allocator rather than by a `malloc` behind
        // `numa_allocate_cpumask`.
        core_mask_t domain_mask;
        if (status_t const grew = domain_mask.resize(); failed(grew)) return grew; // ! Allocation failed

        // First pass - measure
        std::size_t fetched_memory_domains = 0, fetched_cores = 0;
        std::size_t const memory_domain_ids = static_cast<std::size_t>(max_memory_domain_id() + 1); // ? 0 if unread
        for (std::size_t node_number = 0; node_number != memory_domain_ids; ++node_number) {
            memory_domain_id_t const memory_domain_id = static_cast<memory_domain_id_t>(node_number);
            std::size_t node_ram = 0;
            if (failed(read_ram_bytes_of_memory_domain(memory_domain_id, node_ram))) continue; // ! Offline
            if (failed(capture_memory_domain_cores(memory_domain_id, domain_mask))) continue;  // ! No CPU map
            // A cpuless memory domain (HBM-flat, CXL expander, GPU HBM) reports zero cores, yet is
            // a valid memory domain - and so is one whose every core was masked away from us.
            std::size_t node_cores = 0;
            std::size_t const id_space = domain_mask.capacity();
            for (std::size_t bit = 0; bit < id_space; ++bit) {
                core_id_t const core = static_cast<core_id_t>(bit);
                if (!domain_mask.contains(core)) continue;
                if (allowed_known && !allowed.contains(core)) continue;
                ++node_cores;
            }
            fetched_memory_domains += 1;
            fetched_cores += node_cores;
        }
        if (fetched_memory_domains == 0) return status_t::topology_unavailable_k; // ! Not a valid state

        // Second pass - allocate. At most one compute domain per core (fully heterogeneous node).
        // A failed `resize` leaves its array empty, and every array frees itself on the way out.
        dynamic_array<memory_domain_t, memory_domains_allocator_t> nodes {memory_domains_allocator_t {allocator_}};
        dynamic_array<core_id_t, cores_allocator_t> core_ids {cores_allocator_t {allocator_}};
        dynamic_array<compute_domain_t, domains_allocator_t> domains {domains_allocator_t {allocator_}};
        if (status_t const grew = nodes.resize(fetched_memory_domains); failed(grew)) return grew;
        if (status_t const grew = core_ids.resize(fetched_cores); failed(grew)) return grew;
        if (status_t const grew = domains.resize(fetched_cores); failed(grew)) return grew;
        memory_domain_t *const nodes_ptr = nodes.data();
        core_id_t *const core_ids_ptr = core_ids.data();
        compute_domain_t *const domains_ptr = domains.data();

        // A scratch table of every configured CPU's place in the split, filled once below and read
        // by the per-node sorts - O(n^2) comparisons - instead of re-opening sysfs each time.
        dynamic_array<core_order_t, core_orders_allocator_t> core_orders {core_orders_allocator_t {allocator_}};
        if (status_t const grew = core_orders.resize(domain_mask.capacity()); failed(grew)) return grew;

        // Populate
        for (std::size_t node_number = 0, core_index = 0, node_index = 0; node_number != memory_domain_ids;
             ++node_number) {
            memory_domain_id_t const memory_domain_id = static_cast<memory_domain_id_t>(node_number);
            std::size_t node_ram = 0;
            if (failed(read_ram_bytes_of_memory_domain(memory_domain_id, node_ram))) continue;
            if (failed(capture_memory_domain_cores(memory_domain_id, domain_mask))) continue;

            memory_domain_t &node = nodes_ptr[node_index];
            node.memory_domain_id = memory_domain_id;
            node.volume_ram = node_ram;

            // Most likely, this will fill `core_ids_ptr` with `std::iota`-like values. The count is
            // whatever the loop admits, so the mask and the slice can never disagree.
            std::size_t const core_index_before = core_index;
            std::size_t const id_space = domain_mask.capacity();
            for (std::size_t bit_offset = 0; bit_offset < id_space; ++bit_offset) {
                core_id_t const core = static_cast<core_id_t>(bit_offset);
                if (!domain_mask.contains(core)) continue;
                if (allowed_known && !allowed.contains(core)) continue;
                core_ids_ptr[core_index++] = core;
            }
            node.core_ids = std::span(core_ids).subspan(core_index_before, core_index - core_index_before);

            // ? A cpuless memory domain has no core to query, so its socket stays unknown
            node.socket_id = node.core_ids.empty() ? socket_id_t {-1} : socket_id_of_core(node.core_ids.front());

            // Fetch Huge Page sizes for this NUMA node
            [[maybe_unused]] status_t const pages = // ! Optional - huge pages are not required
                node.page_sizes.harvest(memory_domain_id);
            node_index++;
        }

        // Sort the nodes by socket ID, then by number of cores, then by first core ID.
        bubble_sort(std::span(nodes), [](memory_domain_t const &a, memory_domain_t const &b) noexcept {
            if (a.socket_id != b.socket_id) return a.socket_id < b.socket_id;
            if (a.core_ids.size() != b.core_ids.size())
                return a.core_ids.size() > b.core_ids.size(); // ? Sort by descending core count
            // ? Cpuless slices are empty, so guard the dereference and sort them first
            core_id_t const a_first = a.core_ids.empty() ? core_id_t {-1} : a.core_ids.front();
            core_id_t const b_first = b.core_ids.empty() ? core_id_t {-1} : b.core_ids.front();
            return a_first < b_first; // ? Sort by first core ID
        });

        // Cache each harvested core's scheduler capacity once, keyed by core ID. The split below
        // sorts and compares capacities repeatedly, so reading sysfs per comparison would be
        // O(cores^2) file opens on a large node - a single pass here amortizes that to O(cores).
        // Widened first: 32-bit GCC rejects a cast from `std::size_t` to its twin `std::uint32_t`.
        for (core_id_t const core_id : std::span(core_ids))
            core_orders[core_id].capacity = static_cast<std::uint32_t>(std::uint64_t {capacity_of_core(core_id)});

        // A kernel rating every core alike rates nothing - Intel hybrid with SMT on, or an Arm
        // kernel publishing no capacities - yet still names each class exactly, through its PMU.
        bool capacities_differ = false;
        for (core_id_t const core_id : std::span(core_ids))
            capacities_differ = capacities_differ || core_orders[core_id].capacity != core_orders[core_ids[0]].capacity;
        if (!capacities_differ) {
            for (core_id_t const core_id : std::span(core_ids)) core_orders[core_id].capacity = 0;
            rank_classes_by_core_pmus(std::span(core_orders));
        }

        // Split each memory domain's cores into compute domains: by class, then by cache cluster,
        // with first hardware threads ahead of their siblings. The cores sort in place, within the
        // node's slice of `core_ids`, which the harvest still owns.
        auto const same_class = [&](core_id_t const a, core_id_t const b) noexcept {
            return core_orders[a].capacity == core_orders[b].capacity &&
                   core_orders[a].class_max_frequency_khz == core_orders[b].class_max_frequency_khz;
        };
        auto const class_before = [&](core_id_t const &a, core_id_t const &b) noexcept {
            if (core_orders[a].capacity != core_orders[b].capacity)
                return core_orders[a].capacity < core_orders[b].capacity;
            return core_orders[a].class_max_frequency_khz < core_orders[b].class_max_frequency_khz;
        };
        std::size_t domains_written = 0;
        for (std::size_t node_index = 0; node_index != fetched_memory_domains; ++node_index) {
            memory_domain_t const &node = nodes_ptr[node_index];
            if (node.core_ids.empty()) continue; // ? A cpuless node yields no compute domain
            std::span<core_id_t> const node_cores = std::span(core_ids).subspan(
                static_cast<std::size_t>(node.core_ids.data() - core_ids_ptr), node.core_ids.size());

            // Ascending class groups efficiency cores before performance cores.
            bubble_sort(node_cores, class_before);

            // Within each class, name every core's cluster and SMT rank. Only a cache confined to
            // the class and wider than one physical core cuts it: four E-cores' shared L2 does, a
            // P-core's own L2 does not, and a chip-wide L3 is confined to no class.
            for (std::size_t class_begin = 0, core = 1; core <= node_cores.size(); ++core) {
                if (core != node_cores.size() && same_class(node_cores[core], node_cores[class_begin])) continue;
                std::span<core_id_t const> const class_cores = node_cores.subspan(class_begin, core - class_begin);
                for (core_id_t const member : class_cores) {
                    core_siblings_t const siblings = siblings_of_core(member);
                    cache_instance_t const cache = cluster_cache_of_core(member, class_cores);
                    core_orders[member].sibling_rank = siblings.rank;
                    core_orders[member].cluster_core_id =
                        cache.sharing_cores > siblings.count ? cache.first_core_id : core_id_t {-1};
                }
                class_begin = core;
            }

            // Clusters next, then first hardware threads before their siblings, so a pool smaller
            // than its domain spreads over physical cores before doubling up on any.
            bubble_sort(node_cores, [&](core_id_t const &a, core_id_t const &b) noexcept {
                if (!same_class(a, b)) return class_before(a, b);
                if (core_orders[a].cluster_core_id != core_orders[b].cluster_core_id)
                    return core_orders[a].cluster_core_id < core_orders[b].cluster_core_id;
                return core_orders[a].sibling_rank < core_orders[b].sibling_rank;
            });

            std::size_t run_begin = 0;
            for (std::size_t core = 1; core <= node_cores.size(); ++core) {
                core_id_t const first = node_cores[run_begin];
                bool const domain_continues =
                    core != node_cores.size() && same_class(node_cores[core], first) &&
                    core_orders[node_cores[core]].cluster_core_id == core_orders[first].cluster_core_id;
                if (domain_continues) continue;

                std::span<core_id_t const> const domain_cores = node_cores.subspan(run_begin, core - run_begin);
                compute_domain_t &domain = domains_ptr[domains_written++];
                domain.memory_domain_id = node.memory_domain_id;
                domain.memory_domain_index = static_cast<memory_domain_index_t>(node_index);
                // TODO: measure `capacity` in-house too, like the memory edges. The scheduler's
                // `cpu_capacity` is the platform's opinion, and most kernels report none; the
                // measured-distances infrastructure could rate cores by observed throughput,
                // but needs the same bucketing as the fabric's tier derivation, or every domain
                // becomes its own `compute_level` and the QoS split explodes.
                domain.capacity = core_orders[first].capacity; // ? 0 after a tie - ranked, not rated
                domain.cache_bytes_per_core = l2_cache_of_core(first, domain_cores).bytes_per_core();
                domain.core_ids = domain_cores;
                run_begin = core;
            }
        }

        // Rank the domains' classes into dense QoS ordinals, sorted least-to-most performant.
        std::size_t const compute_levels = dense_rank(
            domains_written,
            [&](std::size_t index) noexcept {
                core_order_t const &order = core_orders[domains_ptr[index].core_ids.front()];
                return std::uint64_t {order.capacity} << 32 | order.class_max_frequency_khz;
            },
            [domains_ptr](std::size_t index, std::size_t rank) noexcept {
                domains_ptr[index].compute_level = static_cast<compute_level_t>(rank);
            });

        // Commit. Moving an array keeps its heap pointer, so every `core_ids` slice stays valid.
        memory_domains_ = std::move(nodes);
        domain_core_ids_ = std::move(core_ids);
        compute_domains_ = std::move(domains);
        memory_domains_count_ = fetched_memory_domains;
        logical_cores_count_ = fetched_cores;
        compute_domains_count_ = domains_written;
        compute_levels_count_ = compute_levels;

        // Memory tiers are not the harvest's to declare: the kernel's memory-tiering ranking was
        // dropped alongside ACPI HMAT - both are the platform's opinion of the fabric - and
        // `measured_fabric::harvest` in `distributed.hpp` derives real tiers from observed
        // bandwidths, latency splitting ties.
        return status_t::success_k; // ? Every scratch array above frees itself here
#endif                              // FORKUNION_WITH_TOPOLOGY
#if FORKUNION_OS_APPLE_
        return harvest_apple();
#elif FORKUNION_OS_WINDOWS_
        return harvest_windows();
#elif FORKUNION_OS_FREEBSD_
        return harvest_freebsd();
#else
        return harvest_portable();
#endif
    }

#pragma endregion Linux Harvest and Dispatch

#pragma region Apple Harvest
#if FORKUNION_OS_APPLE_

    /**
     *  @brief Harvests the Apple Silicon topology from @c sysctl performance levels.
     *  @return false if the machine reports no logical CPUs or an allocation failed.
     *
     *  Apple Silicon is one UMA memory domain shared by every core, so we build a single memory
     *  domain. The compute axis is cut twice: first by <tt>hw.perflevelN</tt>, then by @c cpusperl2 within
     *  each level, because a performance level may span several L2 clusters that share no cache.
     *  A compute domain is cores sharing a QoS class @b and locality, so the cluster is the unit.
     *  Domains from one level carry that level's @c compute_level; <tt>hw.perflevel0</tt> ranks highest.
     *
     *  Performance levels rank cores without rating them, and the parts they distinguish need not
     *  differ in clock - some pair equal scalar throughput with unequal cache. So @c capacity stays
     *  0 and only @c cache_bytes_per_core is populated; weighting work by the level ordinal would
     *  hand a wide-cache cluster more tasks than it can necessarily retire any faster.
     *
     *  @note macOS exposes no hard pinning - <tt>thread_policy_set(THREAD_AFFINITY_POLICY)</tt> returns
     *      @c KERN_NOT_SUPPORTED on arm64, and QoS classes are the only placement lever. These
     *      domains are therefore descriptive: @c spawn_on reports them, the kernel still migrates.
     */
    status_t harvest_apple() noexcept {
        std::size_t const total_cores = apple_sysctl_uint("hw.logicalcpu");
        if (total_cores == 0) return status_t::topology_unavailable_k;
        std::size_t const memory_size = apple_sysctl_uint("hw.memsize");
        std::size_t const levels = apple_sysctl_uint("hw.nperflevels");

        // Count the non-empty performance levels so each becomes one compute level.
        std::size_t nonempty_levels = 0;
        for (std::size_t level = 0; level < levels; ++level) {
            char name[64];
            std::snprintf(name, sizeof(name), "hw.perflevel%zu.logicalcpu", level);
            if (apple_sysctl_uint(name)) nonempty_levels += 1;
        }
        if (nonempty_levels == 0) nonempty_levels = 1; // ? One level covering every core

        // `compute_domains_` is sized to `logical_cores_count_` across the class (at most one
        // domain per core).
        dynamic_array<memory_domain_t, memory_domains_allocator_t> nodes {memory_domains_allocator_t {allocator_}};
        dynamic_array<core_id_t, cores_allocator_t> core_ids {cores_allocator_t {allocator_}};
        dynamic_array<compute_domain_t, domains_allocator_t> domains {domains_allocator_t {allocator_}};
        if (status_t const grew = nodes.resize(1); failed(grew)) return grew;
        if (status_t const grew = core_ids.resize(total_cores); failed(grew)) return grew;
        if (status_t const grew = domains.resize(total_cores); failed(grew)) return grew;
        memory_domain_t *const nodes_ptr = nodes.data();
        core_id_t *const core_ids_ptr = core_ids.data();
        compute_domain_t *const domains_ptr = domains.data();
        for (std::size_t i = 0; i < total_cores; ++i) core_ids_ptr[i] = static_cast<core_id_t>(i);

        memory_domain_t &node = nodes_ptr[0];
        node.memory_domain_id = memory_domain_id_t {0};
        node.socket_id = socket_id_t {0};
        node.volume_ram = memory_size;
        node.core_ids = std::span(core_ids);

        // One compute domain per L2 cluster. Apple lists cores fastest-level first, so
        // `hw.perflevel0` takes the highest compute level; every cluster carved out of it repeats
        // that same level.
        std::size_t core_offset = 0, domains_written = 0, levels_written = 0;
        for (std::size_t level = 0; level < levels && core_offset < total_cores; ++level) {
            char name[64];
            std::snprintf(name, sizeof(name), "hw.perflevel%zu.logicalcpu", level);
            std::size_t level_cores = apple_sysctl_uint(name);
            if (level_cores == 0) continue;
            if (core_offset + level_cores > total_cores) level_cores = total_cores - core_offset;

            std::snprintf(name, sizeof(name), "hw.perflevel%zu.l2cachesize", level);
            std::size_t const level_cache_bytes = apple_sysctl_uint(name);
            std::snprintf(name, sizeof(name), "hw.perflevel%zu.cpusperl2", level);
            std::size_t cores_per_cluster = apple_sysctl_uint(name);
            // ? A level with no `cpusperl2` is one undivided cluster, not zero-sized ones.
            if (cores_per_cluster == 0 || cores_per_cluster > level_cores) cores_per_cluster = level_cores;

#if FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS
            // The absolute class the QoS choice keys on; a hidden name (a locked-down sandbox)
            // parses to a big tier, never to efficiency cores.
            std::snprintf(name, sizeof(name), "hw.perflevel%zu.name", level);
            char level_name[32];
            apple_sysctl_string(name, level_name, sizeof(level_name));
            apple_core_quality_t const level_quality = apple_core_quality_from_name(level_name);
#endif

            compute_level_t const level_rank = static_cast<compute_level_t>(nonempty_levels - 1 - levels_written);
            for (std::size_t cut = 0; cut < level_cores; cut += cores_per_cluster) {
                std::size_t const cluster_cores = (level_cores - cut) < cores_per_cluster //
                                                      ? (level_cores - cut)
                                                      : cores_per_cluster;
                compute_domain_t &domain = domains_ptr[domains_written];
                domain.memory_domain_id = memory_domain_id_t {0};
                domain.memory_domain_index = memory_domain_index_t {0};
                domain.compute_level = level_rank; // ? Sibling clusters share their level's rank
#if FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS
                domain.apple_core_quality = level_quality;
#endif
                domain.capacity = 0;
                domain.cache_bytes_per_core = level_cache_bytes / cluster_cores; // ? One L2 per cluster
                domain.core_ids = std::span(core_ids).subspan(core_offset + cut, cluster_cores);
                domains_written += 1;
            }
            core_offset += level_cores;
            levels_written += 1;
        }

        // Fallback: no perflevel data - one compute domain over every core. Intel Macs land here,
        // where the CPUID walk still names the cache the `sysctl` levels could not.
        if (domains_written == 0) {
            compute_domain_t &domain = domains_ptr[0];
            domain.memory_domain_id = memory_domain_id_t {0};
            domain.memory_domain_index = memory_domain_index_t {0};
            domain.compute_level = compute_level_t {0};
            domain.capacity = 0;
            domain.cache_bytes_per_core = l2_cache_of_core(core_ids_ptr[0], node.core_ids).bytes_per_core();
            domain.core_ids = node.core_ids;
            domains_written = 1;
            levels_written = 1;
        }

        // Commit. Moving an array keeps its heap pointer, so every `core_ids` slice stays valid.
        memory_domains_ = std::move(nodes);
        domain_core_ids_ = std::move(core_ids);
        compute_domains_ = std::move(domains);
        memory_domains_count_ = 1;
        logical_cores_count_ = total_cores;
        compute_domains_count_ = domains_written;
        compute_levels_count_ = levels_written; // ! Several clusters may share one level - not `domains_written`
        return status_t::success_k;
    }
#endif // FORKUNION_OS_APPLE_
#pragma endregion Apple Harvest

#pragma region Windows Harvest
#if FORKUNION_OS_WINDOWS_

    /**
     *  @brief Harvests the Windows topology from @c GetLogicalProcessorInformationEx.
     *  @return false if the machine reports no NUMA node or an allocation failed.
     *
     *  Windows describes a machine in the same two axes this library already uses. A @b processor
     *  @b group holds at most 64 logical processors sharing one @c KAFFINITY mask; groups are cut
     *  along NUMA boundaries, so a NUMA node maps to one memory domain. Within a node the compute
     *  axis is cut by @b efficiency @b class - the kernel's rank of a core's performance, where a
     *  higher class is more performant - so a hybrid P/E chip yields one compute domain per class,
     *  exactly as Apple's performance levels do. Non-hybrid chips report class 0 for every core and
     *  collapse to a single compute domain per node.
     *
     *  Rather than a per-processor scratch table, the harvest accumulates one mask per processor
     *  group and efficiency class - a @ref win_group_class_cell_t - so its working set is tiny and
     *  it reads the compute domains straight out of masks, the unit Windows itself speaks in.
     *
     *  Efficiency class is an ordinal, not a magnitude - it ranks cores without rating them - so
     *  @c capacity stays 0 and callers weigh domains by their cores' count, as on Apple. And
     *  @c cache_bytes_per_core is the largest per-core share of an L1/L2 reported for the class.
     *
     *  @note A @c core_id_t here is not a flat index: it packs the group and in-group bit via
     *      @c win_encode_core_id, and @c try_pin_thread_to_cores decodes it into @c GROUP_AFFINITY.
     *  @note A NUMA node spanning several processor groups - the largest servers - is enumerated in
     *      full where the SDK exposes <tt>GroupMasks[]</tt>.
     *  @sa win_numa_for_each_group
     */
    status_t harvest_windows() noexcept {
        // Pull one relationship class into a heap buffer the caller frees. The record layout is
        // variable-length: every entry carries its own `Size`, and iteration advances by it.
        auto query = [](LOGICAL_PROCESSOR_RELATIONSHIP relationship, DWORD &out_len) -> BYTE * {
            DWORD len = 0;
            ::GetLogicalProcessorInformationEx(relationship, nullptr, &len);
            if (len == 0) return nullptr; // ! Nothing to report, or an unexpected failure
            BYTE *buffer = static_cast<BYTE *>(std::malloc(len));
            if (!buffer) return nullptr; // ! Out of memory
            auto *typed = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buffer);
            if (!::GetLogicalProcessorInformationEx(relationship, typed, &len)) {
                std::free(buffer);
                return nullptr; // ! The machine changed between the sizing and the fill
            }
            out_len = len;
            return buffer;
        };
        using cell_allocator_t =
            typename std::allocator_traits<allocator_t>::template rebind_alloc<win_group_class_cell_t>;

        // Everything the `failed_harvest:` label frees must be declared and initialized before the
        // first `goto`, so a jump there never skips an initializer. Only the Win32 buffers still
        // need the label; the arrays below own themselves.
        cell_allocator_t cell_alloc {allocator_};
        BYTE *numa_buf = nullptr, *package_buf = nullptr;
        win_group_class_cell_t *cells = nullptr; // ? [group * class_count + class]: core mask + private cache

        // ! Declared before the first `goto`: jumping over a non-trivial destructor is ill-formed.
        // ! They free themselves at every exit, so only the Win32 buffers below need minding.
        dynamic_array<memory_domain_t, memory_domains_allocator_t> nodes {memory_domains_allocator_t {allocator_}};
        dynamic_array<core_id_t, cores_allocator_t> core_ids {cores_allocator_t {allocator_}};
        dynamic_array<compute_domain_t, domains_allocator_t> domains {domains_allocator_t {allocator_}};
        memory_domain_t *nodes_ptr = nullptr;
        core_id_t *core_ids_ptr = nullptr;
        compute_domain_t *domains_ptr = nullptr;
        DWORD numa_len = 0, cores_len = 0, cache_len = 0, package_len = 0;
        std::size_t class_count = 1, cell_count = 0; // ? `class_count` starts at 1: a non-hybrid machine
        std::size_t counted_nodes = 0, counted_cores = 0;
        std::size_t core_cursor = 0, node_index = 0, domain_cursor = 0, levels = 1;

        // A processor group holds at most 64 logical processors; `group_span` bounds the cell grid.
        WORD const group_span = ::GetActiveProcessorGroupCount() ? ::GetActiveProcessorGroupCount() : 1;

        // Pass 1: from the physical-core relationships, learn how many efficiency classes exist,
        // then OR each core into its group-class cell; two sweeps of one buffer measure, then fill.
        {
            BYTE *cores_buf = query(RelationProcessorCore, cores_len);
            if (!cores_buf) goto failed_harvest; // ! No processor information at all
            for (DWORD offset = 0; offset < cores_len;) {
                auto *record = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(cores_buf + offset);
                if (record->Relationship == RelationProcessorCore &&
                    static_cast<std::size_t>(record->Processor.EfficiencyClass) + 1 > class_count)
                    class_count = static_cast<std::size_t>(record->Processor.EfficiencyClass) + 1;
                if (record->Size == 0) break; // ! Malformed record; stop rather than spin
                offset += record->Size;
            }
            cell_count = static_cast<std::size_t>(group_span) * class_count;
            cells = cell_alloc.allocate(cell_count);
            if (!cells) {
                std::free(cores_buf);
                goto failed_harvest; // ! Out of memory
            }
            for (std::size_t i = 0; i < cell_count; ++i) cells[i] = win_group_class_cell_t {};
            for (DWORD offset = 0; offset < cores_len;) {
                auto *record = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(cores_buf + offset);
                if (record->Relationship == RelationProcessorCore) {
                    std::size_t const cls = record->Processor.EfficiencyClass;
                    for (WORD g = 0; g < record->Processor.GroupCount; ++g) {
                        GROUP_AFFINITY const affinity = record->Processor.GroupMask[g];
                        if (affinity.Group < group_span)
                            cells[static_cast<std::size_t>(affinity.Group) * class_count + cls].mask |= affinity.Mask;
                    }
                }
                if (record->Size == 0) break;
                offset += record->Size;
            }
            std::free(cores_buf);
        }

        // Pass 2: attribute each private L1/L2 cache to the group-class cells its cores belong to.
        // L3 is shared across domains and misreports a domain's private cache, so it's skipped.
        if (BYTE *cache_buf = query(RelationCache, cache_len)) {
            for (DWORD offset = 0; offset < cache_len;) {
                auto *record = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(cache_buf + offset);
                if (record->Relationship == RelationCache && record->Cache.Level <= 2) {
                    GROUP_AFFINITY const affinity = record->Cache.GroupMask;
                    std::size_t const size_bytes = static_cast<std::size_t>(record->Cache.CacheSize);
                    std::size_t const sharing_cores = static_cast<std::size_t>(std::popcount(affinity.Mask));
                    std::size_t const share_bytes = sharing_cores ? size_bytes / sharing_cores : 0;
                    if (affinity.Group < group_span)
                        for (std::size_t c = 0; c < class_count; ++c) {
                            win_group_class_cell_t &cell =
                                cells[static_cast<std::size_t>(affinity.Group) * class_count + c];
                            if ((affinity.Mask & cell.mask) && share_bytes > cell.cache_bytes_per_core)
                                cell.cache_bytes_per_core = share_bytes;
                        }
                }
                if (record->Size == 0) break;
                offset += record->Size;
            }
            std::free(cache_buf);
        }

        // Packages are kept until the fill so each node is tagged with its socket; null is fine.
        package_buf = query(RelationProcessorPackage, package_len);

        // Pass 3: count nodes and total cores - counting the exact bits pass 4 will emit (each node
        // group intersected with the class cells), so the allocation matches the fill and `reset()`
        // later frees the same length it was handed.
        numa_buf = query(RelationNumaNode, numa_len);
        if (!numa_buf) goto failed_harvest; // ! No NUMA information at all
        for (DWORD offset = 0; offset < numa_len;) {
            auto *record = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(numa_buf + offset);
            if (record->Relationship == RelationNumaNode) {
                counted_nodes += 1;
                win_numa_for_each_group(record->NumaNode, [&](WORD group, KAFFINITY node_mask) noexcept {
                    if (group >= group_span) return; // ? Beyond the cell grid; skip as the fill does
                    for (std::size_t c = 0; c < class_count; ++c)
                        counted_cores += std::popcount(static_cast<KAFFINITY>(
                            node_mask & cells[static_cast<std::size_t>(group) * class_count + c].mask));
                });
            }
            if (record->Size == 0) break;
            offset += record->Size;
        }
        if (counted_nodes == 0 || counted_cores == 0) goto failed_harvest; // ! Nothing to spawn onto

        // Allocate the committed arrays. `compute_domains_` is sized to the core count - at most
        // one domain per core. `resize` value-initializes, so the members the fill below does not
        // touch - the `page_sizes` inventory - hold their zeroed defaults rather than garbage.
        if (failed(nodes.resize(counted_nodes))) goto failed_harvest;    // ! Out of memory
        if (failed(core_ids.resize(counted_cores))) goto failed_harvest; // ! Out of memory
        if (failed(domains.resize(counted_cores))) goto failed_harvest;  // ! Out of memory
        nodes_ptr = nodes.data();
        core_ids_ptr = core_ids.data();
        domains_ptr = domains.data();

        // Pass 4: fill each node, emitting its cores one efficiency class at a time (most
        // performant first) so a class's cores land contiguously and become one compute domain -
        // reading the (group, class) cells rather than any per-core table.
        for (DWORD offset = 0; offset < numa_len;) {
            auto *record = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(numa_buf + offset);
            if (record->Relationship != RelationNumaNode) {
                if (record->Size == 0) break;
                offset += record->Size;
                continue;
            }
            NUMA_NODE_RELATIONSHIP const &memory_domain = record->NumaNode;
            std::size_t const node_first_core = core_cursor;

            for (std::size_t class_step = 0; class_step < class_count; ++class_step) {
                std::size_t const cls = class_count - 1 - class_step; // ? Fastest (highest) class first
                std::size_t const domain_first_core = core_cursor;
                std::size_t domain_cache_bytes_per_core = 0;
                win_numa_for_each_group(memory_domain, [&](WORD group, KAFFINITY node_mask) noexcept {
                    if (group >= group_span) return; // ? Beyond the cell grid; should not happen
                    win_group_class_cell_t const &cell = cells[static_cast<std::size_t>(group) * class_count + cls];
                    KAFFINITY const domain_mask = node_mask & cell.mask;
                    if (!domain_mask) return;
                    if (cell.cache_bytes_per_core > domain_cache_bytes_per_core)
                        domain_cache_bytes_per_core = cell.cache_bytes_per_core;
                    for (unsigned bit = 0; bit < win_processors_per_group_k; ++bit)
                        if (domain_mask & (static_cast<KAFFINITY>(1) << bit))
                            core_ids_ptr[core_cursor++] = win_encode_core_id(group, bit);
                });
                if (core_cursor == domain_first_core) continue; // ? No cores of this class on this node

                compute_domain_t &domain = domains_ptr[domain_cursor++];
                domain.memory_domain_id = static_cast<memory_domain_id_t>(memory_domain.NodeNumber);
                domain.memory_domain_index = static_cast<memory_domain_index_t>(node_index);
                domain.compute_level = static_cast<compute_level_t>(cls); // ? Raw class now; dense-ranked below
                domain.capacity = 0;
                domain.cache_bytes_per_core = domain_cache_bytes_per_core;
                domain.core_ids = std::span(core_ids).subspan(domain_first_core, core_cursor - domain_first_core);
            }

            ULONGLONG available_bytes = 0;
            (void)::GetNumaAvailableMemoryNodeEx(static_cast<USHORT>(memory_domain.NodeNumber), &available_bytes);

            memory_domain_t &node = nodes_ptr[node_index];
            node.memory_domain_id = static_cast<memory_domain_id_t>(memory_domain.NodeNumber);
            node.socket_id = win_socket_for_node(package_buf, package_len, memory_domain,
                                                 static_cast<socket_id_t>(memory_domain.NodeNumber));
            node.volume_ram =
                static_cast<std::size_t>(available_bytes); // ? Available, not installed - Windows has no per-node total
            node.core_ids = std::span(core_ids).subspan(node_first_core, core_cursor - node_first_core);
            [[maybe_unused]] status_t const pages = // ! Optional - records the large-page size if any
                node.page_sizes.harvest(node.memory_domain_id);
            node_index += 1;
            if (record->Size == 0) break;
            offset += record->Size;
        }
        std::free(package_buf);
        package_buf = nullptr;
        std::free(numa_buf);
        numa_buf = nullptr; // ? Owned buffers released; keeps the label's blanket free safe on fall-through
        cell_alloc.deallocate(cells, cell_count);
        cells = nullptr;

        // Collapse the raw efficiency classes into a dense 0..K-1 rank, least-performant first -
        // the ordinal `compute_level` promises. A non-hybrid machine ranks every domain at level 0.
        if (domain_cursor != 0)
            levels = dense_rank(
                domain_cursor,
                [domains_ptr](std::size_t i) noexcept {
                    return static_cast<std::size_t>(domains_ptr[i].compute_level);
                },
                [domains_ptr](std::size_t i, std::size_t rank) noexcept {
                    domains_ptr[i].compute_level = static_cast<compute_level_t>(rank);
                });

        // Commit. Moving an array keeps its heap pointer, so every `core_ids` slice stays valid.
        memory_domains_ = std::move(nodes);
        domain_core_ids_ = std::move(core_ids);
        compute_domains_ = std::move(domains);
        memory_domains_count_ = counted_nodes;
        logical_cores_count_ = core_cursor;
        compute_domains_count_ = domain_cursor;
        compute_levels_count_ = levels;
        return status_t::success_k;

    failed_harvest: // ? Only the Win32 buffers are ours to free; the arrays unwind themselves
        if (cells) cell_alloc.deallocate(cells, cell_count);
        std::free(numa_buf);
        std::free(package_buf);
        return status_t::topology_unavailable_k;
    }
#endif // FORKUNION_OS_WINDOWS_
#pragma endregion Windows Harvest
};

using machine_topology_t = machine_topology<>;

#pragma endregion Machine Topology

} // namespace forkunion
} // namespace ashvardanian
