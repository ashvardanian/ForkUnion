/**
 *  @file include/forkunion/distributed.hpp
 *  @author Ash Vardanian
 *  @date June 10, 2025
 *  @brief Pools that know about compute domains: @c colocated_pool and @c distributed_pool.
 *  @note Included by <tt>\<forkunion.hpp\></tt>; not meant to be included on its own.
 *
 *  These are the only pools that touch an operating system beyond @c std::thread: they pin threads
 *  to cores, place their own state on a memory domain, and steal work across domains. The
 *  concurrency protocol - epochs, generation tokens, claim cursors, the invokers - is the same one
 *  @c flat_pool runs, so it is not repeated per platform. Where a kernel call is unavoidable, it
 *  appears inline, guarded, rather than behind a trait: there are three call sites, not thirty.
 */
#pragma once
#include "topology.hpp"
#include "flat.hpp"
#include "allocators.hpp" // `domain_allocator_t`, `replicated_array`, `sharded_array`
#include "forkunion/locks.hpp" // `spin_mutex`, the lock `make_mutex` hands out

namespace ashvardanian {
namespace forkunion {

/** The name a pool and its threads take when given none or an empty one. */
inline constexpr char default_pool_name_k[] = "forkunion";

#if FORKUNION_WITH_OS_THREADS

#if FORKUNION_WITH_RESCHEDULE_THREADS_BY_CLASS && FORKUNION_OS_LINUX_

/**
 *  @brief Moves @p thread to @p policy, capping its utilization at zero under @c SCHED_IDLE, which
 *      @c schedutil follows with the core's frequency.
 *  @note Drivers picking frequency in hardware, such as active @c intel_pstate, ignore the ceiling.
 */
inline void reclass_thread(pid_t const thread, int const policy) noexcept {
    constexpr std::uint64_t utilization_clamp_flags_k = 0x20 | 0x40; // ? `SCHED_FLAG_UTIL_CLAMP_MIN | _MAX`
    constexpr std::uint32_t full_speed_k = 1024;                     // ? `SCHED_CAPACITY_SCALE`
    // ? The kernel's `sched_attr`, which glibc only recently started to declare
    struct {
        std::uint32_t size, policy;
        std::uint64_t flags;
        std::int32_t nice;
        std::uint32_t priority;
        std::uint64_t runtime, deadline, period;
        std::uint32_t utilization_floor, utilization_ceiling;
    } attributes {};
    attributes.size = sizeof(attributes);
    attributes.policy = static_cast<std::uint32_t>(policy);
    attributes.flags = utilization_clamp_flags_k;
    attributes.utilization_ceiling = policy == SCHED_IDLE ? 0 : full_speed_k;
    if (::syscall(SYS_sched_setattr, thread, &attributes, 0u) == 0) return;
    sched_param parameters {};
    ::sched_setscheduler(thread, policy, &parameters); // ? A kernel built without clamps
}

#endif

/**
 *  @brief How tightly a spawned worker is bound to the hardware beneath it.
 *
 *  Pinning to a core keeps a thread's caches warm and its @c capacity predictable, at the cost of
 *  letting it idle while a sibling core is busy. Pinning to a node hands the kernel the whole
 *  domain to schedule within, which survives a core going offline and suits oversubscribed hosts.
 */
enum pin_granularity_t : unsigned int {

    /** Bind each worker to exactly one logical core. */
    pin_to_core_k = 0,

    /** Bind each worker to every core of its NUMA node, and let the kernel choose among them. */
    pin_to_memory_domain_k,
};

/**
 *  @brief Used inside @c colocated_pool to describe a pinned thread.
 *
 *  On Linux, we can advise the scheduler on the importance of certain execution threads, given
 *  their thread IDs - @c pid_t, which is not the same as @c pthread_t, and not a process ID, but a
 *  thread ID... counter-intuitive, I know.
 *
 *  @see https://man7.org/linux/man-pages/man2/gettid.2.html
 *
 *  That @c pid_t can only be retrieved from inside the thread via @c gettid system call, so we need
 *  some shared memory to make those IDs visible to other threads. Moreover, we need to safeguard
 *  the reads/writes with atomics to avoid race conditions.
 *
 *  @see https://stackoverflow.com/a/558815
 */
struct alignas(default_alignment_k) pinned_thread_t {

    /** The OS thread handle: @c pthread_t on POSIX, @c HANDLE on Windows. */
    std::atomic<native_thread_t> handle {};

    /** The OS thread id: @c gettid on Linux, @c pthread_threadid_np on Apple, and
     *  @c GetCurrentThreadId on Windows. */
    std::atomic<std::uint64_t> id {};

    /** The core this worker is pinned to, or -1 when unpinned. */
    core_id_t core_id {-1};

    /** Thread name, written by the spawner and applied by the worker to itself. */
    char name[16] {};
#if FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS

    /**
     *  @brief Apple's absolute class for this worker's domain.
     *  @sa compute_domain_t::apple_core_quality, copied here at spawn.
     */
    apple_core_quality_t apple_core_quality {apple_core_quality_t::unknown_k};
#endif

    /**
     *  @brief This thread's private cursor for @c for_n_dynamic; see @ref dynamic_claim.
     *  @note Lives here, rather than in a second array, so the pool allocates once and the cursor
     *      inherits both this record's cache-line padding and its NUMA node.
     *  @note Fixed to @c std::size_t because @c colocated_pool is not templated on an index width,
     *      unlike @c flat_pool. The narrow-index debug configs, and the cursor's overflow argument,
     *      therefore only ever exercise @c flat_pool.
     */
    dynamic_claim<std::size_t> claim {};
};

#pragma region Colocated Pool

/**
 *  @brief A Linux-only thread-pool pinned to one NUMA node and same QoS level physical cores.
 *
 *  Differs from the @c flat_pool template in the following ways:
 *  - constructor API: receives a name for the threads.
 *  - implementation & API of @c spawn: uses POSIX APIs to allocate, name, & pin threads.
 *  - worker loop: using Linux-specific napping mechanism to reduce power consumption.
 *  - implementation @c sleep: informing the scheduler to move the thread to IDLE state.
 *  - availability of @c terminate: which shreds the pool after the last join, from any thread.
 *
 *  When not to use this thread-pool?
 *  - don't use outside of Linux or in UMA systems - Uniform Memory Access.
 *  - don't use if you just need to pin everything to a single NUMA node, for that:
 *    <tt>numactl --cpunodebind=2 --membind=2 your_program</tt>
 *
 *  How to best leverage this thread-pool?
 *  - use in conjunction with @b linux_numa_allocator to pin memory to the same NUMA node.
 *  - make sure the Linux kernel is built with @b CONFIG_SCHED_IDLE support.
 *  - avoid recreating the @b machine_topology, as it's expensive to harvest.
 *
 *  The synchronization protocol - epochs, generations, contributor counting, and the memory
 *  ordering rules - is identical to @c flat_pool.
 *
 *  @tparam atomic_ref_template_ The reference every synchronizing word is accessed through;
 *      @c wasm_wait_t needs @c wasm_atomic_ref, whose releasing writes notify, or its 32- and
 *      64-bit waits end only on their timeout.
 *  @sa pool_concurrency_model
 */
template <typename micro_yield_type_ = standard_yield_t,
          template <typename> class atomic_ref_template_ = standard_atomic_ref,
          typename cache_hints_type_ = standard_cache_hints_t, std::size_t alignment_ = default_alignment_k>
struct colocated_pool {

  public:
    /** Places the pool's own state on its node, where the platform can. */
    using allocator_t = domain_allocator_t;

    /** Functor spinning threads while they wait on an atomic. */
    using micro_yield_t = micro_yield_type_;

    /** Reference reading and writing the words the pool synchronizes through. */
    template <typename value_type_>
    using atomic_ref = atomic_ref_template_<value_type_>;

    /** Functor demoting and promoting individual cache lines. */
    using cache_hints_t = cache_hints_type_;

    /** Tags this pool as one NUMA-colocated group of threads. */
    static constexpr pool_kind_t kind_k = pool_kind_t::colocated_k;

    /** Alignment isolating the pool's atomics onto their own cache lines. */
    static constexpr std::size_t alignment_k = alignment_;

    /** Not templated like @c flat_pool; narrow-index debug configs live there. */
    using index_t = std::size_t;

    /** Number of previous API calls, in [0, UINT_MAX). */
    using epoch_index_t = index_t;

    /** Token returned from @c unsafe_for_threads. */
    using generation_t = epoch_index_t;

    /** Core index, or thread ID, in [0, threads_count). */
    using thread_index_t = index_t;

    /** One thread paired with the compute domain it runs on. */
    using thread_in_domain_t = thread_in_domain<thread_index_t>;

    /** Pointer to the on-stack fork lambda. */
    using punned_fork_context_t = void *;

    /** Wraps the lambda's <tt>operator()</tt>. */
    using trampoline_t = void (*)(punned_fork_context_t, thread_in_domain_t);

    static_assert(is_wait_functor<micro_yield_t, epoch_index_t, thread_index_t>::value,
                  "Yield must be callable as `yield(watched_atomic, observed_value, thread_index)`");
    static_assert(is_cache_hints_functor<cache_hints_t>::value,
                  "Cache hints must be callable as `hints(address, demote_line_k)`, `(address, promote_line_k)` " //
                  "and `(address, prefetch_line_k)`");

  private:
    /** Traits of the allocator placing the pool's own state. */
    using allocator_traits_t = std::allocator_traits<allocator_t>;

    /** The pool's allocator rebound to the padded per-thread records. */
    using pinned_threads_allocator_t = typename allocator_traits_t::template rebind_alloc<pinned_thread_t>;

    /** Lives inside each @c pinned_thread_t, so no extra array. */
    using claim_t = dynamic_claim<index_t>;

    /* Thread-pool-specific variables. */

    /** Allocator placing the pool's own state on its memory domain. */
    [[no_unique_address]] allocator_t allocator_ {};

    /**
     *  @brief One padded @c pinned_thread_t per thread: its handle, kernel id, and claim cursor.
     *
     *  Differs from STL @c workers_ in base in type and size, as it may contain the @c pthread_self
     *  at the first position. If the @b pin_to_core_k granularity is used, the
     *  @c pinned_thread_t::core_id will be set to the individual core IDs.
     */
    dynamic_padded_array<pinned_thread_t, pinned_threads_allocator_t> pthreads_ {};

    /** The global index of this pool's first thread, offsetting its local indices. */
    thread_index_t first_thread_ {0};

    /** Fixed-size buffer for a POSIX thread name. */
    using char16_name_t = char[16];

    /** Thread name applied to each worker. */
    char16_name_t name_ {};

    /** Whether the caller thread is counted as one of the contributors. */
    caller_exclusivity_t exclusivity_ {caller_inclusive_k};

    /** The OS's id for the memory domain this pool allocates and runs on. */
    memory_domain_id_t memory_domain_id_ {-1};

    /** Our dense index for this pool's compute domain, assigned by the caller. */
    index_t compute_domain_index_ {0};

    /** Whether workers pin to one core each or to the whole memory domain. */
    pin_granularity_t pin_granularity_ {pin_to_core_k};

    /** Workers the kernel refused to place, distinguishing a pinned pool from a crowded one. */
    thread_index_t unpinned_threads_ {0};

    /** The longest a worker stays blocked at @c sleep_k before re-checking, or 0 for no limit. */
    std::size_t wake_up_periodicity_micros_ {0};

    /** Lifecycle switch between spinning at @c grind_k, parking at @c nap_k or @c sleep_k, and
     *  exiting at @c die_k. Workers park on this word: a store wakes a monitor, while a kernel wait
     *  also needs @c os_wake_all_on_word. */
    alignas(alignment_k) mood_t mood_ {mood_t::grind_k};

    /* Task-specific variables. */

    /** Type-erased pointer to the caller's on-stack fork lambda. */
    punned_fork_context_t fork_state_ {nullptr};

    /** Invokes the punned fork lambda for a given @c thread_in_domain_t. */
    trampoline_t fork_trampoline_ {nullptr};

    /** Countdown of contributors still running; the one reaching zero signals completion. */
    alignas(alignment_k) thread_index_t threads_to_sync_ {0};

    /** Generation clock: odd while a fork is in flight, even when idle. */
    alignas(alignment_k) epoch_index_t epoch_ {0};

    /** The generation of the dispatch in flight, stored by its claimer before the epoch that
     *  publishes it, so a token stays exact while forks from thread 0 step the epoch past it. */
    generation_t dispatched_generation_ {0};

  public:
    colocated_pool(colocated_pool &&) = delete;
    colocated_pool(colocated_pool const &) = delete;
    colocated_pool &operator=(colocated_pool &&) = delete;
    colocated_pool &operator=(colocated_pool const &) = delete;

    explicit colocated_pool(char const *name = default_pool_name_k) noexcept { rename(name); }

    /** Replaces the pool's name; only threads spawned after the call pick it up. */
    void rename(char const *name) noexcept {
        // Accept NULL or empty names by falling back to a sensible default
        char const *effective_name = (name && name[0] != '\0') ? name : default_pool_name_k;
        std::size_t const source_length = std::strlen(effective_name);
        std::size_t const name_length = source_length < sizeof(name_) ? source_length : sizeof(name_) - 1;
        std::memcpy(name_, effective_name, name_length);
        name_[name_length] = '\0';
    }

    ~colocated_pool() noexcept { terminate(); }

    /**
     *  @brief Estimates the amount of memory managed by this pool handle and internal structures.
     *  @note This API is @b not synchronized.
     */
    std::size_t memory_usage() const noexcept {
        return sizeof(colocated_pool) + threads_count() * sizeof(pinned_thread_t);
    }

    /** Checks if the thread-pool's core synchronization points are lock-free. */
    bool is_lock_free() const noexcept {
        return std::atomic_ref<mood_t>::is_always_lock_free && std::atomic_ref<thread_index_t>::is_always_lock_free;
    }

    /**
     *  @brief Returns the memory domain this thread-pool is pinned to.
     *  @return -1 if the thread-pool is not initialized or the memory domain is unknown.
     *  @note This API is @b not synchronized.
     */
    memory_domain_id_t memory_domain_id() const noexcept { return memory_domain_id_; }

    /**
     *  @brief Returns the compute_domain index of this thread-pool.
     *  @return 0 if the thread-pool is not initialized or the compute_domain index is unknown.
     *  @note This API is @b not synchronized.
     */
    index_t compute_domain_index() const noexcept { return compute_domain_index_; }

    /**
     *  @brief Returns the first thread index in the thread-pool.
     *  @return 0 in most cases, when the last argument to @c spawn is not specified.
     *  @note This API is @b not synchronized.
     */
    thread_index_t first_thread() const noexcept { return first_thread_; }

    /** Exposes a thread's private claim cursor, kept inside its @c pinned_thread_t. */
    claim_t &unsafe_dynamic_claim_ref(thread_index_t const thread) noexcept { return pthreads_[thread].claim; }

#pragma region Core API

    /**
     *  @brief Returns the number of threads in the thread-pool, including the main thread.
     *  @return 0 if the thread-pool is not initialized, 1 if only the main thread is used.
     *  @note This API is @b not synchronized.
     */
    thread_index_t threads_count() const noexcept { return pthreads_.size(); }

    /** Workers the kernel refused to place; zero on a fully pinned pool. */
    thread_index_t unpinned_threads_count() const noexcept { return unpinned_threads_; }

    /**
     *  @brief Whether every worker sits on the core this pool asked for.
     *  @note False on platforms with no thread placement, and false when a @c cpuset crowded the
     *      pool onto fewer cores than it has threads - which is where spinning workers fall apart.
     */
    bool all_threads_pinned() const noexcept { return threads_count() != 0 && unpinned_threads_ == 0; }

    /**
     *  @brief Reports if the current calling thread will be used for broadcasts.
     *  @note This API is @b not synchronized.
     */
    caller_exclusivity_t caller_exclusivity() const noexcept { return exclusivity_; }

    /**
     *  @brief Creates a thread-pool addressing every core of the given compute @p domain.
     *  @param[in] domain The compute domain to spawn on: its memory domain, cores, and QoS level.
     *  @param[in] exclusivity Should we count the calling thread as one of the threads?
     *  @return true if the thread-pool was created successfully, started, and is ready to use, or
     *      false if the number of threads is zero or if spawning has failed.
     *  @note This is the de-facto @b constructor - you only call it again after @c terminate.
     *  @sa Other overloads of @c spawn that allow to specify the number of threads.
     */
    status_t spawn(compute_domain_t const &domain,
                   caller_exclusivity_t const exclusivity = caller_inclusive_k) noexcept {
        return spawn(domain, domain.core_ids.size(), exclusivity);
    }

    /**
     *  @brief Creates a thread-pool with the given number of @p threads on the given NUMA @p node.
     *  @param[in] domain The compute domain to spawn on: its memory domain, cores, and QoS level.
     *  @param[in] threads The number of threads to be used.
     *  @param[in] exclusivity Should we count the calling thread as one of the threads?
     *  @param[in] pin_granularity How to pin the threads to the NUMA node?
     *  @param[in] compute_domain_index A unique {NUMA node, QoS level} compute_domain index.
     *  @param[in] compute_levels How many QoS levels the machine has, ranking this domain's.
     *  @return true if the thread-pool was created successfully, started, and is ready to use, or
     *      false if the number of threads is zero or if spawning has failed.
     *  @note This is the de-facto @b constructor - you only call it again after @c terminate.
     *
     *  @section pool_core_subscription Over and Under Subscribing Cores
     *
     *  We may accept @p threads different from the @p domain.logical_cores_count, which allows us
     *  to:
     *  - over-subscribe the cores, i.e. use more threads than cores available on the NUMA node.
     *  - under-subscribe the cores, i.e. use fewer threads than cores available on the NUMA node.
     *
     *  If you only have one thread-pool active at any part of your application, that's meaningless.
     *  You'd be better off using exactly the number of cores available on the NUMA node and pinning
     *  them to individual cores with @b pin_to_core_k granularity.
     */
    status_t spawn(compute_domain_t const &domain, thread_index_t const threads,
                   caller_exclusivity_t const exclusivity = caller_inclusive_k,
                   pin_granularity_t const pin_granularity = pin_to_core_k, index_t const compute_domain_index = 0,
                   index_t const compute_levels = 1) noexcept {
        return spawn_(domain, threads, exclusivity, pin_granularity, 0, compute_domain_index, compute_levels);
    }

  private:
    /** @c spawn, numbering threads from @p first_thread for the owning @c distributed_pool. */
    status_t spawn_(compute_domain_t const &domain, thread_index_t const threads,
                    caller_exclusivity_t const exclusivity, pin_granularity_t const pin_granularity,
                    thread_index_t const first_thread, index_t const compute_domain_index,
                    [[maybe_unused]] index_t const compute_levels) noexcept {

        if (threads == 0) return status_t::invalid_argument_k; // ! Can't have zero threads
        if (pthreads_.size() != 0) return status_t::already_spawned_k;

        // Allocate the thread pool of `pinned_thread_t` objects
        allocator_ = domain_allocator_t {domain.memory_domain_id};
        pinned_threads_allocator_t pthread_allocator {allocator_};
        dynamic_padded_array<pinned_thread_t, pinned_threads_allocator_t> pthreads {pthread_allocator};
        if (status_t const grew = pthreads.resize(threads); failed(grew)) return grew;

        // Core IDs may outrun the online core count where cores can be hot-plugged.
        std::size_t const max_possible_cores = possible_cores();

        // Before we start the threads, make sure we set some of the shared state variables that
        // will be used in the `posix_worker_loop_` function.
        pthreads_ = std::move(pthreads);
        first_thread_ = first_thread;
        compute_domain_index_ = compute_domain_index;
        exclusivity_ = exclusivity;
        memory_domain_id_ = domain.memory_domain_id;
        pin_granularity_ = pin_granularity;

        // Include the main thread into the list of handles as slot 0. It keeps its own cores and
        // name: the pool pins and names only the threads it spawns.
        bool const use_caller_thread = exclusivity == caller_inclusive_k;
        if (use_caller_thread) {
#if FORKUNION_OS_WINDOWS_
            // A pseudo-handle that always means "this thread"; valid because slot 0 is only ever
            // pinned from within this very call, on this very thread, and is never joined.
            pthreads_[0].handle.store(::GetCurrentThread(), std::memory_order_release);
#else
            pthreads_[0].handle.store(::pthread_self(), std::memory_order_release);
#endif
            pthreads_[0].id.store(current_thread_id(), std::memory_order_release);
#if FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS
            pthreads_[0].apple_core_quality = domain.apple_core_quality;
#endif
        }

        // The startup sequence for the POSIX threads differs from the `flat_pool`,
        // where at start up there is a race condition to read the `pthreads_`.
        // Mark the threads as napping until all handles are stored, then wait for
        // every worker to publish its metadata before `spawn_` returns.
        thread_index_t const worker_threads = threads - use_caller_thread;
        atomic_ref<thread_index_t>(threads_to_sync_).store(worker_threads, std::memory_order_relaxed);
        atomic_ref<mood_t>(mood_).store(mood_t::nap_k, std::memory_order_release);

        // Initializing the thread pool can fail for all kinds of reasons, like:
        // - `EAGAIN` if we reach the `RLIMIT_NPROC` soft resource limit.
        // - `EINVAL` if an invalid attribute was specified.
        // - `EPERM` if we don't have the right permissions.
        for (thread_index_t i = use_caller_thread; i < threads; ++i) {

            // Spawn one worker. POSIX hands back a `pthread_t` and learns the kernel thread id only
            // from inside, via `gettid`; Windows hands back both a `HANDLE` and the thread id at
            // once, so the parent can publish the id here and let the worker match on it.
            bool created = false;
#if FORKUNION_OS_WINDOWS_
            DWORD new_thread_id = 0;
            HANDLE const new_handle = ::CreateThread(nullptr, 0, &win_worker_loop_, this, 0, &new_thread_id);
            created = new_handle != nullptr;
            pthreads_[i].handle.store(new_handle, std::memory_order_relaxed);
            pthreads_[i].id.store(static_cast<std::uint64_t>(new_thread_id), std::memory_order_relaxed);
#else
            pthread_t new_pthread_handle;
            pthread_attr_t attributes;
            ::pthread_attr_init(&attributes);
#if FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS
            // Apple offers no pinning; a Quality-of-Service class is the whole placement story, and
            // it must be chosen before the thread exists. On a chip with efficiency cores,
            // `UTILITY` confines a thread to them; on an all-performance chip it's inert.
            ::pthread_attr_set_qos_class_np(&attributes, qos_for_domain_(domain, compute_levels), 0);
#endif
            created = ::pthread_create(&new_pthread_handle, &attributes, &posix_worker_loop_, this) == 0;
            ::pthread_attr_destroy(&attributes);
            pthreads_[i].handle.store(new_pthread_handle, std::memory_order_relaxed);
            pthreads_[i].id.store(0, std::memory_order_relaxed); // ? 0 means "not published yet"
#endif
            pthreads_[i].core_id = core_id_t {-1}; // ? Not pinned yet
#if FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS
            pthreads_[i].apple_core_quality = domain.apple_core_quality;
#endif

            if (!created) {
                signal_die_();
                for (thread_index_t j = use_caller_thread; j < i; ++j) {
                    native_thread_t const started = pthreads_[j].handle.load(std::memory_order_relaxed);
#if FORKUNION_OS_WINDOWS_
                    // Workers see `die_k` and are exiting; reap and close each to avoid a leak.
                    ::WaitForSingleObject(started, INFINITE);
                    ::CloseHandle(started);
#else
                    // Spin-loop workers see `die_k` and exit; join reaps each, mirroring the
                    // Windows path. Cancellation is inert without a cancel point, and unwanted.
                    [[maybe_unused]] int join_result = ::pthread_join(started, nullptr);
                    assert(join_result == 0 && "Failed to join a thread");
#endif
                }
                reset_spawned_state_();
                return status_t::thread_refused_k;
            }
        }

        // Compose each thread's name. Apple can only name the calling thread, so the worker applies
        // it to itself; we merely publish it here, before the workers read their cells.

        // ! `i % core_ids.size()` since a pool may outnumber its domain's cores.
        for (thread_index_t i = 0; i < pthreads_.size(); ++i)
            fill_thread_name(pthreads_[i].name, name_,
                             static_cast<std::size_t>(domain.core_ids[i % domain.core_ids.size()]), max_possible_cores);

        // Pin all of the threads. Where the kernel refuses, the domains still describe the machine
        // and the pool still partitions work by them - it simply cannot hold a thread in place.
        // The refusals are counted rather than dropped: a pool the kernel crowded onto a handful of
        // cores spins itself to a standstill, and `all_threads_pinned` is how a caller finds out.
        unpinned_threads_ = 0;
        if (pin_granularity == pin_to_core_k) {
            for (thread_index_t i = use_caller_thread; i < pthreads_.size(); ++i) {
                std::span<core_id_t const> const cpu = domain.core_ids.subspan(i % domain.core_ids.size(), 1);
                native_thread_t const pin_handle = pthreads_[i].handle.load(std::memory_order_relaxed);
                if (succeeded(pin_thread_to_cores(pin_handle, cpu))) pthreads_[i].core_id = cpu.front();
                else ++unpinned_threads_;
            }
        }
        else {
            for (thread_index_t i = use_caller_thread; i < pthreads_.size(); ++i) {
                native_thread_t const pin_handle = pthreads_[i].handle.load(std::memory_order_relaxed);
                if (failed(pin_thread_to_cores(pin_handle, domain.core_ids))) ++unpinned_threads_;
            }
        }

        // If all went well, we can store the thread-pool and start using it
        atomic_ref<mood_t>(mood_).store(mood_t::grind_k, std::memory_order_release);
        micro_yield_t micro_yield;
        thread_index_t remaining;
        while ((remaining = atomic_ref<thread_index_t>(threads_to_sync_).load(std::memory_order_acquire)) != 0)
            micro_yield(&threads_to_sync_, remaining, first_thread_, wait_uncapped_k);
        return status_t::success_k;
    }

  public:
    /**
     *  @brief Executes a @p fork function in parallel on all threads.
     *  @param[in] fork The callback object, receiving the thread index as an argument.
     *  @return A @c broadcast_join synchronization point that waits in the destructor.
     *  @note Even in the @c caller_exclusive_k mode, can be called from just one thread!
     *  @sa For advanced resource management, consider @c unsafe_for_threads and @c unsafe_join.
     */
    template <a_thread_callback<index_t> fork_type_>
    broadcast_join<colocated_pool, fork_type_> for_threads(fork_type_ &&fork) noexcept {
        return {*this, std::forward<fork_type_>(fork)};
    }

#pragma endregion Core API

#pragma region Control Flow

    /**
     *  @brief Stops all threads and deallocates the thread-pool after the last call finishes.
     *  @note Can be called from @b any thread, after the last dispatch was joined. Only the thread
     *      that spawned an inclusive pool gets its affinity back.
     *  @note Must @c spawn again to re-use the pool.
     *
     *  When and how @b not to use this function:
     *  - as a synchronization point between concurrent tasks.
     *
     *  When and how to use this function:
     *  - as a de-facto @b destructor, to stop all threads and deallocate the pool.
     *  - when you want to @b restart with a different number of threads.
     */
    void terminate() noexcept {
        // ! No tasks must be running, and the last dispatch must be joined
        assert(atomic_ref<thread_index_t>(threads_to_sync_).load(std::memory_order_seq_cst) == 0);
        assert((atomic_ref<epoch_index_t>(epoch_).load(std::memory_order_seq_cst) & 1u) == 0);
        if (pthreads_.size() == 0) return; // ? Uninitialized

        // Stop all threads and wait for them to finish
        signal_die_();

        caller_exclusivity_t const exclusivity = caller_exclusivity();
        bool const use_caller_thread = exclusivity == caller_inclusive_k;
        thread_index_t const threads = pthreads_.size();
        for (thread_index_t i = use_caller_thread; i != threads; ++i) {
            native_thread_t const join_handle = pthreads_[i].handle.load(std::memory_order_relaxed);
#if FORKUNION_OS_WINDOWS_
            ::WaitForSingleObject(join_handle, INFINITE);
            ::CloseHandle(join_handle); // ? Release the reference `CreateThread` handed us
#else
            void *returned_value = nullptr;
            [[maybe_unused]] int const join_result = ::pthread_join(join_handle, &returned_value);
            assert(join_result == 0 && "Thread join failed");
#endif
        }

        // Deallocate the handles, IDs, and the claim cursors they carry
        reset_spawned_state_();
        reset_fork_();

        atomic_ref<mood_t>(mood_).store(mood_t::grind_k, std::memory_order_relaxed);
        atomic_ref<epoch_index_t>(epoch_).store(0, std::memory_order_relaxed);
    }

    /**
     *  @brief Blocks "workers" in the kernel until the next dispatch or @c terminate.
     *  @param[in] wake_up_periodicity_micros Longest a worker stays blocked before re-checking,
     *      or 0 to leave the wake to the dispatch alone.
     *  @note Callable only @b between one thread's tasks; performs no synchronization.
     *
     *  Useful in batch processing when we clearly know the next task won't arrive for a while, so
     *  power can be saved at the price of syscalls in that dispatch. Falls back to @c nap where the
     *  kernel can't wait on a word.
     *
     *  It may also be used in a high-level Python or JavaScript library offloading some parallel
     *  operations to an underlying C++ engine, where latency is irrelevant.
     */
    void sleep(std::size_t const wake_up_periodicity_micros = 0) noexcept {
        assert(atomic_ref<thread_index_t>(threads_to_sync_).load(std::memory_order_relaxed) == 0 &&
               "Pools change mood only between one thread's tasks, never beside a dispatch");
        atomic_ref<std::size_t>(wake_up_periodicity_micros_)
            .store(wake_up_periodicity_micros, std::memory_order_relaxed);
        atomic_ref<mood_t>(mood_).store(os_waits_on_words_k ? mood_t::sleep_k : mood_t::nap_k,
                                        std::memory_order_release);
    }

    /**
     *  @brief Parks "workers" on the waiter's monitor until the next dispatch or @c terminate.
     *  @note Callable only @b between one thread's tasks; performs no synchronization.
     *  @sa sleep for long idle periods, where the kernel takes the core back.
     *
     *  Wakes without a syscall into the worker. Waiters with no monitor keep spinning on their
     *  hint, so where the platform allows, the workers also drop to the idle scheduling class.
     */
    void nap() noexcept {
        assert(atomic_ref<thread_index_t>(threads_to_sync_).load(std::memory_order_relaxed) == 0 &&
               "Pools change mood only between one thread's tasks, never beside a dispatch");
        mood_t const mood = atomic_ref<mood_t>(mood_).load(std::memory_order_relaxed);
        atomic_ref<mood_t>(mood_).store(mood_t::nap_k, std::memory_order_release);
        // ? Or the dispatch finds a nap and leaves the workers blocked
        if (mood == mood_t::sleep_k) os_wake_all_on_word(&mood_);

        // On Linux the thread's scheduling class can go IDLE to cut power draw:
#if FORKUNION_WITH_RESCHEDULE_THREADS_BY_CLASS
#if FORKUNION_OS_LINUX_
        // A thread leaves `SCHED_IDLE` only under `CAP_SYS_NICE` or an `RLIMIT_NICE` admitting nice
        // 0; demote only where dispatch can restore the workers, since the nap happens either way.
        rlimit nice_limit {};
        if (::geteuid() != 0 && (::getrlimit(RLIMIT_NICE, &nice_limit) != 0 || nice_limit.rlim_cur < 20)) return;
#endif
        bool const use_caller_thread = caller_exclusivity() == caller_inclusive_k;
        for (std::size_t i = use_caller_thread; i < pthreads_.size(); ++i) {
            std::uint64_t const pthread_id = pthreads_[i].id.load(std::memory_order_acquire);
            if (pthread_id == 0) continue; // ! Unsigned now: `< 0` could never fire
#if FORKUNION_OS_FREEBSD_
            // FreeBSD rejects `SCHED_IDLE`; its idle class is reached through `rtprio` instead.

            // ! Elaborated `struct` tag: `<sys/rtprio.h>` also declares an `rtprio()` function that
            // ! would otherwise hide the type name here.

            // ? Lowest priority within the idle class
            struct ::rtprio rtp {RTP_PRIO_IDLE, RTP_PRIO_MAX};
            ::rtprio_thread(RTP_SET, static_cast<lwpid_t>(pthread_id), &rtp);
#else
            reclass_thread(static_cast<pid_t>(pthread_id), SCHED_IDLE);
#endif
        }
#endif // ? No idle scheduling class on Darwin or Windows
    }

    /** Helper function to create a spin mutex with same yield characteristics. */
    static spin_mutex<micro_yield_t, alignment_k> make_mutex() noexcept { return {}; }

#pragma endregion Control Flow

#pragma region Indexed Task Scheduling

    /**
     *  @brief Splits @p n similar-duration calls between threads as slices, not indices.
     *  @param[in] n The total length of the range to split between threads.
     *  @param[in] fork The callback object, receiving @b tasks_range_t and @b thread_in_domain_t.
     */
    template <a_slice_callback<index_t> fork_type_ = dummy_lambda_t>
    broadcast_join<colocated_pool, invoke_for_slices<fork_type_, index_t>> //
    for_slices(index_t const n, fork_type_ &&fork) noexcept {

        return {*this, {n, threads_count(), std::forward<fork_type_>(fork)}};
    }

    /**
     *  @brief Distributes @p n similar duration calls between threads.
     *  @param[in] n The number of times to call the @p fork.
     *  @param[in] fork The callback object, receiving a task index and a @b thread_in_domain_t.
     *
     *  Is designed for a "balanced" workload, where all threads have roughly the same amount of
     *  work. The @p fork is called @p n times, and each thread receives consecutive tasks.
     *
     *  @sa for_n_dynamic for a more dynamic workload.
     *  @sa for_slices if you prefer to receive workload slices over individual indices.
     */
    template <a_task_callback<index_t> fork_type_ = dummy_lambda_t>
    broadcast_join<colocated_pool, invoke_for_n<fork_type_, index_t>> //
    for_n(index_t const n, fork_type_ &&fork) noexcept {

        return {*this, {n, threads_count(), std::forward<fork_type_>(fork)}};
    }

    /**
     *  @brief Executes uneven tasks on all threads, greedying for work.
     *  @param[in] n The number of times to call the @p fork.
     *  @param[in] fork The callback object, receiving a task index and a @b thread_in_domain_t.
     *  @sa for_n for a more "balanced" evenly-splittable workload.
     */
    template <a_task_callback<index_t> fork_type_ = dummy_lambda_t>
    broadcast_join<colocated_pool, invoke_for_n_dynamic<colocated_pool, fork_type_, index_t>> //
    for_n_dynamic(index_t const n, fork_type_ &&fork) noexcept {

        return {*this, {*this, n, threads_count(), std::forward<fork_type_>(fork)}};
    }

#pragma endregion Indexed Task Scheduling

#pragma region Advanced

    /**
     *  @brief Executes a @p fork function in parallel on all threads, not waiting for the result.
     *  @param[in] fork The callback @b reference, receiving the thread index as an argument.
     *  @return A @c generation_t token identifying this dispatch, or the zero token when the pool
     *      refused it: another dispatch runs, another caller's or the one this call runs inside.
     *  @sa Use in conjunction with @c unsafe_join.
     */
    template <a_thread_callback<index_t> fork_type_>
    generation_t unsafe_for_threads(fork_type_ &fork) noexcept {
        assert(threads_count() != 0 && "Thread pool not initialized");
        // Thread 0 runs code only inside a slice, still holding its own unit of the countdown
        if (called_on_thread_zero()) return fork_from_thread_zero_(fork);
        if (!claim_(threads_count())) return 0;
        if constexpr (is_dynamic_invoker<fork_type_>) fork.rewind(); // ? The cursors are ours only from here
        return publish_(fork);
    }

    /**
     *  @brief Returns true if the generation identified by @p generation has completed.
     *  @note A @c true result synchronizes with all contributors: their writes are visible.
     *
     *  On @c caller_inclusive_k pools this can only turn @c true once @c unsafe_join contributes
     *  the calling thread's slice, so poll-then-join is reserved for @c caller_exclusive_k pools.
     *  A fork from thread 0 steps the epoch past its enclosing generation, which stays in flight
     *  until the epoch turns even.
     *
     *  @sa flat_pool::is_complete
     */
    bool is_complete(generation_t generation) const noexcept {
        return completed_at_(generation, atomic_ref<epoch_index_t const>(epoch_).load(std::memory_order_acquire));
    }

    /**
     *  @brief Blocks the calling thread until the generation identified by @p generation finishes.
     *  @note On @c caller_inclusive_k pools, first executes the calling thread's slice.
     *  @sa flat_pool::unsafe_join
     */
    void unsafe_join(generation_t generation) noexcept {
        assert((generation & 1u) == 1 && "Generation tokens are always odd");
        micro_yield_t micro_yield;
        if (caller_exclusivity() == caller_exclusive_k) {
            assert((!called_on_thread_zero() ||
                    atomic_ref<generation_t const>(dispatched_generation_).load(std::memory_order_relaxed) !=
                        generation) &&
                   "Thread 0 can't join the dispatch enclosing its own slice");
            // Thread 0's own forks read complete at once: they finish inside `unsafe_for_threads`
            epoch_index_t epoch;
            while (
                !completed_at_(generation, epoch = atomic_ref<epoch_index_t>(epoch_).load(std::memory_order_acquire)))
                micro_yield(&epoch_, epoch, static_cast<thread_index_t>(0), wait_uncapped_k);
            return;
        }

        // ? Stale or already complete
        if (atomic_ref<epoch_index_t>(epoch_).load(std::memory_order_acquire) != generation) return;

        // On inclusive pools the calling thread is a contributor: execute its slice and count it
        // down exactly like a worker thread would.
        fork_trampoline_(fork_state_, thread_in_domain_t {static_cast<thread_index_t>(0), compute_domain_index_});
        thread_index_t const before_decrement =
            atomic_ref<thread_index_t>(threads_to_sync_).fetch_sub(1, std::memory_order_acq_rel);
        assert(before_decrement > 0 && "The contributor count must include the caller");

        // The last contributor steps the epoch, as its only writer, to signal completion
        if (before_decrement == 1) atomic_ref<epoch_index_t>(epoch_).store(generation + 1, std::memory_order_release);

        // Wait for the last contributor's completion step. Only `epoch_` moves here, so a
        // monitored waiter arms the right line and the completing store wakes it as an event.
        while (atomic_ref<epoch_index_t>(epoch_).load(std::memory_order_acquire) == generation)
            micro_yield(&epoch_, generation, static_cast<thread_index_t>(0), wait_uncapped_k);
    }

    /** Whether the calling thread is worker 0 of a caller-exclusive pool, whose forks finish inside
     *  the dispatch enclosing its slice; an inclusive pool's slot 0 is its caller. */
    bool called_on_thread_zero() const noexcept {
        if (caller_exclusivity() != caller_exclusive_k || pthreads_.size() == 0) return false;
#if FORKUNION_OS_WINDOWS_
        return pthreads_[0].id.load(std::memory_order_relaxed) == current_thread_id();
#else
        // A thread-local read, where `current_thread_id` costs a `gettid` syscall on Linux
        return ::pthread_equal(pthreads_[0].handle.load(std::memory_order_relaxed), ::pthread_self()) != 0;
#endif
    }

    /** Blocks the calling thread until the currently broadcasted task finishes. */
    void unsafe_join() noexcept {
        epoch_index_t const current_epoch = atomic_ref<epoch_index_t>(epoch_).load(std::memory_order_acquire);
        // Even means idle. An odd epoch may be a fork from thread 0, stepped past the dispatch
        // enclosing it, whose own token reads complete at once, so an exclusive pool joins the
        // dispatch its claimer recorded before publishing it.
        if ((current_epoch & 1u) == 0) return;
        // ? Thread 0's forks ended inside them, and the dispatch around its slice can't end first
        if (called_on_thread_zero()) return;
        if (caller_exclusivity() == caller_exclusive_k)
            return unsafe_join(atomic_ref<generation_t>(dispatched_generation_).load(std::memory_order_acquire));
        unsafe_join(static_cast<generation_t>(current_epoch));
    }

#pragma endregion Advanced

#pragma region ComputeDomains Compatibility

    /**
     *  @brief Number of individual sub-pool with the same NUMA-locality and QoS.
     *  @return 1 constant for compatibility.
     */
    constexpr index_t compute_domains_count() const noexcept { return 1; }

    /** The topology's compute domain behind our only one, set by @c spawn. */
    index_t compute_domain_index_of([[maybe_unused]] index_t colocation_index) const noexcept {
        assert(colocation_index == 0 && "Only one compute_domain is supported");
        return compute_domain_index_;
    }

    /**
     *  @brief Returns the number of threads in one NUMA-specific local @b compute_domain.
     *  @return Same value as <tt>threads_count()</tt>, as we only support one compute_domain.
     *  @note Shape parity with @c distributed_pool: generic callers - the C ABI's @c visit and the
     *      distributed invokers - call <tt>pool.threads_count(domain)</tt> on every pool kind.
     */
    thread_index_t threads_count([[maybe_unused]] index_t compute_domain_index) const noexcept {
        assert(compute_domain_index == 0 && "Only one compute_domain is supported");
        return threads_count();
    }

    /**
     *  @brief Returns the first global thread index of a @b compute_domain.
     *  @return Same value as <tt>first_thread()</tt>, as we only support one compute_domain.
     */
    thread_index_t first_thread([[maybe_unused]] index_t compute_domain_index) const noexcept {
        assert(compute_domain_index == 0 && "Only one compute_domain is supported");
        return first_thread();
    }

    /**
     *  @brief Converts a @p global_thread_index to a local thread index within a @b compute_domain.
     *  @return Same value as @p global_thread_index, as we only support one compute_domain.
     */
    constexpr thread_index_t thread_local_index(thread_index_t global_thread_index,
                                                [[maybe_unused]] index_t compute_domain_index = 0) const noexcept {
        assert(compute_domain_index == 0 && "Only one compute_domain is supported");
        return global_thread_index;
    }

#pragma endregion ComputeDomains Compatibility

  private:
    template <typename, template <typename> class, typename, std::size_t>
    friend struct distributed_pool;

    /** Forgets all @c spawn_ set, so a pool that failed to spawn or terminated starts afresh. */
    void reset_spawned_state_() noexcept {
        pthreads_ = {};
        first_thread_ = 0;
        compute_domain_index_ = 0;
        exclusivity_ = caller_inclusive_k;
        memory_domain_id_ = memory_domain_id_t {-1};
        pin_granularity_ = pin_to_core_k;
        atomic_ref<thread_index_t>(threads_to_sync_).store(0, std::memory_order_relaxed);
    }

    /** Clears the fork state and trampoline between dispatches. */
    void reset_fork_() noexcept {
        fork_state_ = nullptr;
        fork_trampoline_ = nullptr;
    }

    /** Switches the mood to @c die_k, then re-releases the idle epoch, which no worker writes, so
     *  the workers asleep on it wake to exit: the write ends a monitored wait on its line, and a
     *  notifying reference like @c wasm_atomic_ref ends a @c wasm_wait_t one. */
    void signal_die_() noexcept {
        atomic_ref<mood_t>(mood_).store(mood_t::die_k, std::memory_order_release);
        atomic_ref<epoch_index_t> const epoch(epoch_);
        epoch.store(epoch.load(std::memory_order_relaxed), std::memory_order_release);
        os_wake_all_on_word(&mood_);
    }

    /**
     *  @brief Admits one dispatch by exchanging the countdown from zero, as it is with no
     *      contributor running. It counts every contributor: all worker threads, plus the caller
     *      on @c caller_inclusive_k pools, whose slice runs inside @c unsafe_join.
     *  @return Whether this caller now holds the pool, and owes it a @c publish_.
     *
     *  The acquire carries the last generation's odd epoch to the wait in @c publish_, which would
     *  otherwise read an older even one and step the odd epoch to an even token.
     */
    bool claim_(thread_index_t contributors) noexcept {
        thread_index_t idle = 0;
        return atomic_ref<thread_index_t>(threads_to_sync_)
            .compare_exchange_strong(idle, contributors, std::memory_order_acquire, std::memory_order_relaxed);
    }

    /** Gives back a claim no dispatch was published on, released, so the next claimer still follows
     *  the contributors this one acquired. */
    void unclaim_() noexcept { atomic_ref<thread_index_t>(threads_to_sync_).store(0, std::memory_order_release); }

    /**
     *  @brief Publishes @p fork on a pool this caller claimed, once the last dispatch completed.
     *  @return The odd @c generation_t token of this dispatch.
     */
    template <typename fork_type_>
    generation_t publish_(fork_type_ &fork) noexcept {
        // Configure "fork" details: every contributor of the last generation counted down already
        fork_state_ = std::addressof(fork);
        fork_trampoline_ = &call_as_lambda_<fork_type_>;
        return publish_claimed_();
    }

    /** Publishes the fork set on a claimed pool once the last generation's even epoch shows. */
    generation_t publish_claimed_() noexcept {
        // The last contributor counts down to zero just before it steps the epoch to even
        micro_yield_t micro_yield;
        epoch_index_t previous_epoch;
        while ((previous_epoch = atomic_ref<epoch_index_t>(epoch_).load(std::memory_order_acquire)) & 1u)
            micro_yield(&epoch_, previous_epoch, static_cast<thread_index_t>(0), wait_uncapped_k);
        // Released, so a joiner or poller reading another generation here sees this one's results
        atomic_ref<generation_t>(dispatched_generation_).store(previous_epoch + 1, std::memory_order_release);
        return step_epoch_and_wake_(previous_epoch + 1);
    }

    /** Stores the odd @p generation, waking parked workers first; the claim leaves this caller
     *  its only writer. */
    generation_t step_epoch_and_wake_(epoch_index_t const generation) noexcept {
        // We are most likely already "grinding"; parked workers wake on this store. Read first, so
        // a grinding pool takes no extra store or syscall.
        mood_t const mood = atomic_ref<mood_t>(mood_).load(std::memory_order_relaxed);
        if (mood != mood_t::grind_k) atomic_ref<mood_t>(mood_).store(mood_t::grind_k, std::memory_order_release);

        if (mood == mood_t::sleep_k) os_wake_all_on_word(&mood_);

        // Workers that napped dropped to the idle class, even if a `sleep` followed: restore them.
#if FORKUNION_WITH_RESCHEDULE_THREADS_BY_CLASS
        if (mood != mood_t::grind_k) {
            bool const use_caller_thread = caller_exclusivity() == caller_inclusive_k;
            for (std::size_t i = use_caller_thread; i < pthreads_.size(); ++i) {
                std::uint64_t const pthread_id = pthreads_[i].id.load(std::memory_order_acquire);
                if (pthread_id == 0) continue; // ! Unsigned now: `< 0` could never fire
                // Nudge the sleeping worker back onto a runnable class. Darwin has no equivalent
                // for another thread; its QoS class is fixed at creation.
#if FORKUNION_OS_FREEBSD_
                // Restore the timesharing class - "make runnable", not "boost to realtime".
                struct ::rtprio rtp {RTP_PRIO_NORMAL, 0};
                ::rtprio_thread(RTP_SET, static_cast<lwpid_t>(pthread_id), &rtp);
#else
                // Back to the time-sharing class the worker started on: `SCHED_FIFO | SCHED_RR` is
                // `SCHED_BATCH`, and a real-time class would be a boost, not a wake.
                reclass_thread(static_cast<pid_t>(pthread_id), SCHED_OTHER);
#endif
            }
        }
#endif
        // Last, and plain: on an exclusive pool the dispatch may finish, and the pool be freed,
        // right after it, so no notify may follow; WebAssembly waiters see it on their capped wait
        standard_atomic_ref<epoch_index_t>(epoch_).store(generation, std::memory_order_release);
        return generation;
    }

    /** Whether @p generation ended by the time the pool showed @p epoch: nothing runs, or another
     *  dispatch does. A fork from thread 0 leaves the generation enclosing it recorded. */
    bool completed_at_(generation_t generation, epoch_index_t epoch) const noexcept {
        return (epoch & 1u) == 0 ||
               atomic_ref<generation_t const>(dispatched_generation_).load(std::memory_order_acquire) != generation;
    }

    /** Waits until one unit remains in the countdown: thread 0's own, or a distributed dispatch's
     *  hold on a sub-pool without thread 0. */
    void wait_for_other_slices_() noexcept {
        micro_yield_t micro_yield;
        thread_index_t remaining;
        while ((remaining = atomic_ref<thread_index_t>(threads_to_sync_).load(std::memory_order_acquire)) != 1)
            micro_yield(&threads_to_sync_, remaining, first_thread_, wait_uncapped_k);
    }

    /** Re-arms the held pool for @p fork with @p contributors, its remaining unit included. */
    template <typename fork_type_>
    generation_t rearm_held_(fork_type_ &fork, thread_index_t contributors) noexcept {
        fork_state_ = std::addressof(fork);
        fork_trampoline_ = &call_as_lambda_<fork_type_>;
        // The count precedes the epoch's release, so a worker acquiring it decrements a fresh count
        atomic_ref<thread_index_t>(threads_to_sync_).store(contributors, std::memory_order_relaxed);
        epoch_index_t const epoch = atomic_ref<epoch_index_t>(epoch_).load(std::memory_order_relaxed);
        return step_epoch_and_wake_(epoch + 2);
    }

    /** Thread 0 re-arms its held pool for @p fork, runs its own slice, and waits for the rest. */
    template <typename fork_type_>
    generation_t fork_from_thread_zero_(fork_type_ &fork) noexcept {
        wait_for_other_slices_();
        if constexpr (is_dynamic_invoker<fork_type_>) fork.rewind();
        generation_t const generation = rearm_held_(fork, threads_count());
        fork(thread_in_domain_t {first_thread_, compute_domain_index_});
        wait_for_other_slices_();
        return generation;
    }

    /** Ends a distributed dispatch's hold on this sub-pool: the countdown, then the even epoch. */
    void release_hold_() noexcept {
        epoch_index_t const epoch = atomic_ref<epoch_index_t>(epoch_).load(std::memory_order_relaxed);
        atomic_ref<thread_index_t>(threads_to_sync_).store(0, std::memory_order_release);
        atomic_ref<epoch_index_t>(epoch_).store(epoch + 1, std::memory_order_release);
    }

    /**
     *  @brief A trampoline function that is used to call the user-defined lambda.
     *  @param[in] punned_lambda_pointer The pointer to the user-defined lambda.
     *  @param[in] at The thread index paired with this pool's compute domain.
     */
    template <typename fork_type_>
    static void call_as_lambda_(punned_fork_context_t punned_lambda_pointer, thread_in_domain_t at) noexcept {
        fork_type_ &lambda_object = *static_cast<fork_type_ *>(punned_lambda_pointer);
        lambda_object(at);
    }

    /**
     *  @brief The worker's run loop, shared by every platform's thread entry point.
     *  @note POSIX and Windows entry points differ only in signature, so both forward to this body.
     */
    static void worker_loop_body_(colocated_pool *pool) noexcept {

        // Following section until the main `while` loop may introduce race conditions, so spin-loop
        // for a bit until the pool is ready.
        mood_t mood;
        micro_yield_t micro_yield;
        // Only `mood_` moves here, so a monitored waiter wakes on the store leaving `nap_k`.
        while ((mood = atomic_ref<mood_t>(pool->mood_).load(std::memory_order_acquire)) == mood_t::nap_k)
            // Technically, we are not on the zero thread index, but we don't know our index yet.
            micro_yield(&pool->mood_, mood, static_cast<thread_index_t>(0), wait_uncapped_k);

        // If we are ready to start grinding, export this threads metadata to make it externally
        // observable and controllable.
        thread_index_t local_thread_index = 0;
        if (mood == mood_t::grind_k) {
            // Find our own slot in the `pthreads_` array. POSIX matches on the `pthread_t` the
            // parent stored; Windows matches on the thread id the parent published at creation - a
            // `HANDLE` is not reliable identity, since one thread may own several.
            auto &numa_pthreads = pool->pthreads_;
            thread_index_t const numa_pthreads_count = pool->pthreads_.size();
#if FORKUNION_OS_WINDOWS_
            std::uint64_t const self_id = current_thread_id();
            for (local_thread_index = 0; local_thread_index < numa_pthreads_count; ++local_thread_index)
                if (numa_pthreads[local_thread_index].id.load(std::memory_order_acquire) == self_id) break;
#else
            pthread_t const thread_handle = ::pthread_self();
            for (local_thread_index = 0; local_thread_index < numa_pthreads_count; ++local_thread_index)
                if (::pthread_equal(numa_pthreads[local_thread_index].handle.load(std::memory_order_relaxed),
                                    thread_handle))
                    break;
#endif
            // ! Always on: a missed lookup would index one past the end of `pthreads_` in release
            if (local_thread_index == numa_pthreads_count) {
                std::fputs("ForkUnion: a worker thread found no slot of its own in the pool\n", stderr);
                std::abort();
            }

            // Publish the kernel thread id to shared memory. On Windows it already holds this
            // value; re-storing it is harmless and keeps the publish uniform across platforms.
            std::uint64_t const pthread_id = current_thread_id();
            numa_pthreads[local_thread_index].id.store(pthread_id, std::memory_order_release);

            // Apple can only name the calling thread, so every worker names itself.
            set_current_thread_name(numa_pthreads[local_thread_index].name);

            // Ensure this function isn't used by the main caller
            caller_exclusivity_t const exclusivity = pool->caller_exclusivity();
            bool const use_caller_thread = exclusivity == caller_inclusive_k;
            if (use_caller_thread)
                assert(local_thread_index != 0 && "The zero index is for the main thread, not worker!");

            // Released, so the spawn waiting for zero sees this worker's ID before a `nap` reads it
            atomic_ref<thread_index_t>(pool->threads_to_sync_).fetch_sub(1, std::memory_order_release);
        }
        thread_index_t const global_thread_index = pool->first_thread_ + local_thread_index;

        // Run the infinite loop, using Linux-specific napping mechanism
        epoch_index_t last_epoch = 0;
        epoch_index_t new_epoch;
        while (true) {
            // Wait for either a new ticket or a stop flag. Two independent lines guard this loop -
            // arm the hot one, `epoch_`, bumped by a dispatch, and let the waiter's timeout cap
            // bound how late a rare `mood_` change is noticed.
            while ((new_epoch = atomic_ref<epoch_index_t>(pool->epoch_).load(std::memory_order_acquire)) ==
                       last_epoch &&
                   (mood = atomic_ref<mood_t>(pool->mood_).load(std::memory_order_acquire)) == mood_t::grind_k)
                micro_yield(&pool->epoch_, last_epoch, global_thread_index);

            if (mood == mood_t::die_k) [[unlikely]]
                break;
            if (mood == mood_t::nap_k && new_epoch == last_epoch) [[unlikely]] {
                micro_yield(&pool->mood_, mood, global_thread_index, wait_uncapped_k);
                continue;
            }
            if (mood == mood_t::sleep_k && new_epoch == last_epoch) [[unlikely]] {
                std::size_t const period =
                    atomic_ref<std::size_t>(pool->wake_up_periodicity_micros_).load(std::memory_order_relaxed);
                os_wait_on_word(&pool->mood_, mood, period);
                continue;
            }

            // Odd epochs are dispatches, even epochs are completions — skip even
            if (new_epoch & 1) {
                pool->fork_trampoline_(pool->fork_state_,
                                       thread_in_domain_t {global_thread_index, pool->compute_domain_index_});

                // ! The decrement must come after the task is executed. The `acq_rel` ordering
                // ! chains every contributor's writes into the last one, so the completion
                // ! step below publishes all of them at once.
                thread_index_t const before_decrement =
                    atomic_ref<thread_index_t>(pool->threads_to_sync_).fetch_sub(1, std::memory_order_acq_rel);
                assert(before_decrement > 0 && "We can't be here if there are no worker threads");

                // The last contributor steps the epoch to even, as its only writer, and the next
                // claimer waits for that before writing one. Forks from thread 0 may have moved it
                // past the one picked up, so it steps the current one.
                if (before_decrement == 1) {
                    atomic_ref<epoch_index_t> const epoch(pool->epoch_);
                    epoch.store(epoch.load(std::memory_order_relaxed) + 1, std::memory_order_release);
                }
            }
            last_epoch = new_epoch;
        }
    }

    // Thread entry points: same body, different ABI. Only the one this build spawns exists.
#if FORKUNION_OS_WINDOWS_

    /** Windows thread entry point; forwards to @c worker_loop_body_. */
    static DWORD WINAPI win_worker_loop_(LPVOID arg) noexcept {
        worker_loop_body_(static_cast<colocated_pool *>(arg));
        return 0;
    }
#else

    /** POSIX thread entry point; forwards to @c worker_loop_body_. */
    static void *posix_worker_loop_(void *arg) noexcept {
        worker_loop_body_(static_cast<colocated_pool *>(arg));
        return nullptr;
    }
#endif

#if FORKUNION_WITH_PLACE_THREADS_BY_CORE_CLASS

    /**
     *  @brief Maps a compute domain onto the only placement control Darwin offers: a QoS class.
     *  @param[in] levels Distinct levels reported; 1 means every core is interchangeable.
     *
     *  The fastest tier present runs the hot path at @c USER_INITIATED, not @c USER_INTERACTIVE,
     *  which is reserved for work a person is waiting on. Below it, only a tier the OS names
     *  "Efficiency" takes @c UTILITY, the class that confines threads to E-cores. The rank alone
     *  cannot decide that: the bottom rank is E-cores on an A18 but big cores on an M5 Pro, where
     *  @c UTILITY would banish two thirds of the machine. Checking rank first keeps an
     *  all-efficiency chip honest - its E-cores are the fastest thing present. A hidden or unknown
     *  name parses to @c performance_k, falling back to rank alone, never to @c UTILITY.
     */
    static qos_class_t qos_for_domain_(compute_domain_t const &domain, std::size_t const levels) noexcept {
        if (domain.compute_level + 1 >= levels) return QOS_CLASS_USER_INITIATED; // ? The fastest tier present
        if (domain.apple_core_quality == apple_core_quality_t::efficiency_k)
            return QOS_CLASS_UTILITY; // ? Genuine E-cores - confine here
        return QOS_CLASS_DEFAULT;     // ? A slower big tier stays big
    }
#endif

    /** Composes a worker's thread name into @p output_name, truncating the base and zero-padding
     *  the index. */
    static void fill_thread_name(                          //
        char16_name_t &output_name, char const *base_name, //
        std::size_t const index, std::size_t const max_possible_cores) noexcept {

        constexpr int max_visible_chars = sizeof(char16_name_t) - 1; // room left after the terminator
        int const digits = max_possible_cores < 10      ? 1
                           : max_possible_cores < 100   ? 2
                           : max_possible_cores < 1000  ? 3
                           : max_possible_cores < 10000 ? 4
                                                        : 0; // fall-through – let `snprintf` clip

        if (digits == 0) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-truncation"
#endif
            //  "%s:%zu" - worst-case  (base up to 11 chars) + ":" + up-to-2-digit index
            std::snprintf(&output_name[0], sizeof(char16_name_t), "%s:%zu", base_name, index + 1);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
        }
        else {
            int const base_len = max_visible_chars - digits - 1; // -1 for ':'
            // "%.*s"    truncates base_name to base_len
            // "%0*zu"   prints zero-padded index using exactly `digits` characters
            std::snprintf(&output_name[0], sizeof(char16_name_t), "%.*s:%0*zu", base_len, base_name, digits, index + 1);
        }
    }
};

#pragma endregion Colocated Pool

#pragma region Distributed Pool

/**
 *  @brief Wraps the metadata needed for @c for_slices APIs for @c broadcast_join compatibility.
 *  @note Similar to @c invoke_for_slices, but dynamically determines the threads' compute_domain.
 */
template <typename pool_type_, typename fork_type_, typename index_type_>
class invoke_distributed_for_slices {

    pool_type_ &pool_;
    indexed_split<index_type_> split_;
    fork_type_ fork_;

  public:
    invoke_distributed_for_slices(pool_type_ &pool, index_type_ n, index_type_ threads, fork_type_ &&fork) noexcept
        : pool_(pool), split_(n, threads), fork_(std::forward<fork_type_>(fork)) {}

    void operator()(index_type_ const thread) const noexcept {
        tasks_range<index_type_> const range = split_[thread];
        index_type_ const compute_domain = pool_.compute_domain_index_of(pool_.thread_compute_domain(thread));
        fork_(range, thread_in_domain<index_type_> {thread, compute_domain});
    }
};

/**
 *  @brief Wraps the metadata needed for @c for_n APIs for @c broadcast_join compatibility.
 *  @note Similar to @c invoke_for_n, but dynamically determines the threads' compute_domain.
 */
template <typename pool_type_, typename fork_type_, typename index_type_>
class invoke_distributed_for_n {
    pool_type_ &pool_;
    indexed_split<index_type_> split_;
    fork_type_ fork_;

  public:
    invoke_distributed_for_n(pool_type_ &pool, index_type_ n, index_type_ threads, fork_type_ &&fork) noexcept
        : pool_(pool), split_(n, threads), fork_(std::forward<fork_type_>(fork)) {}

    void operator()(index_type_ const thread) const noexcept {
        tasks_range<index_type_> const range = split_[thread];
        thread_in_domain<index_type_> const at {thread,
                                                pool_.compute_domain_index_of(pool_.thread_compute_domain(thread))};
        for (index_type_ const task : range) fork_(task, at);
    }
};

/**
 *  @brief Wraps the metadata needed for @c for_n_dynamic APIs for @c broadcast_join compatibility.
 *  @note Like @c invoke_for_n_dynamic, but determines each thread's compute domain at run time.
 *
 *  @section distributed_scheduling Scheduling Logic
 *
 *  The same protocol as @c invoke_for_n_dynamic, applied at two levels. Let's say we receive N
 *  tasks for T threads across C compute_domains. Each compute_domain takes N/T tasks per local
 *  thread - the union of its threads' even shares, so a large domain never idles early - reserves
 *  one trailing static prong per local thread, and splits the rest into one contiguous slice per
 *  local thread - so every thread drains its own slice with an @b uncontended @c fetch_add on a
 *  cursor line nobody else touches. A drained thread first helps its same-domain neighbours,
 *  walking them in a coprime order, and only when the whole domain runs dry does it cross the
 *  interconnect - walking the other domains, then each domain's threads, in coprime order again.
 *
 *  Tasks are still claimed one at a time, so the makespan guarantee of greedy list scheduling
 *  survives; a cursor line is only ever shared once a thread actually runs dry, which is exactly
 *  when the extra line transfer is worth paying.
 *
 *  @section distributed_overflow Overflow Considerations One Level Up
 *
 *  The flat invoker's proof balances a slice's trailing reservation against its visitor count -
 *  both equal @c threads there, so no cursor passes <tt>max(n, threads)</tt>. Here the reservation is per
 *  domain - @c threads_local static prongs - while helping is pool-wide, so a slice may be visited
 *  by all T threads and its cursor may settle past @c n - by less than @c T increments. No
 *  out-of-range task is ever dispatched - <tt>task >= end</tt> guards every claim - and the read-only
 *  probe in @c drain_claim drives the drained-slice regime to zero overshoot, so wrapping would
 *  need @c n within a core-count of the index type's maximum.
 */
template <typename pool_type_, typename fork_type_, typename index_type_>
class invoke_distributed_for_n_dynamic {

    pool_type_ &pool_;
    fork_type_ fork_;
    index_type_ n_;

    /** Where one domain's tasks live and how they split across its threads. Computed the same way
     *  by @c rewind to publish cursors and by <tt>operator()</tt> to place the static prong, so the two
     *  cannot drift apart. */
    struct domain_layout_t {

        /** This domain's task span inside <tt>[0, n_)</tt>. */
        tasks_range<index_type_> range;

        /** Workers pinned here; 0 for a domain the spawn skipped. */
        index_type_ threads;

        /** Global index of this domain's first worker. */
        index_type_ first_thread;

        /** Leading cursor-drained tasks; the trailing @c threads are static prongs. */
        index_type_ dynamic;
    };

    /** Where @p domain's tasks live: the union of its threads' even shares of <tt>[0, n_)</tt>, so every
     *  domain starts with tasks in proportion to its workers. */
    domain_layout_t layout_of_(index_type_ const domain) const noexcept {
        index_type_ const threads = pool_.threads_count(domain);
        index_type_ const first_thread = pool_.first_thread(domain);
        if (!threads) return {{}, 0, first_thread, 0};
        indexed_split<index_type_> const split_between_threads(n_, static_cast<index_type_>(pool_.threads_count()));
        tasks_range<index_type_> const first_share = split_between_threads[first_thread];
        tasks_range<index_type_> const last_share = split_between_threads[first_thread + threads - 1];
        index_type_ const count = static_cast<index_type_>(last_share.first + last_share.count - first_share.first);
        index_type_ const dynamic = count > threads ? static_cast<index_type_>(count - threads) : 0;
        return {{first_share.first, count}, threads, first_thread, dynamic};
    }

    /** Helps every thread of @p compute_domain, in a coprime order seeded by the caller. */
    void drain_domain_(index_type_ const compute_domain, index_type_ const thread,
                       thread_in_domain<index_type_> const &at) noexcept {
        index_type_ const threads_local = pool_.threads_count(compute_domain);
        if (!threads_local) return; // ? A domain the spawn left empty owns no slices
        index_type_ const first_thread = pool_.first_thread(compute_domain);
        coprime_permutation_range<index_type_> victims(first_thread, threads_local, thread);
        for (auto victim = victims.begin(); victim != std::default_sentinel; ++victim)
            if (*victim != thread) drain_claim(pool_, *victim, at, fork_);
    }

  public:
    invoke_distributed_for_n_dynamic(pool_type_ &pool, index_type_ n, fork_type_ &&fork) noexcept
        : pool_(pool), fork_(std::forward<fork_type_>(fork)), n_(n) {}

    /** Rewinds each thread's cursor in every domain, once this dispatch holds the pool. */
    void rewind() noexcept {
        typename pool_type_::cache_hints_t cache_hints;
        index_type_ const compute_domains_count = pool_.compute_domains_count();
        for (index_type_ domain = 0; domain < compute_domains_count; ++domain) {
            domain_layout_t const layout = layout_of_(domain);
            if (!layout.threads) continue; // ? A domain the spawn left empty owns no slices

            indexed_split<index_type_> const split_local(layout.dynamic, layout.threads);
            for (index_type_ local = 0; local < layout.threads; ++local) {
                tasks_range<index_type_> const slice = split_local[local];
                auto &claim = pool_.unsafe_dynamic_claim_ref(static_cast<index_type_>(layout.first_thread + local));
                claim.end = static_cast<index_type_>(layout.range.first + slice.first + slice.count);
                // ? Relaxed, since the dispatch's release on the epoch carries it
                claim.next.store(static_cast<index_type_>(layout.range.first + slice.first), std::memory_order_relaxed);
                cache_hints(&claim, demote_line_k); // ? Publish away, so each owner's first claim skips this core
            }
        }
    }

    void operator()(index_type_ const thread) noexcept {
        index_type_ const compute_domains_count = pool_.compute_domains_count();
        assert(compute_domains_count > 0 && "There must be at least one compute_domain");

        // The locator's compute_domain is invariant across every steal: it names the domain this
        // thread is pinned to, never the victim's - so a stolen task still reads the thief's
        // node-local replica; replicas are identical, only their distances differ. The reported
        // value is the topology-wide index; the colocation index drives the layout math below.
        index_type_ const native_compute_domain = pool_.thread_compute_domain(thread);
        thread_in_domain<index_type_> const at {thread, pool_.compute_domain_index_of(native_compute_domain)};

        // Run (up to) one static prong from the native domain's trailing reservation.
        domain_layout_t const home = layout_of_(native_compute_domain);
        index_type_ const local = pool_.thread_local_index(thread, native_compute_domain);
        index_type_ const static_index = static_cast<index_type_>(home.dynamic + local);
        if (static_index < home.range.count) [[likely]] // ? Fewer tasks than threads leaves the domain's tail idle
            fork_(static_cast<index_type_>(home.range.first + static_index), at);

        // Home domain first: our own slice (still uncontended), then the same-domain neighbours -
        // the `!= thread` guard inside drain_domain_ keeps us from re-draining the slice we just
        // finished.
        drain_claim(pool_, thread, at, fork_);
        drain_domain_(native_compute_domain, thread, at);

        // Only once the whole home domain is dry do we cross the interconnect, coprime over the
        // domains (the `!= native` guard skips the one we already drained) and coprime over each
        // domain's threads. This guard cannot dissolve the way the flat invoker's did: both the
        // walk's stride and its start derive from `seed % length`, so seeding every thread to start
        // at `native` would also hand every thread the same stride - the very stampede onto one
        // remote domain the coprime order exists to prevent.
        coprime_permutation_range<index_type_> other_domains(0, compute_domains_count, thread);
        for (auto domain = other_domains.begin(); domain != std::default_sentinel; ++domain)
            if (*domain != native_compute_domain) drain_domain_(*domain, thread, at);
    }
};

template <typename pool_type_, typename fork_type_, typename index_type_>
inline constexpr bool is_dynamic_invoker<invoke_distributed_for_n_dynamic<pool_type_, fork_type_, index_type_>> = true;

/**
 *  @brief A Linux-only pool over distributed "thread compute_domains", NUMA nodes, and QoS levels.
 *
 *  Differs from the @c flat_pool template in the following ways:
 *  - constructor API: receives the NUMA nodes topology, & a name for threads.
 *  - implementation of @c spawn: redirects to individual @c colocated_pool instances.
 *
 *  Many of the parallel ops benefit from having some minimal amount of @b "scratch-space" that can
 *  be used as an output buffer for partial results, before they can be aggregated from the calling
 *  thread. Reductions are a great example, and allocating a new buffer for each thread on each call
 *  is quite wasteful, so we always keep some around.
 *
 *  This thread-pool doesn't yet provide "reductions" or other reach operations, but uses a small
 *  pool of NUMA-local memory to dampen the cost of @c for_n_dynamic scheduling.
 *
 *  @tparam atomic_ref_template_ The reference each @c colocated_pool synchronizes through.
 */
template <typename micro_yield_type_ = standard_yield_t,
          template <typename> class atomic_ref_template_ = standard_atomic_ref,
          typename cache_hints_type_ = standard_cache_hints_t, std::size_t alignment_ = default_alignment_k>
struct distributed_pool {

    using colocated_pool_t = colocated_pool<micro_yield_type_, atomic_ref_template_, cache_hints_type_, alignment_>;
    using machine_topology_t = machine_topology<>;
    static constexpr pool_kind_t kind_k = pool_kind_t::distributed_k;

    /** Same allocator as the sub-pools: domain-placing where the kernel can honour it. */
    using allocator_t = typename colocated_pool_t::allocator_t;

    using micro_yield_t = typename colocated_pool_t::micro_yield_t;
    template <typename value_type_>
    using atomic_ref = atomic_ref_template_<value_type_>;
    using cache_hints_t = typename colocated_pool_t::cache_hints_t;
    using index_t = typename colocated_pool_t::index_t;
    using epoch_index_t = typename colocated_pool_t::epoch_index_t;
    using generation_t = epoch_index_t;
    using thread_index_t = typename colocated_pool_t::thread_index_t;
    static constexpr std::size_t alignment_k = colocated_pool_t::alignment_k;
    using thread_in_domain_t = thread_in_domain<index_t>;

  private:
    using colocations_t = dynamic_padded_array<colocated_pool_t, allocator_t>;

    /** Thread name buffer, forwarded to each sub-pool for OS thread naming. */
    char name_[FORKUNION_POOL_NAME_CAPACITY] {};

    /** Total threads across all compute domains, including the caller on inclusive pools. */
    thread_index_t threads_count_ {0};

    /** Whether the caller thread is counted as one of the contributors. */
    caller_exclusivity_t exclusivity_ {caller_inclusive_k};

    /**
     *  @brief One pinned sub-pool per compute domain, in one flat contiguous array.
     *
     *  The array lives on the first domain's node, and that is enough: a worker spinning on its
     *  pool's @c mood_ and @c epoch_ holds a Shared copy in its own cache, and the
     *  @c threads_to_sync_ line ping-pongs between its sharers, not their directory home -
     *  per-domain placement of these signal words measured as pure noise on a 2-socket machine. The
     *  hot per-task state - every worker's @c dynamic_claim cursor inside @c pthreads_ - is
     *  node-local regardless, since each @c colocated_pool allocates it with its own domain
     *  allocator in @c spawn. Entries are sorted by compute-domain index, and the first one always
     *  contains the current thread.
     */
    colocations_t colocations_ {};

    /** The fork of the dispatch in flight, whose slice on thread 0 ends the other holds. */
    void *fork_state_ {nullptr};

  public:
    distributed_pool(distributed_pool &&) = delete;
    distributed_pool(distributed_pool const &) = delete;
    distributed_pool &operator=(distributed_pool &&) = delete;
    distributed_pool &operator=(distributed_pool const &) = delete;

    distributed_pool() noexcept : distributed_pool(default_pool_name_k) {}

    explicit distributed_pool(char const *name) noexcept {
        // Accept null or empty names by falling back to a sensible default
        char const *effective_name = (name && name[0] != '\0') ? name : default_pool_name_k;
        std::size_t const source_length = std::strlen(effective_name);
        std::size_t const name_length = source_length < sizeof(name_) ? source_length : sizeof(name_) - 1;
        std::memcpy(name_, effective_name, name_length);
        name_[name_length] = '\0';
    }

    ~distributed_pool() noexcept { terminate(); }

    /**
     *  @brief Estimates the amount of memory managed by this pool handle and internal structures.
     *  @note This API is @b not synchronized.
     */
    std::size_t memory_usage() const noexcept {
        std::size_t total_bytes = sizeof(distributed_pool);
        for (index_t i = 0; i < colocations_.size(); ++i) total_bytes += colocations_[i].memory_usage();
        return total_bytes;
    }

    /**
     *  @brief Checks if the thread-pool's core synchronization points are lock-free.
     *  @note Only valid after the @c spawn call.
     */
    bool is_lock_free() const noexcept { return colocations_ && colocations_[0].is_lock_free(); }

    /** Global index of the first worker in @p compute_domain; workers are numbered contiguously. */
    thread_index_t first_thread(index_t compute_domain) const noexcept {
        assert(compute_domain < colocations_.size() && "Compute domain index out of bounds");
        return colocations_[compute_domain].first_thread();
    }

    /** One worker's private claim cursor, drained by @c invoke_distributed_for_n_dynamic. */
    dynamic_claim<index_t> &unsafe_dynamic_claim_ref(thread_index_t const thread) noexcept {
        index_t const compute_domain = thread_compute_domain(thread);
        return colocations_[compute_domain].unsafe_dynamic_claim_ref(thread_local_index(thread, compute_domain));
    }

#pragma region Core API

    /**
     *  @brief Returns the number of threads in the thread-pool, including the main thread.
     *  @return 0 if the thread-pool is not initialized, 1 if only the main thread is used.
     *  @note This API is @b not synchronized.
     */
    thread_index_t threads_count() const noexcept { return threads_count_; }

    /** Workers the kernel refused to place, summed over every compute domain. */
    thread_index_t unpinned_threads_count() const noexcept {
        thread_index_t unpinned = 0;
        for (index_t i = 0; i < colocations_.size(); ++i) unpinned += colocations_[i].unpinned_threads_count();
        return unpinned;
    }

    /**
     *  @brief Whether every worker sits on the core this pool asked for.
     *  @note False on platforms with no thread placement, and false when a @c cpuset crowded the
     *      pool onto fewer cores than it has threads - which is where spinning workers fall apart.
     */
    bool all_threads_pinned() const noexcept { return threads_count_ != 0 && unpinned_threads_count() == 0; }

    /**
     *  @brief Reports if the current calling thread will be used for broadcasts.
     *  @note This API is @b not synchronized.
     */
    caller_exclusivity_t caller_exclusivity() const noexcept { return exclusivity_; }

    /**
     *  @brief Creates a thread-pool addressing all cores across all NUMA nodes.
     *  @param[in] topology The NUMA topology to use for the thread-pool.
     *  @param[in] exclusivity Should we count the calling thread as one of the threads?
     *  @param[in] pin_granularity How to pin the threads to the NUMA node?
     *  @return true if the thread-pool was created successfully, started, and is ready to use, or
     *      false if the number of threads is zero or if spawning has failed.
     *  @note This is the de-facto @b constructor - you only call it again after @c terminate.
     */
    status_t spawn( //
        machine_topology_t const &topology, caller_exclusivity_t const exclusivity = caller_inclusive_k,
        pin_granularity_t const pin_granularity = pin_to_core_k) noexcept {
        return spawn(topology, topology.logical_cores_count(), exclusivity, pin_granularity);
    }

    /**
     *  @brief Creates a thread-pool addressing all cores across all NUMA nodes.
     *  @param[in] topology The NUMA topology to use for the thread-pool.
     *  @param[in] threads The number of threads to be used.
     *  @param[in] exclusivity Should we count the calling thread as one of the threads?
     *  @param[in] pin_granularity How to pin the threads to the NUMA node?
     *  @return true if the thread-pool was created successfully, started, and is ready to use, or
     *      false if the number of threads is zero or if spawning has failed.
     *  @note This is the de-facto @b constructor - you only call it again after @c terminate.
     */
    status_t spawn( //
        machine_topology_t const &topology,
        thread_index_t const threads, //
        caller_exclusivity_t const exclusivity = caller_inclusive_k,
        pin_granularity_t const pin_granularity = pin_to_core_k) noexcept {

        // Place the array itself on the first compute domain, leaving the caller where it runs. We
        // spawn one sub-pool per compute domain, not per NUMA node, so performance and efficiency
        // cores on one node become separate, independently pinned pools.
        if (topology.compute_domains_count() == 0) return status_t::invalid_argument_k;
        return spawn_over_domains_(topology, threads, exclusivity, pin_granularity,
                                   topology.compute_domain_at(compute_domain_index_t {}).memory_domain_id,
                                   [](compute_domain_t const &) noexcept { return true; });
    }

    /**
     *  @brief Creates a thread-pool over just the compute domains local to @p memory_domain_id -
     *      every P/E cluster or CCX sharing that NUMA node - so a workload pinned to one node's
     *      memory engages all of its cores rather than one cluster's.
     *  @param[in] topology The NUMA topology to use for the thread-pool.
     *  @param[in] memory_domain_id The OS id of the memory domain whose local cores participate.
     *  @param[in] threads The number of threads to be used.
     *  @param[in] exclusivity Should we count the calling thread as one of the threads?
     *  @param[in] pin_granularity How to pin the threads to the NUMA node?
     *  @note Workers report their compute domain by its @b topology index, exactly as a
     *      whole-machine spawn does, so @c local_memory_of-style lookups stay valid.
     *
     *  @par Statuses:
     *  - @c invalid_argument_k No compute domain is local to @p memory_domain_id.
     */
    status_t spawn_near_memory_domain( //
        machine_topology_t const &topology, memory_domain_id_t const memory_domain_id, thread_index_t const threads,
        caller_exclusivity_t const exclusivity = caller_inclusive_k,
        pin_granularity_t const pin_granularity = pin_to_core_k) noexcept {
        return spawn_over_domains_(topology, threads, exclusivity, pin_granularity, memory_domain_id,
                                   [memory_domain_id](compute_domain_t const &domain) noexcept {
                                       return domain.memory_domain_id == memory_domain_id;
                                   });
    }

    /**
     *  @brief Executes a @p fork function in parallel on all threads.
     *  @param[in] fork The callback object, receiving the thread index as an argument.
     *  @return A @c broadcast_join synchronization point that waits in the destructor.
     *  @note Even in the @c caller_exclusive_k mode, can be called from just one thread!
     *  @sa For advanced resource management, consider @c unsafe_for_threads and @c unsafe_join.
     */
    template <a_thread_callback<index_t> fork_type_>
    broadcast_join<distributed_pool, fork_type_> for_threads(fork_type_ &&fork) noexcept {
        return {*this, std::forward<fork_type_>(fork)};
    }

#pragma endregion Core API

#pragma region Control Flow

    /**
     *  @brief Stops all threads and deallocates the thread-pool after the last call finishes.
     *  @note Can be called from @b any thread, after the last dispatch was joined. Only the thread
     *      that spawned an inclusive pool gets its affinity back.
     *  @note Must @c spawn again to re-use the pool.
     *
     *  When and how @b not to use this function:
     *  - as a synchronization point between concurrent tasks.
     *
     *  When and how to use this function:
     *  - as a de-facto @b destructor, to stop all threads and deallocate the pool.
     *  - when you want to @b restart with a different number of threads.
     */
    void terminate() noexcept {
        if (!colocations_) return; // ? Uninitialized
        for (index_t i = 0; i < colocations_.size(); ++i) colocations_[i].terminate();

        colocations_ = {};
        threads_count_ = 0;
        exclusivity_ = caller_inclusive_k;
    }

    /**
     *  @brief Parks "workers" on the waiter's monitor until the next dispatch or @c terminate.
     *  @note Callable only @b between one thread's tasks; performs no synchronization.
     *  @sa colocated_pool::nap
     */
    void nap() noexcept {
        for (index_t i = 0; i < colocations_.size(); ++i) colocations_[i].nap();
    }

    /**
     *  @brief Blocks "workers" in the kernel until the next dispatch or @c terminate.
     *  @note Callable only @b between one thread's tasks; performs no synchronization.
     *  @sa colocated_pool::sleep
     */
    void sleep(std::size_t const wake_up_periodicity_micros = 0) noexcept {
        for (index_t i = 0; i < colocations_.size(); ++i) colocations_[i].sleep(wake_up_periodicity_micros);
    }

    /** Helper function to create a spin mutex with same yield characteristics. */
    static spin_mutex<micro_yield_t, alignment_k> make_mutex() noexcept { return {}; }

#pragma endregion Control Flow

#pragma region Indexed Task Scheduling

    /**
     *  @brief Splits @p n similar-duration calls between threads as slices, not indices.
     *  @param[in] n The total length of the range to split between threads.
     *  @param[in] fork The callback, receiving a @b tasks_range_t and a @b thread_in_domain_t.
     */
    template <a_slice_callback<index_t> fork_type_ = dummy_lambda_t>
    broadcast_join<distributed_pool, invoke_distributed_for_slices<distributed_pool, fork_type_, index_t>> //
    for_slices(index_t const n, fork_type_ &&fork) noexcept {

        return {*this, {*this, n, threads_count(), std::forward<fork_type_>(fork)}};
    }

    /**
     *  @brief Distributes @p n similar duration calls between threads.
     *  @param[in] n The number of times to call the @p fork.
     *  @param[in] fork The callback object, receiving a task index and a @b thread_in_domain_t.
     *
     *  Is designed for a "balanced" workload, where all threads have roughly the same amount of
     *  work. The @p fork is called @p n times, and each thread receives consecutive tasks.
     *
     *  @sa for_n_dynamic for a more dynamic workload.
     *  @sa for_slices if you prefer to receive workload slices over individual indices.
     */
    template <a_task_callback<index_t> fork_type_ = dummy_lambda_t>
    broadcast_join<distributed_pool, invoke_distributed_for_n<distributed_pool, fork_type_, index_t>> //
    for_n(index_t const n, fork_type_ &&fork) noexcept {

        return {*this, {*this, n, threads_count(), std::forward<fork_type_>(fork)}};
    }

    /**
     *  @brief Executes uneven tasks on all threads, greedying for work.
     *  @param[in] n The number of times to call the @p fork.
     *  @param[in] fork The callback object, receiving a task index and a @b thread_in_domain_t.
     *  @sa for_n for a more "balanced" evenly-splittable workload.
     */
    template <a_task_callback<index_t> fork_type_ = dummy_lambda_t>
    broadcast_join<distributed_pool, invoke_distributed_for_n_dynamic<distributed_pool, fork_type_, index_t>> //
    for_n_dynamic(index_t const n, fork_type_ &&fork) noexcept {

        return {*this, {*this, n, std::forward<fork_type_>(fork)}};
    }

#pragma endregion Indexed Task Scheduling

#pragma region Advanced

    /**
     *  @brief Executes a @p fork function in parallel on all threads, not waiting for the result.
     *  @param[in] fork The callback @b reference, receiving the thread index as an argument.
     *  @return A @c generation_t token identifying this dispatch, or the zero token when a sub-pool
     *      refused it while another dispatch runs, another caller's or the one this call is in.
     *  @sa Use in conjunction with @c unsafe_join.
     */
    template <a_thread_callback<index_t> fork_type_>
    generation_t unsafe_for_threads(fork_type_ &fork) noexcept {
        assert(colocations_ && "Thread pools must be initialized before broadcasting");

        // Thread 0 runs code only inside a slice, while every sub-pool still counts a unit for it
        if (colocations_[0].called_on_thread_zero()) return fork_from_thread_zero_(fork);

        // Claim every sub-pool before publishing on any, so a refused dispatch leaves none running.
        // Sub-pools without thread 0 count one extra unit, a hold its slice ends, so they stay
        // claimed for any fork it makes, and the first sub-pool is still the last to finish.
        for (std::size_t i = 0; i != colocations_.size(); ++i) {
            if (colocations_[i].claim_(colocations_[i].threads_count() + (i != 0 ? 1 : 0))) continue;
            while (i != 0) colocations_[--i].unclaim_();
            return 0;
        }
        if constexpr (is_dynamic_invoker<fork_type_>) fork.rewind(); // ? The cursors are ours only from here

        // Submit to every thread pool. All sub-pool epochs advance in lockstep as long as every
        // dispatch goes through this wrapper - never dispatch to a sub-pool directly.
        generation_t last_sub_generation {};
        for (std::size_t i = 1; i < colocations_.size(); ++i) last_sub_generation = colocations_[i].publish_(fork);
        fork_state_ = std::addressof(fork);
        colocations_[0].fork_state_ = this;
        colocations_[0].fork_trampoline_ = &call_as_lambda_then_end_holds_<fork_type_>;
        generation_t const generation = colocations_[0].publish_claimed_();
        assert((last_sub_generation == 0 || last_sub_generation == generation) &&
               "ComputeDomain sub-pools must advance in generation lockstep");
        (void)last_sub_generation;
        return generation;
    }

    /**
     *  @brief Returns true once @p generation has completed on every sub-pool.
     *  @note A @c true result synchronizes with all contributors: their writes are visible.
     *
     *  On @c caller_inclusive_k pools this can only turn @c true once @c unsafe_join contributes
     *  the calling thread's slice, so poll-then-join is reserved for @c caller_exclusive_k pools.
     */
    bool is_complete(generation_t generation) const noexcept {
        for (index_t i = 0; i < colocations_.size(); ++i)
            if (!colocations_[i].is_complete(generation)) return false;
        return true;
    }

    /**
     *  @brief Blocks the calling thread until the generation identified by @p generation finishes.
     *  @note On @c caller_inclusive_k pools, first executes the calling thread's slice.
     *
     *  Idempotent, returning immediately for already-joined or stale generations.
     */
    void unsafe_join(generation_t generation) noexcept {
        assert(colocations_ && "Thread pools must be initialized before broadcasting");
        // ? Thread 0's forks finish inside their dispatch
        if (colocations_[0].called_on_thread_zero()) return;

        // Join the caller-hosting compute_domain first: on inclusive pools its slice runs here and
        // overlaps the remote sub-pools' completion instead of waiting behind them.
        colocations_[0].unsafe_join(generation);
        for (std::size_t i = 1; i < colocations_.size(); ++i) colocations_[i].unsafe_join(generation);
    }

    /** Whether the calling thread is worker 0 of a caller-exclusive pool, whose forks finish inside
     *  the dispatch enclosing its slice; an inclusive pool's slot 0 is its caller. */
    bool called_on_thread_zero() const noexcept { return colocations_ && colocations_[0].called_on_thread_zero(); }

    /** Blocks the calling thread until the currently broadcasted task finishes. */
    void unsafe_join() noexcept {
        assert(colocations_ && "Thread pools must be initialized before broadcasting");
        // ? Thread 0's forks finish inside their dispatch, and a remote sub-pool's recorded
        // generation is the one enclosing its slice
        if (colocations_[0].called_on_thread_zero()) return;

        // Wait for everyone to finish, starting from the caller-hosting compute_domain
        colocations_[0].unsafe_join();
        for (std::size_t i = 1; i < colocations_.size(); ++i) colocations_[i].unsafe_join();
    }

#pragma endregion Advanced

#pragma region ComputeDomains Compatibility

    /** Number of compute domains this pool spans - one pinned sub-pool each. */
    index_t compute_domains_count() const noexcept { return colocations_.size(); }

    /**
     *  @brief Returns the number of threads in one NUMA-specific local @p compute_domain.
     *  @return 0 if the thread-pool is not initialized, 1 if only the main thread is used.
     *  @note This API is @b not synchronized and doesn't check for out-of-bounds access.
     */
    thread_index_t threads_count(index_t compute_domain) const noexcept {
        assert(colocations_ && "Local pools must be initialized");
        assert(compute_domain < colocations_.size() && "Local pool index out of bounds");
        return colocations_[compute_domain].threads_count();
    }

    /**
     *  @brief Converts a @p global_thread_index to a local thread index within a @p compute_domain.
     *  @return 0 if the thread-pool is not initialized, 1 if only the main thread is used.
     *  @note This API is @b not synchronized and doesn't check for out-of-bounds access.
     */
    thread_index_t thread_local_index(thread_index_t global_thread_index, index_t compute_domain) const noexcept {
        assert(colocations_ && "Local pools must be initialized");
        assert(compute_domain < colocations_.size() && "Local pool index out of bounds");
        return global_thread_index - colocations_[compute_domain].first_thread();
    }

    /** Returns the compute domain index owning @p global_thread_index, or the count if none. */
    index_t thread_compute_domain(thread_index_t global_thread_index) const noexcept {
        index_t compute_domain_index = 0;
        for (; compute_domain_index < colocations_.size(); ++compute_domain_index) {
            colocated_pool_t const &colocation = colocations_[compute_domain_index];
            if (global_thread_index < colocation.first_thread()) continue;
            if (global_thread_index < colocation.first_thread() + colocation.threads_count())
                return compute_domain_index;
        }
        return compute_domain_index; // ? Not found
    }

    /** One sub-pool's topology-wide compute-domain index. Equals @p colocation_index under a
     *  whole-machine spawn and diverges under @c spawn_near_memory_domain, which compacts the array
     *  to one node's local domains, so callbacks get the index @c compute_domain_at takes. */
    index_t compute_domain_index_of(index_t const colocation_index) const noexcept {
        return colocation_index < colocations_.size() ? colocations_[colocation_index].compute_domain_index()
                                                      : colocation_index;
    }

#pragma endregion ComputeDomains Compatibility

  private:
    /**
     *  @brief An allocator that places bytes on @p memory_domain_id, where the kernel allows.
     *  @note On a machine without NUMA memory the node is meaningless and the argument is dropped.
     */
    static allocator_t allocator_for_node(memory_domain_id_t const memory_domain_id) noexcept {
        return allocator_t {memory_domain_id};
    }

    /**
     *  @brief Spawns one sub-pool per compute domain that @p admits, each taking threads in
     *      proportion to its cores, so a four-core cluster never holds as many workers as a
     *      sixteen-thread domain at the same pool size.
     *  @return @c invalid_argument_k when @p threads is zero or no admitted domain has a core.
     *
     *  Shares are cut at integer prefix boundaries over the admitted cores, and a domain whose
     *  share rounds to zero gets no sub-pool. Sub-pools sit at compacted colocation indices but
     *  carry their topology-wide domain index, so a worker's reported compute domain means the same
     *  under every spawn. The topology is borrowed for this call alone, as each sub-pool copies the
     *  slice of it that it needs.
     */
    template <typename admits_type_>
    status_t spawn_over_domains_(                                                        //
        machine_topology_t const &topology, thread_index_t const threads,                //
        caller_exclusivity_t const exclusivity, pin_granularity_t const pin_granularity, //
        memory_domain_id_t const home_memory_domain_id, admits_type_ const &admits) noexcept {

        if (threads == 0) return status_t::invalid_argument_k; // ! Can't have zero threads
        if (threads_count_ != 0) return status_t::already_spawned_k;

        index_t const machine_domains_count = static_cast<index_t>(topology.compute_domains_count());
        auto const domain_at = [&](index_t const domain_index) noexcept -> compute_domain_t const & {
            return topology.compute_domain_at(static_cast<compute_domain_index_t>(domain_index));
        };
        std::size_t admitted_cores = 0;
        for (index_t domain_index = 0; domain_index < machine_domains_count; ++domain_index)
            if (admits(domain_at(domain_index))) admitted_cores += domain_at(domain_index).core_ids.size();
        if (admitted_cores == 0) return status_t::invalid_argument_k;
        auto const threads_before = [&](std::size_t const cores_before) noexcept {
            return static_cast<thread_index_t>(threads * cores_before / admitted_cores);
        };

        // The array is sized to the domains whose share is non-zero; the first of them hosts it.
        index_t colocations_count = 0;
        for (index_t domain_index = 0, cores_before = 0; domain_index < machine_domains_count; ++domain_index) {
            if (!admits(domain_at(domain_index))) continue;
            std::size_t const cores_after = cores_before + domain_at(domain_index).core_ids.size();
            colocations_count += threads_before(cores_after) != threads_before(cores_before);
            cores_before = cores_after;
        }

        colocations_t colocations(allocator_for_node(home_memory_domain_id));
        if (status_t const grew = colocations.resize(colocations_count); failed(grew)) return grew;
        for (index_t colocation_index = 0; colocation_index < colocations_count; ++colocation_index)
            colocations[colocation_index].rename(name_);

        auto reset_on_failure = [&]() noexcept {
            for (index_t colocation_index = 0; colocation_index < colocations_count; ++colocation_index)
                colocations[colocation_index].terminate(); // ? A no-op on the pools not yet spawned
        };

        index_t const compute_levels = static_cast<index_t>(topology.compute_levels_count());
        index_t colocation_index = 0;
        for (index_t domain_index = 0, cores_before = 0; domain_index < machine_domains_count; ++domain_index) {
            compute_domain_t const &domain = domain_at(domain_index);
            if (!admits(domain)) continue;
            thread_index_t const first_thread = threads_before(cores_before);
            cores_before += domain.core_ids.size();
            thread_index_t const domain_threads = threads_before(cores_before) - first_thread;
            if (!domain_threads) continue; // ? A small pool's share of a small domain
            // ? Only the first sub-pool may take the caller; a sub-pool's refusal propagates as is
            caller_exclusivity_t const local_exclusivity = colocation_index == 0 ? exclusivity : caller_exclusive_k;
            if (status_t const spawned =
                    colocations[colocation_index].spawn_(domain, domain_threads, local_exclusivity, pin_granularity,
                                                         first_thread, domain_index, compute_levels);
                failed(spawned)) {
                reset_on_failure();
                return spawned;
            }
            ++colocation_index;
        }

        colocations_ = std::move(colocations);
        threads_count_ = threads;
        exclusivity_ = exclusivity;
        return status_t::success_k;
    }

  private:
    /** Runs a slice of the fork in flight on the first sub-pool; on thread 0 it then ends the holds
     *  of the others, last to first, so a claimer winning the first finds the rest free. */
    template <typename fork_type_>
    static void call_as_lambda_then_end_holds_(void *punned_pool, thread_in_domain_t at) noexcept {
        distributed_pool &pool = *static_cast<distributed_pool *>(punned_pool);
        (*static_cast<fork_type_ *>(pool.fork_state_))(at);
        if (at.thread != 0) return;
        for (std::size_t i = pool.colocations_.size(); --i != 0;) {
            pool.colocations_[i].wait_for_other_slices_();
            pool.colocations_[i].release_hold_();
        }
    }

    /** Thread 0 re-arms every sub-pool it holds for @p fork, runs its slice in place, and waits. */
    template <typename fork_type_>
    generation_t fork_from_thread_zero_(fork_type_ &fork) noexcept {
        for (std::size_t i = 0; i != colocations_.size(); ++i) colocations_[i].wait_for_other_slices_();
        if constexpr (is_dynamic_invoker<fork_type_>) fork.rewind();
        generation_t generation {};
        for (std::size_t i = colocations_.size(); i-- != 0;)
            generation = colocations_[i].rearm_held_(fork, colocations_[i].threads_count() + (i != 0 ? 1 : 0));
        fork(thread_in_domain_t {0, colocations_[0].compute_domain_index_});
        for (std::size_t i = 0; i != colocations_.size(); ++i) colocations_[i].wait_for_other_slices_();
        return generation;
    }
};

using colocated_pool_t = colocated_pool<>;
using distributed_pool_t = distributed_pool<>;

static_assert(an_unsafe_pool<flat_pool_t> && an_unsafe_pool<colocated_pool_t>,
              "The C ABI's non-blocking fork drives these pools through a split launch and join");
static_assert(a_pool<flat_pool_t> && a_pool<colocated_pool_t> && a_pool<distributed_pool_t>,
              "These thread pools must be fully compatible with the high-level APIs");

#pragma endregion Distributed Pool

#endif // FORKUNION_WITH_OS_THREADS

#pragma region Measured Memory Distances

/**
 *  @brief One recorded observation of a memory-fabric edge: what @p initiator's cores see when
 *      reaching memory resident on @p target.
 *
 *  The chase and the stream are separate experiments, so each record carries its own experiment's
 *  metric and 0 for the other; @c measured_fabric folds the log into per-metric envelopes.
 */
struct measured_edge_t {

    /** The compute domain whose cores issued the loads - the pool's pinning unit, never a memory
     *  domain: sibling domains on one controller still measure apart. */
    compute_domain_index_t initiator {};

    /** The memory domain whose DRAM answered the loads. */
    memory_domain_index_t target {};

    /** Dependent-load latency of a lone core, in nanoseconds; 0 if unobserved. */
    std::size_t nanoseconds {0};

    /** Saturated read bandwidth of all the initiator's cores at once, in MB/s; 0 if unobserved. */
    std::size_t megabytes_per_second {0};
};

/** One hop of the latency walk, padded to a cache line so consecutive slots never share one. */
struct alignas(default_alignment_k) chase_slot_t {

    /** Index of the slot the walk visits next; no initializer, as @c resize_uninitialized demands
     *  trivial construction and @c thread_chase_list_ writes every slot anyway. */
    std::uint32_t next_slot_index;
};

/**
 *  @brief Threads a single Sattolo cycle through @p slots - a linked list where each load's address
 *      depends on the one before it, defeating prefetch and paying true latency.
 *  @note Writing the links is also the first touch of every page, which is what places the list on
 *      the toucher's memory domain on every OS - no @c mbind, no @c libnuma, no ACPI.
 */
inline void thread_chase_list_(chase_slot_t *slots, std::size_t const count) noexcept {
    for (std::size_t i = 0; i != count; ++i) slots[i].next_slot_index = static_cast<std::uint32_t>(i);
    for (std::size_t i = count - 1; i != 0; --i) { // ? Sattolo: swap below self, never with self
        std::uint64_t const j = split_mix(i) % i;
        std::uint32_t const swapped = slots[i].next_slot_index;
        slots[i].next_slot_index = slots[j].next_slot_index;
        slots[j].next_slot_index = swapped;
    }
}

/**
 *  @brief Walks dependent loads through the list in @p segments timed stretches, returning the
 *      @b fastest stretch's nanoseconds per hop - the least-contended glimpse of the fabric.
 *  @note Each stretch continues where the last stopped, and the single Sattolo cycle revisits no
 *      slot until it closes, so every stretch walks lines no stretch has cached before.
 */
inline std::size_t chase_ns_per_hop_(chase_slot_t const *slots, std::size_t const hops,
                                     std::size_t const segments) noexcept {
    std::uint32_t position = 0;
    std::size_t best_nanoseconds = ~std::size_t(0);
    for (std::size_t segment = 0; segment != segments; ++segment) {
        auto const started = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i != hops; ++i) position = slots[position].next_slot_index;
        auto const elapsed = std::chrono::steady_clock::now() - started;
        std::size_t const nanoseconds =
            static_cast<std::size_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
        best_nanoseconds = min_of(best_nanoseconds, nanoseconds);
    }
    return best_nanoseconds / hops + (position == ~0u); // ? The data-dependent tail defeats elision
}

/** Runs @p work on the one pool worker with the given global @p thread index; the other workers
 *  pass through the broadcast untouched. A pool busy with another dispatch runs nothing. */
template <typename pool_type_, typename work_type_>
inline status_t run_on_worker_(pool_type_ &pool, std::size_t const thread, work_type_ &&work) noexcept {
    // ? A `thread_in_domain_t` converts to its global index, so it fits every pool's callback shape
    return dispatched_status(pool.for_threads([&](std::size_t const local_thread_index) noexcept {
        if (local_thread_index == thread) work();
    }));
}

/**
 *  @brief Bytes a chase list needs, within what the @p target domain itself can hold.
 *
 *  Deliberately @b not scaled by cache size: the Sattolo cycle revisits no slot within a lap, so no
 *  cache can shortcut the walk - while every extra page costs TLB reach and risks billing each hop
 *  for a memory-bound page walk. 128 MB fits three revisit-free million-hop stretches.
 */
inline std::size_t chase_list_bytes_(memory_domain_t const &target) noexcept {
    std::size_t bytes = std::size_t(128) << 20;
    if (target.volume_ram) bytes = min_of(bytes, target.volume_ram / 8);
    return bytes;
}

/** Fills @p words with @c split_mix draws - the first touch that places every page on the filling
 *  worker's memory domain, and data no reduction can constant-fold away. */
inline void fill_stream_words_(std::uint64_t *words, std::size_t const count) noexcept {
    for (std::size_t i = 0; i != count; ++i) words[i] = split_mix(i);
}

/** Sums @p count words - a plain reduction the compiler is free to vectorize, since saturating the
 *  controller is exactly what a bandwidth probe wants. */
inline std::uint64_t stream_words_(std::uint64_t const *words, std::size_t const count) noexcept {
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i != count; ++i) sum += words[i];
    return sum;
}

/** Bytes a stream needs to dwarf every cache - 8x the widest domain's L2s, floored at 128 MB for
 *  the L3 the harvest does not name - its repeats re-read the same buffer, and a cache-resident
 *  buffer would report the cache's bandwidth - and to run long past the fork-join overhead: at
 *  least 8 MB per worker reading it. */
inline std::size_t stream_bytes_(machine_topology_t const &topology, memory_domain_t const &target,
                                 std::size_t const widest_domain_threads) noexcept {
    std::uint64_t largest_cache = 0;
    for (std::size_t domain = 0; domain != topology.compute_domains_count(); ++domain) {
        compute_domain_t const &compute = topology.compute_domain_at(static_cast<compute_domain_index_t>(domain));
        largest_cache =
            max_of(largest_cache, static_cast<std::uint64_t>(compute.cache_bytes_per_core) * compute.core_ids.size());
    }
    // ? 64-bit math: giant L2s times 8 overflow a 32-bit `size_t` before the RAM clamp can bite
    std::uint64_t bytes = max_of(max_of(largest_cache * 8, std::uint64_t(128) << 20),
                                 static_cast<std::uint64_t>(widest_domain_threads) * (std::uint64_t(8) << 20));
    if (target.volume_ram) bytes = min_of(bytes, static_cast<std::uint64_t>(target.volume_ram) / 8);
    bytes = min_of(bytes, std::uint64_t {~std::size_t(0)} / 2);
    return static_cast<std::size_t>(bytes);
}

/** Marks a fabric position the pool has no worker on - cpuless, or beyond a partial spawn. */
inline constexpr std::size_t unreachable_position_k = ~static_cast<std::size_t>(0);

/** One pool worker per memory domain, for first-touching lists onto it - placement is a property of
 *  the touching thread's position, so any local domain's worker serves. */
template <typename pool_type_>
inline status_t touchers_per_position_(machine_topology_t const &topology, pool_type_ &pool,
                                       dynamic_array<std::size_t> &touchers) noexcept {
    // ? The C ABI lets callers pair a pool with a topology it never spawned from - refuse it
    if (pool.compute_domains_count() == 0 || pool.compute_domains_count() > topology.compute_domains_count())
        return status_t::config_mismatch_k;
    if (status_t const grew = touchers.resize(topology.memory_domains_count()); failed(grew)) return grew;
    for (std::size_t position = 0; position != touchers.size(); ++position) touchers[position] = unreachable_position_k;
    for (std::size_t domain = 0; domain != pool.compute_domains_count(); ++domain) {
        memory_domain_index_t const position =
            topology.compute_domain_at(static_cast<compute_domain_index_t>(pool.compute_domain_index_of(domain)))
                .memory_domain_index;
        if (position >= touchers.size()) return status_t::config_mismatch_k; // ? A foreign topology
        if (touchers[position] == unreachable_position_k) touchers[position] = pool.first_thread(domain);
    }
    return status_t::success_k;
}

/**
 *  @brief Measures the saturated read bandwidth from every initiator compute domain to one @p
 *      target memory domain, appending the observations to @p edges.
 *  @return The first failure to allocate the stream, dispatch on @p pool or record an edge.
 *
 *  One @p toucher-filled buffer serves every initiator: streams need no cold start, they evict
 *  themselves. Each initiator's workers read disjoint stripes inside one broadcast, wall-clocked
 *  fork to join - what a fork-join workload actually gets - best of three laps, the first doubling
 *  as warm-up. Worker checksums land in @p checksums and fold into a data-dependent tail.
 */
template <typename pool_type_, typename edges_array_type_>
inline status_t measure_bandwidth_edges_(machine_topology_t const &topology, pool_type_ &pool, std::size_t const target,
                                         std::size_t const toucher, dynamic_array<std::uint64_t> &checksums,
                                         edges_array_type_ &edges) noexcept {

    memory_domain_t const &target_domain = topology.memory_domain_at(static_cast<memory_domain_index_t>(target));
    std::size_t widest_domain_threads = 1;
    for (std::size_t domain = 0; domain != pool.compute_domains_count(); ++domain)
        widest_domain_threads = max_of(widest_domain_threads, static_cast<std::size_t>(pool.threads_count(domain)));

    std::size_t const words = max_of(
        stream_bytes_(topology, target_domain, widest_domain_threads) / sizeof(std::uint64_t), widest_domain_threads);
    dynamic_array<std::uint64_t> stream;
    if (status_t const grew = stream.resize_uninitialized(words); failed(grew)) return grew;
    if (status_t const filled =
            run_on_worker_(pool, toucher, [&]() noexcept { fill_stream_words_(stream.data(), words); });
        failed(filled))
        return filled;

    for (std::size_t initiator = 0; initiator != pool.compute_domains_count(); ++initiator) {
        std::size_t const first_thread = pool.first_thread(initiator);
        std::size_t const domain_threads = pool.threads_count(initiator);
        indexed_split<std::size_t> const stripes(words, domain_threads);

        std::uint64_t best_megabytes_per_second = 0;
        for (std::size_t repeat = 0; repeat != 3; ++repeat) {
            auto const started = std::chrono::steady_clock::now();
            status_t const streamed = dispatched_status(pool.for_threads([&](std::size_t const thread) noexcept {
                if (thread - first_thread >= domain_threads) return; // ? Another domain's worker sits out
                auto const stripe = stripes[thread - first_thread];
                checksums[thread] = stream_words_(stream.data() + stripe.first, stripe.count);
            }));
            if (failed(streamed)) return streamed;
            auto const elapsed = std::chrono::steady_clock::now() - started;
            std::uint64_t const nanoseconds = max_of(
                static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()),
                std::uint64_t(1));
            std::uint64_t folded = 0;
            for (std::size_t thread = 0; thread != domain_threads; ++thread) folded ^= checksums[first_thread + thread];
            std::uint64_t const megabytes_per_second =
                static_cast<std::uint64_t>(words) * sizeof(std::uint64_t) * 1000u / nanoseconds +
                (folded == 0x5Fu); // ? The data-dependent tail defeats elision
            best_megabytes_per_second = max_of(best_megabytes_per_second, megabytes_per_second);
        }

        // ? A bandwidth-only observation: the streaming experiment says nothing about latency
        measured_edge_t const edge {static_cast<compute_domain_index_t>(pool.compute_domain_index_of(initiator)),
                                    static_cast<memory_domain_index_t>(target), 0,
                                    static_cast<std::size_t>(best_megabytes_per_second)};
        if (status_t const added = edges.push_back(edge); failed(added)) return added;
    }
    return status_t::success_k;
}

/**
 *  @brief Derives dense memory-tier ordinals from an edge log, writing one rank per memory domain
 *      into @p levels and returning the number of distinct tiers, at least 1.
 *  @param[out] scratch Caller-provided workspace of <tt>4 * memory_domains_count</tt> entries.
 *
 *  A tier is a property of the medium, independent of any initiator: each target is keyed by the
 *  best bandwidth any initiator sustained to it, ties split by the best latency - a 3 TB/s HBM pool
 *  outranks DDR even at equal latency. Targets cluster greedily along the sorted keys: a new tier
 *  opens where bandwidth trails its tier's anchor by over 1.25x, or, within one bandwidth band,
 *  where latency trails by over 1.5x - each band above its probe's jitter under load, below every
 *  real gap. Unobserved targets share one tier past the slowest observed.
 */
inline std::size_t derive_memory_levels_(measured_edge_t const *edges, std::size_t const edges_count,
                                         std::size_t *levels, std::size_t const memory_domains_count,
                                         std::size_t *scratch) noexcept {
    for (std::size_t i = 0; i != memory_domains_count; ++i) levels[i] = 0;
    if (memory_domains_count == 0) return 1;

    // ? Four scratch regions: the two per-target envelope keys, the sort order, the tier buckets
    std::size_t *const bandwidths = scratch;
    std::size_t *const latencies = scratch + memory_domains_count;
    std::size_t *const order = scratch + memory_domains_count * 2;
    std::size_t *const buckets = scratch + memory_domains_count * 3;

    for (std::size_t i = 0; i != memory_domains_count; ++i) bandwidths[i] = 0, latencies[i] = 0, order[i] = i;
    for (std::size_t i = 0; i != edges_count; ++i) {
        measured_edge_t const &edge = edges[i];
        if (edge.target >= memory_domains_count) continue;
        if (edge.megabytes_per_second > bandwidths[edge.target]) bandwidths[edge.target] = edge.megabytes_per_second;
        if (edge.nanoseconds && (latencies[edge.target] == 0 || edge.nanoseconds < latencies[edge.target]))
            latencies[edge.target] = edge.nanoseconds;
    }

    bool any_observed = false;
    for (std::size_t i = 0; i != memory_domains_count && !any_observed; ++i)
        any_observed = bandwidths[i] != 0 || latencies[i] != 0;
    if (!any_observed) return 1; // ? Nothing probed yet - a single tier covers every domain

    bubble_sort(std::span(order, memory_domains_count),
                [bandwidths, latencies](std::size_t const &a, std::size_t const &b) noexcept {
                    if (bandwidths[a] != bandwidths[b]) return bandwidths[a] > bandwidths[b];
                    std::size_t const latency_a = latencies[a] ? latencies[a] : ~std::size_t(0);
                    std::size_t const latency_b = latencies[b] ? latencies[b] : ~std::size_t(0);
                    return latency_a < latency_b; // ? Unobserved metrics sort as worst
                });

    std::size_t anchor_bandwidth = bandwidths[order[0]];
    std::size_t anchor_latency = latencies[order[0]];
    std::size_t bucket = 0;
    for (std::size_t i = 0; i != memory_domains_count; ++i) {
        std::size_t const bandwidth = bandwidths[order[i]];
        std::size_t const latency = latencies[order[i]];
        if (bandwidth == 0 && latency == 0) { // ? The unobserved tail shares one tier past the slowest
            for (; i != memory_domains_count; ++i) buckets[order[i]] = bucket + 1;
            break;
        }
        bool const bandwidth_fell = anchor_bandwidth * 4 > bandwidth * 5;
        bool const latency_grew = anchor_latency != 0 && latency * 2 > anchor_latency * 3;
        if (bandwidth_fell || latency_grew) bucket += 1, anchor_bandwidth = bandwidth, anchor_latency = latency;
        if (anchor_latency == 0) anchor_latency = latency; // ? A latency-less opener adopts its tier's first
        buckets[order[i]] = bucket;
    }

    return dense_rank(
        memory_domains_count, [buckets](std::size_t index) noexcept { return buckets[index]; },
        [levels](std::size_t index, std::size_t rank) noexcept { levels[index] = rank; });
}

/**
 *  @brief The measured memory fabric - what this process @b observed, as opposed to the structure
 *      the OS @b declared in @c machine_topology.
 *
 *  Two query families: edge queries @b (initiator,target) describe one interconnect link; medium
 *  queries @b (target) describe the memory pool itself, independent of any initiator.
 *
 *  Completes the @c harvest pipeline: a @c machine_topology is harvested first and stays immutable,
 *  a pool spawns on it, and the fabric then harvests through that pool's workers, snapshotting what
 *  it needs so the topology may be freed after. @c harvest is the only mutator and replaces the
 *  whole snapshot; before it, every query answers 0 and @c memory_levels_count answers 1.
 */
template <typename allocator_type_ = std::allocator<char>>
class measured_fabric {

  public:
    using allocator_t = allocator_type_;
    using edges_allocator_t = typename std::allocator_traits<allocator_t>::template rebind_alloc<measured_edge_t>;
    using indices_allocator_t = typename std::allocator_traits<allocator_t>::template rebind_alloc<std::size_t>;

  private:
    /** Allocator the derivation scratch rebinds from; the arrays rebind their own. */
    [[no_unique_address]] allocator_t allocator_ {};

    /** The observation log: sparse, only walked edges exist, each metric enveloped on query. */
    dynamic_array<measured_edge_t, edges_allocator_t> edges_;

    /** Each compute domain's @c local_memory_of, cached so @c memory_distance needs no topology. */
    dynamic_array<std::size_t, indices_allocator_t> local_memory_;

    /** Derived memory-tier ordinal per memory domain, 0 = fastest. */
    dynamic_array<std::size_t, indices_allocator_t> memory_levels_;

    /** Number of distinct derived tiers, at least 1. */
    std::size_t memory_levels_count_ {1};

    /** Snapshot of the topology's compute domain count; 0 marks an unharvested fabric. */
    std::size_t compute_domains_count_ {0};

    /** Snapshot of the topology's memory domain count; 0 marks an unharvested fabric. */
    std::size_t memory_domains_count_ {0};

  public:
    constexpr measured_fabric() noexcept = default;

    measured_fabric(measured_fabric &&o) noexcept
        : allocator_(std::move(o.allocator_)), edges_(std::move(o.edges_)), local_memory_(std::move(o.local_memory_)),
          memory_levels_(std::move(o.memory_levels_)), memory_levels_count_(std::exchange(o.memory_levels_count_, 1)),
          compute_domains_count_(std::exchange(o.compute_domains_count_, 0)),
          memory_domains_count_(std::exchange(o.memory_domains_count_, 0)) {}

    measured_fabric &operator=(measured_fabric &&other) noexcept {
        if (this != &other) {
            allocator_ = std::move(other.allocator_);
            edges_ = std::move(other.edges_);
            local_memory_ = std::move(other.local_memory_);
            memory_levels_ = std::move(other.memory_levels_);
            memory_levels_count_ = std::exchange(other.memory_levels_count_, 1);
            compute_domains_count_ = std::exchange(other.compute_domains_count_, 0);
            memory_domains_count_ = std::exchange(other.memory_domains_count_, 0);
        }
        return *this;
    }

    measured_fabric(measured_fabric const &) = delete;
    measured_fabric &operator=(measured_fabric const &) = delete;

    ~measured_fabric() noexcept { reset(); }

    void reset() noexcept {
        edges_.reset();
        local_memory_.reset();
        memory_levels_.reset();
        memory_levels_count_ = 1;
        compute_domains_count_ = memory_domains_count_ = 0;
    }

    /** Snapshot of the topology's compute domain count at harvest time; 0 before any harvest. */
    std::size_t compute_domains_count() const noexcept { return compute_domains_count_; }

    /** Snapshot of the topology's memory domain count at harvest time; 0 before any harvest. */
    std::size_t memory_domains_count() const noexcept { return memory_domains_count_; }

    /**
     *  @brief Best dependent-load latency per edge, in nanoseconds; 0 if unwalked or out of range.
     *  @note The minimum across recordings, since interference only ever adds nanoseconds.
     */
    std::size_t memory_latency(compute_domain_index_t const initiator,
                               memory_domain_index_t const target) const noexcept {
        if (initiator >= compute_domains_count_ || target >= memory_domains_count_) return 0;
        std::size_t best = 0;
        for (std::size_t i = 0; i != edges_.size(); ++i) {
            measured_edge_t const &edge = edges_[i];
            if (edge.initiator != initiator || edge.target != target || edge.nanoseconds == 0) continue;
            if (best == 0 || edge.nanoseconds < best) best = edge.nanoseconds;
        }
        return best;
    }

    /**
     *  @brief Best saturated read bandwidth per edge, in MB/s; 0 if unwalked or out of range.
     *  @note The maximum across recordings, since interference only ever subtracts megabytes.
     */
    std::size_t memory_bandwidth(compute_domain_index_t const initiator,
                                 memory_domain_index_t const target) const noexcept {
        if (initiator >= compute_domains_count_ || target >= memory_domains_count_) return 0;
        std::size_t best = 0;
        for (std::size_t i = 0; i != edges_.size(); ++i) {
            measured_edge_t const &edge = edges_[i];
            if (edge.initiator == initiator && edge.target == target && edge.megabytes_per_second > best)
                best = edge.megabytes_per_second;
        }
        return best;
    }

    /**
     *  @brief Relative access distance on an edge, 10 = local per SLIT; 0 if out of range.
     *
     *  The measured latency ratio to the initiator's local domain, times 10, rounded half-up and
     *  clamped to at least 10, so the local domain always carries the row's minimum. Unwalked edges
     *  fall back to 10-local / 20-remote; unclamped nanoseconds live in @c memory_latency.
     */
    std::size_t memory_distance(compute_domain_index_t const initiator,
                                memory_domain_index_t const target) const noexcept {
        if (initiator >= compute_domains_count_ || target >= memory_domains_count_) return 0;
        std::size_t const local = local_memory_[initiator];
        std::size_t const to_target = memory_latency(initiator, target);
        std::size_t const to_local = memory_latency(initiator, static_cast<memory_domain_index_t>(local));
        if (to_target == 0 || to_local == 0) return local == target ? 10u : 20u;
        return max_of((10 * to_target + to_local / 2) / to_local, std::size_t(10));
    }

    /**
     *  @brief The pool's derived speed class, 0 = fastest; keyed by the best bandwidth any
     *      initiator sustains to it, ties split by the best latency. 0 if out of range.
     *  @note Tier boundaries are measurement-derived and can shift between harvests.
     */
    std::size_t memory_level_in(memory_domain_index_t const memory_domain_index) const noexcept {
        if (memory_domain_index >= memory_domains_count_) return 0;
        return memory_levels_[memory_domain_index];
    }

    /** Number of distinct derived memory tiers, at least 1. */
    std::size_t memory_levels_count() const noexcept { return memory_levels_count_; }

    /** Number of recorded observations; each carries one experiment's metrics for one edge. */
    std::size_t edges_count() const noexcept { return edges_.size(); }

    /** The observation at @p index, in [0, <tt>edges_count()</tt>). */
    measured_edge_t const &edge_at(std::size_t const index) const noexcept {
        assert(index < edges_.size() && "Edge index is out of bounds");
        return edges_[index];
    }

    /**
     *  @brief Harvests every reachable edge and the tiers derived from them through @p pool's
     *      workers, replacing any previous snapshot. The @p topology is only read.
     *  @note Not thread-safe: dispatches on the pool and rebuilds this fabric, so call it between
     *      task batches and do not query concurrently. Expect seconds of runtime on large fabrics.
     *
     *  Targets are the memory domains some worker can first-touch; @b cpuless domains, like CXL
     *  expanders, stay unwalked, since portable first-touch cannot place pages there.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The pool cannot place pages on every domain it would walk, as a
     *    terminated pool or an unpinned one on a machine of several domains cannot.
     *  - @c contended_k The pool is running another dispatch.
     */
    template <typename pool_type_>
    status_t harvest(machine_topology_t const &topology, pool_type_ &pool) noexcept {
        reset();
        status_t const measured = harvest_(topology, pool);
        if (succeeded(measured)) return measured;
        reset(); // ? Bulk construction: a failed harvest leaves no partial matrix behind
        return measured;
    }

  private:
    template <typename pool_type_>
    status_t harvest_(machine_topology_t const &topology, pool_type_ &pool) noexcept {

        // Unpinned threads place pages randomly; only a distributed pool walks several domains.
        if (pool.threads_count() == 0) return status_t::config_mismatch_k;
        if constexpr (pool_type_::kind_k != pool_kind_t::distributed_k)
            if (topology.compute_domains_count() != 1 || topology.memory_domains_count() != 1)
                return status_t::config_mismatch_k;

        // Snapshot the coordinate system, so the topology can be freed once this call returns.
        std::size_t const compute_domains = topology.compute_domains_count();
        std::size_t const memory_domains = topology.memory_domains_count();
        if (status_t const grew = local_memory_.resize(compute_domains); failed(grew)) return grew;
        for (std::size_t domain = 0; domain != compute_domains; ++domain)
            local_memory_[domain] = topology.local_memory_of(static_cast<compute_domain_index_t>(domain));
        if (status_t const grew = memory_levels_.resize(memory_domains); failed(grew)) return grew;
        compute_domains_count_ = compute_domains;
        memory_domains_count_ = memory_domains;

        dynamic_array<std::size_t> touchers;
        if (status_t const mapped = touchers_per_position_(topology, pool, touchers); failed(mapped)) return mapped;

        // A scratch the toucher streams through after each fill, flushing the freshly written list
        // out of its own caches; generous, but never past what a tight cgroup can spare.
        std::size_t evictor_bytes = std::size_t(256) << 20;
        if (volume_ram()) evictor_bytes = min_of(evictor_bytes, volume_ram() / 8);
        dynamic_array<chase_slot_t> evictor;
        if (status_t const grew = evictor.resize(max_of(evictor_bytes / sizeof(chase_slot_t), std::size_t(1)));
            failed(grew))
            return grew;

        for (std::size_t target = 0; target != touchers.size(); ++target) {
            if (touchers[target] == unreachable_position_k) continue; // ? Nothing nearby can first-touch it

            // Sattolo's single cycle never revisits a slot before the walk closes, so three timed
            // stretches fit revisit-free as long as together they stay within one lap of the cycle.
            std::size_t const segments = 3;
            memory_domain_t const &target_domain =
                topology.memory_domain_at(static_cast<memory_domain_index_t>(target));
            std::size_t const slots = max_of(chase_list_bytes_(target_domain) / sizeof(chase_slot_t), segments);
            std::size_t const hops =
                min_of(slots / segments, std::size_t(1) << 20); // ? At least 1, as slots >= segments

            // Every compute domain chases separately: sibling domains on one memory controller
            // still differ - efficiency cores trail performance cores to the very same DRAM.
            for (std::size_t initiator = 0; initiator != pool.compute_domains_count(); ++initiator) {

                // Every edge gets a fresh list, first-touched by the target's worker - that write
                // is the whole portable placement story - then evicted, since a chase must start
                // cold or the previous walker's cached copies re-route it through the directory.
                dynamic_array<chase_slot_t> list;
                if (status_t const grew = list.resize_uninitialized(slots); failed(grew)) return grew;
                std::size_t drained = 0; // ! Escapes the broadcast and feeds the tail below, or the drain elides
                status_t const placed = run_on_worker_(pool, touchers[target], [&]() noexcept {
                    thread_chase_list_(list.data(), slots);
                    std::size_t sum = 0;
                    for (std::size_t i = 0; i != evictor.size(); ++i) sum += evictor[i].next_slot_index;
                    drained = sum;
                });
                if (failed(placed)) return placed;

                std::size_t nanoseconds = 0;
                status_t const chased = run_on_worker_(pool, pool.first_thread(initiator), [&]() noexcept {
                    nanoseconds = chase_ns_per_hop_(list.data(), hops, segments);
                });
                if (failed(chased)) return chased;
                nanoseconds += drained == ~std::size_t(0); // ? The data-dependent tail defeats elision
                // ? A latency-only observation: the lone-core chase says nothing about bandwidth
                measured_edge_t const edge {
                    static_cast<compute_domain_index_t>(pool.compute_domain_index_of(initiator)),
                    static_cast<memory_domain_index_t>(target), nanoseconds, 0};
                if (status_t const added = edges_.push_back(edge); failed(added)) return added;
            }
        }

        evictor.reset(); // ? Streams evict themselves, so the scratch would only crowd them out

        dynamic_array<std::uint64_t> checksums;
        if (status_t const grew = checksums.resize(pool.threads_count()); failed(grew)) return grew;
        for (std::size_t target = 0; target != touchers.size(); ++target) {
            if (touchers[target] == unreachable_position_k) continue; // ? Nothing nearby can first-touch it
            if (status_t const measured =
                    measure_bandwidth_edges_(topology, pool, target, touchers[target], checksums, edges_);
                failed(measured))
                return measured;
        }

        // The tiers need both metrics - bandwidth ranks the medium, latency splits ties.
        dynamic_array<std::size_t, indices_allocator_t> scratch {indices_allocator_t {allocator_}};
        if (status_t const grew = scratch.resize(memory_domains * 4); failed(grew)) return grew;
        memory_levels_count_ =
            derive_memory_levels_(edges_.data(), edges_.size(), memory_levels_.data(), memory_domains, scratch.data());
        return status_t::success_k;
    }
};

using measured_fabric_t = measured_fabric<>;

#pragma endregion Measured Memory Distances

} // namespace forkunion
} // namespace ashvardanian
