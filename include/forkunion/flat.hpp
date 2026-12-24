/**
 *  @file include/forkunion/flat.hpp
 *  @author Ash Vardanian
 *  @date May 2, 2025
 *  @brief The portable @c flat_pool, built on @c std::thread.
 *  @note Included by <tt>\<forkunion.hpp\></tt>; not meant to be included on its own.
 */
#pragma once
#include "forkunion/types.hpp"
#include "forkunion/topology.hpp"   // `destructive_interference_bytes` - the stride `spawn` pads cells by
#include "forkunion/allocators.hpp" // `portable_aligned_allocator`
#include "forkunion/atomics.hpp"    // `standard_atomic_ref`
#include "forkunion/locks.hpp"      // `spin_mutex`, the lock `make_mutex` hands out

namespace ashvardanian {
namespace forkunion {

/**
 *  @brief Minimalistic STL-based non-resizable thread-pool for simultaneous blocking tasks.
 *
 *  This thread-pool @b can't:
 *  - dynamically @b resize: all threads must be stopped and re-initialized to grow/shrink.
 *  - @b re-enter: a dispatch from inside its own fork, or beside another caller's, is refused.
 *  - @b copy/move: the threads depend on the address of the parent structure.
 *  - handle @b exceptions: you must @c try-catch them yourself and return @c void.
 *  - @b stop early: assuming the user can do it better, knowing the task granularity.
 *  - @b overflow: as all APIs are aggressively tested with smaller index types.
 *
 *  This allows this thread-pool to be extremely lightweight and fast, @b without heap allocations
 *  and no expensive abstractions. It only uses @c std::thread and @c std::atomic, but avoids
 *  @c std::function, @c std::future, @c std::promise, @c std::condition_variable, that bring
 *  unnecessary overhead.
 *
 *  @see https://ashvardanian.com/posts/beyond-openmp-in-cpp-rust/#four-horsemen-of-performance
 *
 *  Repeated operations are performed with a @b "weak" memory model, to leverage in-hardware support
 *  for atomic fence-less operations on Arm and IBM Power architectures. Most atomic counters use
 *  the "acquire-release" model, and some going further to "relaxed" model.
 *
 *  @see https://en.cppreference.com/w/cpp/atomic/memory_order#Release-Acquire_ordering
 *  @see https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2020/p2055r0.pdf
 *
 *  A minimal example, similar to <tt>\#pragma omp parallel</tt> in OpenMP:
 *
 *  @code{.cpp}
 *  #include <cstdio>         // `std::printf`
 *  #include <cstdlib>        // `EXIT_FAILURE`, `EXIT_SUCCESS`
 *  #include <forkunion.hpp>  // `flat_pool_t`
 *
 *  namespace fu = ashvardanian::forkunion;
 *  int main() {
 *      fu::flat_pool_t pool; // ? Alias to `fu::flat_pool<>` template
 *      if (fu::failed(pool.spawn(fu::allowed_cores_count()))) return EXIT_FAILURE;
 *      fu::status_t const dispatched = fu::dispatched_status(pool.for_threads(
 *          [](std::size_t i) noexcept { std::printf("Hi from thread %zu\n", i); }));
 *      return fu::succeeded(dispatched) ? EXIT_SUCCESS : EXIT_FAILURE;
 *  }
 *  @endcode
 *
 *  Unlike OpenMP, however, separate thread-pools can be created isolating work and resources.
 *  This is handy when some logic has to be split between "performance" & "efficiency" cores,
 *  between different NUMA nodes, between GUI and background tasks, etc. It may look like this:
 *
 *  @code{.cpp}
 *  #include <cstdio>         // `std::printf`
 *  #include <cstdlib>        // `EXIT_FAILURE`, `EXIT_SUCCESS`
 *  #include <forkunion.hpp>  // `flat_pool_t`
 *
 *  namespace fu = ashvardanian::forkunion;
 *  int main() {
 *      fu::flat_pool_t first_pool, second_pool;
 *      if (fu::failed(first_pool.spawn(2)) || fu::failed(second_pool.spawn(2, fu::caller_exclusive_k)))
 *          return EXIT_FAILURE;
 *      auto broadcast = second_pool.for_threads([](std::size_t i) noexcept { poll_ssd(i); });
 *      fu::status_t const dispatched = fu::dispatched_status(
 *          first_pool.for_threads([](std::size_t i) noexcept { poll_nic(i); }));
 *      broadcast.join(); // ! Wait for the second pool to finish
 *      if (fu::failed(dispatched) || fu::failed(fu::dispatched_status(broadcast))) return EXIT_FAILURE;
 *      return EXIT_SUCCESS;
 *  }
 *  @endcode
 *
 *  @section pool_concurrency_model Concurrency Model
 *
 *  Three roles interact with a pool:
 *  - the @b dispatcher - the one thread whose dispatch the pool admitted: it dispatches, polls, and
 *    joins, while any other dispatch, nested or concurrent, is refused with the zero token; that
 *    @c spawn and @c terminate overlap no dispatch is contractual and not enforced;
 *  - the @b contributors - threads executing one slice each per generation: all workers, plus the
 *    calling thread itself on @c caller_inclusive_k pools, whose slice runs inside @c unsafe_join;
 *  - the @b pollers - any threads calling @c is_complete, which is a read-only probe.
 *
 *  All synchronization is built from three cache-line-aligned atomics and no mutexes: one
 *  compare-and-swap per dispatch, one @c fetch_sub per contributor, and plain loads and stores:
 *  - @c epoch_ - the generation clock: @b odd while a fork is in flight, @b even when idle; stepped
 *    once by the dispatcher on dispatch and once by the last contributor on completion, so every
 *    generation advances it by exactly two, each step a store by the clock's only writer;
 *  - @c threads_to_sync_ - the countdown identifying the @b last contributor - the only thread
 *    allowed to make the completion step; zero exactly when no contributor runs, so a dispatch
 *    claims the pool by exchanging it from zero;
 *  - @c mood_ - the lifecycle switch between spinning, sleeping, and exiting workers.
 *
 *  Four synchronization edges keep the non-atomic fork state safe:
 *  1. @b claim: the dispatcher exchanges the countdown from zero with an acquire, so the fork state
 *     it writes next follows every read of the previous one, then waits out the previous completion
 *     step, so a dispatch never races it and generation tokens are always odd;
 *  2. @b publish: the dispatcher releases the dispatch step; contributors acquire it and see the
 *     fork state and the countdown;
 *  3. @b completion @b chain: every contributor decrements the countdown with @c acq_rel, chaining
 *     each contributor's writes into the last one;
 *  4. @b completion @b edge: the last contributor releases the completion step, so any
 *     acquire-load observing it sees @b all contributors' results - @c is_complete included.
 *
 *  On @c caller_inclusive_k pools the calling thread owes a slice that only runs inside
 *  @c unsafe_join, so @c is_complete stays @c false until then: the poll-then-join pattern is
 *  reserved for @c caller_exclusive_k pools.
 *
 *  @tparam allocator_type_ The type of the allocator to be used for the thread pool.
 *  @tparam micro_yield_type_ The type of the yield function to be used for busy-waiting.
 *  @tparam atomic_ref_template_ The reference every synchronizing word is accessed through;
 *      @c wasm_wait_t needs @c wasm_atomic_ref, whose releasing writes notify, or its 32- and
 *      64-bit waits end only on their timeout.
 *  @tparam cache_hints_type_ The cache-line demote/promote policy for the dynamic claim cursors.
 *  @tparam index_type_ Use @c std::size_t, but or a smaller type for debugging.
 *  @tparam alignment_ The alignment of the thread pool. Defaults to @c default_alignment_k.
 */
template <                                                                //
    typename allocator_type_ = portable_aligned_allocator<std::thread>,   //
    typename micro_yield_type_ = standard_yield_t,                        //
    template <typename> class atomic_ref_template_ = standard_atomic_ref, //
    typename cache_hints_type_ = standard_cache_hints_t,                  //
    typename index_type_ = std::size_t,                                   //
    std::size_t alignment_ = default_alignment_k                          //
    >
class flat_pool {

  public:
    /** Allocator the pool rebinds to its worker cells - the pool's one allocation. */
    using allocator_t = allocator_type_;

    /** Functor spinning threads while they wait on an atomic. */
    using micro_yield_t = micro_yield_type_;

    /** Reference reading and writing the words the pool synchronizes through. */
    template <typename value_type_>
    using atomic_ref = atomic_ref_template_<value_type_>;

    /** Functor demoting and promoting individual cache lines. */
    using cache_hints_t = cache_hints_type_;

    /** Tags this pool as the domain-agnostic shape. */
    static constexpr pool_kind_t kind_k = pool_kind_t::flat_k;

    /** Alignment isolating the pool's atomics onto their own cache lines. */
    static constexpr std::size_t alignment_k = alignment_;

    /** Unsigned counter width; narrow it below @c std::size_t only to debug wrap-around. */
    using index_t = index_type_;
    static_assert(std::unsigned_integral<index_t>,
                  "Counters wrap around their width, which only unsigned arithmetic defines");

    /**
     *  @brief Number of previous API calls, in [0, UINT_MAX).
     *  @note At the @c fu8_t and @c fu16_t debug widths a worker stalled across exactly <tt>2^bits</tt>
     *      epochs would alias its @c last_epoch - astronomically unlikely at @c size_t.
     */
    using epoch_index_t = index_t;

    /** Token returned from @c unsafe_for_threads; always odd, or zero for a refused dispatch. */
    using generation_t = epoch_index_t;

    /** Core index, or thread ID, in [0, threads_count). */
    using thread_index_t = index_t;

    /** Dense index in [0, compute_domains_count). */
    using compute_domain_index_t = index_t;

    /** Half-open range of tasks handed to one thread. */
    using indexed_split_t = indexed_split<index_t>;

    /** One thread paired with the compute domain it runs on. */
    using thread_in_domain_t = thread_in_domain<index_t>;

    /** One private cursor per thread. */
    using claim_t = dynamic_claim<index_t>;

    /**
     *  @brief Everything the pool keeps @b per @b thread, on a cache line of its own.
     *
     *  The claim cursor must not share a line with anything, or the dynamic scheduler reintroduces
     *  the very coherence traffic that giving each thread a private cursor exists to remove. Rather
     *  than allocate a second array beside @c std::thread, both live in one padded cell, so the
     *  pool still performs exactly one allocation - in @c spawn, never on a dispatch path.
     *
     *  Cells are indexed by @b thread @b index, so on inclusive pools cell 0 belongs to the caller
     *  and holds no @c std::thread, costing a cell but giving @c claim and @c worker one index.
     *
     *  @note Separation comes from the buffer's @b stride, not from an @c alignas on this type. A
     *      @c std::allocator only promises @c __STDCPP_DEFAULT_NEW_ALIGNMENT__, so over-aligning
     *      the cell would placement-new it into storage that cannot satisfy the request.
     */
    struct worker_cell_t {

        /** This thread's private @ref dynamic_claim cursor for @c for_n_dynamic. */
        claim_t claim {};

        /** The worker thread; default-constructed, and left so for the caller's own cell. */
        std::thread worker {};
    };

    /** The pool's allocator rebound to the padded per-thread cells. */
    using worker_cell_allocator_t = typename std::allocator_traits<allocator_t>::template rebind_alloc<worker_cell_t>;

    /** The pool's single buffer: one worker cell per @c alignment_k stride. */
    using worker_cells_t = dynamic_padded_array<worker_cell_t, worker_cell_allocator_t>;

    /** Pointer to the on-stack fork lambda. */
    using punned_fork_context_t = void *;

    /** Wraps the lambda's <tt>operator()</tt>. */
    using trampoline_t = void (*)(punned_fork_context_t, thread_index_t);

    static_assert(is_wait_functor<micro_yield_t, epoch_index_t, thread_index_t>::value,
                  "Yield must be callable as `yield(watched_atomic, observed_value, thread_index)`");
    static_assert(is_cache_hints_functor<cache_hints_t>::value,
                  "Cache hints must be callable as `hints(address, demote_line_k)`, `(address, promote_line_k)` " //
                  "and `(address, prefetch_line_k)`");

  private:
    /* Thread-pool-specific variables: */

    /** Allocator backing the pool's single worker-cells allocation. */
    [[no_unique_address]] allocator_t allocator_ {};

    /** One padded cell per thread: its @c std::thread and its claim cursor. */
    worker_cells_t workers_ {};

    /** Total threads in the pool, including the caller on inclusive pools. */
    thread_index_t threads_count_ {0};

    /** Whether the caller thread is counted as one of the contributors. */
    caller_exclusivity_t exclusivity_ {caller_inclusive_k};

    /** The longest a worker stays blocked at @c sleep_k before re-checking, or 0 for no limit. */
    std::size_t wake_up_periodicity_micros_ {0};

    /** Lifecycle switch between spinning at @c grind_k, parking at @c nap_k or @c sleep_k, and
     *  exiting at @c die_k. Workers park on this word: a store wakes a monitor, while a kernel wait
     *  also needs @c os_wake_all_on_word. */
    alignas(alignment_k) mood_t mood_ {mood_t::grind_k};

    /* Task-specific variables: */

    /** Type-erased pointer to the caller's on-stack fork lambda. */
    punned_fork_context_t fork_state_ {nullptr};

    /** Invokes the punned fork lambda for a given thread index. */
    trampoline_t fork_trampoline_ {nullptr};

    /** Countdown of contributors still running; the one reaching zero signals completion. */
    alignas(alignment_k) thread_index_t threads_to_sync_ {0};

    /** Generation clock: odd while a fork is in flight, even when idle. */
    alignas(alignment_k) epoch_index_t epoch_ {0};

    /** The generation of the dispatch in flight, stored by its claimer before the epoch that
     *  publishes it, so a token stays exact while forks from thread 0 step the epoch past it. */
    generation_t dispatched_generation_ {0};

  public:
    flat_pool(flat_pool &&) = delete;
    flat_pool(flat_pool const &) = delete;
    flat_pool &operator=(flat_pool &&) = delete;
    flat_pool &operator=(flat_pool const &) = delete;

    flat_pool(allocator_t const &alloc = {}) noexcept : allocator_(alloc) {}
    ~flat_pool() noexcept { terminate(); }

    /**
     *  @brief Estimates the amount of memory managed by this pool handle and internal structures.
     *  @note This API is @b not synchronized.
     */
    std::size_t memory_usage() const noexcept { return sizeof(flat_pool) + workers_.size() * workers_.stride(); }

    /** Checks if the thread-pool's core synchronization points are lock-free. */
    bool is_lock_free() const noexcept {
        return std::atomic_ref<mood_t>::is_always_lock_free && std::atomic_ref<thread_index_t>::is_always_lock_free;
    }

    /**
     *  @brief Returns the memory domain this thread-pool is pinned to.
     *  @return -1, since this pool is not memory-domain-aware.
     */
    constexpr memory_domain_id_t memory_domain_id() const noexcept { return memory_domain_id_t {-1}; }

    /**
     *  @brief Returns the first thread index in the thread-pool.
     *  @return 0, since this pool is not built for compute-domain or distributed topologies.
     */
    constexpr thread_index_t first_thread() const noexcept { return 0; }

    /** Exposes a thread's private claim cursor. Use with caution. */
    claim_t &unsafe_dynamic_claim_ref(thread_index_t const thread) noexcept { return workers_[thread].claim; }

#pragma region Core API

    /**
     *  @brief Returns the number of threads in the thread-pool, including the main thread.
     *  @return The thread count: 0 if uninitialized, 1 if only the main thread is used.
     *  @note This API is @b not synchronized.
     */
    thread_index_t threads_count() const noexcept { return threads_count_; }

    /**
     *  @brief Reports if the current calling thread will be used for broadcasts.
     *  @note This API is @b not synchronized.
     */
    caller_exclusivity_t caller_exclusivity() const noexcept { return exclusivity_; }

    /**
     *  @brief Creates a thread-pool with the given number of threads.
     *  @param[in] threads The number of threads to be used.
     *  @param[in] exclusivity Should we count the calling thread as one of the threads?
     *  @note This is the de-facto @b constructor - you only call it again after @c terminate.
     *
     *  @par Statuses:
     *  - @c invalid_argument_k Zero @p threads.
     *  - @c already_spawned_k The pool still holds workers.
     *  - @c unsupported_k A caller-exclusive or multi-thread pool without OS threads.
     */
    status_t spawn(                   //
        thread_index_t const threads, //
        caller_exclusivity_t const exclusivity = caller_inclusive_k) noexcept {

        if (threads == 0) return status_t::invalid_argument_k; // ! Can't have zero threads
        if (threads_count_ != 0) return status_t::already_spawned_k;

        // ! Without OS threads the caller is the only thread
        if constexpr (!FORKUNION_WITH_OS_THREADS)
            if (threads > 1 || exclusivity == caller_exclusive_k) return status_t::unsupported_k;

        bool const use_caller_thread = exclusivity == caller_inclusive_k;

        // Allocate the thread pool: one padded cell per thread, holding its worker and its cursor.
        // This is the pool's only allocation, and `for_n_dynamic` performs none of its own. The
        // stride is what keeps two threads' cursors off a shared cache line, and it is a runtime
        // argument - so the width the machine reports wins over the compiled guess, which stands in
        // only where no platform source names a line. Both widths are powers of two, so a cell
        // rounded up to one both fits its slot and lands on its own alignment.
        std::size_t const measured = destructive_interference_bytes();
        std::size_t const stride = max_of(measured ? measured : alignment_k, round_up_to_pow2(sizeof(worker_cell_t)));
        worker_cells_t cells {worker_cell_allocator_t {allocator_}, stride};
        if (status_t const grew = cells.resize(threads); failed(grew)) return grew;

        // Before we start the threads, make sure we set some of the shared state variables that
        // will be used in the `worker_loop_` function.
        workers_ = std::move(cells);
        threads_count_ = threads;
        exclusivity_ = exclusivity;
        atomic_ref<mood_t>(mood_).store(mood_t::grind_k, std::memory_order_release);
        auto reset_on_failure = [&]() noexcept {
            workers_ = {}; // ? Cells are default-constructed, so no `std::thread` is joinable here
            threads_count_ = 0;
        };

        // Initializing the thread pool can fail for all kinds of reasons, that the `std::thread`
        // documentation describes as "implementation-defined".
        // https://en.cppreference.com/w/cpp/thread/thread/thread
        thread_index_t const worker_threads = threads - use_caller_thread;
        auto spawn_worker = [&](thread_index_t i) noexcept -> bool {
            thread_index_t const i_with_caller = i + use_caller_thread;
#if FORKUNION_ALLOW_UNSAFE
            try {
                workers_[i_with_caller].worker = std::thread([this, i_with_caller] { worker_loop_(i_with_caller); });
                return true;
            }
            catch (...) {
                return false;
            }
#else
            workers_[i_with_caller].worker = std::thread([this, i_with_caller] { worker_loop_(i_with_caller); });
            return true;
#endif
        };

        for (thread_index_t i = 0; i < worker_threads; ++i) {
            if (spawn_worker(i)) continue;

            // ! Failed to spawn a thread, roll back everything
            signal_die_();
            for (thread_index_t j = 0; j < i; ++j) workers_[j + use_caller_thread].worker.join();
            reset_on_failure();
            return status_t::thread_refused_k;
        }

        return status_t::success_k;
    }

    /**
     *  @brief Executes a @p fork function in parallel on all threads.
     *  @param[in] fork The callback object, receiving the thread index as an argument.
     *  @return @c broadcast_join synchronization point that waits in the destructor.
     *  @note Even in the @c caller_exclusive_k mode, can be called from just one thread!
     *  @sa For advanced resource management, consider @c unsafe_for_threads and @c unsafe_join.
     */
    template <a_thread_callback<index_t> fork_type_>
    broadcast_join<flat_pool, fork_type_> for_threads(fork_type_ &&fork) noexcept {
        return {*this, std::forward<fork_type_>(fork)};
    }

#pragma endregion Core API

#pragma region Control Flow

    /**
     *  @brief Stops all threads and deallocates the thread-pool after the last call finishes.
     *  @note Can be called from @b any thread, after the last dispatch was joined.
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
        if (threads_count_ == 0) return; // ? Uninitialized

        caller_exclusivity_t const exclusivity = caller_exclusivity();
        bool const use_caller_thread = exclusivity == caller_inclusive_k;
        // ! No tasks must be running, and the last dispatch must be joined
        assert(atomic_ref<thread_index_t>(threads_to_sync_).load(std::memory_order_seq_cst) == 0);
        assert((atomic_ref<epoch_index_t>(epoch_).load(std::memory_order_seq_cst) & 1u) == 0);

        // Notify all worker threads...
        signal_die_();

        // ... and wait for them to finish
        thread_index_t const worker_threads = threads_count_ - use_caller_thread;
        for (thread_index_t i = 0; i != worker_threads; ++i)
            workers_[i + use_caller_thread].worker.join(); // ? Wait for the thread to finish

        // Prepare for future spawns: a joined thread is not joinable, so destroying the cells here
        // runs `~thread` on quiescent objects rather than calling `std::terminate`.
        threads_count_ = 0;
        exclusivity_ = caller_inclusive_k;
        workers_ = {};
        reset_fork_();
        atomic_ref<mood_t>(mood_).store(mood_t::grind_k, std::memory_order_relaxed);
        atomic_ref<epoch_index_t>(epoch_).store(0, std::memory_order_relaxed);
    }

    /**
     *  @brief Parks "workers" on the waiter's monitor until the next dispatch or @c terminate.
     *  @note Callable only @b between tasks on a single thread; no synchronization runs.
     *  @sa sleep for long idle periods, where the kernel takes the core back.
     *
     *  Wakes without a syscall. Waiters with no monitor keep spinning on their hint.
     */
    void nap() noexcept {
        assert(atomic_ref<thread_index_t>(threads_to_sync_).load(std::memory_order_relaxed) == 0 &&
               "Pools change mood only between one thread's tasks, never beside a dispatch");
        mood_t const mood = atomic_ref<mood_t>(mood_).load(std::memory_order_relaxed);
        atomic_ref<mood_t>(mood_).store(mood_t::nap_k, std::memory_order_release);
        // ? Or the dispatch finds a nap and leaves the workers blocked
        if (mood == mood_t::sleep_k) os_wake_all_on_word(&mood_);
    }

    /**
     *  @brief Blocks "workers" in the kernel until the next dispatch or @c terminate.
     *  @param[in] wake_up_periodicity_micros Longest a worker stays blocked before re-checking,
     *      or 0 to leave the wake to the dispatch alone.
     *  @note Callable only @b between tasks on a single thread; no synchronization runs.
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

    /** Helper function to create a spin mutex with same yield characteristics. */
    static spin_mutex<micro_yield_t, alignment_k> make_mutex() noexcept { return {}; }

#pragma endregion Control Flow

#pragma region Indexed Task Scheduling

    /**
     *  @brief Distributes @p n similar-duration calls between threads in slices, not per index.
     *  @param[in] n The total length of the range to split between threads.
     *  @param[in] fork The callback, receiving a @b tasks_range_t and a @b thread_in_domain_t.
     */
    template <a_slice_callback<index_t> fork_type_ = dummy_lambda_t>
    broadcast_join<flat_pool, invoke_for_slices<fork_type_, index_t>> //
    for_slices(index_t const n, fork_type_ &&fork) noexcept {

        return {*this, {n, threads_count(), std::forward<fork_type_>(fork)}};
    }

    /**
     *  @brief Distributes @p n similar duration calls between threads.
     *  @param[in] n The number of times to call the @p fork.
     *  @param[in] fork The callback object, receiving a task index and a @b thread_in_domain_t.
     *
     *  Designed for a "balanced" workload where all threads do roughly equal work, and @p fork runs
     *  @p n times, with each thread receiving a slice of consecutive tasks.
     *
     *  @sa for_n_dynamic for a more dynamic workload.
     *  @sa for_slices if you prefer to receive workload slices over individual indices.
     */
    template <a_task_callback<index_t> fork_type_ = dummy_lambda_t>
    broadcast_join<flat_pool, invoke_for_n<fork_type_, index_t>> //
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
    broadcast_join<flat_pool, invoke_for_n_dynamic<flat_pool, fork_type_, index_t>> //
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
     *
     *  On a @c caller_exclusive_k pool, thread 0 may fork from inside its own slice. That fork
     *  waits for every other slice of the enclosing one, runs on all threads, and returns complete,
     *  so its join does nothing. A slice on any other thread still has its fork refused.
     */
    template <a_thread_callback<index_t> fork_type_>
    generation_t unsafe_for_threads(fork_type_ &fork) noexcept {

        thread_index_t const threads = threads_count();
        assert(threads != 0 && "Thread pool not initialized");
        // Thread 0 runs code only inside a slice, still holding its own unit of the countdown
        if (called_on_thread_zero()) return fork_from_thread_zero_(fork);

        // The countdown is zero exactly when no contributor runs, so claiming it from zero admits
        // one dispatch, and its acquire carries the last generation's odd epoch to the wait below.
        // Every contributor gets counted: all worker threads, plus the calling thread itself on
        // `caller_inclusive_k` pools, where its slice runs inside `unsafe_join`.
        thread_index_t idle = 0;
        if (!atomic_ref<thread_index_t>(threads_to_sync_)
                 .compare_exchange_strong(idle, threads, std::memory_order_acquire, std::memory_order_relaxed))
            return 0;
        if constexpr (is_dynamic_invoker<fork_type_>) fork.rewind(); // ? The cursors are ours only from here

        // Configure "fork" details: every contributor of the last generation counted down already
        fork_state_ = std::addressof(fork);
        fork_trampoline_ = &call_as_lambda_<fork_type_>;
        return publish_claimed_();
    }

    /**
     *  @brief Returns true if the generation identified by @p generation has completed.
     *  @note A @c true result synchronizes with all contributors: their writes are visible.
     *
     *  On @c caller_inclusive_k pools this only turns @c true once @c unsafe_join runs the caller's
     *  slice, so poll-then-join applies only to @c caller_exclusive_k pools. A fork from thread 0
     *  steps the epoch past its enclosing generation, which stays in flight until the epoch turns
     *  even, while a token of that fork reads complete at once.
     */
    bool is_complete(generation_t generation) const noexcept {
        return completed_at_(generation, atomic_ref<epoch_index_t const>(epoch_).load(std::memory_order_acquire));
    }

    /**
     *  @brief Blocks the calling thread until the generation identified by @p generation finishes.
     *  @note On @c caller_inclusive_k pools, first executes the calling thread's slice.
     *
     *  Idempotent, returning immediately for already-joined or stale generations, and for the
     *  forks of thread 0, which finish inside @c unsafe_for_threads.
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
        fork_trampoline_(fork_state_, static_cast<thread_index_t>(0));
        thread_index_t const before_decrement =
            atomic_ref<thread_index_t>(threads_to_sync_).fetch_sub(1, std::memory_order_acq_rel);
        assert(before_decrement > 0 && "The contributor count must include the caller");

        // The last contributor steps the epoch, as its only writer, to signal completion
        if (before_decrement == 1)
            atomic_ref<epoch_index_t>(epoch_).store(static_cast<epoch_index_t>(generation + 1),
                                                    std::memory_order_release);

        // Wait for the last contributor's completion step: only `epoch_` moves here, so a
        // monitored waiter arms the right line, and the completing store's release wakes it.
        while (atomic_ref<epoch_index_t>(epoch_).load(std::memory_order_acquire) == generation)
            micro_yield(&epoch_, generation, static_cast<thread_index_t>(0), wait_uncapped_k);
    }

    /** Whether the calling thread is worker 0 of a caller-exclusive pool, whose forks finish inside
     *  the dispatch enclosing its slice; an inclusive pool's slot 0 is its caller. */
    bool called_on_thread_zero() const noexcept {
        return caller_exclusivity() == caller_exclusive_k && threads_count_ != 0 &&
               workers_[0].worker.get_id() == std::this_thread::get_id();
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
     *  @brief Number of individual sub-pools with the same NUMA-locality and QoS.
     *  @return 1, as this pool spans a single compute domain.
     */
    constexpr index_t compute_domains_count() const noexcept { return 1; }

    /** The topology's compute domain behind our only one, so the identity. */
    constexpr index_t compute_domain_index_of(index_t compute_domain_index) const noexcept {
        return compute_domain_index;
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
    constexpr thread_index_t first_thread([[maybe_unused]] index_t compute_domain_index) const noexcept {
        assert(compute_domain_index == 0 && "Only one compute_domain is supported");
        return first_thread();
    }

    /**
     *  @brief Converts a @p global_thread_index to a local thread index within a @b compute_domain.
     *  @return Same value as @p global_thread_index, as we only support one compute_domain.
     */
    constexpr thread_index_t thread_local_index(thread_index_t global_thread_index,
                                                [[maybe_unused]] index_t compute_domain_index) const noexcept {
        assert(compute_domain_index == 0 && "Only one compute_domain is supported");
        return global_thread_index;
    }

#pragma endregion ComputeDomains Compatibility

  private:
    /** Publishes the claimed dispatch once the last generation's even epoch shows; the claim
     *  leaves this caller the epoch's only writer until its contributors count down. */
    generation_t publish_claimed_() noexcept {
        // The last contributor counts down to zero just before it steps the epoch to even
        micro_yield_t micro_yield;
        epoch_index_t previous_epoch;
        while ((previous_epoch = atomic_ref<epoch_index_t>(epoch_).load(std::memory_order_acquire)) & 1u)
            micro_yield(&epoch_, previous_epoch, static_cast<thread_index_t>(0), wait_uncapped_k);
        // Released, so a joiner or poller reading another generation here sees this one's results
        atomic_ref<generation_t>(dispatched_generation_)
            .store(static_cast<generation_t>(previous_epoch + 1), std::memory_order_release);
        return step_epoch_and_wake_(static_cast<epoch_index_t>(previous_epoch + 1));
    }

    /** Stores the odd @p generation, waking parked workers first. */
    generation_t step_epoch_and_wake_(epoch_index_t generation) noexcept {
        // We are most likely already "grinding"; parked workers wake on this store and then spin on
        // `epoch_`. Read first, so a grinding pool takes no extra store or syscall.
        mood_t const mood = atomic_ref<mood_t>(mood_).load(std::memory_order_relaxed);
        if (mood != mood_t::grind_k) atomic_ref<mood_t>(mood_).store(mood_t::grind_k, std::memory_order_release);
        if (mood == mood_t::sleep_k) os_wake_all_on_word(&mood_);
        // Last, and plain: on an exclusive pool the dispatch may finish, and the pool be freed,
        // right after it, so no notify may follow; WebAssembly waiters see it on their capped wait
        standard_atomic_ref<epoch_index_t>(epoch_).store(generation, std::memory_order_release);
        return static_cast<generation_t>(generation);
    }

    /** Whether @p generation ended by the time the pool showed @p epoch: nothing runs, or another
     *  dispatch does. A fork from thread 0 leaves the generation enclosing it recorded. */
    bool completed_at_(generation_t generation, epoch_index_t epoch) const noexcept {
        return (epoch & 1u) == 0 ||
               atomic_ref<generation_t const>(dispatched_generation_).load(std::memory_order_acquire) != generation;
    }

    /** Waits until only thread 0's own unit remains: every other slice of the fork has ended. */
    void wait_for_other_slices_() noexcept {
        micro_yield_t micro_yield;
        thread_index_t remaining;
        while ((remaining = atomic_ref<thread_index_t>(threads_to_sync_).load(std::memory_order_acquire)) != 1)
            micro_yield(&threads_to_sync_, remaining, static_cast<thread_index_t>(0), wait_uncapped_k);
    }

    /** Thread 0 re-arms its held pool for @p fork, runs its own slice, and waits for the rest. */
    template <typename fork_type_>
    generation_t fork_from_thread_zero_(fork_type_ &fork) noexcept {
        wait_for_other_slices_();
        if constexpr (is_dynamic_invoker<fork_type_>) fork.rewind();
        fork_state_ = std::addressof(fork);
        fork_trampoline_ = &call_as_lambda_<fork_type_>;
        // The count precedes the epoch's release, so a worker acquiring it counts a fresh value;
        // thread 0's unit stays counted for the enclosing fork, which it counts down when that ends
        atomic_ref<thread_index_t>(threads_to_sync_).store(threads_count(), std::memory_order_relaxed);
        epoch_index_t const epoch = atomic_ref<epoch_index_t>(epoch_).load(std::memory_order_relaxed);
        generation_t const generation = step_epoch_and_wake_(static_cast<epoch_index_t>(epoch + 2));
        call_as_lambda_<fork_type_>(fork_state_, static_cast<thread_index_t>(0));
        wait_for_other_slices_();
        return generation;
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
     *  @brief A trampoline function that is used to call the user-defined lambda.
     *  @param[in] punned_lambda_pointer The pointer to the user-defined lambda.
     *  @param[in] thread_index The thread whose slice of the broadcast this call runs.
     */
    template <typename fork_type_>
    static void call_as_lambda_(punned_fork_context_t punned_lambda_pointer, thread_index_t thread_index) noexcept {
        fork_type_ &lambda_object = *static_cast<fork_type_ *>(punned_lambda_pointer);
        lambda_object(thread_in_domain_t {thread_index, 0});
    }

    /**
     *  @brief The worker thread loop that is called by each of @c this->workers_.
     *  @param[in] thread_index The index of the thread that is executing this function.
     */
    void worker_loop_(thread_index_t const thread_index) noexcept {
        caller_exclusivity_t const exclusivity = caller_exclusivity();
        bool const use_caller_thread = exclusivity == caller_inclusive_k;
        if (use_caller_thread) assert(thread_index != 0 && "The zero index is for the main thread, not worker!");

        epoch_index_t last_epoch = 0;
        while (true) {
            // Wait for either: a new ticket or a stop flag
            epoch_index_t new_epoch;       // Will definitely be initialized in the loop
            mood_t mood = mood_t::grind_k; // May not be initialized in the loop
            micro_yield_t micro_yield;
            // This loop guards two lines, the epoch and the mood: a monitor arms only the hot one,
            // since a dispatch bumps `epoch_`, while the waiter's timeout bounds how late a rare
            // `mood_` change is caught.
            while ((new_epoch = atomic_ref<epoch_index_t>(epoch_).load(std::memory_order_acquire)) == last_epoch &&
                   (mood = atomic_ref<mood_t>(mood_).load(std::memory_order_acquire)) == mood_t::grind_k)
                micro_yield(&epoch_, last_epoch, thread_index);

            if (mood == mood_t::die_k) [[unlikely]]
                break;
            if (mood == mood_t::nap_k && new_epoch == last_epoch) [[unlikely]] {
                micro_yield(&mood_, mood, thread_index, wait_uncapped_k);
                continue;
            }
            if (mood == mood_t::sleep_k && new_epoch == last_epoch) [[unlikely]] {
                std::size_t const period =
                    atomic_ref<std::size_t>(wake_up_periodicity_micros_).load(std::memory_order_relaxed);
                os_wait_on_word(&mood_, mood, period);
                continue;
            }

            // Odd epochs are dispatches, even epochs are completions — skip even
            if (new_epoch & 1) {
                fork_trampoline_(fork_state_, thread_index);

                // ! The decrement must come after the task is executed. The `acq_rel` ordering
                // ! chains every contributor's writes into the last one, so the completion
                // ! step below publishes all of them at once.
                thread_index_t const before_decrement =
                    atomic_ref<thread_index_t>(threads_to_sync_).fetch_sub(1, std::memory_order_acq_rel);
                assert(before_decrement > 0 && "We can't be here if there are no worker threads");

                // The last contributor steps the epoch to even, as its only writer, and the next
                // claimer waits for that before writing one. Forks from thread 0 may have moved it
                // past the one picked up, so it steps the current one.
                if (before_decrement == 1) {
                    atomic_ref<epoch_index_t> const epoch(epoch_);
                    epoch.store(static_cast<epoch_index_t>(epoch.load(std::memory_order_relaxed) + 1),
                                std::memory_order_release);
                }
            }
            last_epoch = new_epoch;
        }
    }
};

using flat_pool_t = flat_pool<>;

#pragma region Concepts

/** Does nothing on every thread, the default fork for a @c broadcast_join needing only a join. */
struct broadcasted_noop_t {
    template <std::unsigned_integral index_type_>
    static void operator()(index_type_) noexcept {}
};

/** A pool the high-level APIs accept: it counts threads and broadcasts a fork however passed. */
template <typename pool_type_>
concept a_pool = requires(pool_type_ &pool, pool_type_ const &const_pool, broadcasted_noop_t &noop,
                          broadcasted_noop_t const &const_noop) {
    { const_pool.threads_count() } -> std::unsigned_integral;
    pool.for_threads(broadcasted_noop_t {});
    pool.for_threads(const_noop);
    pool.for_threads(noop);
};

/** A pool that also splits a broadcast into a launch and a join, keyed by a generation. */
template <typename pool_type_>
concept an_unsafe_pool = a_pool<pool_type_> && requires(pool_type_ &pool, broadcasted_noop_t &noop,
                                                        typename pool_type_::generation_t generation) {
    { pool.unsafe_for_threads(noop) } -> std::same_as<typename pool_type_::generation_t>;
    { pool.unsafe_join() } -> std::same_as<void>;
    { pool.unsafe_join(generation) } -> std::same_as<void>;
    { pool.is_complete(generation) } -> std::same_as<bool>;
};

#pragma endregion Concepts

} // namespace forkunion
} // namespace ashvardanian
