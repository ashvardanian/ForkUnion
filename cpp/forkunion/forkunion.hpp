/**
 *  @file cpp/forkunion/forkunion.hpp
 *  @author Ash Vardanian
 *  @date November 24, 2026
 *  @brief The C++ SDK over the @c fu_* C ABI: RAII owners of a harvested topology, @c topology_t,
 *      and of a compiled pool, @c pool_t.
 *
 *  Links as @c forkunion::cpp, which brings the compiled library along. The header-only pools stay
 *  behind <tt>\<forkunion.hpp\></tt>; this header takes only their vocabulary: the statuses, the caller
 *  exclusivity and the callback concepts, so code on either kind reads alike.
 *
 *  @code{.cpp}
 *  #include <forkunion/forkunion.hpp> // `fu::topology_t`, `fu::pool_t`
 *
 *  namespace fu = ashvardanian::forkunion;
 *  fu::topology_t topology;
 *  if (fu::failed(topology.harvest())) return;
 *  std::size_t const threads = fu::default_threads_count(topology.logical_cores_count());
 *  fu::pool_t pool;
 *  if (fu::failed(pool.spawn(topology, threads, fu::caller_inclusive_k))) return;
 *  auto const tally = [&](std::size_t row, std::size_t thread) noexcept { sums[thread] += row; };
 *  if (fu::failed(pool.for_n(rows, tally))) return; // ! Busy with another dispatch
 *  @endcode
 */
#pragma once

#include <cstddef> // `std::size_t`

#include <memory>      // `std::addressof`
#include <type_traits> // `std::remove_reference_t`
#include <utility>     // `std::exchange`, `std::swap`

#include "forkunion/forkunion.h" // `fu_topology_t`, `fu_pool_t` and their verbs
#include "forkunion/types.hpp"   // `status_t`, `caller_exclusivity_t`, the callback concepts

namespace ashvardanian {
namespace forkunion {

/** One logical core in this many is left to the kernel, interrupts and the caller's other
 *  threads when a caller names no thread count, so they run without preempting a worker
 *  mid-dispatch. A policy the engines spawning on ForkUnion share, not a measurement. */
inline constexpr std::size_t idle_cores_denominator_k = 8;

/**
 *  @brief Workers a pool spawns over @p cores when its caller names none.
 *  @param[in] cores Logical cores the pool may span, as @c fu_logical_cores_count reports them.
 *  @return All but one core in @c idle_cores_denominator_k, and at least one. The idle share
 *      already covers a caller-exclusive spawner's own core on machines of eight cores or more,
 *      and holding one more back would cost small machines a quarter to half of their workers.
 */
[[nodiscard]] constexpr std::size_t default_threads_count(std::size_t cores) noexcept {
    std::size_t const kept = cores - cores / idle_cores_denominator_k;
    return kept ? kept : 1;
}

/**
 *  @brief Owns a topology of the @c fu_* C ABI: the machine's cores, compute and memory domains.
 *
 *  An empty owner, default-constructed or moved-from, holds nothing until @c harvest fills it, and
 *  answers 0 for every count and -1 for every memory domain. Pools read a topology only while they
 *  spawn, so it may be dropped as soon as the last spawn returns.
 */
class topology_t {
  public:
    constexpr topology_t() noexcept = default;

    topology_t(topology_t &&other) noexcept : topology_(std::exchange(other.topology_, nullptr)) {}

    topology_t &operator=(topology_t &&other) noexcept {
        std::swap(topology_, other.topology_);
        return *this;
    }

    topology_t(topology_t const &) = delete;
    topology_t &operator=(topology_t const &) = delete;

    ~topology_t() noexcept { fu_topology_delete(topology_); }

    /**
     *  @brief Harvests the topology of the machine the process runs on.
     *  @return The status of @c fu_topology_new; after a failure, this owner keeps whichever
     *      topology it held before the call.
     */
    status_t harvest() noexcept {
        topology_t harvested;
        if (fu_status_t const status = fu_topology_new(&harvested.topology_); status != fu_success_k)
            return static_cast<status_t>(status);
        std::swap(topology_, harvested.topology_);
        return status_t::success_k;
    }

    /** Memory domains the process may allocate on: 1 on a uniform machine, 0 when empty. */
    [[nodiscard]] std::size_t memory_domains_count() const noexcept {
        std::size_t count = 0;
        return fu_memory_domains_count(topology_, &count) == fu_success_k ? count : 0;
    }

    /** The OS id of memory domain @p index, which the allocators take, or -1 past the last one. */
    [[nodiscard]] fu_memory_domain_id_t memory_domain(std::size_t index) const noexcept {
        fu_memory_domain_id_t identifier = -1;
        return fu_memory_domain_id_at_index(topology_, index, &identifier) == fu_success_k ? identifier : -1;
    }

    /** Compute domains, the clusters of same-class cores a pool spreads its threads over. */
    [[nodiscard]] std::size_t compute_domains_count() const noexcept {
        std::size_t count = 0;
        return fu_compute_domains_count(topology_, &count) == fu_success_k ? count : 0;
    }

    /** The OS id of the memory domain nearest @p compute_domain, or -1 past the last one. */
    [[nodiscard]] fu_memory_domain_id_t memory_domain_near(std::size_t compute_domain) const noexcept {
        std::size_t index = 0;
        if (fu_local_memory_of(topology_, compute_domain, &index) != fu_success_k) return -1;
        return memory_domain(index);
    }

    /** Logical cores of @p compute_domain, or 0 past the last one. */
    [[nodiscard]] std::size_t cores_in(std::size_t compute_domain) const noexcept {
        std::size_t cores = 0;
        return fu_logical_cores_count_in(topology_, compute_domain, &cores) == fu_success_k ? cores : 0;
    }

    /** Logical cores the process may run on, hyper-threads and every core class included. */
    [[nodiscard]] std::size_t logical_cores_count() const noexcept {
        std::size_t cores = 0;
        return fu_logical_cores_count(topology_, &cores) == fu_success_k ? cores : 0;
    }

    /** The OS id of the memory domain nearest the PCI function at @p bus_id, spelled
     *  @c domain:bus:device.function, or -1 off Linux, for no such device, or for one the kernel
     *  ties to no memory domain. Needs no harvested topology. */
    [[nodiscard]] static fu_memory_domain_id_t memory_domain_of_pci(char const *bus_id) noexcept {
        fu_memory_domain_id_t identifier = -1;
        return fu_memory_domain_id_of_pci(bus_id, &identifier) == fu_success_k ? identifier : -1;
    }

    /** The topology for the @c fu_* verbs this owner does not wrap, or NULL when empty. */
    [[nodiscard]] fu_topology_t get() const noexcept { return topology_; }

  private:
    /** The harvested topology, owned and deleted here, or NULL before @c harvest. */
    fu_topology_t topology_ = nullptr;
};

/**
 *  @brief Owns a pool of the @c fu_* C ABI; an empty one runs every dispatch on the calling thread.
 *
 *  An empty owner, default-constructed or moved-from, is a valid serial executor: @c for_n,
 *  @c for_n_dynamic and @c for_threads run on the caller as thread 0 of compute domain 0, the
 *  generation of @c unsafe_for_threads is 1, and @c unsafe_join and @c sleep have nothing to wait
 *  for. Dispatch is not @c const, as on @c flat_pool, because it claims the pool.
 */
class pool_t {
  public:
    /** Where a @c for_threads callback runs, named as every pool names it. */
    using thread_in_domain_t = forkunion::thread_in_domain_t;

    constexpr pool_t() noexcept = default;

    /** Acquires @p taken, which this owner deletes, reading its exclusivity once. */
    explicit pool_t(fu_pool_t taken) noexcept : pool_(taken) {
        fu_caller_exclusivity_t exclusivity = fu_caller_inclusive_k;
        if (taken && fu_pool_caller_exclusivity(taken, &exclusivity) == fu_success_k)
            exclusivity_ = static_cast<caller_exclusivity_t>(exclusivity);
    }

    pool_t(pool_t &&other) noexcept
        : pool_(std::exchange(other.pool_, nullptr)),
          exclusivity_(std::exchange(other.exclusivity_, caller_inclusive_k)) {}

    pool_t &operator=(pool_t &&other) noexcept {
        std::swap(pool_, other.pool_);
        std::swap(exclusivity_, other.exclusivity_);
        return *this;
    }

    pool_t(pool_t const &) = delete;
    pool_t &operator=(pool_t const &) = delete;

    ~pool_t() noexcept {
        if (pool_) fu_pool_delete(pool_); // ? An empty owner makes no call into the library
    }

    /**
     *  @brief Creates a pool and spawns @p threads workers across the whole machine.
     *  @param[in] topology Machine topology from @c fu_topology_new; read only during this call.
     *  @param[in] threads Worker count, at least one; an inclusive pool counts the caller as one.
     *  @param[in] exclusivity Whether the calling thread also runs a slice of every dispatch.
     *  @param[in] allowed Allow-mask of @c fu_capabilities_t the pool may use.
     *  @param[in] name The pool's thread name, or NULL for the default.
     *  @return The status of @c fu_pool_new or @c fu_pool_spawn; after a failure, this owner keeps
     *      whichever pool it held before the call.
     *
     *  A build without OS threads, like WebAssembly's per @c fu_comptime_capabilities, spawns
     *  nothing: one thread or fewer leaves this owner empty, to run every dispatch on the caller,
     *  and succeeds, while more answer @c status_t::unsupported_k.
     */
    status_t spawn(fu_topology_t topology, std::size_t threads, caller_exclusivity_t exclusivity,
                   fu_capabilities_t allowed = fu_capabilities_all_k, char const *name = nullptr) noexcept {
        if (!(fu_comptime_capabilities() & fu_capability_os_threads_k)) return spawn_on_the_caller_(threads);
        pool_t created;
        if (fu_status_t const status = fu_pool_new(name, allowed, &created.pool_); status != fu_success_k)
            return static_cast<status_t>(status);
        fu_caller_exclusivity_t const spawned = static_cast<fu_caller_exclusivity_t>(exclusivity);
        if (fu_status_t const status = fu_pool_spawn(topology, created.pool_, threads, spawned); status != fu_success_k)
            return static_cast<status_t>(status);
        std::swap(pool_, created.pool_);
        exclusivity_ = exclusivity;
        return status_t::success_k;
    }

    /** Spawns over an owned @p topology, as the @c fu_topology_t overload does. */
    status_t spawn(topology_t const &topology, std::size_t threads, caller_exclusivity_t exclusivity,
                   fu_capabilities_t allowed = fu_capabilities_all_k, char const *name = nullptr) noexcept {
        return spawn(topology.get(), threads, exclusivity, allowed, name);
    }

    /**
     *  @brief Creates a pool and spawns @p threads workers near one memory domain.
     *  @param[in] topology Machine topology from @c fu_topology_new; read only during this call.
     *  @param[in] memory_domain The OS id of the memory domain whose local compute domains run.
     *  @param[in] threads Worker count, at least one, split across the local compute domains.
     *  @param[in] exclusivity Whether the calling thread also runs a slice of every dispatch.
     *  @param[in] allowed Allow-mask of @c fu_capabilities_t the pool may use.
     *  @param[in] name The pool's thread name, or NULL for the default.
     *  @return The status of @c fu_pool_new or @c fu_pool_spawn_near_memory_domain; after a
     *      failure, this owner keeps whichever pool it held before the call.
     *
     *  A build without OS threads, like WebAssembly's per @c fu_comptime_capabilities, spawns
     *  nothing: one thread or fewer leaves this owner empty, to run every dispatch on the caller,
     *  and succeeds, while more answer @c status_t::unsupported_k.
     */
    status_t spawn_near(fu_topology_t topology, fu_memory_domain_id_t memory_domain, std::size_t threads,
                        caller_exclusivity_t exclusivity, fu_capabilities_t allowed = fu_capabilities_all_k,
                        char const *name = nullptr) noexcept {
        if (!(fu_comptime_capabilities() & fu_capability_os_threads_k)) return spawn_on_the_caller_(threads);
        pool_t created;
        if (fu_status_t const status = fu_pool_new(name, allowed, &created.pool_); status != fu_success_k)
            return static_cast<status_t>(status);
        fu_caller_exclusivity_t const spawned = static_cast<fu_caller_exclusivity_t>(exclusivity);
        if (fu_status_t const status =
                fu_pool_spawn_near_memory_domain(topology, created.pool_, memory_domain, threads, spawned);
            status != fu_success_k)
            return static_cast<status_t>(status);
        std::swap(pool_, created.pool_);
        exclusivity_ = exclusivity;
        return status_t::success_k;
    }

    /** The @c fu_topology_t overload of @c spawn_near, over an owned @p topology. */
    status_t spawn_near(topology_t const &topology, fu_memory_domain_id_t memory_domain, std::size_t threads,
                        caller_exclusivity_t exclusivity, fu_capabilities_t allowed = fu_capabilities_all_k,
                        char const *name = nullptr) noexcept {
        return spawn_near(topology.get(), memory_domain, threads, exclusivity, allowed, name);
    }

    /** Runs @p fork on @p n similar-cost tasks, split evenly, and blocks until all finish. */
    template <a_task_callback fork_type_>
    status_t for_n(std::size_t n, fork_type_ &&fork) noexcept {
        if (!pool_) return run_tasks_serially_(n, fork);
        return static_cast<status_t>(fu_pool_for_n(pool_, n, &run_task_<fork_type_>, context_of_(fork)));
    }

    /** Runs @p fork for each of @p n uneven-cost tasks, each thread claiming the next one as it
     *  finishes one, and blocks until all finish. */
    template <a_task_callback fork_type_>
    status_t for_n_dynamic(std::size_t n, fork_type_ &&fork) noexcept {
        if (!pool_) return run_tasks_serially_(n, fork);
        return static_cast<status_t>(fu_pool_for_n_dynamic(pool_, n, &run_task_<fork_type_>, context_of_(fork)));
    }

    /** Runs @p fork once per thread, blocking until all return; an empty pool runs it once. */
    template <a_thread_callback fork_type_>
    status_t for_threads(fork_type_ &&fork) noexcept {
        if (!pool_) {
            fork(thread_in_domain_t {0, 0});
            return status_t::success_k;
        }
        return static_cast<status_t>(fu_pool_for_threads(pool_, &run_thread_<fork_type_>, context_of_(fork)));
    }

    /**
     *  @brief Dispatches @p fork on every thread without blocking, for @c unsafe_join to wait on.
     *  @param[in] fork The C callback each thread runs.
     *  @param[in] context The pointer every call of @p fork receives.
     *  @param[out] generation Receives the token: 1 on an empty pool, whose caller ran @p fork.
     *  @note On thread 0 of an exclusive pool the fork ends before this returns, so its join
     *      returns at once; any other thread's slice is refused while a split dispatch holds it.
     */
    status_t unsafe_for_threads(fu_for_threads_t fork, fu_lambda_context_t context,
                                fu_generation_t &generation) noexcept {
        if (!pool_) {
            fork(context, 0, 0);
            generation = 1; // ! Zero means refused, and tokens are odd
            return status_t::success_k;
        }
        return static_cast<status_t>(fu_pool_unsafe_for_threads(pool_, fork, context, &generation));
    }

    /**
     *  @brief Waits for @p generation to complete, running the caller's slice on an inclusive pool.
     *  @param[in] generation The dispatch's token. An exclusive pool reads none, so its callers may
     *      pass zero, while an inclusive pool joins nothing on zero and stays held.
     *  @note Exactly one thread joins each split dispatch.
     */
    void unsafe_join(fu_generation_t generation) noexcept {
        if (pool_) fu_pool_unsafe_join(pool_, generation);
    }

    /** Blocks idle workers in the kernel for up to @p micros, or until the next dispatch for 0. */
    void sleep(std::size_t micros = 0) noexcept {
        if (pool_) fu_pool_sleep(pool_, micros);
    }

    /** Threads every dispatch runs on: 1 when empty, 0 for a held pool that never spawned. */
    [[nodiscard]] std::size_t threads_count() const noexcept {
        if (!pool_) return 1;
        std::size_t threads = 0;
        return fu_pool_threads_count(pool_, &threads) == fu_success_k ? threads : 0;
    }

    /** Whether the spawner runs a slice of each dispatch; an empty pool's caller runs them all. */
    [[nodiscard]] caller_exclusivity_t caller_exclusivity() const noexcept { return exclusivity_; }

    /** The pool for the @c fu_* verbs this owner does not wrap, or NULL when empty. */
    [[nodiscard]] fu_pool_t get() const noexcept { return pool_; }

  private:
    /** The pool owned and deleted here, or NULL to run every dispatch on the calling thread. */
    fu_pool_t pool_ = nullptr;

    /** The exclusivity @c pool_ spawned with, kept because callers ask on every split dispatch and
     *  a pool's exclusivity never changes once spawned; inclusive while empty. */
    caller_exclusivity_t exclusivity_ = caller_inclusive_k;

    /** The address of @p fork as the C ABI's opaque context. */
    template <typename fork_type_>
    static fu_lambda_context_t context_of_(fork_type_ &fork) noexcept {
        return const_cast<std::remove_const_t<fork_type_> *>(std::addressof(fork));
    }

    /** A task of @p fork_type_ as the C pool runs it, its context addressing the fork. */
    template <typename fork_type_>
    static void run_task_(fu_lambda_context_t context, std::size_t task, std::size_t thread,
                          std::size_t compute_domain) noexcept {
        (*static_cast<std::remove_reference_t<fork_type_> *>(context))(task,
                                                                       thread_in_domain_t {thread, compute_domain});
    }

    /** A thread's slice of @p fork_type_ as the C pool runs it, its context addressing the fork. */
    template <typename fork_type_>
    static void run_thread_(fu_lambda_context_t context, std::size_t thread, std::size_t compute_domain) noexcept {
        (*static_cast<std::remove_reference_t<fork_type_> *>(context))(thread_in_domain_t {thread, compute_domain});
    }

    /** A spawn in a build without OS threads: empties this owner for one thread or fewer, and
     *  refuses more, keeping whichever pool it held. */
    status_t spawn_on_the_caller_(std::size_t threads) noexcept {
        if (threads > 1) return status_t::unsupported_k;
        pool_t emptied;
        std::swap(pool_, emptied.pool_);
        std::swap(exclusivity_, emptied.exclusivity_);
        return status_t::success_k;
    }

    /** Runs @p n tasks of @p fork in order on the caller, as thread 0 of compute domain 0. */
    template <typename fork_type_>
    static status_t run_tasks_serially_(std::size_t n, fork_type_ &fork) noexcept {
        for (std::size_t task = 0; task != n; ++task) fork(task, thread_in_domain_t {0, 0});
        return status_t::success_k;
    }
};

} // namespace forkunion
} // namespace ashvardanian
