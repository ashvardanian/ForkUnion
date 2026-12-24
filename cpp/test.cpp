/**
 *  @file cpp/test.cpp
 *  @author Ash Vardanian
 *  @date November 26, 2026
 *  @brief The smoke test of the C++ SDK: @c fu::topology_t and @c fu::pool_t over the C ABI,
 *      from an empty pool on the caller to spawns near each memory domain and exclusive pools
 *      whose thread 0 forks, joins and hands its claim back.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cinttypes> // `PRIuLEAST32` - `std::source_location::line` is a `std::uint_least32_t`
#include <cmath>     // `std::llround`, `std::isfinite`
#include <cstddef>   // `std::size_t`
#include <cstdio>    // `std::printf`, `std::fprintf`
#include <cstdlib>   // `std::getenv`, `std::strtod`
#include <cstring>   // `std::strcmp`, `std::strncmp`

#include <algorithm>       // `std::find`
#include <atomic>          // `std::atomic` - the run's failed checks and the cases' counters
#include <chrono>          // `std::chrono::steady_clock` - case timings and the wait limit
#include <format>          // `std::format` - a failed comparison's operands
#include <regex>           // `std::regex` - the filter
#include <source_location> // `std::source_location` - where a check failed
#include <string>          // `std::string`
#include <string_view>     // `std::string_view` - the settings' names
#include <thread>          // `std::thread`, `std::this_thread::yield` - the drain and the bounded waits
#include <type_traits>     // `std::is_enum_v`, `std::invoke_result_t`, `std::is_convertible_v` - case results, handles
#include <utility>         // `std::move`
#include <vector>          // `std::vector`

#include "forkunion/forkunion.h"   // `fu_pool_for_threads`, `fu_name_capabilities`, the C ABI the cases cross-check
#include "forkunion/forkunion.hpp" // `fu::topology_t`, `fu::pool_t`, the SDK over the C ABI

namespace fu = ashvardanian::forkunion;

#pragma region Run

/** The text of a setting: its @p flag when given, else its environment @p variable , else null. */
inline char const *setting_text(int argc, char **argv, char const *variable, std::string_view flag) noexcept {
    for (int index = 1; index < argc; ++index) {
        std::string_view const argument {argv[index]};
        if (argument == flag)
            return index + 1 < argc && std::strncmp(argv[index + 1], "--", 2) != 0 ? argv[index + 1] : "1";
        if (argument.size() > flag.size() && argument.starts_with(flag) && argument[flag.size()] == '=')
            return argv[index] + flag.size() + 1;
    }
    char const *text = std::getenv(variable);
    return text && *text ? text : nullptr;
}

/** A switch, @p fallback when unset: 0, false, off and no turn it off, anything else on. */
inline bool read_flag_setting(int argc, char **argv, char const *variable, std::string_view flag,
                              bool fallback = false) noexcept {
    char const *text = setting_text(argc, argv, variable, flag);
    if (!text) return fallback;
    for (char const *off : {"0", "false", "off", "no"})
        if (std::strcmp(text, off) == 0) return false;
    return true;
}

/** What a case reports beyond its checks: that it ran, or why it skipped. */
struct case_result_t {
    char const *skip_reason = nullptr;

    [[nodiscard]] static constexpr case_result_t skipped(char const *reason) noexcept { return {reason}; }
};

/** The run in progress, the one mutable global, as in @c test/main.cpp : the checks that failed
 *  on any thread, the case they failed in, and the @c FORKUNION_SCALE repetitions run at. */
struct test_run_t {
    double scale = 1.0;
    char const *current_case = nullptr;
    std::atomic<std::size_t> failed_checks {0};
    std::size_t passed_cases = 0;
    std::size_t failed_cases = 0;
    std::size_t skipped_cases = 0;
};

inline test_run_t test_run;

/** How long any wait in a test may take; a passing case never waits it out, so it bounds hangs. */
inline constexpr std::chrono::seconds wait_limit_k {120};

/** Yields until @p predicate holds; false when @ref wait_limit_k passed first. */
template <typename predicate_type_>
bool spin_until(predicate_type_ &&predicate) noexcept {
    auto const deadline = std::chrono::steady_clock::now() + wait_limit_k;
    while (!predicate()) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::yield();
    }
    return true;
}

/** @p baseline iterations under the @c SCALE setting, never fewer than one. */
inline std::size_t scaled_iterations(std::size_t baseline) noexcept {
    double const scaled = static_cast<double>(baseline) * test_run.scale;
    return scaled < 1 ? 1 : static_cast<std::size_t>(std::llround(scaled));
}

/** Counts one failed check at @p where . */
inline void record_failed_check(std::source_location where) noexcept {
    std::fflush(stdout); // so a log that merges both streams keeps the failure under its case
    std::fprintf(stderr, "  check failed at %s:%" PRIuLEAST32 "\n", where.file_name(), where.line());
    test_run.failed_checks.fetch_add(1, std::memory_order_relaxed);
}

/** Holds when @p is_satisfied does; otherwise counts a failed check at the caller's line. */
inline bool expect_true(bool is_satisfied, std::source_location where = std::source_location::current()) noexcept {
    if (!is_satisfied) record_failed_check(where);
    return is_satisfied;
}

/** Spells one side of a failed comparison, an enum, such as a status, by its underlying value. */
template <typename type_>
std::string spell_operand_(type_ const &value) noexcept {
    if constexpr (std::is_enum_v<type_>) return std::format("{}", static_cast<std::underlying_type_t<type_>>(value));
    else return std::format("{}", value);
}

/** Holds when @p actual equals @p wanted ; otherwise counts a failed check and prints both. */
template <typename actual_type_, typename wanted_type_>
static bool expect_equal(actual_type_ const &actual, wanted_type_ const &wanted,
                         std::source_location where = std::source_location::current()) noexcept {
    if (actual == wanted) return true;
    record_failed_check(where);
    std::fprintf(stderr, "    expected %s, got %s\n", spell_operand_(wanted).c_str(), spell_operand_(actual).c_str());
    return false;
}

#pragma endregion Run

/*  The SDK's thread-count policy: a core in eight stays idle, and at least one thread spawns. */
static_assert(fu::default_threads_count(0) == 1, "A machine reporting no cores still gets one thread to spawn");
static_assert(fu::default_threads_count(1) == 1, "A single core keeps its thread, as it holds no whole share of eight");
static_assert(fu::default_threads_count(4) == 4,
              "Small machines keep every core, as idling one would cost a quarter of them");
static_assert(fu::default_threads_count(9) == 8, "The idle share rounds down, so nine cores idle only one");
static_assert(fu::default_threads_count(64) == 56,
              "Large machines leave one core in eight to the kernel and the caller's other threads");

/*  The C handles name distinct record types, so a swapped argument fails to compile. */
static_assert(!std::is_convertible_v<fu_pool_t, fu_topology_t> && !std::is_convertible_v<fu_topology_t, fu_pool_t>,
              "A pool and a topology handle never convert into each other");
static_assert(!std::is_convertible_v<fu_fabric_t, fu_topology_t> && !std::is_convertible_v<fu_topology_t, fu_fabric_t>,
              "A fabric and a topology handle never convert into each other");
static_assert(!std::is_convertible_v<fu_fabric_t, fu_pool_t> && !std::is_convertible_v<fu_pool_t, fu_fabric_t>,
              "A fabric and a pool handle never convert into each other");

/** Counts one fork of the C ABI into the @c std::size_t its context addresses. */
static void count_fork(fu_lambda_context_t context, std::size_t, std::size_t) noexcept {
    ++*static_cast<std::size_t *>(context);
}

/** Counts one fork of the C ABI into the @c std::atomic its context addresses, from any thread. */
static void count_atomic_fork(fu_lambda_context_t context, std::size_t, std::size_t) noexcept {
    static_cast<std::atomic<std::size_t> *>(context)->fetch_add(1, std::memory_order_relaxed);
}

/** An empty @c fu::pool_t runs every dispatch on its caller, as thread 0 of compute domain 0. */
static void test_sdk_pool_runs_on_the_caller_when_empty() noexcept {
    fu::pool_t pool;
    expect_equal(pool.threads_count(), std::size_t {1});
    expect_equal(pool.caller_exclusivity(), fu::caller_inclusive_k);

    std::vector<std::size_t> visits(5);
    std::size_t elsewhere = 0;
    auto visit = [&](std::size_t task, fu::thread_in_domain_t at) noexcept {
        ++visits[task];
        elsewhere += at.thread != 0 || at.compute_domain != 0;
    };
    expect_true(fu::succeeded(pool.for_n(visits.size(), visit)));
    expect_true(fu::succeeded(pool.for_n_dynamic(visits.size(), visit)));
    for (std::size_t const count : visits) expect_equal(count, std::size_t {2});
    expect_equal(elsewhere, std::size_t {0});

    std::size_t forks = 0;
    expect_true(fu::succeeded(pool.for_threads([&](std::size_t thread) noexcept { forks += 1 + thread; })));
    expect_equal(forks, std::size_t {1}); // ? Once, as thread 0

    fu_generation_t generation = 0;
    expect_true(fu::succeeded(pool.unsafe_for_threads(&count_fork, &forks, generation)));
    expect_equal(generation, fu_generation_t {1}); // ? Zero would mean refused
    expect_equal(forks, std::size_t {2});          // ? The caller ran it before the join
    pool.unsafe_join(generation);
    pool.sleep();
}

/** Whether this build spawns OS threads, as @c fu_comptime_capabilities reports it. */
static bool sdk_has_os_threads() noexcept { return (fu_comptime_capabilities() & fu_capability_os_threads_k) != 0; }

/** A harvested @c fu::topology_t answers what the C ABI does, and an empty one answers nothing. */
static case_result_t test_sdk_topology_answers_the_c_abi() noexcept {
    fu::topology_t empty;
    expect_true(empty.get() == nullptr);
    expect_equal(empty.memory_domains_count(), std::size_t {0});
    expect_equal(empty.compute_domains_count(), std::size_t {0});
    expect_equal(empty.logical_cores_count(), std::size_t {0});
    expect_equal(empty.cores_in(0), std::size_t {0});
    expect_equal(empty.memory_domain(0), fu_memory_domain_id_t {-1});
    expect_equal(empty.memory_domain_near(0), fu_memory_domain_id_t {-1});
    expect_equal(fu::topology_t::memory_domain_of_pci(nullptr), fu_memory_domain_id_t {-1});
    expect_equal(fu::topology_t::memory_domain_of_pci("not a bus id"), fu_memory_domain_id_t {-1});

    fu::topology_t topology;
    if (fu::failed(topology.harvest()))
        return case_result_t::skipped("fu::topology_t::harvest is refused on this machine");
    if (!expect_true(topology.get() != nullptr)) return {};

    std::size_t memory_domains = 0, compute_domains = 0, cores = 0;
    expect_equal(fu_memory_domains_count(topology.get(), &memory_domains), fu_success_k);
    expect_equal(fu_compute_domains_count(topology.get(), &compute_domains), fu_success_k);
    expect_equal(fu_logical_cores_count(topology.get(), &cores), fu_success_k);
    expect_equal(topology.memory_domains_count(), memory_domains);
    expect_equal(topology.compute_domains_count(), compute_domains);
    expect_equal(topology.logical_cores_count(), cores);
    expect_true(memory_domains != 0 && compute_domains != 0 && cores != 0);

    std::vector<fu_memory_domain_id_t> identifiers(memory_domains);
    for (std::size_t index = 0; index != memory_domains; ++index) {
        identifiers[index] = topology.memory_domain(index);
        expect_true(identifiers[index] >= 0);
    }
    expect_equal(topology.memory_domain(memory_domains), fu_memory_domain_id_t {-1});

    std::size_t cores_across_domains = 0;
    for (std::size_t compute_domain = 0; compute_domain != compute_domains; ++compute_domain) {
        std::size_t const in_domain = topology.cores_in(compute_domain);
        expect_true(in_domain != 0);
        cores_across_domains += in_domain;
        fu_memory_domain_id_t const nearest = topology.memory_domain_near(compute_domain);
        expect_true(std::find(identifiers.begin(), identifiers.end(), nearest) != identifiers.end());
    }
    expect_equal(cores_across_domains, cores); // ? Every core belongs to exactly one compute domain
    expect_equal(topology.cores_in(compute_domains), std::size_t {0});
    expect_equal(topology.memory_domain_near(compute_domains), fu_memory_domain_id_t {-1});
    return {};
}

/** A @c fu::topology_t hands its handle over on a move, and a second harvest replaces the first. */
static case_result_t test_sdk_topology_moves_its_handle() noexcept {
    fu::topology_t topology;
    if (fu::failed(topology.harvest()))
        return case_result_t::skipped("fu::topology_t::harvest is refused on this machine");
    fu_topology_t const harvested = topology.get();
    std::size_t const cores = topology.logical_cores_count();

    fu::topology_t taken {std::move(topology)};
    expect_true(topology.get() == nullptr);
    expect_equal(topology.logical_cores_count(), std::size_t {0});
    expect_true(taken.get() == harvested);
    expect_equal(taken.logical_cores_count(), cores);

    topology = std::move(taken); // ? Move-assignment swaps, so the empty owner changes places
    expect_true(taken.get() == nullptr);
    expect_true(topology.get() == harvested);

    if (!expect_true(fu::succeeded(taken.harvest()))) return {};
    topology = std::move(taken); // ? Each now holds the other's, and both are freed on exit
    expect_true(taken.get() == harvested);
    expect_true(topology.get() != nullptr && topology.get() != harvested);
    if (!expect_true(fu::succeeded(topology.harvest()))) return {}; // ? Re-harvesting frees the one it held
    expect_equal(topology.logical_cores_count(), cores);
    return {};
}

/** A spawned @c fu::pool_t reaches every worker through the C ABI, and a move hands it over. */
static case_result_t test_sdk_pool_dispatches_once_spawned() noexcept {
    if (!sdk_has_os_threads()) return case_result_t::skipped("built without FORKUNION_WITH_OS_THREADS");
    fu::topology_t topology;
    if (!expect_true(fu::succeeded(topology.harvest()))) return {};
    std::size_t const threads = fu::default_threads_count(topology.logical_cores_count());
    fu::pool_t pool;
    fu::status_t const spawned =
        pool.spawn(topology, threads, fu::caller_inclusive_k, fu_capabilities_all_k, "fu_sdk_test");
    if (!expect_true(fu::succeeded(spawned))) return {};
    expect_equal(pool.threads_count(), threads);
    expect_equal(pool.caller_exclusivity(), fu::caller_inclusive_k);
    expect_equal(pool.spawn(nullptr, threads, fu::caller_inclusive_k), fu::status_t::invalid_argument_k);
    expect_true(pool.get() != nullptr); // ? A refused spawn keeps what the owner held

    std::vector<std::atomic<std::size_t>> visits(threads * 3 + 1);
    auto visit = [&](std::size_t task, std::size_t) noexcept { visits[task].fetch_add(1, std::memory_order_relaxed); };
    expect_true(fu::succeeded(pool.for_n(visits.size(), visit)));
    expect_true(fu::succeeded(pool.for_n_dynamic(visits.size(), visit)));
    for (auto const &count : visits) expect_equal(count.load(std::memory_order_relaxed), std::size_t {2});

    std::vector<std::atomic<std::size_t>> reached(threads);
    expect_true(fu::succeeded(pool.for_threads(
        [&](fu::thread_in_domain_t at) noexcept { reached[at.thread].fetch_add(1, std::memory_order_relaxed); })));
    for (auto const &count : reached) expect_equal(count.load(std::memory_order_relaxed), std::size_t {1});

    std::atomic<std::size_t> forks {0};
    fu_generation_t generation = 0;
    expect_true(fu::succeeded(pool.unsafe_for_threads(&count_atomic_fork, &forks, generation)));
    pool.unsafe_join(generation);
    expect_true(generation % 2 == 1);
    expect_equal(forks.load(std::memory_order_relaxed), threads);

    fu::pool_t taken {std::move(pool)};
    expect_true(pool.get() == nullptr);
    expect_equal(pool.threads_count(), std::size_t {1});
    expect_equal(taken.threads_count(), threads);
    pool = std::move(taken); // ? Move-assignment swaps, so the empty owner changes places
    expect_true(taken.get() == nullptr);
    expect_equal(pool.threads_count(), threads);
    return {};
}

/** A @c fu::pool_t spawns near each memory domain of a @c fu::topology_t, refusing an empty one. */
static case_result_t test_sdk_pool_spawns_near_a_memory_domain() noexcept {
    if (!sdk_has_os_threads()) return case_result_t::skipped("built without FORKUNION_WITH_OS_THREADS");
    fu::topology_t topology;
    if (!expect_true(fu::succeeded(topology.harvest()))) return {};

    fu::pool_t pool;
    expect_equal(pool.spawn(fu::topology_t {}, 1, fu::caller_inclusive_k), fu::status_t::invalid_argument_k);
    expect_equal(pool.spawn_near(fu::topology_t {}, 0, 1, fu::caller_inclusive_k), fu::status_t::invalid_argument_k);
    expect_true(pool.get() == nullptr); // ? A refused spawn keeps the empty owner empty

    for (std::size_t index = 0; index != topology.memory_domains_count(); ++index) {
        fu_memory_domain_id_t const memory_domain = topology.memory_domain(index);
        std::size_t cores_near = 0;
        for (std::size_t compute_domain = 0; compute_domain != topology.compute_domains_count(); ++compute_domain)
            if (topology.memory_domain_near(compute_domain) == memory_domain)
                cores_near += topology.cores_in(compute_domain);
        if (cores_near == 0) continue; // ? A cpuless memory domain, as a CXL expander, has none to spawn
        std::size_t const threads = fu::default_threads_count(cores_near);
        fu::pool_t spawned;
        if (!expect_true(fu::succeeded(spawned.spawn_near(topology, memory_domain, threads, fu::caller_exclusive_k,
                                                          fu_capabilities_all_k, "fu_sdk_near"))))
            continue;
        expect_equal(spawned.threads_count(), threads);
        expect_equal(spawned.caller_exclusivity(), fu::caller_exclusive_k);
        std::vector<std::atomic<std::size_t>> visits(threads * 2 + 1);
        expect_true(fu::succeeded(spawned.for_n(visits.size(), [&](std::size_t task, std::size_t) noexcept {
            visits[task].fetch_add(1, std::memory_order_relaxed);
        })));
        for (auto const &count : visits) expect_equal(count.load(std::memory_order_relaxed), std::size_t {1});
        pool = std::move(spawned); // ? The last one stays held past its topology's spawn
    }
    return {};
}

/** A @c fu::pool_t spawn follows what the build offers: a real pool with OS threads, and without
 *  them an empty owner for one thread and @c unsupported_k for more. */
static void test_sdk_pool_spawn_follows_the_build_threads() noexcept {
    fu::topology_t topology;
    bool const harvested = fu::succeeded(topology.harvest());
    fu_memory_domain_id_t const memory_domain = harvested ? topology.memory_domain(0) : 0;

    fu::pool_t pool;
    if (sdk_has_os_threads()) {
        if (!expect_true(harvested)) return;
        if (!expect_true(fu::succeeded(pool.spawn(topology, 1, fu::caller_inclusive_k)))) return;
        expect_true(pool.get() != nullptr); // ? One thread still holds a C pool when threads exist
        expect_equal(pool.threads_count(), std::size_t {1});
        if (!expect_true(fu::succeeded(pool.spawn_near(topology, memory_domain, 1, fu::caller_inclusive_k)))) return;
        expect_true(pool.get() != nullptr);
        return;
    }
    expect_true(fu::succeeded(pool.spawn(topology, 1, fu::caller_exclusive_k)));
    expect_true(fu::succeeded(pool.spawn(topology, 0, fu::caller_inclusive_k)));
    expect_true(fu::succeeded(pool.spawn_near(topology, memory_domain, 1, fu::caller_inclusive_k)));
    expect_true(pool.get() == nullptr); // ? The calling thread runs every dispatch
    expect_equal(pool.threads_count(), std::size_t {1});
    expect_equal(pool.spawn(topology, 2, fu::caller_inclusive_k), fu::status_t::unsupported_k);
    expect_equal(pool.spawn_near(topology, memory_domain, 3, fu::caller_inclusive_k), fu::status_t::unsupported_k);
}

/** On an exclusive pool a token-less join, as a caller that learned of a call's end from the call
 *  joins, waits out a dispatch whose thread 0 forked from its slice and still holds its unit, so
 *  the next dispatch is admitted, whether the C ABI built a flat pool or a distributed one. */
static case_result_t test_sdk_tokenless_join_after_thread_zero_forks() noexcept {
    if (!sdk_has_os_threads()) return case_result_t::skipped("built without FORKUNION_WITH_OS_THREADS");
    fu::topology_t topology;
    if (!expect_true(fu::succeeded(topology.harvest()))) return {};
    std::size_t const threads = fu::min_of(topology.logical_cores_count(), std::size_t {4});
    if (threads < 2) return case_result_t::skipped("thread 0 forks only with another thread to wait for");

    struct call_t {
        fu::pool_t pool;
        std::atomic<bool> ended {false};
        std::atomic<std::size_t> forked {0};
    };
    // Thread 0 forks, then reports the call's end and lingers in its slice, holding its unit
    auto forking_call = [](fu_lambda_context_t context, std::size_t thread, std::size_t) noexcept {
        if (thread != 0) return;
        call_t &call = *static_cast<call_t *>(context);
        expect_true(
            fu::succeeded(call.pool.for_threads([&](fu::thread_in_domain_t) noexcept { call.forked.fetch_add(1); })));
        call.ended.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    };
    auto noop = [](fu_lambda_context_t, std::size_t, std::size_t) noexcept {};

    constexpr std::size_t rounds_k = 8;
    fu_capabilities_t const flat_only =
        static_cast<fu_capabilities_t>(fu_capabilities_all_k & ~fu_capability_place_memory_on_domain_k);
    for (fu_capabilities_t const allowed : {flat_only, fu_capabilities_all_k}) {
        call_t call;
        if (!expect_true(fu::succeeded(call.pool.spawn(topology, threads, fu::caller_exclusive_k, allowed)))) return {};
        for (std::size_t round = 0; round != rounds_k; ++round) {
            call.ended.store(false, std::memory_order_relaxed);
            fu_generation_t generation = 0;
            if (!expect_true(fu::succeeded(call.pool.unsafe_for_threads(forking_call, &call, generation)))) return {};
            if (!expect_true(spin_until([&] { return call.ended.load(std::memory_order_acquire); }))) return {};
            call.pool.unsafe_join(0);
            fu_generation_t next = 0;
            if (!expect_true(fu::succeeded(call.pool.unsafe_for_threads(noop, nullptr, next)))) {
                // ? Wait out the forking call by its token, which stays exact, before the pool ends
                fu_bool_t complete = 0;
                spin_until([&] {
                    return fu_pool_is_complete(call.pool.get(), generation, &complete) != fu_success_k || complete;
                });
                return {};
            }
            call.pool.unsafe_join(0);
        }
        expect_equal(call.forked.load(), rounds_k * threads);
    }
    return {};
}

/** On an exclusive pool thread 0's slice forks through the C ABI with a blocking verb and with a
 *  split one, whose token-less join returns at once and leaves the slot to the enclosing dispatch,
 *  so the submitter's own token-less join waits for that dispatch and its next one is admitted,
 *  whether the C ABI built a flat pool or a distributed one. */
static case_result_t test_sdk_tokenless_join_on_thread_zero_returns() noexcept {
    if (!sdk_has_os_threads()) return case_result_t::skipped("built without FORKUNION_WITH_OS_THREADS");
    fu::topology_t topology;
    if (!expect_true(fu::succeeded(topology.harvest()))) return {};
    std::size_t const threads = fu::min_of(topology.logical_cores_count(), std::size_t {4});
    if (threads < 2) return case_result_t::skipped("thread 0 forks only with another thread to wait for");

    struct call_t {
        fu::pool_t pool;
        std::atomic<bool> joined {false};
        std::atomic<std::size_t> forked {0};
    };
    // Thread 0 forks with a blocking verb and a split one, then joins from its own slice
    auto joining_call = [](fu_lambda_context_t context, std::size_t thread, std::size_t) noexcept {
        if (thread != 0) return;
        call_t &call = *static_cast<call_t *>(context);
        expect_equal(fu_pool_for_threads(call.pool.get(), &count_atomic_fork, &call.forked), fu_success_k);
        fu_generation_t fork = 0;
        expect_equal(fu_pool_unsafe_for_threads(call.pool.get(), &count_atomic_fork, &call.forked, &fork),
                     fu_success_k);
        fu_pool_unsafe_join(call.pool.get(), fork);
        fu_pool_unsafe_join(call.pool.get(), 0);
        call.joined.store(true, std::memory_order_release);
    };

    fu_capabilities_t const flat_only =
        static_cast<fu_capabilities_t>(fu_capabilities_all_k & ~fu_capability_place_memory_on_domain_k);
    for (fu_capabilities_t const allowed : {flat_only, fu_capabilities_all_k}) {
        // ? Thread 0 stuck in its join would hang the teardown, so a failed wait leaks the call
        auto *call = new call_t;
        if (!expect_true(fu::succeeded(call->pool.spawn(topology, threads, fu::caller_exclusive_k, allowed)))) {
            delete call;
            return {};
        }
        fu_generation_t generation = 0;
        expect_true(fu::succeeded(call->pool.unsafe_for_threads(joining_call, call, generation)));
        if (!expect_true(spin_until([&] { return call->joined.load(std::memory_order_acquire); }))) return {};
        call->pool.unsafe_join(0);
        expect_equal(call->forked.load(std::memory_order_relaxed), 2 * threads);

        std::atomic<std::size_t> visits {0};
        fu_generation_t next = 0;
        expect_true(fu::succeeded(call->pool.unsafe_for_threads(&count_atomic_fork, &visits, next)));
        call->pool.unsafe_join(0);
        expect_equal(visits.load(std::memory_order_relaxed), threads);
        delete call;
    }
    return {};
}

/** An executor's claim word over an exclusive pool: each submitter takes it, joins with zero and
 *  split-dispatches a call whose thread 0 forks and then hands the claim back from its slice, while
 *  a drain thread takes it in between, joins with zero and puts the pool to sleep. No dispatch is
 *  refused and every fork reaches every thread, on a flat pool and on a distributed one alike. */
static case_result_t test_sdk_claimed_calls_beside_a_drain() noexcept {
    if (!sdk_has_os_threads()) return case_result_t::skipped("built without FORKUNION_WITH_OS_THREADS");
    fu::topology_t topology;
    if (!expect_true(fu::succeeded(topology.harvest()))) return {};
    std::size_t const threads = fu::min_of(topology.logical_cores_count(), std::size_t {4});
    if (threads < 2) return case_result_t::skipped("thread 0 forks only with another thread to wait for");

    struct executor_t {
        fu::pool_t pool;
        std::atomic<bool> claimed {false}, stopped {false};
        std::atomic<std::size_t> forked {0}, calls {0}, refused {0};

        bool try_claim() noexcept {
            bool idle = false;
            return claimed.compare_exchange_strong(idle, true, std::memory_order_acquire, std::memory_order_relaxed);
        }
        void release() noexcept { claimed.store(false, std::memory_order_release); }
    };
    // Thread 0 forks, then ends the call by handing the claim back, still holding its unit
    auto call = [](fu_lambda_context_t context, std::size_t thread, std::size_t) noexcept {
        if (thread != 0) return;
        executor_t &executor = *static_cast<executor_t *>(context);
        expect_true(fu::succeeded(executor.pool.for_threads(
            [&](fu::thread_in_domain_t) noexcept { executor.forked.fetch_add(1, std::memory_order_relaxed); })));
        executor.calls.fetch_add(1, std::memory_order_relaxed);
        executor.release();
    };

    std::size_t const rounds = scaled_iterations(1000);
    fu_capabilities_t const flat_only =
        static_cast<fu_capabilities_t>(fu_capabilities_all_k & ~fu_capability_place_memory_on_domain_k);
    for (fu_capabilities_t const allowed : {flat_only, fu_capabilities_all_k}) {
        // ? A join that never returns would hang the teardown, so a failed wait leaks the executor
        auto *executor = new executor_t;
        if (!expect_true(fu::succeeded(executor->pool.spawn(topology, threads, fu::caller_exclusive_k, allowed)))) {
            delete executor;
            return {};
        }
        std::thread drain([executor] {
            while (!executor->stopped.load(std::memory_order_acquire)) {
                if (!executor->try_claim()) {
                    std::this_thread::yield();
                    continue;
                }
                executor->pool.unsafe_join(0);
                executor->pool.sleep();
                executor->release();
            }
        });
        bool claimed = true;
        for (std::size_t round = 0; claimed && round != rounds; ++round) {
            claimed = spin_until([&] { return executor->try_claim(); });
            if (!claimed) break;
            executor->pool.unsafe_join(0);
            fu_generation_t generation = 0;
            if (fu::failed(executor->pool.unsafe_for_threads(call, executor, generation))) {
                executor->refused.fetch_add(1, std::memory_order_relaxed);
                executor->release();
            }
        }
        // The last call ends once its claim comes back; joining it leaves the pool idle
        claimed = claimed && spin_until([&] { return executor->try_claim(); });
        executor->stopped.store(true, std::memory_order_release);
        if (!expect_true(claimed)) {
            drain.detach();
            return {};
        }
        executor->pool.unsafe_join(0);
        drain.join();
        expect_equal(executor->refused.load(std::memory_order_relaxed), std::size_t {0});
        expect_equal(executor->calls.load(std::memory_order_relaxed), rounds);
        expect_equal(executor->forked.load(std::memory_order_relaxed), rounds * threads);
        delete executor;
    }
    return {};
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, BUFSIZ); // before any output, or the C library keeps its buffering
    if (char const *text = setting_text(argc, argv, "FORKUNION_SCALE", "--scale")) {
        char *end = nullptr;
        test_run.scale = std::strtod(text, &end);
        if (*end != '\0' || !(test_run.scale > 0) || !std::isfinite(test_run.scale)) {
            std::fprintf(stderr, "FORKUNION_SCALE=\"%s\" does not parse, expected a positive number like 0.1 or 10\n",
                         text);
            return 1;
        }
    }
    char const *filter_text = setting_text(argc, argv, "FORKUNION_FILTER", "--filter");
    std::regex const filter {filter_text ? filter_text : ""};
    bool const skips_refused = read_flag_setting(argc, argv, "FORKUNION_NO_SKIPS", "--no-skips");

    char capabilities[FORKUNION_CAPABILITIES_NAME_CAPACITY] = {};
    std::size_t capabilities_length = 0;
    std::printf("ForkUnion %d.%d.%d through the SDK\n", fu_version_major(), fu_version_minor(), fu_version_patch());
    fu_name_capabilities(fu_comptime_capabilities(), capabilities, sizeof(capabilities), &capabilities_length);
    std::printf("- Compiled for: %s\n", capabilities);
    fu_name_capabilities(fu_runtime_capabilities(), capabilities, sizeof(capabilities), &capabilities_length);
    std::printf("- This machine: %s\n", capabilities);
    std::printf("- Scale: %g, filter: %s\n", test_run.scale, filter_text ? filter_text : "none");

    // Runs one case unless the filter leaves it out, and prints whether it passed or skipped
    auto run_test_case = [&](char const *label, auto &&case_function) noexcept {
        if (!std::regex_search(label, filter)) return;
        test_run.current_case = label;
        std::size_t const failed_before = test_run.failed_checks.load();
        auto const started = std::chrono::steady_clock::now();
        case_result_t result {};
        if constexpr (std::is_void_v<std::invoke_result_t<decltype(case_function)>>) case_function();
        else result = case_function();
        std::chrono::duration<double> const elapsed = std::chrono::steady_clock::now() - started;
        std::size_t const failed_checks = test_run.failed_checks.load() - failed_before;
        test_run.current_case = nullptr;
        if (result.skip_reason) {
            ++test_run.skipped_cases;
            std::printf("- %s ... skipped: %s\n", label, result.skip_reason);
        }
        else if (failed_checks == 0) {
            ++test_run.passed_cases;
            std::printf("- %s ... ok (%.2f s)\n", label, elapsed.count());
        }
        else {
            ++test_run.failed_cases;
            std::fflush(stdout);
            std::fprintf(stderr, "- %s ... FAILED: %zu failed check(s)\n", label, failed_checks);
            std::fprintf(stderr, "  rerun: %s --filter '^%s$'\n", argc != 0 ? argv[0] : "", label);
        }
    };

    run_test_case("test_sdk_pool_runs_on_the_caller_when_empty", test_sdk_pool_runs_on_the_caller_when_empty);
    run_test_case("test_sdk_topology_answers_the_c_abi", test_sdk_topology_answers_the_c_abi);
    run_test_case("test_sdk_topology_moves_its_handle", test_sdk_topology_moves_its_handle);
    run_test_case("test_sdk_pool_dispatches_once_spawned", test_sdk_pool_dispatches_once_spawned);
    run_test_case("test_sdk_pool_spawns_near_a_memory_domain", test_sdk_pool_spawns_near_a_memory_domain);
    run_test_case("test_sdk_pool_spawn_follows_the_build_threads", test_sdk_pool_spawn_follows_the_build_threads);
    run_test_case("test_sdk_tokenless_join_after_thread_zero_forks", test_sdk_tokenless_join_after_thread_zero_forks);
    run_test_case("test_sdk_tokenless_join_on_thread_zero_returns", test_sdk_tokenless_join_on_thread_zero_returns);
    run_test_case("test_sdk_claimed_calls_beside_a_drain", test_sdk_claimed_calls_beside_a_drain);

    // 1 when a case or a stray check failed or nothing ran; 3 when skips are refused and one ran
    std::printf("%zu passed, %zu failed, %zu skipped\n", test_run.passed_cases, test_run.failed_cases,
                test_run.skipped_cases);
    if (test_run.failed_cases != 0 || test_run.failed_checks.load() != 0) return 1;
    if (test_run.passed_cases + test_run.skipped_cases == 0) return 1;
    if (test_run.skipped_cases != 0 && skips_refused) return 3;
    return 0;
}
