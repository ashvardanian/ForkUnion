/**
 *  @file test/main.c
 *  @author Ash Vardanian
 *  @date October 11, 2025
 *  @brief Tests the `fu_*` C ABI: spawns, loops, generation tokens, topology, fabric, allocation.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <stdio.h>  // `printf`, `fprintf`, `snprintf`
#include <stdlib.h> // `EXIT_FAILURE`, `getenv`, `strtoull`
#include <string.h> // `memset`, `strlen`, `strcmp`
#include <time.h>   // `timespec_get`

#include <unistd.h> // `write`, `STDERR_FILENO`
#include <sched.h>  // `sched_yield`

#include <inttypes.h>  // `PRIu64`
#include <stdatomic.h> // `atomic_size_t`, `atomic_fetch_add`
#include <stdbool.h>   // `bool`, `true`, `false`
#include <stdint.h>    // `uint64_t`

#include "forkunion/forkunion.h"

/*  region Shared C Checks  */
static size_t failed_checks = 0;
static size_t failed_checks_before_case = 0;
static size_t passed_cases = 0;
static size_t failed_cases = 0;
static size_t skipped_cases = 0;
static char const *current_case = NULL;
static char const *program_name = "";
static uint64_t test_seed = 42;
static double test_scale = 1.0;
static bool refuse_skips = false;

/** Fills the settings above from the file's own spelled-out variables and flags. */
static void read_test_settings(int argc, char **argv);

/** SplitMix64's finalizer, a bijection that spreads every input bit over all 64 output bits. */
static inline uint64_t split_mix_bits(uint64_t value) {
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}

/** Writes @p text to the standard error through a raw @c write, which a signal handler may call. */
static void write_text(char const *text) { (void)!write(STDERR_FILENO, text, strlen(text)); }

/** Counts a failed check at @p file : @p line without stopping, so one run lists every mismatch. */
static inline bool expect_at(bool is_met, char const *file, int line, char const *what) {
    if (is_met) return true;
    fflush(stdout);
    char message[512];
    snprintf(message, sizeof message, "  check failed at %s:%d\n    %s\n", file, line, what);
    write_text(message);
    ++failed_checks;
    return false;
}

/** The text of a setting: its @p flag when given, else its environment @p variable , else NULL. */
static inline char const *setting_text(int argc, char **argv, char const *variable, char const *flag) {
    size_t const flag_length = strlen(flag);
    for (int index = 1; index < argc; ++index) {
        if (strcmp(argv[index], flag) == 0)
            return index + 1 < argc && strncmp(argv[index + 1], "--", 2) != 0 ? argv[index + 1] : "1";
        if (strncmp(argv[index], flag, flag_length) == 0 && argv[index][flag_length] == '=')
            return argv[index] + flag_length + 1;
    }
    char const *text = getenv(variable);
    return text && *text ? text : NULL;
}

/** Exits with one line naming a setting that does not parse, so a bad value never runs anything. */
static inline void exit_unparsed(char const *variable, char const *text, char const *expected) {
    char message[512];
    snprintf(message, sizeof message, "%s=\"%s\" does not parse, expected %s\n", variable, text, expected);
    write_text(message);
    exit(1);
}

/** The run's seed: 42 when unset, drawn afresh for @c random , else any unsigned 64-bit value. */
static inline uint64_t read_seed_setting(int argc, char **argv, char const *variable, char const *flag) {
    char const *text = setting_text(argc, argv, variable, flag);
    char *end = NULL;
    if (!text) return 42;
    if (strcmp(text, "random") == 0) {
        struct timespec now;
        timespec_get(&now, TIME_UTC);
        return split_mix_bits((uint64_t)now.tv_sec ^ (uint64_t)now.tv_nsec);
    }
    uint64_t const seed = (uint64_t)strtoull(text, &end, 10);
    if (*end != '\0' || *text == '-') exit_unparsed(variable, text, "an unsigned integer or random");
    return seed;
}

/** A positive real, @p fallback when unset. */
static inline double read_real_setting(int argc, char **argv, char const *variable, char const *flag, double fallback) {
    char const *text = setting_text(argc, argv, variable, flag);
    char *end = NULL;
    if (!text) return fallback;
    double const value = strtod(text, &end);
    if (*end != '\0' || !(value > 0)) exit_unparsed(variable, text, "a positive number like 0.1 or 10");
    return value;
}

/** A switch, @p fallback when unset: 0, false, off and no turn it off, anything else on. */
static inline bool read_flag_setting(int argc, char **argv, char const *variable, char const *flag, bool fallback) {
    char const *text = setting_text(argc, argv, variable, flag);
    if (!text) return fallback;
    return strcmp(text, "0") != 0 && strcmp(text, "false") != 0 && strcmp(text, "off") != 0 && strcmp(text, "no") != 0;
}

/** Reads the settings and prints the settings line, before the first case. */
static inline void start_test_run(int argc, char **argv) {
    program_name = argc != 0 ? argv[0] : "";
    read_test_settings(argc, argv);
    printf("- Seed: %" PRIu64 ", scale: %g\n", test_seed, test_scale);
}

/** Starts the case @p label, which every run runs. */
static inline void start_test_case(char const *label) {
    current_case = label;
    failed_checks_before_case = failed_checks;
}

/** Ends the case @ref start_test_case began: @p skip_reason when it skipped, NULL when it ran. */
static inline void finish_test_case(char const *skip_reason) {
    size_t const failed = failed_checks - failed_checks_before_case;
    if (skip_reason) {
        ++skipped_cases;
        printf("- %s ... skipped: %s\n", current_case, skip_reason);
    }
    else if (failed == 0) {
        ++passed_cases;
        printf("- %s ... ok\n", current_case);
    }
    else {
        ++failed_cases;
        fflush(stdout);
        char message[512];
        snprintf(message, sizeof message, "- %s ... FAILED: %zu failed check(s)\n", current_case, failed);
        write_text(message);
        snprintf(message, sizeof message, "  rerun: %s --seed %" PRIu64 "\n", program_name, test_seed);
        write_text(message);
    }
    current_case = NULL;
}

/** The exit code: 1 when a case or a check outside any case failed, or nothing ran; 3 when
 *  skips are refused and one happened; else 0. */
static inline int finish_test_run(void) {
    printf("%zu passed, %zu failed, %zu skipped, seed %" PRIu64 "\n", passed_cases, failed_cases, skipped_cases,
           test_seed);
    if (failed_cases != 0 || failed_checks != 0 || passed_cases + skipped_cases == 0) return 1;
    if (skipped_cases != 0 && refuse_skips) return 3;
    return 0;
}
/*  endregion Shared C Checks  */

static void read_test_settings(int argc, char **argv) {
    test_seed = read_seed_setting(argc, argv, "FORKUNION_SEED", "--seed");
    test_scale = read_real_setting(argc, argv, "FORKUNION_SCALE", "--scale", 1.0);
    refuse_skips = read_flag_setting(argc, argv, "FORKUNION_NO_SKIPS", "--no-skips", false);
}

/** @p baseline iterations under @c FORKUNION_SCALE , never fewer than one. */
static inline size_t scaled_iterations(size_t baseline) {
    double const scaled = (double)baseline * test_scale + 0.5;
    return scaled < 1 ? 1 : (size_t)scaled;
}

/** Checks @p condition, naming it and its line on failure; undefined at the end of the file. */
#define expect_(condition) expect_at((condition), __FILE__, __LINE__, #condition)

static const size_t default_parallel_tasks_k = 10000; // 10K

/** The machine topology, probed once in @c main and threaded through every spawn and query below.
 *  The C ABI reads it only during a call, so a single handle serves the whole suite. */
static fu_topology_t machine_topology = NULL;

/** Caller-exclusive where OS threads can take the caller's place, else caller-inclusive. */
static fu_caller_exclusivity_t preferred_exclusivity(void) {
    return (fu_comptime_capabilities() & fu_capability_os_threads_k) ? fu_caller_exclusive_k : fu_caller_inclusive_k;
}

/** @p wanted where OS threads exist, else the caller alone. */
static size_t spawnable_threads(size_t wanted) {
    return (fu_comptime_capabilities() & fu_capability_os_threads_k) ? wanted : 1;
}

/** Creates a pool from @p mask with a default crew, or counts a failed check, returns NULL. */
static fu_pool_t spawn_default_pool(char const *name, fu_capabilities_t mask, fu_caller_exclusivity_t mode) {
    fu_pool_t pool = NULL;
    size_t threads = 0;
    if (fu_logical_cores_count(machine_topology, &threads) != fu_success_k || threads == 0) threads = 4;
    if (expect_(fu_pool_new(name, mask, &pool) == fu_success_k &&
                fu_pool_spawn(machine_topology, pool, spawnable_threads(threads), mode) == fu_success_k))
        return pool;
    fu_pool_delete(pool);
    return NULL;
}

/** Zero threads is not a pool, nor is more than one without OS threads: both spawns are refused
 *  cleanly. */
static void test_spawn_rejects_zero_threads(fu_capabilities_t mask) {
    fu_pool_t pool = NULL;
    if (!expect_(fu_pool_new("test_zero", mask, &pool) == fu_success_k)) return;
    expect_(fu_pool_spawn(machine_topology, pool, 0u, fu_caller_inclusive_k) == fu_invalid_argument_k);
    if (!(fu_comptime_capabilities() & fu_capability_os_threads_k))
        expect_(fu_pool_spawn(machine_topology, pool, 2u, fu_caller_inclusive_k) == fu_unsupported_k);
    fu_pool_delete(pool);
}

/** The default spawn - one thread per logical core - must succeed and tear down cleanly. */
static void test_spawn_succeeds_at_full_width(fu_capabilities_t mask) {
    fu_pool_delete(spawn_default_pool("test_spawn", mask, fu_caller_inclusive_k));
}

/** Context for the @c for_threads and generation tests. */
struct for_threads_context_t {
    atomic_size_t *visits;
};

/** Counts a visit in the calling worker's slot of the shared @c visits array. */
static void for_threads_callback(void *context_punned, size_t thread, size_t compute_domain) {
    (void)compute_domain;
    struct for_threads_context_t *context = (struct for_threads_context_t *)context_punned;
    atomic_fetch_add(&context->visits[thread], 1);
}

/** One @c for_threads broadcast must visit every worker exactly once, none skipped. */
static void test_for_threads_reaches_every_worker(fu_capabilities_t mask) {
    fu_pool_t pool = spawn_default_pool("test_for_threads", mask, fu_caller_inclusive_k);
    if (!pool) return;

    size_t threads_count = 0;
    if (!expect_(fu_pool_threads_count(pool, &threads_count) == fu_success_k)) {
        fu_pool_delete(pool);
        return;
    }
    atomic_size_t *visits = calloc(threads_count, sizeof(atomic_size_t));
    struct for_threads_context_t context = {.visits = visits};

    expect_(fu_pool_for_threads(pool, for_threads_callback, &context) == fu_success_k);
    for (size_t i = 0; i < threads_count; ++i) expect_(atomic_load(&visits[i]) == 1);

    free(visits);
    fu_pool_delete(pool);
}

/**
 *  @brief The pool reports the exclusivity it was spawned with, even across a
 *      terminate-and-respawn, and a build without OS threads refuses an exclusive spawn.
 *
 *  Callers branch on @c fu_pool_caller_exclusivity to decide who owes a slice of every dispatch, so
 *  a stale answer after a mode change would deadlock a join or double-run a slice.
 */
static void test_caller_exclusivity_is_queried_not_cached(fu_capabilities_t mask) {
    fu_pool_t pool = NULL;
    if (!expect_(fu_pool_new("test_exclusivity", mask, &pool) == fu_success_k)) return;

    size_t threads = 0;
    if (fu_logical_cores_count(machine_topology, &threads) != fu_success_k || threads == 0) threads = 4;

    // The pool is the single source of truth, even after a re-spawn with a different mode.
    bool const os_threads = (fu_comptime_capabilities() & fu_capability_os_threads_k) != 0;
    fu_caller_exclusivity_t reported = fu_caller_inclusive_k;
    expect_(fu_pool_spawn(machine_topology, pool, spawnable_threads(threads), fu_caller_inclusive_k) == fu_success_k);
    expect_(fu_pool_caller_exclusivity(pool, &reported) == fu_success_k && reported == fu_caller_inclusive_k);

    fu_pool_terminate(pool);
    fu_status_t const respawned = fu_pool_spawn(machine_topology, pool, threads, fu_caller_exclusive_k);
    if (!os_threads) expect_(respawned == fu_unsupported_k);
    else {
        expect_(respawned == fu_success_k);
        expect_(fu_pool_caller_exclusivity(pool, &reported) == fu_success_k && reported == fu_caller_exclusive_k);
    }

    fu_pool_delete(pool);
}

/**
 *  @brief `fu_pool_spawn_on` pins a pool to each compute domain in turn, sized to that domain.
 *
 *  Every real domain must accept a pool of its own core count, and an out-of-range domain index
 *  must fail the spawn instead of crashing.
 */
static void test_per_compute_domain_pools(fu_capabilities_t mask) {
    size_t compute_domains = 0;
    expect_(fu_compute_domains_count(machine_topology, &compute_domains) == fu_success_k && compute_domains != 0);

    // Spawn one pool per compute domain, sized to that domain's core count.
    for (size_t compute_domain = 0; compute_domain < compute_domains; ++compute_domain) {
        size_t cores = 0;
        if (fu_logical_cores_count_in(machine_topology, compute_domain, &cores) != fu_success_k || cores == 0)
            cores = 2; /* Non-NUMA build reports via hardware_concurrency */
        cores = spawnable_threads(cores);

        fu_pool_t pool = NULL;
        if (!expect_(fu_pool_new("compute_domain", mask, &pool) == fu_success_k)) return;
        size_t spawned = 0;
        expect_(fu_pool_spawn_on(machine_topology, pool, compute_domain, cores, preferred_exclusivity()) ==
                fu_success_k);
        expect_(fu_pool_threads_count(pool, &spawned) == fu_success_k && spawned != 0);
        fu_pool_delete(pool);
    }

    // Out-of-range compute domain must fail cleanly, not crash.
    fu_pool_t out_of_range = NULL;
    if (!expect_(fu_pool_new("bad", mask, &out_of_range) == fu_success_k)) return;
    expect_(fu_pool_spawn_on(machine_topology, out_of_range, compute_domains + 100, 2, preferred_exclusivity()) !=
            fu_success_k);
    fu_pool_delete(out_of_range);
}

/**
 *  @brief Two unsafe dispatches, each polled and joined by its token, on either caller exclusivity.
 *
 *  On an exclusive pool @c fu_pool_is_complete must turn true without the caller contributing work.
 *  Joining the first token again while the second dispatch is in flight must leave that dispatch
 *  alone: an inclusive pool runs the caller's slice only inside the join, so a stale join that
 *  dropped the held callback would leave slot 0 unvisited.
 */
static void test_generation_polling_on_an_exclusive_pool(fu_capabilities_t mask) {
    fu_caller_exclusivity_t const exclusivities[] = {preferred_exclusivity(), fu_caller_inclusive_k};
    for (size_t e = 0; e != 2; ++e) {
        fu_pool_t pool = spawn_default_pool("test_generation", mask, exclusivities[e]);
        if (!pool) return;
        size_t threads_count = 0;
        if (!expect_(fu_pool_threads_count(pool, &threads_count) == fu_success_k)) {
            fu_pool_delete(pool);
            return;
        }
        atomic_size_t *visits = calloc(threads_count, sizeof(atomic_size_t));
        struct for_threads_context_t context = {.visits = visits};

        fu_generation_t first = 0;
        for (size_t dispatch = 0; dispatch != 2; ++dispatch) {
            fu_generation_t generation = 0;
            if (!expect_(fu_pool_unsafe_for_threads(pool, for_threads_callback, &context, &generation) == fu_success_k))
                break;
            if (dispatch == 0) first = generation;
            else fu_pool_unsafe_join(pool, first); // ? Stale by now, so it must be a no-op

            // Polling before join is the caller-exclusive pattern: no caller slice is owed.
            fu_bool_t complete = exclusivities[e] == fu_caller_inclusive_k;
            while (!complete && fu_pool_is_complete(pool, generation, &complete) == fu_success_k) sched_yield();
            fu_pool_unsafe_join(pool, generation);
            for (size_t i = 0; i < threads_count; ++i) expect_(atomic_load(&visits[i]) == dispatch + 1);
        }

        free(visits);
        fu_pool_delete(pool);
    }
}

/** Context for uncomfortable input size test */
struct uncomfortable_context_t {
    size_t input_size;
    atomic_bool out_of_bounds;
};

/** Raises the shared flag on any task index at or past the requested bound. */
static void uncomfortable_callback(void *context_punned, size_t task, size_t thread, size_t compute_domain) {
    (void)thread;
    (void)compute_domain;
    struct uncomfortable_context_t *context = (struct uncomfortable_context_t *)context_punned;
    if (task >= context->input_size) atomic_store(&context->out_of_bounds, true);
}

/**
 *  @brief Sweeps every task count from 0 to 3x the thread count through @c for_n.
 *
 *  The uncomfortable sizes - fewer tasks than threads, one extra, one short - are where a splitter
 *  hands out phantom indices; the callback records any task id at or past the requested bound.
 */
static void test_for_n_across_uncomfortable_sizes(fu_capabilities_t mask) {
    fu_pool_t pool = spawn_default_pool("test_uncomfortable", mask, fu_caller_inclusive_k);
    if (!pool) return;

    size_t threads_count = 0;
    expect_(fu_pool_threads_count(pool, &threads_count) == fu_success_k);
    size_t max_input_size = threads_count * 3;

    for (size_t input_size = 0; input_size <= max_input_size; ++input_size) {
        struct uncomfortable_context_t context = {.input_size = input_size, .out_of_bounds = false};
        expect_(fu_pool_for_n(pool, input_size, uncomfortable_callback, &context) == fu_success_k);
        expect_(!atomic_load(&context.out_of_bounds));
    }

    fu_pool_delete(pool);
}

/** @c qsort comparator ordering visited task indices, so a sorted pass can assert iota coverage. */
static int compare_visits(const void *a, const void *b) {
    size_t const first = *(size_t const *)a, second = *(size_t const *)b;
    return (first > second) - (first < second);
}

/** Sorts the visit records in place and answers whether they cover [0, @p size) exactly once. */
static bool contains_iota(size_t *visited, size_t size) {
    qsort(visited, size, sizeof(size_t), compare_visits);
    size_t covered = 0;
    while (covered != size && visited[covered] == covered) ++covered;
    return covered == size;
}

/** Context for for_n test */
struct for_n_context_t {
    atomic_size_t counter;
    size_t *visited;
};

/** Appends the task index to the shared visit log at the next free slot. */
static void for_n_callback(void *context_punned, size_t task, size_t thread, size_t compute_domain) {
    (void)thread;
    (void)compute_domain;
    struct for_n_context_t *context = (struct for_n_context_t *)context_punned;

    size_t count_populated = atomic_fetch_add(&context->counter, 1);
    context->visited[count_populated] = task;
}

/** @c for_n must execute each of N tasks exactly once - and again on a repeated dispatch. */
static void test_for_n_visits_each_task_once_and_again(fu_capabilities_t mask) {
    fu_pool_t pool = spawn_default_pool("test_for_n", mask, fu_caller_inclusive_k);
    if (!pool) return;

    size_t *visited = calloc(default_parallel_tasks_k, sizeof(size_t));
    struct for_n_context_t context = {.counter = 0, .visited = visited};

    fu_pool_for_n(pool, default_parallel_tasks_k, for_n_callback, &context);
    expect_(atomic_load(&context.counter) == default_parallel_tasks_k);
    expect_(contains_iota(visited, default_parallel_tasks_k));

    // Test repeated calls
    atomic_store(&context.counter, 0);
    fu_pool_for_n(pool, default_parallel_tasks_k, for_n_callback, &context);
    expect_(atomic_load(&context.counter) == default_parallel_tasks_k);
    expect_(contains_iota(visited, default_parallel_tasks_k));

    // A terminated pool has no threads to split the tasks between, so it refuses the dispatch.
    fu_pool_terminate(pool);
    atomic_store(&context.counter, 0);
    expect_(fu_pool_for_n(pool, default_parallel_tasks_k, for_n_callback, &context) == fu_not_spawned_k);
    expect_(atomic_load(&context.counter) == 0);

    free(visited);
    fu_pool_delete(pool);
}

/** @c for_n_dynamic work-stealing must cover each task exactly once, dispatch after dispatch. */
static void test_for_n_dynamic_covers_uneven_work(fu_capabilities_t mask) {
    fu_pool_t pool = spawn_default_pool("test_for_n_dynamic", mask, fu_caller_inclusive_k);
    if (!pool) return;

    size_t *visited = calloc(default_parallel_tasks_k, sizeof(size_t));
    struct for_n_context_t context = {.counter = 0, .visited = visited};

    fu_pool_for_n_dynamic(pool, default_parallel_tasks_k, for_n_callback, &context);
    expect_(atomic_load(&context.counter) == default_parallel_tasks_k);
    expect_(contains_iota(visited, default_parallel_tasks_k));

    // Test repeated calls
    atomic_store(&context.counter, 0);
    fu_pool_for_n_dynamic(pool, default_parallel_tasks_k, for_n_callback, &context);
    expect_(atomic_load(&context.counter) == default_parallel_tasks_k);
    expect_(contains_iota(visited, default_parallel_tasks_k));

    free(visited);
    fu_pool_delete(pool);
}

/** Like @c for_n_callback, but burns a task-dependent amount of work to skew the timing. */
static void oversubscribed_callback(void *context_punned, size_t task, size_t thread, size_t compute_domain) {
    (void)thread;
    (void)compute_domain;
    struct for_n_context_t *context = (struct for_n_context_t *)context_punned;

    // Perform some weird amount of work, that is not very different between consecutive tasks
    static _Thread_local volatile size_t some_local_work = 0;
    for (size_t i = 0; i != task % 3; ++i) some_local_work = some_local_work + i * i;

    size_t count_populated = atomic_fetch_add(&context->counter, 1);
    context->visited[count_populated] = task;
}

/**
 *  @brief Spawns 3x more workers than cores and drives an uneven dynamic workload through them.
 *
 *  Oversubscription forces preemption mid-claim, so this is the test that catches lost or
 *  double-claimed tasks in the dynamic scheduler's cursor arithmetic.
 */
static void test_for_n_dynamic_oversubscribed(fu_capabilities_t mask) {
    const size_t oversubscription = 3;

    fu_pool_t pool = NULL;
    if (!expect_(fu_pool_new("test_oversubscribed", mask, &pool) == fu_success_k)) return;

    size_t threads = 0;
    if (fu_logical_cores_count(machine_topology, &threads) != fu_success_k || threads == 0) threads = 4;

    if (!expect_(fu_pool_spawn(machine_topology, pool, spawnable_threads(threads * oversubscription),
                               fu_caller_inclusive_k) == fu_success_k)) {
        fu_pool_delete(pool);
        return;
    }

    size_t *visited = calloc(default_parallel_tasks_k, sizeof(size_t));
    struct for_n_context_t context = {.counter = 0, .visited = visited};

    fu_pool_for_n_dynamic(pool, default_parallel_tasks_k, oversubscribed_callback, &context);
    expect_(atomic_load(&context.counter) == default_parallel_tasks_k);
    expect_(contains_iota(visited, default_parallel_tasks_k));

    free(visited);
    fu_pool_delete(pool);
}

/** Context for the @c for_slices test. */
struct for_slices_context_t {
    atomic_uint *executions;
    size_t n;
    atomic_size_t calls;
    atomic_bool bounds_violated;
};

/** Bumps a per-index execution counter for the run, flagging out-of-bounds ones. */
static void for_slices_callback(void *context_punned, size_t first, size_t count, size_t thread,
                                size_t compute_domain) {
    (void)thread;
    (void)compute_domain;
    struct for_slices_context_t *context = (struct for_slices_context_t *)context_punned;
    atomic_fetch_add(&context->calls, 1);
    if (first + count > context->n) {
        atomic_store(&context->bounds_violated, true);
        return;
    }
    for (size_t i = 0; i != count; ++i) atomic_fetch_add(&context->executions[first + i], 1);
}

/** @c for_slices partitions [0, N) into in-bounds runs, calling every thread exactly once. */
static void test_for_slices_partitions_the_range(fu_capabilities_t mask) {
    fu_pool_t pool = spawn_default_pool("test_for_slices", mask, fu_caller_inclusive_k);
    if (!pool) return;

    size_t const n = 1000;
    atomic_uint *executions = calloc(n, sizeof(atomic_uint));
    struct for_slices_context_t context = {.executions = executions, .n = n};

    size_t threads = 0;
    expect_(fu_pool_for_slices(pool, n, for_slices_callback, &context) == fu_success_k);
    expect_(fu_pool_threads_count(pool, &threads) == fu_success_k);

    // Every thread is dispatched exactly once, whether or not it drew any tasks.
    expect_(!atomic_load(&context.bounds_violated));
    expect_(atomic_load(&context.calls) == threads);
    for (size_t i = 0; i < n; ++i) expect_(atomic_load(&executions[i]) == 1);

    free(executions);
    fu_pool_delete(pool);
}

/**
 *  @brief A sleeping pool must wake on the next dispatch with no tasks lost.
 *
 *  @c fu_pool_nap and @c fu_pool_sleep park the workers; the following @c for_n is itself the
 *  wake-up call, and every task must still run exactly once after either.
 */
static void test_sleep_then_wake_loses_nothing(fu_capabilities_t mask) {
    fu_pool_t pool = spawn_default_pool("test_sleep", mask, fu_caller_inclusive_k);
    if (!pool) return;

    size_t *visited = calloc(default_parallel_tasks_k, sizeof(size_t));
    struct for_n_context_t context = {.counter = 0, .visited = visited};

    // Each batch naps the workers, then the dispatch itself must wake them - exactly once per task.
    for (size_t batch = 0; batch != 2; ++batch) {
        if (batch % 2) fu_pool_sleep(pool, batch);
        else fu_pool_nap(pool);
        atomic_store(&context.counter, 0);
        fu_pool_for_n(pool, default_parallel_tasks_k, for_n_callback, &context);
        expect_(atomic_load(&context.counter) == default_parallel_tasks_k);
        expect_(contains_iota(visited, default_parallel_tasks_k));
    }

    free(visited);
    fu_pool_delete(pool);
}

/** Tasks each dispatch on the shared pool runs. */
static const size_t contended_tasks_k = 100;

/** Context for the refusal test: the shared pool, and what its dispatchers saw. */
struct contended_context_t {
    fu_pool_t pool;
    size_t threads_count;
    atomic_size_t admitted;
    atomic_size_t refused;
    atomic_size_t holders;
    atomic_size_t overlaps;
    atomic_size_t tasks;
};

/** Counts one task on the shared pool, and any task of another dispatch running beside it. */
static void count_contended_task(void *context_punned, size_t task, size_t thread, size_t compute_domain) {
    struct contended_context_t *context = (struct contended_context_t *)context_punned;
    // One dispatch runs at most one task per thread at a time, so more holders mean two overlap
    if (atomic_fetch_add(&context->holders, 1) >= context->threads_count) atomic_fetch_add(&context->overlaps, 1);
    atomic_fetch_add(&context->tasks, 1);
    atomic_fetch_sub(&context->holders, 1);
}

/** Dispatches on the shared pool from inside a dispatch on it, both ways, counting the refusals. */
static void dispatch_from_inside(void *context_punned, size_t thread, size_t compute_domain) {
    struct contended_context_t *context = (struct contended_context_t *)context_punned;
    fu_generation_t generation = 1;
    if (fu_pool_for_n(context->pool, contended_tasks_k, count_contended_task, context) == fu_contended_k &&
        fu_pool_unsafe_for_threads(context->pool, dispatch_from_inside, context, &generation) == fu_contended_k &&
        generation == 0)
        atomic_fetch_add(&context->refused, 1);
}

/** Dispatches on the shared pool from another pool's thread, counting admissions and refusals. */
static void dispatch_beside(void *context_punned, size_t round, size_t thread, size_t compute_domain) {
    struct contended_context_t *context = (struct contended_context_t *)context_punned;
    fu_status_t const status = fu_pool_for_n(context->pool, contended_tasks_k, count_contended_task, context);
    if (status == fu_success_k) atomic_fetch_add(&context->admitted, 1);
    else if (status == fu_contended_k) atomic_fetch_add(&context->refused, 1);
}

/**
 *  @brief A pool refuses a dispatch while it runs another, and runs every dispatch it admits.
 *
 *  A dispatch from inside the pool's own fork would wait on itself, so every thread of it must be
 *  answered @c fu_contended_k at once, by the blocking and the split calls alike, running nothing.
 *  The threads of a second pool then dispatch on the first concurrently: no task of one admitted
 *  dispatch may meet another's, and each admitted dispatch must run all of its tasks.
 */
static void test_pool_refuses_a_dispatch_while_running_another(fu_capabilities_t mask) {
    fu_pool_t pool = spawn_default_pool("test_refusal", mask, fu_caller_inclusive_k);
    if (!pool) return;

    struct contended_context_t context = {.pool = pool};
    expect_(fu_pool_threads_count(pool, &context.threads_count) == fu_success_k);
    expect_(fu_pool_for_threads(pool, dispatch_from_inside, &context) == fu_success_k);
    expect_(atomic_load(&context.refused) == context.threads_count);
    expect_(atomic_load(&context.tasks) == 0);

    size_t const rounds = scaled_iterations(64);
    atomic_store(&context.refused, 0);
    fu_pool_t dispatchers = spawn_default_pool("test_dispatchers", mask, preferred_exclusivity());
    if (dispatchers) {
        expect_(fu_pool_for_n(dispatchers, rounds, dispatch_beside, &context) == fu_success_k);
        expect_(atomic_load(&context.admitted) + atomic_load(&context.refused) == rounds);
        expect_(atomic_load(&context.admitted) != 0);
        expect_(atomic_load(&context.overlaps) == 0);
        expect_(atomic_load(&context.tasks) == atomic_load(&context.admitted) * contended_tasks_k);
    }
    fu_pool_delete(dispatchers);
    fu_pool_delete(pool);
}

/** What the call thread 0 runs shares with the test thread. */
struct nested_context_t {

    fu_pool_t pool;
    size_t *visited;
    atomic_size_t counter;
    atomic_size_t inner_counter;

    /** Zero while the call runs, one once it stored its status. */
    atomic_int status;
};

static void count_inner_task(void *context_punned, size_t task, size_t thread, size_t compute_domain) {
    struct nested_context_t *context = (struct nested_context_t *)context_punned;
    atomic_fetch_add(&context->inner_counter, 1);
}

static void record_outer_task(void *context_punned, size_t task, size_t thread, size_t compute_domain) {
    struct nested_context_t *context = (struct nested_context_t *)context_punned;
    context->visited[atomic_fetch_add(&context->counter, 1)] = task;
    // Thread 0 forks again from inside its slice of this fork
    if (thread == 0 && task == 0) fu_pool_for_n_dynamic(context->pool, contended_tasks_k, count_inner_task, context);
}

static void run_call_on_thread_zero(void *context_punned, size_t thread, size_t compute_domain) {
    struct nested_context_t *context = (struct nested_context_t *)context_punned;
    if (thread != 0) return;
    fu_pool_for_n(context->pool, default_parallel_tasks_k, record_outer_task, context);
    atomic_store_explicit(&context->status, 1, memory_order_release);
}

/** Thread 0 runs a whole call on an exclusive pool, forking it two levels deep, while its caller
 *  only polls; a zero-token join then frees the pool for the next dispatch. */
static void test_forks_from_thread_zero(fu_capabilities_t mask) {
    fu_pool_t pool = spawn_default_pool("test_forks_from_thread_zero", mask, fu_caller_exclusive_k);
    if (!pool) return;
    size_t *visited = calloc(default_parallel_tasks_k, sizeof(size_t));
    struct nested_context_t context = {.pool = pool, .visited = visited, .counter = 0, .inner_counter = 0, .status = 0};
    fu_generation_t generation = 0;
    if (expect_(fu_pool_unsafe_for_threads(pool, run_call_on_thread_zero, &context, &generation) == fu_success_k)) {
        while (atomic_load_explicit(&context.status, memory_order_acquire) == 0) sched_yield();
        fu_pool_unsafe_join(pool, 0);
        expect_(atomic_load(&context.counter) == default_parallel_tasks_k);
        expect_(contains_iota(visited, default_parallel_tasks_k));
        expect_(atomic_load(&context.inner_counter) == contended_tasks_k);
        struct for_n_context_t tasks = {.counter = 0, .visited = visited};
        expect_(fu_pool_for_n(pool, default_parallel_tasks_k, for_n_callback, &tasks) == fu_success_k);
    }
    free(visited);
    fu_pool_delete(pool);
}

/** What a call on an exclusive pool shares with the thread that frees the pool once it is final. */
struct freed_by_waiter_context_t {

    /** The exclusive pool thread 0 dispatches to and thread 1 frees. */
    fu_pool_t pool;

    /** What @c fu_pool_unsafe_for_threads answered. */
    fu_status_t submitted;

    /** Zero while the call runs, one once thread 0 finished it. */
    atomic_int status;
};

static void finish_call_on_thread_zero(void *context_punned, size_t thread, size_t compute_domain) {
    struct freed_by_waiter_context_t *context = (struct freed_by_waiter_context_t *)context_punned;
    if (thread == 0) atomic_store_explicit(&context->status, 1, memory_order_release);
}

/** Thread 0 submits the call and returns, while thread 1 waits for it and frees its pool. */
static void submit_or_free(void *context_punned, size_t thread, size_t compute_domain) {
    struct freed_by_waiter_context_t *context = (struct freed_by_waiter_context_t *)context_punned;
    if (thread == 0) {
        fu_generation_t generation = 0;
        context->submitted =
            fu_pool_unsafe_for_threads(context->pool, finish_call_on_thread_zero, context, &generation);
        // A refused call never reaches thread 0, so the waiter must not wait for it
        if (context->submitted != fu_success_k) atomic_store_explicit(&context->status, 1, memory_order_release);
        return;
    }
    while (atomic_load_explicit(&context->status, memory_order_acquire) == 0) sched_yield();
    fu_pool_unsafe_join(context->pool, 0);
    fu_pool_delete(context->pool);
}

/** Thread 0 of an exclusive pool finishes a call whose waiter frees the pool while the submitter
 *  still returns from the dispatch, which must touch nothing of the pool after. */
static void test_pool_freed_while_its_submitter_returns(fu_capabilities_t mask) {
    fu_pool_t dispatchers = NULL;
    if (!expect_(fu_pool_new("test_freeing_dispatchers", mask, &dispatchers) == fu_success_k &&
                 fu_pool_spawn(machine_topology, dispatchers, 2, fu_caller_inclusive_k) == fu_success_k)) {
        fu_pool_delete(dispatchers);
        return;
    }
    size_t const rounds = scaled_iterations(64);
    for (size_t round = 0; round != rounds; ++round) {
        fu_pool_t pool = spawn_default_pool("test_freed_by_waiter", mask, fu_caller_exclusive_k);
        if (!pool) break;
        // A sleeping pool's dispatch also wakes the kernel's waiters, before the call can finish
        if (round % 2) fu_pool_sleep(pool, 1);
        struct freed_by_waiter_context_t context = {.pool = pool, .submitted = fu_invalid_argument_k, .status = 0};
        expect_(fu_pool_for_threads(dispatchers, submit_or_free, &context) == fu_success_k);
        expect_(context.submitted == fu_success_k);
    }
    fu_pool_delete(dispatchers);
}

/**
 *  @brief Topology counts must be non-zero, levels dense, and cores partitioned exactly once.
 *
 *  A compute level ordinal at or past the level count means the dense ranking leaked, and a core
 *  counted zero or twice across domains means the pools would over- or under-subscribe it.
 */
static void test_topology_counts_and_core_partition(fu_capabilities_t mask) {
    (void)mask;
    size_t cores = 0, compute_domains = 0, compute_levels = 0;
    expect_(fu_logical_cores_count(machine_topology, &cores) == fu_success_k);
    expect_(fu_compute_domains_count(machine_topology, &compute_domains) == fu_success_k);
    expect_(fu_compute_levels_count(machine_topology, &compute_levels) == fu_success_k);
    expect_(cores != 0 && compute_domains != 0 && compute_levels != 0);
    expect_(compute_levels <= compute_domains);

    size_t cores_across_domains = 0;
    for (size_t i = 0; i < compute_domains; ++i) {
        size_t domain_cores = 0, domain_level = 0;
        expect_(fu_logical_cores_count_in(machine_topology, i, &domain_cores) == fu_success_k);
        expect_(domain_cores != 0);
        expect_(fu_compute_level_in(machine_topology, i, &domain_level) == fu_success_k);
        expect_(domain_level < compute_levels);
        cores_across_domains += domain_cores;
    }
    expect_(cores_across_domains == cores);
}

/** Every memory domain id must be a valid allocator input, its RAM within the machine total. */
static void test_topology_memory_bounds(fu_capabilities_t mask) {
    (void)mask;
    size_t memory_domains = 0, total_ram = 0;
    expect_(fu_memory_domains_count(machine_topology, &memory_domains) == fu_success_k && memory_domains != 0);

    expect_(fu_volume_ram(machine_topology, &total_ram) == fu_success_k);
    for (size_t i = 0; i < memory_domains; ++i) {
        fu_memory_domain_id_t identifier = -1;
        size_t domain_ram = 0;
        expect_(fu_memory_domain_id_at_index(machine_topology, i, &identifier) == fu_success_k && identifier >= 0);
        expect_(fu_volume_ram_in(machine_topology, i, &domain_ram) == fu_success_k);
        expect_(total_ram == 0 || domain_ram <= total_ram);
    }
    // An index past the end is a reported refusal, never a bogus id.
    fu_memory_domain_id_t past_end = -1;
    expect_(fu_memory_domain_id_at_index(machine_topology, memory_domains + 100, &past_end) != fu_success_k);
}

/** @c fu_fabric_harvest must fill every reachable edge with sane numbers and keep the SLIT
 *  convention: no row's distance may undercut its own local domain. Runs once from @c main, not in
 *  the battery - the harvest takes seconds and is identical under every mask. */
static void test_fabric_harvest_fills_edges(fu_capabilities_t mask) {
    fu_pool_t pool = spawn_default_pool("test_fabric", mask, preferred_exclusivity());
    if (!pool) return;
    fu_fabric_t fabric = NULL;
    if (!expect_(fu_fabric_new(&fabric) == fu_success_k)) {
        fu_pool_delete(pool);
        return;
    }

    size_t latency = 1, bandwidth = 0, distance = 0, levels = 0;
    // ? Unharvested: zeros everywhere, and a single tier
    expect_(fu_fabric_memory_latency(fabric, 0, 0, &latency) == fu_success_k && latency == 0);
    expect_(fu_fabric_memory_levels_count(fabric, &levels) == fu_success_k && levels == 1);

    if (fu_fabric_harvest(machine_topology, pool, fabric) != fu_success_k) {
        // ? An unpinned pool declines a machine of several domains and measures just one.
        fu_capabilities_t spawned_with = 0;
        size_t memory_domains = 0, compute_domains = 0;
        expect_(fu_pool_capabilities(pool, &spawned_with) == fu_success_k);
        expect_((spawned_with & fu_capability_place_memory_on_domain_k) == 0);
        expect_(fu_memory_domains_count(machine_topology, &memory_domains) == fu_success_k);
        expect_(fu_compute_domains_count(machine_topology, &compute_domains) == fu_success_k);
        expect_(memory_domains > 1 || compute_domains > 1);
    }
    else {
        size_t local = 0;
        expect_(fu_local_memory_of(machine_topology, 0, &local) == fu_success_k);
        expect_(fu_fabric_memory_latency(fabric, 0, local, &latency) == fu_success_k && latency != 0);
        expect_(fu_fabric_memory_bandwidth(fabric, 0, local, &bandwidth) == fu_success_k && bandwidth != 0);
        expect_(fu_fabric_memory_distance(fabric, 0, local, &distance) == fu_success_k && distance == 10);
        expect_(fu_fabric_memory_levels_count(fabric, &levels) == fu_success_k && levels >= 1);

        // Per the SLIT convention no row's distance may undercut its own local domain.
        size_t memory_domains = 0, compute_domains = 0;
        expect_(fu_memory_domains_count(machine_topology, &memory_domains) == fu_success_k);
        expect_(fu_compute_domains_count(machine_topology, &compute_domains) == fu_success_k);
        for (size_t c = 0; c < compute_domains; ++c) {
            size_t row_local = 0, local_distance = 0, edge = 0;
            expect_(fu_local_memory_of(machine_topology, c, &row_local) == fu_success_k);
            expect_(fu_fabric_memory_distance(fabric, c, row_local, &local_distance) == fu_success_k);
            for (size_t m = 0; m < memory_domains && local_distance != 0; ++m)
                expect_(fu_fabric_memory_distance(fabric, c, m, &edge) == fu_success_k && edge >= local_distance);
        }
    }
    fu_fabric_delete(fabric);
    fu_pool_delete(pool);
}

/**
 *  @brief A pool's effective capability mask is the request narrowed by the machine.
 *
 *  @c fu_pool_new may drop bits the hardware lacks, but must never invent one that neither the
 *  caller requested nor the runtime reported - otherwise a pool could claim a waiter it cannot run.
 */
static void test_pool_capabilities_only_narrow(fu_capabilities_t mask) {
    // The effective mask only exists once a spawn picks the concrete pool, so an unspawned pool
    // reports `fu_not_spawned_k` rather than a zero that would satisfy the subset test vacuously.
    fu_pool_t unspawned = NULL;
    if (!expect_(fu_pool_new("test_unspawned", mask, &unspawned) == fu_success_k)) return;
    fu_capabilities_t premature = 0;
    expect_(fu_pool_capabilities(unspawned, &premature) == fu_not_spawned_k);
    fu_pool_delete(unspawned);

    fu_pool_t pool = spawn_default_pool("test_narrowing", mask, fu_caller_inclusive_k);
    if (!pool) return;
    fu_capabilities_t effective = 0;
    expect_(fu_pool_capabilities(pool, &effective) == fu_success_k);
    expect_((effective & ~(mask & fu_runtime_capabilities())) == 0);
    fu_pool_delete(pool);
}

/**
 *  @brief Per-domain worker counts must sum to the pool total, with contiguous global numbering.
 *
 *  @c fu_pool_locate_thread_in maps a global thread id to its offset within a compute domain; the
 *  first id of each domain must localize to 0 and the last to `count - 1`, or the distributed
 *  dispatch would address the wrong worker cells.
 */
static void test_pool_domain_accounting(fu_capabilities_t mask) {
    fu_pool_t pool = spawn_default_pool("test_accounting", mask, fu_caller_inclusive_k);
    if (!pool) return;

    size_t threads = 0, domains = 0;
    expect_(fu_pool_threads_count(pool, &threads) == fu_success_k);
    expect_(fu_pool_compute_domains_count(pool, &domains) == fu_success_k && domains != 0);

    size_t prefix = 0;
    for (size_t domain = 0; domain < domains; ++domain) {
        size_t local_threads = 0, first_local = 0, last_local = 0;
        if (!expect_(fu_pool_threads_count_in(pool, domain, &local_threads) == fu_success_k && local_threads != 0))
            break;
        // Workers are numbered contiguously per domain, so prefix boundaries must localize to 0.
        expect_(fu_pool_locate_thread_in(pool, prefix, domain, &first_local) == fu_success_k && first_local == 0);
        expect_(fu_pool_locate_thread_in(pool, prefix + local_threads - 1, domain, &last_local) == fu_success_k &&
                last_local == local_threads - 1);
        prefix += local_threads;
    }
    expect_(prefix == threads);

    // One past the last domain is refused rather than read out of bounds.
    size_t past_the_end = 0;
    expect_(fu_pool_threads_count_in(pool, domains, &past_the_end) == fu_invalid_argument_k);
    expect_(fu_pool_locate_thread_in(pool, 0, domains, &past_the_end) == fu_invalid_argument_k);

    fu_pool_delete(pool);
}

/** Round-trips both allocation shapes of @p bytes on every memory domain in turn. */
static void check_allocations_round_trip(size_t bytes) {
    size_t domains = 0;
    expect_(fu_memory_domains_count(machine_topology, &domains) == fu_success_k);
    for (size_t index = 0; index < domains; ++index) {
        fu_memory_domain_id_t domain_id = -1;
        expect_(fu_memory_domain_id_at_index(machine_topology, index, &domain_id) == fu_success_k);

        unsigned char *plain = NULL;
        if (!expect_(fu_allocate_on_domain_id(domain_id, bytes, (void **)&plain) == fu_success_k)) continue;
        memset(plain, 0x5A, bytes);
        expect_(plain[0] == 0x5A && plain[bytes - 1] == 0x5A);
        fu_free_on_domain_id(domain_id, plain, bytes);

        size_t allocated = 0, page = 0;
        unsigned char *sized = NULL;
        if (!expect_(fu_allocate_at_least_on_domain_id(domain_id, bytes, &allocated, &page, (void **)&sized) ==
                     fu_success_k))
            continue;
        expect_(allocated >= bytes);
        memset(sized, 0x5A, allocated);
        fu_free_on_domain_id(domain_id, sized, allocated);
    }
}

/**
 *  @brief Every domain allocator must round-trip on every machine, placement or not.
 *
 *  Where NUMA placement exists the pages land on the requested domain; where it does not, the
 *  allocators fall back to the heap - so allocate, touch, and free must succeed everywhere, for
 *  both exact-size and at-least-size shapes.
 */
static void test_allocations_on_every_memory_domain(fu_capabilities_t mask) {
    (void)mask;
    size_t domains = 0;
    expect_(fu_memory_domains_count(machine_topology, &domains) == fu_success_k && domains != 0);

    // 8 MB crosses the 2 MB huge-page ladder threshold, so the second size exercises the
    // MAP_HUGETLB / MAP_ALIGNED_SUPER attempts and their base-page fallbacks.
    size_t const sizes[] = {1u << 20, 8u << 20};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(*sizes); ++s) check_allocations_round_trip(sizes[s]);
}

/**
 *  @brief One symmetric mapping must stripe every memory domain at a uniform stride.
 *
 *  Each slice must be independently writable, and the reported stride, domain count, and total must
 *  agree - a mismatch means slices alias or the mapping under-covers the topology.
 */
static void test_symmetric_allocation_stripes_every_domain(fu_capabilities_t mask) {
    (void)mask;
    size_t domains = 0;
    expect_(fu_memory_domains_count(machine_topology, &domains) == fu_success_k && domains != 0);

    size_t stride = 0, mapped_domains = 0, total = 0, page = 0;
    unsigned char *base = NULL;
    if (!expect_(fu_allocate_symmetric(machine_topology, 4096, &stride, &mapped_domains, &total, &page,
                                       (void **)&base) == fu_success_k))
        return;
    expect_(mapped_domains == domains);
    if (expect_(stride >= 4096) && expect_(total == mapped_domains * stride))
        for (size_t d = 0; d < mapped_domains; ++d) {
            unsigned char *slice = base + d * stride;
            memset(slice, (int)(d + 1), 4096);
            expect_(slice[0] == (unsigned char)(d + 1) && slice[4095] == (unsigned char)(d + 1));
        }
    fu_free_symmetric(base, total);
}

/* GCC nested functions extension test */
#if defined(__GNUC__) && !defined(__clang__)

/*  Alpine's GCC enables `-Wtrampolines` by default. */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wtrampolines"

/** The C ABI accepts a GCC nested function as the callback, trampoline and all. */
static void test_gcc_nested_functions_serve_as_callbacks(fu_capabilities_t mask) {
    fu_pool_t pool = spawn_default_pool("test_gcc_nested", mask, fu_caller_inclusive_k);
    if (!pool) return;

    atomic_size_t counter = 0;
    atomic_bool out_of_bounds = false;
    size_t num_tasks = 100;

    // GCC nested function - captures local variables
    __extension__ void nested_callback(void *context, size_t task, size_t thread, size_t compute_domain) {
        (void)context;
        (void)thread;
        (void)compute_domain;
        atomic_fetch_add(&counter, 1);
        if (task >= num_tasks) atomic_store(&out_of_bounds, true);
    }

    expect_(fu_pool_for_n(pool, num_tasks, nested_callback, NULL) == fu_success_k);
    expect_(atomic_load(&counter) == num_tasks);
    expect_(!atomic_load(&out_of_bounds));
    fu_pool_delete(pool);
}

#pragma GCC diagnostic pop

#endif // defined(__GNUC__) && !defined(__clang__)

/* Clang blocks extension test */
#if defined(__clang__) && defined(__BLOCKS__)

#include <Block.h>

typedef void (^task_block_t)(void *, size_t, size_t, size_t);

struct block_wrapper {
    task_block_t block;
};

/** Unwraps the heap-copied block from the context pointer and invokes it. */
static void block_callback_wrapper(void *context_punned, size_t task, size_t thread, size_t compute_domain) {
    struct block_wrapper *wrapper = (struct block_wrapper *)context_punned;
    wrapper->block(NULL, task, thread, compute_domain);
}

/** The C ABI accepts a heap-copied Clang block through a small wrapper callback. */
static void test_clang_blocks_serve_as_callbacks(fu_capabilities_t mask) {
    fu_pool_t pool = spawn_default_pool("test_clang_blocks", mask, fu_caller_inclusive_k);
    if (!pool) return;

    __block atomic_size_t counter = 0;
    __block atomic_bool out_of_bounds = false;
    size_t num_tasks = 100;

    // Clang block - captures local variables with __block
    task_block_t my_block = ^(void *ctx, size_t task, size_t thread, size_t compute_domain) {
      (void)ctx;
      (void)thread;
      (void)compute_domain;
      atomic_fetch_add(&counter, 1);
      if (task >= num_tasks) atomic_store(&out_of_bounds, true);
    };

    task_block_t heap_block = Block_copy(my_block);
    struct block_wrapper wrapper = {.block = heap_block};

    fu_pool_for_n(pool, num_tasks, block_callback_wrapper, &wrapper);

    Block_release(heap_block);

    expect_(atomic_load(&counter) == num_tasks);
    expect_(!atomic_load(&out_of_bounds));
    fu_pool_delete(pool);
}

#endif // defined(__clang__) && defined(__BLOCKS__)

/** Runs every case under one capability @p mask , labelled <tt>c.<case>.<mask></tt> by its names. */
static void run_battery(fu_capabilities_t mask) {
    static struct {
        char const *name;
        void (*function)(fu_capabilities_t);
        bool needs_os_threads;
    } const cases[] = {
        {"test_spawn_rejects_zero_threads", test_spawn_rejects_zero_threads, false},
        {"test_spawn_succeeds_at_full_width", test_spawn_succeeds_at_full_width, false},
        {"test_caller_exclusivity_is_queried_not_cached", test_caller_exclusivity_is_queried_not_cached, false},
        {"test_per_compute_domain_pools", test_per_compute_domain_pools, false},
        {"test_for_threads_reaches_every_worker", test_for_threads_reaches_every_worker, false},
        {"test_generation_polling_on_an_exclusive_pool", test_generation_polling_on_an_exclusive_pool, false},
        {"test_for_n_across_uncomfortable_sizes", test_for_n_across_uncomfortable_sizes, false},
        {"test_for_n_visits_each_task_once_and_again", test_for_n_visits_each_task_once_and_again, false},
        {"test_for_slices_partitions_the_range", test_for_slices_partitions_the_range, false},
        {"test_for_n_dynamic_covers_uneven_work", test_for_n_dynamic_covers_uneven_work, false},
        {"test_for_n_dynamic_oversubscribed", test_for_n_dynamic_oversubscribed, false},
        {"test_sleep_then_wake_loses_nothing", test_sleep_then_wake_loses_nothing, false},
        {"test_pool_refuses_a_dispatch_while_running_another", test_pool_refuses_a_dispatch_while_running_another,
         false},
        {"test_forks_from_thread_zero", test_forks_from_thread_zero, true},
        {"test_pool_freed_while_its_submitter_returns", test_pool_freed_while_its_submitter_returns, true},
        {"test_topology_counts_and_core_partition", test_topology_counts_and_core_partition, false},
        {"test_topology_memory_bounds", test_topology_memory_bounds, false},
        {"test_pool_capabilities_only_narrow", test_pool_capabilities_only_narrow, false},
        {"test_pool_domain_accounting", test_pool_domain_accounting, false},
        {"test_allocations_on_every_memory_domain", test_allocations_on_every_memory_domain, false},
        {"test_symmetric_allocation_stripes_every_domain", test_symmetric_allocation_stripes_every_domain, false},
#if defined(__GNUC__) && !defined(__clang__)
        {"test_gcc_nested_functions_serve_as_callbacks", test_gcc_nested_functions_serve_as_callbacks, false},
#endif
#if defined(__clang__) && defined(__BLOCKS__)
        {"test_clang_blocks_serve_as_callbacks", test_clang_blocks_serve_as_callbacks, false},
#endif
    };

    static struct {
        fu_capabilities_t bit;
        char const *name;
    } const bit_names[] = {
        {fu_capability_os_threads_k, "fu_capability_os_threads_k"},
        {fu_capability_topology_k, "fu_capability_topology_k"},
        {fu_capability_place_memory_on_domain_k, "fu_capability_place_memory_on_domain_k"},
        {fu_capability_x86_pause_k, "fu_capability_x86_pause_k"},
        {fu_capability_x86_tpause_k, "fu_capability_x86_tpause_k"},
        {fu_capability_x86_cldemote_k, "fu_capability_x86_cldemote_k"},
        {fu_capability_arm64_yield_k, "fu_capability_arm64_yield_k"},
        {fu_capability_arm64_wfet_k, "fu_capability_arm64_wfet_k"},
        {fu_capability_arm64_dc_cvac_k, "fu_capability_arm64_dc_cvac_k"},
        {fu_capability_arm64_lse_k, "fu_capability_arm64_lse_k"},
        {fu_capability_arm64_rcpc_k, "fu_capability_arm64_rcpc_k"},
        {fu_capability_riscv64_pause_k, "fu_capability_riscv64_pause_k"},
        {fu_capability_riscv64_wrs_k, "fu_capability_riscv64_wrs_k"},
        {fu_capability_riscv64_zicbom_k, "fu_capability_riscv64_zicbom_k"},
        {fu_capability_ppc64_yield_k, "fu_capability_ppc64_yield_k"},
        {fu_capability_ppc64_pause_k, "fu_capability_ppc64_pause_k"},
    };

    char argument[1024] = "";
    size_t argument_length = 0;
    for (size_t i = 0; i < sizeof(bit_names) / sizeof(bit_names[0]); ++i) {
        if ((mask & bit_names[i].bit) != bit_names[i].bit) continue;
        argument_length += (size_t)snprintf(argument + argument_length, sizeof(argument) - argument_length, "%s%s",
                                            argument_length ? " | " : "", bit_names[i].name);
    }
    if (!argument_length) snprintf(argument, sizeof(argument), "fu_capabilities_unknown_k");

    bool const os_threads = (fu_comptime_capabilities() & fu_capability_os_threads_k) != 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        char label[1280];
        snprintf(label, sizeof(label), "%s(%s)", cases[i].name, argument);
        start_test_case(label);
        if (cases[i].needs_os_threads && !os_threads) {
            finish_test_case("built without FORKUNION_WITH_OS_THREADS");
            continue;
        }
        cases[i].function(mask);
        finish_test_case(NULL);
    }
}

int main(int argc, char **argv) {
    printf("ForkUnion %d.%d.%d\n", fu_version_major(), fu_version_minor(), fu_version_patch());

    fu_capabilities_t const comptime_mask = fu_comptime_capabilities();
    fu_capabilities_t const runtime_mask = fu_runtime_capabilities();

    if (fu_topology_new(&machine_topology) != fu_success_k) {
        fprintf(stderr, "Failed to probe machine topology\n");
        return EXIT_FAILURE;
    }

    char comptime_mask_name[FORKUNION_CAPABILITIES_NAME_CAPACITY],
        runtime_mask_name[FORKUNION_CAPABILITIES_NAME_CAPACITY];
    size_t comptime_name_length = 0, runtime_name_length = 0;
    if (fu_name_capabilities(comptime_mask, comptime_mask_name, sizeof(comptime_mask_name), &comptime_name_length) !=
        fu_success_k)
        comptime_mask_name[0] = '\0';
    if (fu_name_capabilities(runtime_mask, runtime_mask_name, sizeof(runtime_mask_name), &runtime_name_length) !=
        fu_success_k)
        runtime_mask_name[0] = '\0';

    size_t cores = 0, memory_domains = 0, compute_domains = 0;
    if (fu_logical_cores_count(machine_topology, &cores) != fu_success_k ||
        fu_memory_domains_count(machine_topology, &memory_domains) != fu_success_k ||
        fu_compute_domains_count(machine_topology, &compute_domains) != fu_success_k) {
        fprintf(stderr, "Failed to describe the machine\n");
        fu_topology_delete(machine_topology);
        return EXIT_FAILURE;
    }
    printf("- Compiled for: %s\n", comptime_mask_name);
    printf("- This machine: %s\n", runtime_mask_name);
    printf("- Logical cores: %zu\n", cores);
    printf("- Memory domains: %zu\n", memory_domains);
    printf("- Compute domains: %zu\n", compute_domains);
    start_test_run(argc, argv);

    // One entry per silicon-real cell of the shim's `select_pool` cascade, hints included, so every
    // curated pool variant a machine can offer is constructed and dispatched at least once.
    fu_capabilities_t const yield_variants[] = {
        fu_capabilities_unknown_k,
        fu_capability_x86_pause_k,
        fu_capability_x86_tpause_k,
        fu_capability_x86_tpause_k | fu_capability_x86_cldemote_k, /* Tremont, SPR, GNR */
        fu_capability_arm64_yield_k,
        fu_capability_arm64_yield_k | fu_capability_arm64_dc_cvac_k | fu_capability_arm64_lse_k,
        fu_capability_arm64_yield_k | fu_capability_arm64_dc_cvac_k | fu_capability_arm64_lse_k |
            fu_capability_arm64_rcpc_k,
        fu_capability_arm64_wfet_k | fu_capability_arm64_dc_cvac_k | fu_capability_arm64_lse_k |
            fu_capability_arm64_rcpc_k,
        fu_capability_riscv64_pause_k,
        fu_capability_riscv64_wrs_k,
        fu_capability_riscv64_wrs_k | fu_capability_riscv64_zicbom_k, /* RVA23 mandates them together */
        fu_capability_ppc64_yield_k,
        fu_capability_ppc64_pause_k,
    };

    fu_capabilities_t const topology_variants[] = {
        comptime_mask & fu_capability_os_threads_k,
        fu_capability_os_threads_k | fu_capability_topology_k | fu_capability_place_memory_on_domain_k,
    };

    for (size_t i = 0; i < sizeof(yield_variants) / sizeof(*yield_variants); ++i) {
        fu_capabilities_t yield_variant = yield_variants[i];

        // A yield the machine lacks would be silently narrowed by `fu_pool_new`, so the battery
        // would mislabel which variant it exercised. Facility bits only need to be compiled in -
        // the runtime mask never carries them, and the library narrows the rest per pool.
        if ((yield_variant & runtime_mask) != yield_variant) continue;
        for (size_t j = 0; j < sizeof(topology_variants) / sizeof(*topology_variants); ++j) {
            fu_capabilities_t topology_variant = topology_variants[j];
            if ((topology_variant & comptime_mask) != topology_variant) continue;
            run_battery(yield_variant | topology_variant);
        }
    }

    // One-shot, outside the battery: the harvest takes seconds and is mask-independent. The full
    // comptime mask, as facility bits never appear in the runtime mask, and `fu_pool_new` narrows
    // the yields to what the machine offers.
    start_test_case("test_fabric_harvest_fills_edges"), test_fabric_harvest_fills_edges(comptime_mask),
        finish_test_case(NULL);

    fu_topology_delete(machine_topology);
    return finish_test_run();
}

#undef expect_
