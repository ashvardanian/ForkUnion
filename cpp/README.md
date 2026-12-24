# ForkUnion for C++

The native header-only pools, `flat_pool`, `colocated_pool` and `distributed_pool`, stay behind `<forkunion.hpp>`, as [Native Pools](#native-pools) documents.
They compile into your translation units, with every template, allocator and parallel iterator, while the [SDK](#precompiled-sdk) links one prebuilt archive and dispatches through its `fu_*` verbs.
A file never includes both `<forkunion/forkunion.hpp>` and `<forkunion.hpp>`, and the pre-commit hook refuses one that does.

## Native Pools

To integrate into your C++ project, either copy the `c/` and `include/` directories into your project and add both to the include path, add a Git submodule, or CMake.
The `forkunion.hpp` umbrella is a list of `#include`s; the implementation lives beside it in `include/forkunion/`, one header per concern, so a platform backend can be read or replaced on its own.
For a Git submodule, run:

```bash
git submodule add https://github.com/ashvardanian/ForkUnion.git extern/forkunion
```

Alternatively, using CMake:

```cmake
FetchContent_Declare(
    forkunion
    GIT_REPOSITORY https://github.com/ashvardanian/ForkUnion
    GIT_TAG v4.0.0-rc.1
)
FetchContent_MakeAvailable(forkunion)
target_link_libraries(your_target PRIVATE forkunion::header)
```

Then, include the header in your C++ code:

```cpp
#include <forkunion.hpp>    // `flat_pool_t`
#include <cstdio>           // `stderr`
#include <cstdlib>          // `EXIT_SUCCESS`

namespace fu = ashvardanian::forkunion;

int main() {
    alignas(fu::default_alignment_k) fu::flat_pool_t pool;
    if (fu::failed(pool.spawn(fu::allowed_cores_count()))) {
        std::fprintf(stderr, "Failed to fork the threads\n");
        return EXIT_FAILURE;
    }

    // Dispatch a callback to each thread in the pool, which refuses it while running another
    fu::status_t dispatched = fu::dispatched_status(pool.for_threads([&](std::size_t thread_index) noexcept {
        std::printf("Hello from thread # %zu (of %zu)\n", thread_index + 1, pool.threads_count());
    }));
    if (fu::failed(dispatched)) return EXIT_FAILURE;

    // Execute 1000 tasks in parallel, expecting them to have comparable runtimes
    // and mostly co-locating subsequent tasks on the same thread. Analogous to:
    //
    //      #pragma omp parallel for schedule(static)
    //      for (int i = 0; i < 1000; ++i) { ... }
    //
    // You can also think about it as a shortcut for the `for_slices` + `for`.
    dispatched = fu::dispatched_status(pool.for_n(1000, [](std::size_t task, fu::thread_in_domain_t) noexcept {
        std::printf("Running task %zu of 1000\n", task + 1);
    }));
    if (fu::failed(dispatched)) return EXIT_FAILURE;
    dispatched = fu::dispatched_status(pool.for_slices(1000, [](fu::tasks_range_t range, fu::thread_in_domain_t) noexcept {
        std::printf("Running run [%zu, %zu)\n", range.first, range.first + range.count);
    }));
    if (fu::failed(dispatched)) return EXIT_FAILURE;

    // Like `for_n`, but each thread greedily steals tasks, without waiting for  
    // the others or expecting individual tasks to have same runtimes. Analogous to:
    //
    //      #pragma omp parallel for schedule(dynamic, 1)
    //      for (int i = 0; i < 3; ++i) { ... }
    dispatched = fu::dispatched_status(pool.for_n_dynamic(3, [](std::size_t task, fu::thread_in_domain_t) noexcept {
        std::printf("Running dynamic task %zu of 3\n", task + 1);
    }));
    return fu::succeeded(dispatched) ? EXIT_SUCCESS : EXIT_FAILURE;
}
```

It provides [NUMA extensions](#numa).
That includes the `colocated_pool` analog of the `flat_pool` and the `domain_allocator_t` for allocating memory in a specific memory domain.
Those are out-of-the-box compatible with the higher-level APIs.
Most interestingly, for Big Data applications, a higher-level `distributed_pool` class addresses and balances the work across all compute domains.

> `domain_allocator_t` is backed by `linux_numa_allocator_t`, `freebsd_numa_allocator_t`, or `windows_numa_allocator_t`.

For advanced usage, refer to the [NUMA section below](#numa).
To link the pools precompiled instead, the [C++ SDK](#precompiled-sdk) wraps the C ABI in `fu::topology_t` and `fu::pool_t`, linked as `forkunion::cpp`.

### NUMA

The portable `domain_allocator_t` alias picks the right backend per platform - `linux_numa_allocator_t`, `freebsd_numa_allocator_t`, `windows_numa_allocator_t`, or a plain aligned fallback - each an STL-compatible allocator bound to one `memory_domain_id_t`.

Let's say you are building a Big Data application — brute-forcing Vector Search with the [NumKong](https://github.com/ashvardanian/NumKong) library — on a 2 dual-socket CPU system, the kind that powers production [USearch](https://github.com/unum-cloud/USearch/pulls) deployments.
The first part of that program may be responsible for sharding the incoming stream of data between distinct memory regions.
That part, in our simple example will be single-threaded:

```cpp
#include <vector>            // `std::vector`
#include <span>              // `std::span`
#include <forkunion.hpp>     // `linux_numa_allocator`, `machine_topology_t`, `distributed_pool_t`
#include <numkong/spatial.h> // `nk_angular_f32_best`, `nk_f64_t`

namespace fu = ashvardanian::forkunion;
using floats_alloc_t = fu::linux_numa_allocator<float>;

constexpr std::size_t dimensions = 768; /// Matches most BERT-like models
static std::vector<float, floats_alloc_t> first_half(floats_alloc_t(fu::memory_domain_id_t {0}));
static std::vector<float, floats_alloc_t> second_half(floats_alloc_t(fu::memory_domain_id_t {1}));
static fu::machine_topology_t machine_topology;
static fu::distributed_pool_t distributed_pool;

/// Dynamically shards incoming vectors across 2 nodes in a round-robin fashion.
void append(std::span<float, dimensions> vector) {
    bool put_in_second = first_half.size() > second_half.size();
    if (put_in_second) second_half.insert(second_half.end(), vector.begin(), vector.end());
    else first_half.insert(first_half.end(), vector.begin(), vector.end());
}
```

The concurrent part would involve spawning threads adjacent to every memory pool to find the best `search_result_t`.
The primary `search` function, in ideal world would look like this:

1. Each thread finds the best match within its "slice" of a compute domain, tracking the best distance and index in a local CPU register.
2. All threads in each compute domain atomically synchronize using a domain-local instance of `search_result_t`.
3. The main thread collects aggregates of partial results from all compute domains.

That is, however, overly complicated to implement.
Such tree-like hierarchical reductions are optimal in a theoretical sense.
Still, assuming the relative cost of spin-locking once at the end of a thread scope and the complexity of organizing the code, the more straightforward path is better.
A minimal example would look like this:

```cpp
/// On each compute domain we'll synchronize the threads
struct search_result_t {
    nk_f64_t best_distance {std::numeric_limits<nk_f64_t>::max()};
    std::size_t best_index {0};
};

inline search_result_t pick_best(search_result_t const& a, search_result_t const& b) noexcept {
    return a.best_distance < b.best_distance ? a : b;
}

/// Uses all CPU threads to search for the closest vector to the @p query.
search_result_t search(std::span<float, dimensions> query) {

    bool const need_to_spawn_threads = distributed_pool.threads_count() == 0;
    if (need_to_spawn_threads) {
        fu::status_t const harvested = machine_topology.harvest();
        assert(fu::succeeded(harvested) && "Failed to harvest NUMA topology");
        assert(machine_topology.memory_domains_count() == 2 && "Expected exactly 2 NUMA nodes");
        fu::status_t const spawned = distributed_pool.spawn(machine_topology);
        assert(fu::succeeded(spawned) && "Failed to spawn NUMA pools");
    }

    search_result_t result;
    fu::spin_mutex_t result_update; // ? Lighter `std::mutex` alternative w/out futexes

    std::size_t const first_vectors = first_half.size() / dimensions;
    std::size_t const total_vectors = first_vectors + second_half.size() / dimensions;

    auto slices = distributed_pool.for_slices(total_vectors,
        [&](fu::tasks_range_t tasks, fu::thread_in_domain_t) noexcept {

        search_result_t thread_local_result;
        for (std::size_t const task : tasks) {
            bool const in_second = task >= first_vectors;
            auto const &shard = in_second ? second_half : first_half;
            std::size_t const local_index = in_second ? task - first_vectors : task;

            nk_f64_t distance;
            nk_angular_f32_best(query.data(), shard.data() + local_index * dimensions, dimensions, &distance,
                                nk_cap_cpus_k, nullptr);
            thread_local_result = pick_best(thread_local_result, {distance, task});
        }

        // ! Still synchronizing over a shared mutex for brevity.
        std::lock_guard<fu::spin_mutex_t> lock(result_update);
        result = pick_best(result, thread_local_result);
    });
    slices.join();
    assert(fu::succeeded(fu::dispatched_status(slices)) && "The pool runs another dispatch");
    return result;
}
```

In a dream world, we would call `distributed_pool.for_n`, but there is no clean way to make the scheduling processes aware of the data distribution in an arbitrary application, so that's left to the user.
The `for_slices` helper pairs each run with a `fu::thread_in_domain_t` naming its compute domain, but slices follow the thread count rather than the shard boundary, so the callback above picks the shard per task.
For more flexibility around building higher-level low-latency systems, there are unsafe APIs expecting you to manually "join" the broadcasted calls: `unsafe_for_threads` returns a generation token, `is_complete` polls it without blocking, and `unsafe_join` blocks until that generation completes.

### Busy Waiting

Here's what "busy waiting" looks like in C++:

```cpp
while (!has_work_to_do())
    std::this_thread::yield();
```

On Linux, the `std::this_thread::yield()` translates into a `sched_yield` system call, which means context switching to the kernel and back.
Instead, you can replace the `standard_yield_t` wrapper with a platform-specific micro-wait instruction, which is much cheaper.
Those instructions, like [`WFET` on Arm](https://developer.arm.com/documentation/ddi0602/2025-03/Base-Instructions/WFET--Wait-for-event-with-timeout-), generally hint the CPU to transition to a low-power state.

| Wrapper           | ISA          | Instruction           | Privileges |
| :---------------- | :----------- | :-------------------- | :--------- |
| `x86_pause_t`     | x86          | `PAUSE`               | R3         |
| `x86_tpause_t`    | x86+WAITPKG  | `UMONITOR`+`UMWAIT`   | R3         |
| `arm64_yield_t`   | AArch64      | `YIELD`               | EL0        |
| `arm64_wfe_t`     | AArch64      | `LDAXR`+`WFE`         | EL0        |
| `arm64_wfet_t`    | AArch64+WFXT | `WFET`                | EL0        |
| `riscv64_pause_t` | RISC-V       | `PAUSE`               | U          |
| `riscv64_wrs_t`   | RISC-V+Zawrs | `WRS.STO`/`WRS.NTO`   | U          |
| `ppc64_yield_t`   | Power        | `or 1,1,1`+`or 2,2,2` | Problem    |
| `ppc64_pause_t`   | Power+ISA3.1 | `pause_short`         | Problem    |

No kernel calls.
No futexes.
Works in tight loops.

The `UMWAIT`, `WFE`, `WFET`, and `WRS` wrappers go a step further than a spin hint: they sleep the core until a store to the watched line, capped by a timeout only where the loop guards more than one word, so the pool parks a worker in a low-power state rather than burning the core.
`spin_mutex<fu::preferred_yield_t>` takes the same wrappers, while the default `spin_mutex_t` yields to the scheduler and Rust's `SpinMutex` spins on `core::hint::spin_loop` - a futex-free `std::mutex` alternative, and the lock used in the NUMA example above.
On WebAssembly threads the waiter is `wasm_wait_t`: a 32- or 64-bit watch sleeps in `memory.atomic.wait` until a `wasm_atomic_ref` releasing write notifies or 1 µs passes, so pair the two; uncapped waits and 1- or 2-byte watches spin.

## Precompiled SDK

The C++ SDK is a header-only C++23 layer over the compiled [C ABI](../c/README.md), so the pools it drives are the ones the library compiled once, and none is instantiated in your build.
`cpp/forkunion/forkunion.hpp` holds two RAII owners, `fu::topology_t` over a harvested `fu_topology_t` and `fu::pool_t` over a `fu_pool_t`, and the `fu::default_threads_count` policy, all in `ashvardanian::forkunion`.
It takes only the vocabulary of the native library: the statuses, the caller exclusivity and the callback concepts, so code on either kind reads alike, and nothing throws.

### Installation

Fetch the repository at configure time and link the SDK target:

```cmake
FetchContent_Declare(
    forkunion
    GIT_REPOSITORY https://github.com/ashvardanian/ForkUnion
    GIT_TAG v4.0.0-rc.1
)
FetchContent_MakeAvailable(forkunion)
target_link_libraries(your_target PRIVATE forkunion::cpp)
```

`forkunion::cpp` adds `cpp/` as an include root beside the C header of `forkunion::abi`, requires C++23, and links the archive `forkunion::static`.
`cpp/test.cpp` runs the SDK against that archive, as `forkunion_test_cpp`.

### Quickstart

This program spawns a pool over the harvested topology and sums the numbers below 1000 across its threads:

```cpp
#include <cstddef>                 // `std::size_t`
#include <cstdio>                  // `std::printf`
#include <vector>                  // `std::vector`

#include <forkunion/forkunion.hpp> // `fu::topology_t`, `fu::pool_t`, `fu::default_threads_count`

namespace fu = ashvardanian::forkunion;

int main() {
    fu::topology_t topology;
    if (fu::failed(topology.harvest())) return 1; // a pool spawns over a harvested topology
    std::size_t const threads = fu::default_threads_count(topology.logical_cores_count());
    fu::pool_t pool;
    if (fu::failed(pool.spawn(topology, threads, fu::caller_inclusive_k))) return 1;

    std::vector<std::size_t> sums(pool.threads_count(), 0);
    auto const tally = [&](std::size_t row, fu::thread_in_domain_t at) noexcept { sums[at.thread] += row; };
    if (fu::failed(pool.for_n(1000, tally))) return 1; // refused while another dispatch runs
    std::size_t total = 0;
    for (std::size_t const sum : sums) total += sum;
    std::printf("%zu threads summed %zu\n", pool.threads_count(), total);
    return total == 499500 ? 0 : 1;
}
```

Every fallible member returns an `fu::status_t`, tested with `fu::succeeded` and `fu::failed`, and a call that fails leaves its owner holding whatever it held before.

### Topology

A `fu::topology_t` holds nothing until `harvest` fills it, and an empty one answers 0 for every count and -1 for every memory domain.
A pool reads its topology only while it spawns, so the topology may be dropped as soon as the last spawn returns.

```cpp
fu::topology_t topology;
if (fu::failed(topology.harvest())) return;
for (std::size_t index = 0; index != topology.memory_domains_count(); ++index) {
    fu_memory_domain_id_t const memory_domain = topology.memory_domain(index); // the OS id the allocators take
    std::size_t cores_near = 0;
    for (std::size_t compute_domain = 0; compute_domain != topology.compute_domains_count(); ++compute_domain)
        if (topology.memory_domain_near(compute_domain) == memory_domain) cores_near += topology.cores_in(compute_domain);
    std::printf("memory domain %d feeds %zu cores\n", memory_domain, cores_near);
}
```

`fu::topology_t::memory_domain_of_pci("0000:3b:00.0")` names the memory domain nearest a PCI function, needing no harvested topology, and `get()` hands the `fu_topology_t` to the `fu_*` queries the owner does not wrap.

### Pools

`spawn` creates a pool across the whole machine, and `spawn_near` one across the compute domains local to one memory domain, each taking the topology, a thread count, the caller's exclusivity, and optionally an allow-mask of `fu_capabilities_t` and a thread name.
An inclusive pool counts its caller as one of its threads, and `fu::default_threads_count(cores)` leaves one core in eight to the kernel and the caller's other threads, and at least one thread to spawn.

```cpp
fu::pool_t near;
std::size_t const threads = fu::default_threads_count(cores_near);
if (fu::failed(near.spawn_near(topology, memory_domain, threads, fu::caller_exclusive_k))) return;
```

An empty `fu::pool_t`, default-constructed or moved-from, is a valid serial executor: every dispatch runs on the calling thread as thread 0 of compute domain 0, and `threads_count()` answers 1.
A build without OS threads, like a single-threaded WebAssembly module, spawns nothing: one thread or fewer leaves the owner empty and succeeds, while more answer `fu::status_t::unsupported_k`.

### Dispatch

`for_n` runs similar-cost tasks split evenly, `for_n_dynamic` lets each thread claim the next task as it finishes one, and `for_threads` runs a callback once per thread, each blocking until all finish.
Callbacks are `noexcept`, and take a task index and an `fu::thread_in_domain_t`, or the thread alone for `for_threads`.
Dispatch is not `const`, as it claims the pool: one dispatch runs at a time, and any other is refused with `fu::status_t::contended_k`, including one from inside the pool's own callbacks.

`unsafe_for_threads` dispatches a C callback on every thread without blocking and writes a generation token, which `unsafe_join` waits on, running the caller's slice on an inclusive pool:

```cpp
auto count_fork = [](fu_lambda_context_t context, std::size_t, std::size_t) noexcept {
    static_cast<std::atomic<std::size_t> *>(context)->fetch_add(1, std::memory_order_relaxed);
};
std::atomic<std::size_t> forks {0};
fu_generation_t generation = 0;
if (fu::failed(pool.unsafe_for_threads(count_fork, &forks, generation))) return;
pool.unsafe_join(generation); // exactly one thread joins each split dispatch
```

On an exclusive pool, thread 0's slice may itself fork the pool through the blocking verbs, so a whole multi-step call can run there while its submitter only polls; the [C guide](../c/README.md#split-dispatch) describes the rules.
`sleep` blocks idle workers in the kernel between batches, and `get()` hands the `fu_pool_t` to the `fu_*` verbs the owner does not wrap, like `fu_pool_for_slices`, `fu_pool_nap` and `fu_pool_is_complete`.
