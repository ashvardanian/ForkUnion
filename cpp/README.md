# ForkUnion for C++

The C++ SDK is a header-only C++20 layer over the compiled [C ABI](../c/README.md), so the pools it drives are the ones the library compiled once, and none is instantiated in your build.
`cpp/forkunion/forkunion.hpp` holds two RAII owners, `fu::topology_t` over a harvested `fu_topology_t` and `fu::pool_t` over a `fu_pool_t`, and the `fu::default_threads_count` policy, all in `ashvardanian::forkunion`.
It takes only the vocabulary of the native library: the statuses, the caller exclusivity and the callback concepts, so code on either kind reads alike, and nothing throws.

The native header-only pools, `flat_pool`, `colocated_pool` and `distributed_pool`, stay behind `<forkunion.hpp>` and the [root README](https://github.com/ashvardanian/ForkUnion/blob/main/README.md#intro-in-c) documents them.
They compile into your translation units, with every template, allocator and parallel iterator, while the SDK links one prebuilt archive and dispatches through its `fu_*` verbs.
A file never includes both `<forkunion/forkunion.hpp>` and `<forkunion.hpp>`, and the pre-commit hook refuses one that does.

## Installation

```cmake
FetchContent_Declare(
    forkunion
    GIT_REPOSITORY https://github.com/ashvardanian/ForkUnion
    GIT_TAG v4.0.0-rc.1
)
FetchContent_MakeAvailable(forkunion)
target_link_libraries(your_target PRIVATE forkunion::cpp)
```

`forkunion::cpp` adds `cpp/` as an include root beside the C header of `forkunion::abi`, requires C++20, and links the archive `forkunion::static`.
`cpp/test.cpp` runs the SDK against that archive, as `forkunion_test_cpp`.

## Quickstart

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

## Topology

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

## Pools

`spawn` creates a pool across the whole machine, and `spawn_near` one across the compute domains local to one memory domain, each taking the topology, a thread count, the caller's exclusivity, and optionally an allow-mask of `fu_capabilities_t` and a thread name.
An inclusive pool counts its caller as one of its threads, and `fu::default_threads_count(cores)` leaves one core in eight to the kernel and the caller's other threads, and at least one thread to spawn.

```cpp
fu::pool_t near;
std::size_t const threads = fu::default_threads_count(cores_near);
if (fu::failed(near.spawn_near(topology, memory_domain, threads, fu::caller_exclusive_k))) return;
```

An empty `fu::pool_t`, default-constructed or moved-from, is a valid serial executor: every dispatch runs on the calling thread as thread 0 of compute domain 0, and `threads_count()` answers 1.
A build without OS threads, like a single-threaded WebAssembly module, spawns nothing: one thread or fewer leaves the owner empty and succeeds, while more answer `fu::status_t::unsupported_k`.

## Dispatch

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
