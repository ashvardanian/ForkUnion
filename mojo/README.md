# ForkUnion for Mojo

Unlike `max.algorithm.parallelize`, which takes every hardware thread and offers no way to ask for fewer, ForkUnion's pool width is an argument.
On a machine you are sharing, that is the difference between a speedup and a slowdown.

## Installation

To integrate into your Mojo project, let Pixi build the package from source — there is no channel to add and no linker flag to pass:

```toml
[workspace]
preview = ["pixi-build"]

[dependencies]
forkunion = {git = "https://github.com/ashvardanian/ForkUnion", tag = "v4.0.0-rc.1"}
```

Vendoring works too and needs no manifest: Mojo resolves a source package ahead of a compiled one, so `mojo run -I <path-to>/mojo` is enough once `libforkunion_shared.so`, or `libforkunion_shared.dylib` on macOS, is on the loader path.

## Quickstart

Then import and use in your code:

```mojo
from forkunion import ComputeDomain, Library, Pool, SyncMutPointer, TasksRange, ThreadInDomain, Topology

@fieldwise_init
struct Output(ImplicitlyCopyable, TrivialRegisterPassable):
    """The output array every kernel below writes into."""

    var values: SyncMutPointer[Int64]

def double(task: Int, at: ThreadInDomain, mut output: Output):
    output.values.at(task) = Int64(task * 2)

def announce(thread_index: Int, compute_domain_index: Int, mut output: Output):
    print(t"thread {thread_index} on compute domain {compute_domain_index}")

def sweep(tasks: TasksRange, at: ThreadInDomain, mut output: Output):
    for task in tasks:
        output.values.at(task) += 1

def main() raises:
    var library = Library()
    var topology = Topology(library)
    var pool = Pool(topology, threads=4, name="demo")

    var results = List[Int64](length=1000, fill=0)
    var output = Output(SyncMutPointer(results.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()))

    pool.for_threads[announce](output)          # once per worker, OpenMP-style parallel
    pool.for_n[double](1000, output)            # evenly split, OpenMP-style parallel for
    pool.for_n_dynamic[double](1000, output)    # claimed as threads free up, for uneven work
    pool.for_slices[sweep](1000, output)        # one contiguous run per worker
    print(t"results[7] = {results[7]}")         # 15: doubled to 14, then swept once
```

The callback is a compile-time parameter and the state it needs is a separate runtime argument.
Mojo cannot hand a capturing closure to C at all, so a callback carries no captures — the scratch is the only channel, and its type and origin are inferred from the argument, leaving a call site to name only the work.
Fallible calls raise `Error` and nothing else, and a call raises if and only if it can fail - a refusal is never folded into an `Optional` the caller has to interpret.

The non-blocking dispatch is a context manager, so the join cannot be forgotten and the pool cannot be torn down while its workers are still running:

```mojo
with pool.unsafe_for_threads[work](scratch) as dispatch:
    while not dispatch.is_complete(): # exclusive pools only
        prepare_next_batch()
```

The `Topology` handle reports the [hardware topology](https://github.com/ashvardanian/ForkUnion/blob/main/README.md#topology), to size and place work:

```mojo
var topology = Topology(library)
for index in range(topology.compute_domains_count()):
    var domain = ComputeDomain(index)
    var cores = topology.logical_cores_count_in(domain)
    var level = topology.compute_level_in(domain)
    print(t"domain {index}: {cores} cores, level {level}, allocate on {topology.local_memory_of(domain)}")
```

Handles release themselves, so there is no `defer` to forget — though Mojo destroys a value after its __last use__ rather than at the end of the scope, which is earlier than a Zig `defer` fires.

