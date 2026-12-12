# ForkUnion for Rust

Unlike Rayon, ForkUnion's parallel iterators don't depend on the global state and allow explicit control over the thread pool and scheduling strategy.

## Installation

To integrate into your Rust project, add the following lines to Cargo.toml:

```toml
[dependencies]
forkunion = "4.0.0-rc.1"                                                      # detect what the platform offers
forkunion = { version = "4.0.0-rc.1", features = ["portable"] }               # STL thread pool only
forkunion = { version = "4.0.0-rc.1", features = ["place-memory-on-domain"] } # require NUMA-aware allocations
```

Or for the preview development version:

```toml
[dependencies]
forkunion = { git = "https://github.com/ashvardanian/ForkUnion.git", branch = "main" }
```

## Quickstart

A minimal example may look like this:

```rust
use forkunion as fu;
let topology = fu::Topology::new().expect("Failed to detect hardware topology");
let mut pool = fu::spawn(&topology, 2);
pool.broadcast(|thread_index, compute_domain_index| {
    println!("Hello from thread # {} on compute domain # {}", thread_index + 1, compute_domain_index + 1);
});
```

Higher-level APIs distribute index-addressable tasks across the threads in the pool:

```rust
pool.for_n(100, |task, at| {
    println!("Running task {} on thread # {}", task + 1, at.thread + 1);
})?;
pool.for_slices(100, |range, at| {
    println!("Running run [{}, {}) on thread # {}", range.first, range.end(), at.thread + 1);
})?;
pool.for_n_dynamic(100, |task, at| {
    println!("Running task {} on thread # {}", task + 1, at.thread + 1);
})?;
```

To let a worker closure borrow the caller's stack, reach for a scope.
`Scope` dispatches and joins on the calling thread; `ScopeView` is its `Copy` read-only half, and is what a worker carries:

```rust
let counter = fu::SpinMutex::new(0usize);
pool.scope(|scope| {
    let view = scope.view();
    scope.broadcast(|thread_index, compute_domain_index| {
        let local = view.locate_thread_in(thread_index, compute_domain_index);
        println!("thread # {} is # {} within its compute domain", thread_index, local);
        *counter.lock() += 1;
    });
});
```

`Scope` is deliberately not `Sync`, so a worker cannot capture it and start a second dispatch on a pool that is still mid-generation — the pool would refuse it as contended.
Taking a `ScopeView` first is the one line that separates the two capabilities.

A more realistic example with named threads and error handling may look like this:

```rust
use std::error::Error;
use forkunion as fu;

fn heavy_math(_: usize) {}

fn main() -> Result<(), Box<dyn Error>> {
    let topology = fu::Topology::new()?;
    let mut pool = fu::ThreadPool::named_spawn(&topology, "heavy-math", 4)?;
    pool.for_n_dynamic(400, |task, _at| {
        heavy_math(task);
    })?;
    Ok(())
}
```

The `Topology` handle reports the [hardware topology](https://github.com/ashvardanian/ForkUnion/blob/main/README.md#topology), to size and place work:

```rust
let topology = fu::Topology::new()?;
for domain in 0..topology.compute_domains_count()? {
    let domain = fu::ComputeDomain(domain);
    println!("domain {}: {} cores, level {}, allocate on memory domain {}",
        domain.get(), topology.logical_cores_count_in(domain)?,
        topology.compute_level_in(domain)?.get(), topology.local_memory_of(domain)?.get());
}
```

For advanced usage, refer to the [NUMA section](https://github.com/ashvardanian/ForkUnion/blob/main/README.md#numa).
For Rayon-style parallel iterators, import the `prelude` module and [check out related examples](#parallel-iterators).

## Parallel Iterators

For Rayon-style ergonomics, use the parallel iterator API with the `prelude`.
For statically shaped workloads, the default static scheduling is more efficient:

```rust
use forkunion as fu;
use forkunion::prelude::*;

let topology = fu::Topology::new().expect("Failed to detect hardware topology");
let mut pool = fu::spawn(&topology, 4);
let mut data: Vec<usize> = (0..1000).collect();

(&data[..])
    .into_par_iter()
    .with_pool(&mut pool)
    .for_each(|value, _task, _at| {
        println!("Value: {}", value);
    })?;
```

For dynamic work-stealing, use `with_schedule` with `DynamicScheduler`:

```rust
(&mut data[..])
    .into_par_iter()
    .with_schedule(&mut pool, DynamicScheduler)
    .for_each(|value, _task, _at| {
        *value *= 2;
    })?;
```

This easily composes with other iterator adaptors, like `map`, `filter`, and `zip`:

```rust
(&data[..])
    .into_par_iter()
    .filter(|&x| x % 2 == 0)
    .map(|x| x * x)
    .with_pool(&mut pool)
    .for_each(|value, _task, _at| {
        println!("Squared even: {}", value);
    })?;
```

For parallel reductions, ForkUnion provides Rayon-like convenience methods with automatic cache-aligned scratch allocation:

```rust
let data: Vec<u64> = (0..1_000_000).map(|i| i as u64).collect();

// Sum all elements with automatic scratch allocation
let total: u64 = (&data[..])
    .into_par_iter()
    .with_pool(&mut pool)
    .sum()?;

// Count elements matching a predicate
let evens = (&data[..])
    .into_par_iter()
    .filter(|&x| x % 2 == 0)
    .with_pool(&mut pool)
    .count()?;

// Custom reduction (maximum)
let maximum = (&data[..])
    .into_par_iter()
    .with_pool(&mut pool)
    .reduce(
        || 0u64,                                      // initial value
        |acc, value, _, _| *acc = (*acc).max(*value), // fold function
        |a, b| a.max(b)                               // combine function
    )?;
```

For manual control over scratch allocation, use `reduce_with_scratch`:

```rust
// Cache-line aligned wrapper to prevent false sharing
let mut scratch: Vec<CacheAligned<u64>> =
    (0..pool.threads_count()).map(|_| CacheAligned(0)).collect();

let total = (&data[..])
    .into_par_iter()
    .with_pool(&mut pool)
    .reduce_with_scratch(
        scratch.as_mut_slice(),
        |acc, value, _, _| acc.0 += *value,  // fold
        |a, b| a.0 += b.0                    // combine in-place
    )?;
```

Beyond reductions, the iterators offer short-circuiting searches - `find_first` and `find_last` for the deterministic lowest- or highest-index match, `find_any` for whichever match is found first with cooperative cancellation, and `any` / `all` for boolean predicates that stop the moment the answer is known.
Fallible bodies get `for_each_fallible` and `fold_with_scratch_fallible`, which propagate the first error and signal the other workers to stop.
Their two answers stay apart: the outer `Result` reports whether the dispatch ran, the inner one whether the caller's own work succeeded, so the caller's error type carries no constraint.
This Rayon-style layer is __Rust-only__; C, C++, Zig, and Mojo expose the pool primitives `for_threads`, `for_n`, `for_n_dynamic`, and `for_slices` directly.
Zig additionally mirrors Rust's `for_slices_mut` as `forSlicesMut`, which hands each thread a disjoint sub-slice rather than the `TasksRange` its indices would form.
