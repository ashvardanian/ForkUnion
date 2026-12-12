# ForkUnion for Zig

The Zig standard library no longer ships a fork-join pool at all; its replacement, `std.Io.Group`, allocates per task, grows its thread set lazily, runs work inline on the caller once saturated, and knows nothing about NUMA.

## Installation

To integrate into your Zig project, let `zig fetch` pin the dependency and its content hash into `build.zig.zon`:

```bash
zig fetch --save=forkunion https://github.com/ashvardanian/ForkUnion/archive/refs/tags/v4.0.0-rc.1.tar.gz
```

That records the dependency; `build.zig` still has to wire it, and the module carries the compiled artifact so a consumer does not relink it by hand:

```zig
const forkunion = b.dependency("forkunion", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("forkunion", forkunion.module("forkunion"));
```

## Quickstart

Then import and use in your code:

```zig
const std = @import("std");
const fu = @import("forkunion");

pub fn main() !void {
    const topology = try fu.Topology.init();
    defer topology.deinit();
    const pool = try fu.Pool.init(topology, .{ .threads = 4 });
    defer pool.deinit();

    // Execute work on each thread (OpenMP-style parallel)
    try pool.forThreads({}, struct {
        fn work(thread_index: usize, compute_domain: fu.ComputeDomain) void {
            _ = compute_domain;
            std.debug.print("Thread {}\n", .{thread_index});
        }
    }.work);

    // Distribute 1000 tasks across threads (OpenMP-style parallel for)
    var results = [_]i32{0} ** 1000;
    try pool.forN(1000, &results, struct {
        fn process(slots: *[1000]i32, task: usize, at: fu.ThreadInDomain) void {
            _ = at;
            slots[task] = @intCast(task * 2);
        }
    }.process);

    // Or let the pool hand each thread a disjoint sub-slice, with no index arithmetic
    try pool.forSlicesMut(i32, &results, {}, struct {
        fn scale(chunk: []i32, at: fu.ThreadInDomain) void {
            _ = at;
            for (chunk) |*slot| slot.* *= 2;
        }
    }.scale);
}
```

The context comes before the callback and travels as a caller-owned pointer, so the callback receives exactly the qualifiers the caller chose — the same shape `std.sort` uses, and the reason a `std.atomic.Value` in a context can never be silently copied per task.
Pass `{}` when a kernel needs no state at all.

The `Topology` handle reports the [hardware topology](https://github.com/ashvardanian/ForkUnion/blob/main/README.md#topology), to size and place work:

```zig
const topology = try fu.Topology.init();
defer topology.deinit();
for (0..try topology.computeDomainsCount()) |index| {
    const domain = fu.ComputeDomain.at(index);
    std.debug.print("domain {d}: {d} cores, level {d}, allocate on memory domain {d}\n", .{
        index, try topology.logicalCoresCountIn(domain), try topology.computeLevelIn(domain), (try topology.localMemoryOf(domain)).index(),
    });
}
```

A compute domain, a memory domain, and a memory domain's OS id are three distinct types — `ComputeDomain`, `MemoryDomain`, and `MemoryDomainId` — exactly as in Rust and Mojo, so passing one where another belongs is a compile error rather than a silent read of the wrong node.

