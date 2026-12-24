//! Machine topology discovery and library capability introspection.
//!
//! Mirrors the C++ `topology` header: an owned `Topology` handle enumerating this machine's compute
//! and memory domains, the `Capabilities` bitset describing what the library was built for and what
//! the machine offers, and the library version accessors.
//!
//! File: zig/forkunion/topology.zig
//! Author: Ash Vardanian
//! Date: July 13, 2026

const std = @import("std");
const types = @import("types.zig");
const ComputeDomain = types.ComputeDomain;
const MemoryDomain = types.MemoryDomain;
const MemoryDomainId = types.MemoryDomainId;
const Error = types.Error;
const check = types.check;

extern fn fu_version_major() c_int;
extern fn fu_version_minor() c_int;
extern fn fu_version_patch() c_int;
extern fn fu_comptime_capabilities() u32;
extern fn fu_runtime_capabilities() u32;
extern fn fu_name_capabilities(caps: u32, buf: [*]u8, len: usize, written_out: *usize) c_int;

extern fn fu_topology_new(topology_out: *?*types.TopologyHandle) c_int;
extern fn fu_topology_delete(topology: *types.TopologyHandle) void;

extern fn fu_logical_cores_count(topology: *types.TopologyHandle, out: *usize) c_int;
extern fn fu_compute_domains_count(topology: *types.TopologyHandle, out: *usize) c_int;
extern fn fu_compute_levels_count(topology: *types.TopologyHandle, out: *usize) c_int;
extern fn fu_logical_cores_count_in(topology: *types.TopologyHandle, compute_domain_index: usize, out: *usize) c_int;
extern fn fu_compute_level_in(topology: *types.TopologyHandle, compute_domain_index: usize, out: *usize) c_int;
extern fn fu_compute_capacity_in(topology: *types.TopologyHandle, compute_domain_index: usize, out: *usize) c_int;
extern fn fu_compute_cache_bytes_per_core_in(topology: *types.TopologyHandle, compute_domain_index: usize, out: *usize) c_int;

extern fn fu_memory_domains_count(topology: *types.TopologyHandle, out: *usize) c_int;
extern fn fu_volume_ram(topology: *types.TopologyHandle, out: *usize) c_int;
extern fn fu_volume_ram_in(topology: *types.TopologyHandle, memory_domain_index: usize, out: *usize) c_int;
extern fn fu_volume_huge_pages(topology: *types.TopologyHandle, out: *usize) c_int;
extern fn fu_volume_huge_pages_in(topology: *types.TopologyHandle, memory_domain_index: usize, out: *usize) c_int;
extern fn fu_huge_pages_count(topology: *types.TopologyHandle, out: *usize) c_int;
extern fn fu_huge_pages_count_in(topology: *types.TopologyHandle, memory_domain_index: usize, out: *usize) c_int;
extern fn fu_local_memory_of(topology: *types.TopologyHandle, compute_domain_index: usize, out: *usize) c_int;
extern fn fu_memory_domain_id_at_index(topology: *types.TopologyHandle, memory_domain_index: usize, id_out: *i32) c_int;
extern fn fu_memory_domain_id_of_pci(pci_bus_id: [*:0]const u8, id_out: *i32) c_int;

/// Defines whether the calling thread participates in task execution
pub const CallerExclusivity = enum(c_int) {
    /// Calling thread participates in workload, spawning N-1 workers.
    inclusive = 0,
    /// Calling thread only coordinates, spawning N workers.
    exclusive = 1,
};

/// Returns the library version as a struct
pub fn version() struct { major: u32, minor: u32, patch: u32 } {
    return .{
        .major = @intCast(fu_version_major()),
        .minor = @intCast(fu_version_minor()),
        .patch = @intCast(fu_version_patch()),
    };
}

/// Everything the library can do, whether decided when it was compiled or found on this machine.
///
/// One bit per facility, and two accessors ask two questions of the same bit.
/// `comptimeCapabilities` reports whether the code was _built_: a set `place_huge_pages_on_domain`
/// means we compiled the path that asks for them. `runtimeCapabilities` reports whether the machine
/// _offers_ it now.
///
/// Neither implies the other. A binary that built `place_memory_on_domain` runs perfectly well on a
/// single-node box, where the runtime accessor never sets that bit; and a machine with four NUMA
/// nodes reports none of them to a build that left the topology out.
pub const Capabilities = packed struct(u32) {
    /// x86 `pause` instruction
    x86_pause: bool = false,
    /// x86-64 `tpause` instruction, with `WAITPKG` support
    x86_tpause: bool = false,
    /// Arm `yield` instruction
    arm64_yield: bool = false,
    /// AArch64 `wfet` instruction, with `FEAT_WFxT` support
    arm64_wfet: bool = false,
    /// RISC-V `pause` instruction
    riscv64_pause: bool = false,
    /// RISC-V `WRS.STO` monitored wait, from the `Zawrs` extension
    riscv64_wrs: bool = false,

    /// Own the raw OS thread handle instead of a `std::thread`
    os_threads: bool = false,
    /// Enumerate this machine's cores, compute domains, and memory domains
    topology: bool = false,
    /// Bind a thread to a set of cores, choosing where it runs
    place_threads_by_affinity: bool = false,
    /// Steer a thread onto a class of core at creation, choosing where it runs
    place_threads_by_core_class: bool = false,
    /// Reclass a thread's scheduler to sleep or wake it, choosing when it runs
    reschedule_threads_by_class: bool = false,
    /// Place a buffer's pages on a chosen memory domain
    place_memory_on_domain: bool = false,
    /// Place larger-than-base pages on a chosen memory domain
    place_huge_pages_on_domain: bool = false,
    /// The kernel promotes base pages to huge pages on its own
    huge_transparent_pages: bool = false,
    /// The domain-aware `colocated_pool` and `distributed_pool` are compiled in
    colocate_pools_on_domain: bool = false,

    /// `CLDEMOTE` moves a just-written line toward the shared LLC and retains it. Reporting-only:
    /// the emitter is chosen at compile time by `FORKUNION_WITH_DEMOTE_CACHE_LINES`, never
    /// dispatched.
    x86_cldemote: bool = false,
    /// `DC CVAC` cleans a dirty line to the coherency point - AArch64's nearest demote. Set where
    /// EL0 execution is known-legal, i.e. Linux, which sets `SCTLR_EL1.UCI`.
    arm64_dc_cvac: bool = false,
    /// The kernel enabled user-mode Zicbom cache-block management, attested through `hwprobe` - the
    /// bit the C ABI's cascade selects `cbo.clean` on.
    riscv64_zicbom: bool = false,
    /// `CMPCCXADD`, the conditional atomic add, admitting `x86_cmpccxadd_atomic_ref`.
    x86_cmpccxadd: bool = false,
    /// RAO-INT `aadd` and its family, executed at the shared cache.
    x86_raoint: bool = false,
    /// Armv8.1 `FEAT_LSE`: one instruction per read-modify-write.
    arm64_lse: bool = false,
    /// Armv8.3 `FEAT_LRCPC`: `LDAPR` acquires, cheaper than `LDAR`'s.
    arm64_rcpc: bool = false,
    /// RISC-V Zacas, the `amocas` compare-and-swap.
    riscv64_zacas: bool = false,
    /// The RISC-V A extension's `lr`, `sc` and `amo` words.
    riscv64_atomic: bool = false,
    /// `PRFM`, AArch64's prefetch hint.
    arm64_prfm: bool = false,
    /// RISC-V Zicbop, the `prefetch.w` hint.
    riscv64_zicbop: bool = false,
    /// RISC-V Zabha, byte and halfword atomics.
    riscv64_zabha: bool = false,
    /// Power's `or 1,1,1` and `or 2,2,2` thread-priority hints.
    ppc64_yield: bool = false,
    /// Power ISA 3.1 `pause_short`.
    ppc64_pause: bool = false,
    /// Power ISA 3.0 store atomics, `stwat` and `stdat`.
    ppc64_amo: bool = false,

    _unused: u2 = 0,

    /// All-ones allow-mask: pass to a pool constructor to disable capability filtering.
    pub fn all() Capabilities {
        return @bitCast(@as(u32, 0xFFFF_FFFF));
    }
};

/// Which kernel facilities this build of ForkUnion was compiled to use.
pub fn comptimeCapabilities() Capabilities {
    return @bitCast(fu_comptime_capabilities());
}

/// The set `comptimeCapabilities` bits, comma-separated, like `"threads,topology"`.
///
/// POLISH: writes into a caller-provided buffer so the returned slice borrows `buf`; the buffer
/// must outlive the slice. Callers pass their own stack buffer.
pub fn comptimeCapabilitiesString(buf: []u8) Error![]const u8 {
    var written: usize = 0;
    try check(fu_name_capabilities(fu_comptime_capabilities(), buf.ptr, buf.len, &written));
    return buf[0..written];
}

/// Which features this machine turned out to offer, probing the CPU and the memory system.
pub fn runtimeCapabilities() Capabilities {
    return @bitCast(fu_runtime_capabilities());
}

/// The set `runtimeCapabilities` bits, comma-separated: `"arm64_yield,place_memory_on_domain"`.
///
/// POLISH: writes into a caller-provided buffer so the returned slice borrows `buf`; the buffer
/// must outlive the slice. Callers pass their own stack buffer.
pub fn runtimeCapabilitiesString(buf: []u8) Error![]const u8 {
    var written: usize = 0;
    try check(fu_name_capabilities(fu_runtime_capabilities(), buf.ptr, buf.len, &written));
    return buf[0..written];
}

/// Returns the memory domain nearest a PCI device, such as a GPU or a NIC, from its
/// `domain:bus:device.function` ID as drivers report it, with no `Topology` needed.
pub fn memoryDomainIdOfPci(pci_bus_id: [*:0]const u8) Error!MemoryDomainId {
    var raw: i32 = -1;
    try check(fu_memory_domain_id_of_pci(pci_bus_id, &raw));
    return @enumFromInt(raw);
}

/// An explicit, owned handle to this machine's discovered compute and memory topology.
///
/// Build one with `init`, query it through the methods below, and hand it to pool constructors and
/// memory-domain allocators so they know which machine they are placing work and pages onto.
pub const Topology = struct {
    handle: *types.TopologyHandle,

    /// Discovers this machine's topology, returning an owned handle.
    pub fn init() Error!Topology {
        // ? An allocation failure and a machine that will not describe itself now arrive apart.
        var handle: ?*types.TopologyHandle = null;
        try check(fu_topology_new(&handle));
        return .{ .handle = handle.? };
    }

    /// Releases the topology handle.
    pub fn deinit(self: Topology) void {
        fu_topology_delete(self.handle);
    }

    /// Returns the number of logical CPU cores available
    pub fn logicalCoresCount(self: Topology) Error!usize {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_logical_cores_count(self.handle, &answer));
        return answer;
    }

    /// Returns the number of memory domains available
    pub fn memoryDomainsCount(self: Topology) Error!usize {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_memory_domains_count(self.handle, &answer));
        return answer;
    }

    /// Resolves a memory domain's dense index to the allocator's OS id; `.none` if out of range. A
    /// real domain may itself carry `.none` where the OS names none, so an index this machine does
    /// not have is a reported refusal rather than that same value.
    pub fn memoryDomainIdAtIndex(self: Topology, memory_domain: MemoryDomain) Error!MemoryDomainId {
        var raw: i32 = -1;
        try check(fu_memory_domain_id_at_index(self.handle, memory_domain.index(), &raw));
        return @enumFromInt(raw);
    }

    /// Returns the number of distinct thread compute_domains
    pub fn computeDomainsCount(self: Topology) Error!usize {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_compute_domains_count(self.handle, &answer));
        return answer;
    }

    /// Returns the number of logical cores backing a given compute domain (0 if out of range).
    pub fn logicalCoresCountIn(self: Topology, compute_domain: ComputeDomain) Error!usize {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_logical_cores_count_in(self.handle, compute_domain.index(), &answer));
        return answer;
    }

    /// Returns the performance level of a compute domain (higher = more performant).
    pub fn computeLevelIn(self: Topology, compute_domain: ComputeDomain) Error!usize {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_compute_level_in(self.handle, compute_domain.index(), &answer));
        return answer;
    }

    /// Returns the memory domain nearest a given compute domain, its local allocation target.
    ///
    /// Performance - tiers, latencies, bandwidths, distances - is not the topology's to declare:
    /// harvest a `Fabric` to measure it in-process.
    pub fn localMemoryOf(self: Topology, compute_domain: ComputeDomain) Error!MemoryDomain {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_local_memory_of(self.handle, compute_domain.index(), &answer));
        return @enumFromInt(answer);
    }

    /// Returns the number of distinct Quality-of-Service levels.
    ///
    /// May be smaller than `computeDomainsCount`, as several domains can share one level -
    /// equally-fast cores may still be split across cache clusters, or across NUMA nodes.
    pub fn computeLevelsCount(self: Topology) Error!usize {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_compute_levels_count(self.handle, &answer));
        return answer;
    }

    /// Returns the relative throughput of one core in a compute domain (0 if unknown).
    ///
    /// A magnitude on the Linux `cpu_capacity` scale, where 1024 is the fastest core present.
    /// Weight work by this - `computeLevelIn` is a dense ordinal and must never be divided by.
    /// Platforms that rank cores without rating them report 0; weigh by core count instead.
    pub fn computeCapacityIn(self: Topology, compute_domain: ComputeDomain) Error!usize {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_compute_capacity_in(self.handle, compute_domain.index(), &answer));
        return answer;
    }

    /// Returns each core's share of the L2 serving a compute domain (0 if unknown).
    ///
    /// Sizes a cache-resident chunk, a different question from how many chunks a domain deserves -
    /// domains of equal throughput may back onto very differently sized caches.
    pub fn computeCacheBytesPerCoreIn(self: Topology, compute_domain: ComputeDomain) Error!usize {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_compute_cache_bytes_per_core_in(self.handle, compute_domain.index(), &answer));
        return answer;
    }

    /// Returns the total RAM volume, in bytes, across all memory domains, regardless of page size.
    pub fn volumeRam(self: Topology) Error!usize {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_volume_ram(self.handle, &answer));
        return answer;
    }

    /// Returns the RAM volume, in bytes, held by a given memory domain (0 if out of range).
    pub fn volumeRamIn(self: Topology, memory_domain: MemoryDomain) Error!usize {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_volume_ram_in(self.handle, memory_domain.index(), &answer));
        return answer;
    }

    /// Returns the total huge-page volume, in bytes, across all memory domains.
    pub fn volumeHugePages(self: Topology) Error!usize {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_volume_huge_pages(self.handle, &answer));
        return answer;
    }

    /// Returns the huge-page volume, in bytes, held by a given memory domain (0 if out of range).
    pub fn volumeHugePagesIn(self: Topology, memory_domain: MemoryDomain) Error!usize {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_volume_huge_pages_in(self.handle, memory_domain.index(), &answer));
        return answer;
    }

    /// Returns the total number of free huge pages across all memory domains.
    pub fn hugePagesCount(self: Topology) Error!usize {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_huge_pages_count(self.handle, &answer));
        return answer;
    }

    /// Returns the number of free huge pages in a given memory domain (0 if out of range).
    pub fn hugePagesCountIn(self: Topology, memory_domain: MemoryDomain) Error!usize {
        var answer: usize = std.math.maxInt(usize);
        try check(fu_huge_pages_count_in(self.handle, memory_domain.index(), &answer));
        return answer;
    }
};

test "capability bits match the C ABI numbering" {
    // The packed struct's field order is the wire format, so a field inserted in the wrong place
    // silently remaps every bit above it - and a field left out drops the core's answer into
    // padding, unseen. Pin the boundaries of each group against the C header's `1 << n`.
    const bit = struct {
        fn at(position: u5) Capabilities {
            return @bitCast(@as(u32, 1) << position);
        }
    }.at;
    try std.testing.expect(bit(0).x86_pause);
    try std.testing.expect(bit(5).riscv64_wrs);
    try std.testing.expect(bit(6).os_threads);
    try std.testing.expect(bit(14).colocate_pools_on_domain);
    try std.testing.expect(bit(15).x86_cldemote);
    try std.testing.expect(bit(16).arm64_dc_cvac);
    try std.testing.expect(bit(17).riscv64_zicbom);
    try std.testing.expect(bit(18).x86_cmpccxadd);
    try std.testing.expect(bit(26).riscv64_zabha);
    try std.testing.expect(bit(29).ppc64_amo);

    // Every bit the core defines must have a field; none may fall through to `_unused`.
    const all_defined: Capabilities = @bitCast(@as(u32, (1 << 30) - 1));
    try std.testing.expectEqual(0, all_defined._unused);
}

test "system capabilities" {
    const comptime_caps = comptimeCapabilities();
    const runtime_caps = runtimeCapabilities();
    // `FORKUNION_CAPABILITIES_NAME_CAPACITY`: 27 names total 427 bytes, plus a terminator.
    var runtime_buf: [512]u8 = undefined;
    try std.testing.expect((try runtimeCapabilitiesString(&runtime_buf)).len > 0);

    const topo = try Topology.init();
    defer topo.deinit();

    // Threads are the one facility every supported platform has.
    try std.testing.expect(comptime_caps.os_threads);

    // The aggregate is implied, never hand-set: pools need threads and a topology to spawn onto.
    try std.testing.expectEqual(
        comptime_caps.os_threads and comptime_caps.topology,
        comptime_caps.colocate_pools_on_domain,
    );

    // Placing pages on a node presumes we discovered the nodes.
    if (comptime_caps.place_memory_on_domain) try std.testing.expect(comptime_caps.topology);

    // Without the pools, the library can still see exactly one domain, and never more.
    if (!comptime_caps.colocate_pools_on_domain) try std.testing.expectEqual(@as(usize, 1), try topo.computeDomainsCount());

    // A machine can only _offer_ page placement if this build compiled the path that asks for it.
    if (runtime_caps.place_memory_on_domain) try std.testing.expect(comptime_caps.place_memory_on_domain);
}

test "system metadata" {
    const topo = try Topology.init();
    defer topo.deinit();

    const cores = try topo.logicalCoresCount();
    try std.testing.expect(cores > 0);

    const numa = try topo.memoryDomainsCount();
    try std.testing.expect(numa > 0);

    const colocs = try topo.computeDomainsCount();
    try std.testing.expect(colocs > 0);
}
