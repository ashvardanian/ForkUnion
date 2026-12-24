//! Machine topology, capabilities, and library version - the read-only view of the hardware.
//!
//! Owns the `fu_topology_*`, capability, and version FFI; mirrors the C++ `topology` header.
//!
//! File: rust/forkunion/topology.rs
//! Author: Ash Vardanian
//! Date: July 13, 2026

use core::ffi::{c_char, c_int};

#[cfg(feature = "std")]
use crate::types::Status;
use crate::types::{Error, Result, TopologyHandle};

unsafe extern "C" {
    fn fu_version_major() -> c_int;
    fn fu_version_minor() -> c_int;
    fn fu_version_patch() -> c_int;
    fn fu_comptime_capabilities() -> u32;
    fn fu_runtime_capabilities() -> u32;
    #[cfg(feature = "std")]
    fn fu_name_capabilities(caps: u32, buf: *mut c_char, len: usize, written_out: *mut usize) -> c_int;

    fn fu_topology_new(topology_out: *mut *mut TopologyHandle) -> c_int;
    fn fu_topology_delete(topology: *mut TopologyHandle);
    fn fu_logical_cores_count_in(
        topology: *mut TopologyHandle,
        compute_domain_index: usize,
        cores_out: *mut usize,
    ) -> c_int;
    fn fu_logical_cores_count(topology: *mut TopologyHandle, cores_out: *mut usize) -> c_int;
    fn fu_compute_domains_count(topology: *mut TopologyHandle, count_out: *mut usize) -> c_int;
    fn fu_compute_level_in(topology: *mut TopologyHandle, compute_domain_index: usize, level_out: *mut usize) -> c_int;
    fn fu_compute_levels_count(topology: *mut TopologyHandle, count_out: *mut usize) -> c_int;
    fn fu_compute_capacity_in(
        topology: *mut TopologyHandle,
        compute_domain_index: usize,
        capacity_out: *mut usize,
    ) -> c_int;
    fn fu_compute_cache_bytes_per_core_in(
        topology: *mut TopologyHandle,
        compute_domain_index: usize,
        bytes_out: *mut usize,
    ) -> c_int;
    fn fu_memory_domains_count(topology: *mut TopologyHandle, count_out: *mut usize) -> c_int;
    fn fu_local_memory_of(
        topology: *mut TopologyHandle,
        compute_domain_index: usize,
        memory_domain_out: *mut usize,
    ) -> c_int;
    fn fu_memory_domain_id_of_pci(pci_bus_id: *const c_char, memory_domain_id_out: *mut i32) -> c_int;
    fn fu_volume_ram_in(topology: *mut TopologyHandle, memory_domain_index: usize, bytes_out: *mut usize) -> c_int;
    fn fu_volume_ram(topology: *mut TopologyHandle, bytes_out: *mut usize) -> c_int;
    fn fu_volume_huge_pages_in(
        topology: *mut TopologyHandle,
        memory_domain_index: usize,
        bytes_out: *mut usize,
    ) -> c_int;
    fn fu_volume_huge_pages(topology: *mut TopologyHandle, bytes_out: *mut usize) -> c_int;
    fn fu_huge_pages_count_in(
        topology: *mut TopologyHandle,
        memory_domain_index: usize,
        pages_out: *mut usize,
    ) -> c_int;
    fn fu_huge_pages_count(topology: *mut TopologyHandle, pages_out: *mut usize) -> c_int;
    fn fu_memory_domain_id_at_index(
        topology: *mut TopologyHandle,
        memory_domain_index: usize,
        memory_domain_id_out: *mut i32,
    ) -> c_int;
}

/// Everything the library can do, whether decided when it was compiled or found on this machine.
///
/// One bit per facility, and two accessors ask two questions of the same bit.
/// [`comptime_capabilities`] reports whether the code was _built_: a set
/// [`Capabilities::PLACE_HUGE_PAGES_ON_DOMAIN`] means we compiled the path that asks for them.
/// [`runtime_capabilities`] reports whether the machine _offers_ it now.
///
/// Neither implies the other. A binary that built [`Capabilities::PLACE_MEMORY_ON_DOMAIN`] runs
/// perfectly well on a single-node box, where the runtime accessor never sets that bit; and a
/// machine with four NUMA nodes reports none of them to a build that left the topology out.
///
/// ```
/// use forkunion::{comptime_capabilities, Capabilities};
/// if comptime_capabilities().contains(Capabilities::COLOCATE_POOLS_ON_DOMAIN) {
///     // `spawn_in`, `DomainAllocator`, and friends are real here.
/// }
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Capabilities(pub u32);

impl Capabilities {
    /// Nothing detected, or nothing compiled in.
    pub const NONE: Capabilities = Capabilities(0);

    /// x86 `pause` instruction.
    pub const X86_PAUSE: Capabilities = Capabilities(1 << 0);
    /// x86-64 `tpause` instruction, with `WAITPKG` support.
    pub const X86_TPAUSE: Capabilities = Capabilities(1 << 1);
    /// Arm `yield` instruction.
    pub const ARM64_YIELD: Capabilities = Capabilities(1 << 2);
    /// AArch64 `wfet` instruction, with `FEAT_WFxT` support.
    pub const ARM64_WFET: Capabilities = Capabilities(1 << 3);
    /// RISC-V `pause` instruction.
    pub const RISCV64_PAUSE: Capabilities = Capabilities(1 << 4);
    /// RISC-V `WRS.STO` monitored wait, from the `Zawrs` extension.
    pub const RISCV64_WRS: Capabilities = Capabilities(1 << 5);

    /// Own the raw OS thread handle instead of a `std::thread`.
    pub const OS_THREADS: Capabilities = Capabilities(1 << 6);
    /// Enumerate this machine's cores, compute domains, and memory domains.
    pub const TOPOLOGY: Capabilities = Capabilities(1 << 7);
    /// Bind a thread to a set of cores, choosing where it runs.
    pub const PLACE_THREADS_BY_AFFINITY: Capabilities = Capabilities(1 << 8);
    /// Steer a thread onto a class of core at creation, choosing where it runs.
    pub const PLACE_THREADS_BY_CORE_CLASS: Capabilities = Capabilities(1 << 9);
    /// Reclass a thread's scheduler to sleep or wake it, choosing when it runs.
    pub const RESCHEDULE_THREADS_BY_CLASS: Capabilities = Capabilities(1 << 10);
    /// Place a buffer's pages on a chosen memory domain.
    pub const PLACE_MEMORY_ON_DOMAIN: Capabilities = Capabilities(1 << 11);
    /// Place larger-than-base pages on a chosen memory domain.
    pub const PLACE_HUGE_PAGES_ON_DOMAIN: Capabilities = Capabilities(1 << 12);
    /// The kernel promotes base pages to huge pages on its own.
    pub const HUGE_TRANSPARENT_PAGES: Capabilities = Capabilities(1 << 13);
    /// The domain-aware `colocated_pool` and `distributed_pool` are compiled in.
    pub const COLOCATE_POOLS_ON_DOMAIN: Capabilities = Capabilities(1 << 14);

    /// `CLDEMOTE` moves a just-written line toward the shared LLC and retains it. Reporting-only:
    /// the emitter is chosen at compile time by `FORKUNION_WITH_DEMOTE_CACHE_LINES`, never
    /// dispatched.
    pub const X86_CLDEMOTE: Capabilities = Capabilities(1 << 15);
    /// `DC CVAC` cleans a dirty line to the coherency point - AArch64's nearest demote. Set where
    /// EL0 execution is known-legal, i.e. Linux, which sets `SCTLR_EL1.UCI`.
    pub const ARM64_DC_CVAC: Capabilities = Capabilities(1 << 16);
    /// The kernel enabled user-mode Zicbom cache-block management, attested through `hwprobe` - the
    /// bit the C ABI's cascade selects `cbo.clean` on.
    pub const RISCV64_ZICBOM: Capabilities = Capabilities(1 << 17);
    /// `CMPCCXADD`, the conditional atomic add, admitting `x86_cmpccxadd_atomic_ref`.
    pub const X86_CMPCCXADD: Capabilities = Capabilities(1 << 18);
    /// RAO-INT `aadd` and its family, executed at the shared cache.
    pub const X86_RAOINT: Capabilities = Capabilities(1 << 19);
    /// Armv8.1 `FEAT_LSE`: one instruction per read-modify-write.
    pub const ARM64_LSE: Capabilities = Capabilities(1 << 20);
    /// Armv8.3 `FEAT_LRCPC`: `LDAPR` acquires, cheaper than `LDAR`'s.
    pub const ARM64_RCPC: Capabilities = Capabilities(1 << 21);
    /// RISC-V Zacas, the `amocas` compare-and-swap.
    pub const RISCV64_ZACAS: Capabilities = Capabilities(1 << 22);
    /// The RISC-V A extension's `lr`, `sc` and `amo` words.
    pub const RISCV64_ATOMIC: Capabilities = Capabilities(1 << 23);
    /// `PRFM`, AArch64's prefetch hint.
    pub const ARM64_PRFM: Capabilities = Capabilities(1 << 24);
    /// RISC-V Zicbop, the `prefetch.w` hint.
    pub const RISCV64_ZICBOP: Capabilities = Capabilities(1 << 25);
    /// RISC-V Zabha, byte and halfword atomics.
    pub const RISCV64_ZABHA: Capabilities = Capabilities(1 << 26);
    /// Power's `or 1,1,1` and `or 2,2,2` thread-priority hints.
    pub const PPC64_YIELD: Capabilities = Capabilities(1 << 27);
    /// Power ISA 3.1 `pause_short`.
    pub const PPC64_PAUSE: Capabilities = Capabilities(1 << 28);
    /// Power ISA 3.0 store atomics, `stwat` and `stdat`.
    pub const PPC64_AMO: Capabilities = Capabilities(1 << 29);

    /// All-ones allow-mask: pass to a pool constructor to disable capability filtering.
    pub const ALL: Capabilities = Capabilities(u32::MAX);

    /// Whether every bit of `other` is set in `self`.
    #[must_use]
    pub const fn contains(self, other: Capabilities) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Returns the major version number of the ForkUnion library.
#[must_use]
pub fn version_major() -> usize {
    unsafe { fu_version_major() as usize }
}

/// Returns the minor version number of the ForkUnion library.
#[must_use]
pub fn version_minor() -> usize {
    unsafe { fu_version_minor() as usize }
}

/// Returns the patch version number of the ForkUnion library.
#[must_use]
pub fn version_patch() -> usize {
    unsafe { fu_version_patch() as usize }
}

/// Returns the library version as a tuple of (major, minor, patch).
#[must_use]
pub fn version() -> (usize, usize, usize) {
    (version_major(), version_minor(), version_patch())
}

/// Which kernel facilities this build of ForkUnion was compiled to use.
#[must_use]
pub fn comptime_capabilities() -> Capabilities {
    Capabilities(unsafe { fu_comptime_capabilities() })
}

/// Formats a capability bitset into a comma-separated name list, like `"threads,topology"`.
///
/// POLISH: returns an owned `String`, since `fu_name_capabilities` writes into a caller buffer, not
/// a static pointer; a fixed-capacity stack type would avoid this allocation.
#[cfg(feature = "std")]
pub fn name_capabilities(caps: Capabilities) -> Result<std::string::String> {
    // `FORKUNION_CAPABILITIES_NAME_CAPACITY`: 18 names total 306 bytes, plus a terminator.
    let mut buf = [0u8; 512];
    let mut written = 0usize;
    Error::check(
        unsafe { fu_name_capabilities(caps.0, buf.as_mut_ptr() as *mut c_char, buf.len(), &mut written) },
        "fu_name_capabilities",
    )?;
    let len = core::cmp::min(written, buf.len());
    // Trim any trailing NUL the C side may have written.
    let bytes = &buf[..len];
    let bytes = match bytes.iter().position(|&b| b == 0) {
        Some(nul) => &bytes[..nul],
        None => bytes,
    };
    match core::str::from_utf8(bytes) {
        Ok(text) => Ok(std::string::String::from(text)),
        Err(_) => Err(Error::new(Status::Unknown, "fu_name_capabilities wrote invalid UTF-8")),
    }
}

/// The set [`comptime_capabilities`] bits, comma-separated, like `"threads,topology"`.
#[cfg(feature = "std")]
pub fn comptime_capabilities_string() -> Result<std::string::String> {
    name_capabilities(comptime_capabilities())
}

/// Which features this machine turned out to offer, probing the CPU and the memory system.
#[must_use]
pub fn runtime_capabilities() -> Capabilities {
    Capabilities(unsafe { fu_runtime_capabilities() })
}

/// The set [`runtime_capabilities`] bits, comma-separated, like `"arm64_yield,numa_aware"`.
#[cfg(feature = "std")]
pub fn runtime_capabilities_string() -> Result<std::string::String> {
    name_capabilities(runtime_capabilities())
}

/// Returns the memory domain nearest a PCI device, such as a GPU or a NIC, from its
/// `domain:bus:device.function` ID as drivers report it, with no [`Topology`] needed.
pub fn memory_domain_id_of_pci(pci_bus_id: &core::ffi::CStr) -> Result<MemoryDomainId> {
    let mut raw: i32 = -1;
    Error::check(
        unsafe { fu_memory_domain_id_of_pci(pci_bus_id.as_ptr(), &mut raw) },
        "fu_memory_domain_id_of_pci",
    )?;
    Ok(MemoryDomainId(raw))
}

/// A position in the topology's array of __compute__ domains, in `[0, compute_domains_count())`.
///
/// Distinct from [`MemoryDomain`], and deliberately not interchangeable with it. The two axes are
/// indexed independently: an Apple M5 Pro reports three compute domains over a single memory
/// domain, so a compute index of `2` names no memory domain at all.
///
/// This is not hypothetical. Handing a compute-domain index to `DomainAllocator::new`, which
/// expects a memory-domain index, compiles and works on every machine where the two counts happen
/// to match, then misplaces memory where they diverge. Unlike a C++ `enum`, a newtype also refuses
/// `slice[compute_domain]`, because `Index<usize>` will not accept it - which is the other half of
/// the same bug.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComputeDomain(pub usize);

/// A position in the topology's array of __memory__ domains, in `[0, memory_domains_count())`, kept
/// separate from [`ComputeDomain`] for the reasons given there.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemoryDomain(pub usize);

/// A rung of the dense QoS ladder, in `[0, compute_levels_count())`, least performant first.
///
/// An ordinal for grouping, never a magnitude to weigh work by, and never a domain position -
/// so it is neither a bare `usize` nor interchangeable with [`ComputeDomain`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComputeLevel(pub usize);

/// An OS memory-domain ID - a NUMA node - the allocators key off, obtained from
/// [`Topology::memory_domain_id_at_index`]; `-1` when there is none.
///
/// Distinct from [`MemoryDomain`]: that is a dense index for iteration, this is the sparse OS ID
/// the kernel labels a node with. A [`DomainAllocator`](crate::DomainAllocator) holds only this
/// ID, so it - and every [`AllocationResult`](crate::AllocationResult) it hands out - is free of
/// the topology handle and can outlive it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemoryDomainId(pub i32);

impl ComputeDomain {
    /// The raw index, for the FFI boundary and for arithmetic.
    #[inline]
    #[must_use]
    pub fn get(self) -> usize {
        self.0
    }
}

impl MemoryDomain {
    /// The raw index, for the FFI boundary and for arithmetic.
    #[inline]
    #[must_use]
    pub fn get(self) -> usize {
        self.0
    }
}

impl ComputeLevel {
    /// The raw rung, for the FFI boundary and for indexing a per-level table.
    #[inline]
    #[must_use]
    pub fn get(self) -> usize {
        self.0
    }
}

impl MemoryDomainId {
    /// The raw OS ID, for the FFI boundary; `-1` names no domain.
    #[inline]
    #[must_use]
    pub fn get(self) -> i32 {
        self.0
    }

    /// Whether this ID names a real domain rather than the `-1` sentinel.
    #[inline]
    #[must_use]
    pub fn is_valid(self) -> bool {
        self.0 >= 0
    }
}

/// An explicit, owned handle to the machine's compute and memory topology.
///
/// The topology is discovered once, when [`Topology::new`] is called, and every affinity query,
/// NUMA allocation, and pool spawn is answered against this handle rather than a process-wide
/// singleton. Create one near the start of a program and share it (`&Topology`) with the pools and
/// allocators that need it; it is [`Send`] + [`Sync`], so a single handle serves every thread.
///
/// # Examples
///
/// ```rust
/// use forkunion::*;
///
/// let topology = Topology::new().expect("Failed to probe topology");
/// let cores = topology.logical_cores_count().unwrap();
/// let pool = ThreadPool::spawn(&topology, cores.max(1)).expect("Failed to spawn pool");
/// assert_eq!(pool.threads_count(), cores.max(1));
/// ```
pub struct Topology {
    inner: *mut TopologyHandle,
}

unsafe impl Send for Topology {}
unsafe impl Sync for Topology {}

impl Topology {
    /// Probes the machine and builds a fresh topology handle.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if the C side could not allocate or populate the handle.
    pub fn new() -> Result<Self> {
        let mut inner: *mut TopologyHandle = core::ptr::null_mut();
        // ? An allocation failure and a machine that will not describe itself now arrive apart.
        Error::check(unsafe { fu_topology_new(&mut inner) }, "fu_topology_new")?;
        Ok(Self { inner })
    }

    /// Raw C handle, for FFI that takes the topology pointer directly - the symmetric allocator.
    pub(crate) fn raw(&self) -> *mut TopologyHandle {
        self.inner
    }

    /// Returns the number of logical cores backing a given compute domain.
    ///
    /// Zero if `compute_domain` is out of range. Use it to size a per-compute-domain pool
    /// ([`ThreadPool::spawn_on`](crate::ThreadPool::spawn_on)) or to weight work across uneven
    /// compute domains.
    pub fn logical_cores_count_in(&self, compute_domain: ComputeDomain) -> Result<usize> {
        let mut answer = usize::MAX;
        Error::check(
            unsafe { fu_logical_cores_count_in(self.inner, compute_domain.get(), &mut answer) },
            "fu_logical_cores_count_in",
        )?;
        Ok(answer)
    }

    /// Returns the number of logical CPU cores available on the system.
    pub fn logical_cores_count(&self) -> Result<usize> {
        let mut answer = usize::MAX;
        Error::check(
            unsafe { fu_logical_cores_count(self.inner, &mut answer) },
            "fu_logical_cores_count",
        )?;
        Ok(answer)
    }

    /// Returns the number of distinct thread compute_domains available.
    ///
    /// A "compute_domain" represents a group of threads that share the same:
    /// - __NUMA memory domain__ - threads with fast local memory access
    /// - __Quality-of-Service level__ - P-cores vs E-cores on heterogeneous CPUs
    /// - __Cache hierarchy__ - threads sharing L3 cache
    ///
    /// # Typical Values
    ///
    /// - `1` on most desktop, laptop, or IoT platforms with unified memory
    /// - `2-8` on typical dual-socket servers or heterogeneous mobile chips
    /// - `4-32` on high-end cloud servers with multiple sockets
    pub fn compute_domains_count(&self) -> Result<usize> {
        let mut answer = usize::MAX;
        Error::check(
            unsafe { fu_compute_domains_count(self.inner, &mut answer) },
            "fu_compute_domains_count",
        )?;
        Ok(answer)
    }

    /// Returns the performance level of a compute domain (higher = more performant).
    pub fn compute_level_in(&self, compute_domain: ComputeDomain) -> Result<ComputeLevel> {
        let mut answer = usize::MAX;
        Error::check(
            unsafe { fu_compute_level_in(self.inner, compute_domain.get(), &mut answer) },
            "fu_compute_level_in",
        )?;
        Ok(ComputeLevel(answer))
    }

    /// Returns the number of distinct Quality-of-Service levels.
    ///
    /// May be smaller than [`compute_domains_count`](Self::compute_domains_count), as several
    /// domains can share one level - equally-fast cores may still be split across cache clusters,
    /// or across NUMA nodes.
    pub fn compute_levels_count(&self) -> Result<usize> {
        let mut answer = usize::MAX;
        Error::check(
            unsafe { fu_compute_levels_count(self.inner, &mut answer) },
            "fu_compute_levels_count",
        )?;
        Ok(answer)
    }

    /// Returns the relative throughput of one core in a compute domain (0 if unknown).
    ///
    /// A magnitude on the Linux `cpu_capacity` scale, where 1024 is the fastest core present.
    /// This is the number to weight work by - [`compute_level_in`](Self::compute_level_in) is a
    /// dense ordinal and must never be divided by. Platforms that rank cores without rating them
    /// report 0 here; fall back to [`threads_count_in`](crate::ThreadPool::threads_count_in) when
    /// they do.
    pub fn compute_capacity_in(&self, compute_domain: ComputeDomain) -> Result<usize> {
        let mut answer = usize::MAX;
        Error::check(
            unsafe { fu_compute_capacity_in(self.inner, compute_domain.get(), &mut answer) },
            "fu_compute_capacity_in",
        )?;
        Ok(answer)
    }

    /// Returns each core's share of the L2 serving a compute domain (0 if unknown).
    ///
    /// Sizes a cache-resident chunk, which is a different question from how many chunks a domain
    /// deserves - domains of equal throughput may back onto very differently sized caches.
    pub fn compute_cache_bytes_per_core_in(&self, compute_domain: ComputeDomain) -> Result<usize> {
        let mut answer = usize::MAX;
        Error::check(
            unsafe { fu_compute_cache_bytes_per_core_in(self.inner, compute_domain.get(), &mut answer) },
            "fu_compute_cache_bytes_per_core_in",
        )?;
        Ok(answer)
    }

    /// Returns the number of memory domains available.
    pub fn memory_domains_count(&self) -> Result<usize> {
        let mut answer = usize::MAX;
        Error::check(
            unsafe { fu_memory_domains_count(self.inner, &mut answer) },
            "fu_memory_domains_count",
        )?;
        Ok(answer)
    }

    /// Resolves a memory domain's dense index to the OS ID a
    /// [`DomainAllocator`](crate::DomainAllocator) takes.
    ///
    /// A real domain may itself carry `-1` where the OS names none, so an out-of-range index is a
    /// reported failure rather than the same sentinel.
    pub fn memory_domain_id_at_index(&self, memory_domain: MemoryDomain) -> Result<MemoryDomainId> {
        let mut raw: i32 = -1;
        Error::check(
            unsafe { fu_memory_domain_id_at_index(self.inner, memory_domain.get(), &mut raw) },
            "fu_memory_domain_id_at_index",
        )?;
        Ok(MemoryDomainId(raw))
    }

    /// Returns the memory domain nearest a given compute domain, its local allocation target.
    ///
    /// Performance - tiers, latencies, bandwidths, distances - is not the topology's to declare:
    /// harvest a [`Fabric`](crate::Fabric) to measure it in-process.
    pub fn local_memory_of(&self, compute_domain: ComputeDomain) -> Result<MemoryDomain> {
        let mut answer = usize::MAX;
        let raw = unsafe { fu_local_memory_of(self.inner, compute_domain.get(), &mut answer) };
        Error::check(raw, "fu_local_memory_of")?;
        Ok(MemoryDomain(answer))
    }

    /// Returns the RAM volume, in bytes, held by a given memory domain (0 if out of range).
    pub fn volume_ram_in(&self, memory_domain: MemoryDomain) -> Result<usize> {
        let mut answer = usize::MAX;
        Error::check(
            unsafe { fu_volume_ram_in(self.inner, memory_domain.get(), &mut answer) },
            "fu_volume_ram_in",
        )?;
        Ok(answer)
    }

    /// Returns the total RAM volume, in bytes, across all memory domains, regardless of page size.
    pub fn volume_ram(&self) -> Result<usize> {
        let mut answer = usize::MAX;
        Error::check(unsafe { fu_volume_ram(self.inner, &mut answer) }, "fu_volume_ram")?;
        Ok(answer)
    }

    /// Returns the huge-page volume, in bytes, on a given memory domain (0 if out of range).
    pub fn volume_huge_pages_in(&self, memory_domain: MemoryDomain) -> Result<usize> {
        let mut answer = usize::MAX;
        Error::check(
            unsafe { fu_volume_huge_pages_in(self.inner, memory_domain.get(), &mut answer) },
            "fu_volume_huge_pages_in",
        )?;
        Ok(answer)
    }

    /// Returns the total huge-page volume, in bytes, across all memory domains.
    pub fn volume_huge_pages(&self) -> Result<usize> {
        let mut answer = usize::MAX;
        Error::check(
            unsafe { fu_volume_huge_pages(self.inner, &mut answer) },
            "fu_volume_huge_pages",
        )?;
        Ok(answer)
    }

    /// Returns the number of free huge pages in a given memory domain (0 if out of range).
    pub fn huge_pages_count_in(&self, memory_domain: MemoryDomain) -> Result<usize> {
        let mut answer = usize::MAX;
        Error::check(
            unsafe { fu_huge_pages_count_in(self.inner, memory_domain.get(), &mut answer) },
            "fu_huge_pages_count_in",
        )?;
        Ok(answer)
    }

    /// Returns the total number of free huge pages across all memory domains.
    pub fn huge_pages_count(&self) -> Result<usize> {
        let mut answer = usize::MAX;
        Error::check(
            unsafe { fu_huge_pages_count(self.inner, &mut answer) },
            "fu_huge_pages_count",
        )?;
        Ok(answer)
    }
}

impl Drop for Topology {
    fn drop(&mut self) {
        unsafe {
            fu_topology_delete(self.inner);
        }
    }
}

/// Defines whether the calling thread participates in task execution.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CallerExclusivity {
    /// The calling thread participates in the workload, spawning N-1 workers
    Inclusive = 0,
    /// The calling thread only coordinates, doesn't execute tasks, spawning N workers
    Exclusive = 1,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    #[cfg_attr(miri, ignore)]
    #[test]
    fn capabilities_are_reported_and_nameable() {
        let topology = Topology::new().unwrap();
        let comptime = comptime_capabilities();
        let runtime = runtime_capabilities();
        std::eprintln!("Comptime: {:?}", comptime_capabilities_string());
        std::eprintln!("Runtime:  {:?}", runtime_capabilities_string());
        assert!(runtime_capabilities_string().is_ok());

        // Threads are the one facility every supported platform has.
        assert!(comptime.contains(Capabilities::OS_THREADS));

        // The aggregate is implied, never hand-set: pools need threads and a topology to spawn.
        assert_eq!(
            comptime.contains(Capabilities::COLOCATE_POOLS_ON_DOMAIN),
            comptime.contains(Capabilities::OS_THREADS) && comptime.contains(Capabilities::TOPOLOGY)
        );

        // Placing pages on a node presumes we discovered the nodes.
        if comptime.contains(Capabilities::PLACE_MEMORY_ON_DOMAIN) {
            assert!(comptime.contains(Capabilities::TOPOLOGY));
        }

        // Whatever we can construct, we can only construct because a capability was compiled in.
        if !comptime.contains(Capabilities::COLOCATE_POOLS_ON_DOMAIN) {
            assert_eq!(topology.compute_domains_count().unwrap(), 1);
        }

        // One facility, two questions of the same bit: a machine can only _offer_ page placement if
        // this build compiled the path that asks for it.
        if runtime.contains(Capabilities::PLACE_MEMORY_ON_DOMAIN) {
            assert!(comptime.contains(Capabilities::PLACE_MEMORY_ON_DOMAIN));
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn topology_counts_and_core_partition() {
        let topology = Topology::new().unwrap();
        let cores = topology.logical_cores_count().unwrap();
        let compute_domains = topology.compute_domains_count().unwrap();
        let compute_levels = topology.compute_levels_count().unwrap();
        let memory_domains = topology.memory_domains_count().unwrap();
        assert!(cores > 0 && compute_domains > 0 && memory_domains > 0);

        // Every core belongs to exactly one compute domain.
        let partitioned: usize = (0..compute_domains)
            .map(|domain| topology.logical_cores_count_in(ComputeDomain(domain)).unwrap())
            .sum();
        assert_eq!(partitioned, cores);

        // Levels are dense ranks over domains, so they can never outnumber them.
        assert!(compute_levels <= compute_domains);

        for domain in (0..compute_domains).map(ComputeDomain) {
            assert!(topology.compute_level_in(domain).unwrap().get() < compute_levels.max(1));
            assert!(topology.local_memory_of(domain).unwrap().get() < memory_domains);
            // Capacity and cache are magnitudes; 0 is unknown, never negative, nonzero unasserted.
            let _capacity = topology.compute_capacity_in(domain).unwrap();
            let _cache_bytes_per_core = topology.compute_cache_bytes_per_core_in(domain).unwrap();
        }

        // An index this machine does not have is absence, and now says so instead of answering 0 -
        // which was indistinguishable from a domain that genuinely rates zero.
        assert!(
            topology
                .compute_capacity_in(ComputeDomain(compute_domains + 64))
                .is_err()
        );
        assert!(
            topology
                .compute_cache_bytes_per_core_in(ComputeDomain(compute_domains + 64))
                .is_err()
        );
        assert!(topology.local_memory_of(ComputeDomain(compute_domains + 64)).is_err());
    }
}
