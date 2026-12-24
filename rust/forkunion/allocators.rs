//! NUMA-aware allocation - domain allocators, pinned vectors, replicated and sharded arrays.
//!
//! Owns the `fu_allocate_*`/`fu_free_*` FFI; mirrors the C++ `allocators` header.
//!
//! File: rust/forkunion/allocators.rs
//! Author: Ash Vardanian
//! Date: July 13, 2026

use alloc::collections::TryReserveError;
use alloc::vec::Vec;
use core::alloc::{AllocError, Allocator, Layout};
use core::ffi::{c_int, c_void};
use core::ptr::NonNull;
use core::slice;

use crate::parallel::{ParallelSlice, ParallelSliceMut};
use crate::topology::{MemoryDomain, MemoryDomainId, Topology};
use crate::types::{DEFAULT_ALIGNMENT, Error, Result, Status, SyncMutPtr, TopologyHandle, bytes_for_elements};

// C FFI declarations
unsafe extern "C" {
    fn fu_allocate_at_least_on_domain_id(
        memory_domain_id: i32,
        minimum_bytes: usize,
        allocated_bytes: *mut usize,
        bytes_per_page: *mut usize,
        memory_out: *mut *mut c_void,
    ) -> c_int;
    fn fu_allocate_on_domain_id(memory_domain_id: i32, bytes: usize, memory_out: *mut *mut c_void) -> c_int;
    fn fu_free_on_domain_id(memory_domain_id: i32, pointer: *mut c_void, bytes: usize);
    fn fu_allocate_symmetric(
        topology: *mut TopologyHandle,
        bytes_per_domain: usize,
        stride_bytes: *mut usize,
        memory_domains_count: *mut usize,
        total_bytes: *mut usize,
        bytes_per_page: *mut usize,
        memory_out: *mut *mut c_void,
    ) -> c_int;
    fn fu_free_symmetric(base: *mut c_void, total_bytes: usize);
}

/// Result of a memory-domain allocation; carries only the OS ID, so it can outlive the topology.
#[derive(Debug)]
pub struct AllocationResult {
    ptr: NonNull<u8>,
    allocated_bytes: usize,
    bytes_per_page: usize,
    // The OS memory-domain ID is all `fu_free_on_domain_id` needs, so the allocation carries no
    // topology handle and can outlive the `Topology` it came from.
    memory_domain_id: MemoryDomainId,
}

impl AllocationResult {
    /// Returns the allocated memory as a mutable byte slice.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.allocated_bytes) }
    }

    /// Returns the allocated memory as an immutable byte slice.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.allocated_bytes) }
    }

    /// Returns the raw pointer to the allocated memory.
    #[must_use]
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Returns the number of bytes actually allocated, which may be larger than requested.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    /// Returns the page size used for this allocation.
    #[must_use]
    pub fn bytes_per_page(&self) -> usize {
        self.bytes_per_page
    }

    /// Returns the OS ID of the memory domain this memory was allocated on.
    #[must_use]
    pub fn memory_domain_id(&self) -> MemoryDomainId {
        self.memory_domain_id
    }

    /// Converts a typed slice into the allocation's memory space.
    ///
    /// # Safety
    ///
    /// The caller must ensure that:
    /// - `T` has the correct alignment for the allocated memory
    /// - The allocation is large enough to hold the requested number of `T` elements
    /// - The memory is properly initialized before use
    #[must_use]
    pub unsafe fn as_mut_slice_of<T>(&mut self) -> &mut [T] {
        let element_size = core::mem::size_of::<T>();
        let element_count = self.allocated_bytes / element_size;
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr() as *mut T, element_count) }
    }

    /// Converts a typed slice into the allocation's memory space, immutably.
    ///
    /// # Safety
    ///
    /// The caller must ensure that:
    /// - `T` has the correct alignment for the allocated memory
    /// - The allocation contains valid data of type `T`
    #[must_use]
    pub unsafe fn as_slice_of<T>(&self) -> &[T] {
        let element_size = core::mem::size_of::<T>();
        let element_count = self.allocated_bytes / element_size;
        unsafe { slice::from_raw_parts(self.ptr.as_ptr() as *const T, element_count) }
    }
}

impl Drop for AllocationResult {
    fn drop(&mut self) {
        unsafe {
            fu_free_on_domain_id(
                self.memory_domain_id.get(),
                self.ptr.as_ptr() as *mut c_void,
                self.allocated_bytes,
            );
        }
    }
}

// Safety: AllocationResult can be sent between threads since it owns its memory

unsafe impl Send for AllocationResult {}
// Safety: AllocationResult can be shared between threads with proper synchronization
unsafe impl Sync for AllocationResult {}

/// An allocator bound to a single memory domain, so every block it hands out is domain-local.
///
/// On a machine whose memory access latency varies with the domain a block lives on, keeping an
/// allocation on the domain of the cores that read it avoids the cross-domain penalty.
///
/// # Examples
///
/// ```rust
/// use forkunion::*;
/// let topology = Topology::new().unwrap();
/// let id = topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap();
/// let allocator = DomainAllocator::new(id).expect("failed to bind allocator to memory domain 0");
/// let allocation = allocator.allocate(1024).expect("failed to allocate 1024 bytes");
///
/// // Access the allocated memory
/// let memory_slice = allocation.as_slice();
/// assert_eq!(memory_slice.len(), 1024);
/// println!("Allocated {} bytes on memory domain {}",
///          allocation.allocated_bytes(), allocation.memory_domain_id().get());
/// ```
#[derive(Debug, Clone, Copy)]
pub struct DomainAllocator {
    memory_domain_id: MemoryDomainId,
}

impl DomainAllocator {
    /// Creates an allocator bound to the memory domain named by `memory_domain_id`.
    ///
    /// # Arguments
    ///
    /// - `memory_domain_id` - The OS memory-domain ID from [`Topology::memory_domain_id_at_index`]
    ///
    /// # Errors
    ///
    /// Returns `None` if the ID is the `-1` sentinel, i.e. it names no domain.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use forkunion::*;
    ///
    /// let topology = Topology::new().unwrap();
    /// // Bind an allocator to the first memory domain
    /// let id = topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap();
    /// let allocator = DomainAllocator::new(id).expect("memory domain 0 should be available");
    ///
    /// // Bind another to a second memory domain when the machine has one
    /// let memory_domains = topology.memory_domains_count().unwrap();
    /// if memory_domains > 1 {
    ///     let id2 = topology.memory_domain_id_at_index(MemoryDomain(1)).unwrap();
    ///     let allocator2 = DomainAllocator::new(id2).expect("memory domain 1 should be available");
    ///     println!("Bound allocator to memory domain: {}", allocator2.memory_domain_id().get());
    /// }
    /// ```
    pub fn new(memory_domain_id: MemoryDomainId) -> Result<Self> {
        if !memory_domain_id.is_valid() {
            return Err(Error::new(
                Status::InvalidArgument,
                "the memory domain ID names no domain",
            ));
        }

        Ok(Self { memory_domain_id })
    }

    /// Returns the OS ID of the memory domain this allocator is bound to.
    #[must_use]
    pub fn memory_domain_id(&self) -> MemoryDomainId {
        self.memory_domain_id
    }

    /// Allocates memory with at least the requested size on this allocator's memory domain.
    ///
    /// Returns both the actual allocated size and page size information, which can be useful for
    /// optimizing memory access patterns.
    ///
    /// # Arguments
    ///
    /// - `minimum_bytes` - The minimum number of bytes to allocate
    ///
    /// # Errors
    ///
    /// Reports `InvalidArgument` for a zero request, and the core's own status otherwise.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use forkunion::*;
    ///
    /// let topology = Topology::new().unwrap();
    /// let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap()).unwrap();
    /// let allocation = allocator.allocate_at_least(1024).expect("Failed to allocate memory");
    ///
    /// println!("Requested 1024 bytes, got {} bytes on {} byte pages",
    ///          allocation.allocated_bytes(), allocation.bytes_per_page());
    ///
    /// // The allocation might be larger than requested due to page alignment
    /// assert!(allocation.allocated_bytes() >= 1024);
    ///
    /// // Access the memory as a byte slice
    /// let memory = allocation.as_slice();
    /// println!("Can access {} bytes of memory", memory.len());
    /// ```
    pub fn allocate_at_least(&self, minimum_bytes: usize) -> Result<AllocationResult> {
        if minimum_bytes == 0 {
            return Err(Error::new(Status::InvalidArgument, "minimum_bytes is zero"));
        }

        let mut allocated_bytes = 0usize;
        let mut bytes_per_page = 0usize;

        unsafe {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            Error::check(
                fu_allocate_at_least_on_domain_id(
                    self.memory_domain_id.get(),
                    minimum_bytes,
                    &mut allocated_bytes as *mut usize,
                    &mut bytes_per_page as *mut usize,
                    &mut ptr,
                ),
                "fu_allocate_at_least_on_domain_id",
            )?;

            Ok(AllocationResult {
                ptr: NonNull::new_unchecked(ptr as *mut u8),
                allocated_bytes,
                bytes_per_page,
                memory_domain_id: self.memory_domain_id,
            })
        }
    }

    /// Allocates exactly the requested number of bytes on this allocator's memory domain.
    ///
    /// # Arguments
    ///
    /// - `bytes` - The exact number of bytes to allocate
    ///
    /// # Errors
    ///
    /// Reports `InvalidArgument` for a zero request, and the core's own status otherwise.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use forkunion::*;
    ///
    /// let topology = Topology::new().unwrap();
    /// let id = topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap();
    /// let allocator = DomainAllocator::new(id).unwrap();
    /// let allocation = allocator.allocate(1024).expect("Failed to allocate memory");
    /// assert_eq!(allocation.allocated_bytes(), 1024);
    ///
    /// // Write some data to the allocated memory
    /// let mut allocation = allocation; // Make mutable
    /// let memory = allocation.as_mut_slice();
    /// memory[0] = 42;
    /// memory[1023] = 255;
    ///
    /// // Verify the data was written
    /// assert_eq!(memory[0], 42);
    /// assert_eq!(memory[1023], 255);
    /// ```
    pub fn allocate(&self, bytes: usize) -> Result<AllocationResult> {
        if bytes == 0 {
            return Err(Error::new(Status::InvalidArgument, "bytes is zero"));
        }

        unsafe {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            Error::check(
                fu_allocate_on_domain_id(self.memory_domain_id.get(), bytes, &mut ptr),
                "fu_allocate_on_domain_id",
            )?;

            Ok(AllocationResult {
                ptr: NonNull::new_unchecked(ptr as *mut u8),
                allocated_bytes: bytes,
                bytes_per_page: 0, // Not provided by fu_allocate
                memory_domain_id: self.memory_domain_id,
            })
        }
    }

    /// Allocates memory for a specific number of elements of type T.
    ///
    /// # Arguments
    ///
    /// - `count` - The number of elements to allocate space for
    ///
    /// # Examples
    ///
    /// ```rust
    /// use forkunion::*;
    ///
    /// let topology = Topology::new().unwrap();
    /// let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap()).unwrap();
    /// let mut allocation = allocator.allocate_for::<u64>(100).expect("Failed to allocate");
    ///
    /// // Verify the allocation size first
    /// assert_eq!(allocation.allocated_bytes(), 100 * std::mem::size_of::<u64>());
    ///
    /// // Access as typed slice
    /// let slice = unsafe { allocation.as_mut_slice_of::<u64>() };
    /// slice[0] = 42;
    /// slice[99] = 12345;
    ///
    /// // Read back the values
    /// assert_eq!(slice[0], 42);
    /// assert_eq!(slice[99], 12345);
    /// ```
    pub fn allocate_for<T>(&self, count: usize) -> Result<AllocationResult> {
        // The allocator guarantees `DEFAULT_ALIGNMENT`, so any element type up to that alignment is
        // satisfied directly; a stricter type cannot be honored and is refused.
        if core::mem::align_of::<T>() > DEFAULT_ALIGNMENT {
            return Err(Error::new(
                Status::Unsupported,
                "element alignment exceeds the allocator's",
            ));
        }
        self.allocate(bytes_for_elements(count, core::mem::size_of::<T>())?)
    }

    /// Allocates memory for at least the specified number of elements of type T.
    ///
    /// This function may allocate more elements than requested for optimal page alignment.
    ///
    /// # Arguments
    ///
    /// - `min_count` - The minimum number of elements to allocate space for
    ///
    /// # Examples
    ///
    /// ```rust
    /// use forkunion::*;
    ///
    /// let topology = Topology::new().unwrap();
    /// let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap()).unwrap();
    /// let mut allocation = allocator.allocate_for_at_least::<u32>(1000).expect("Failed to allocate");
    /// let actual_count = allocation.allocated_bytes() / std::mem::size_of::<u32>();
    /// println!("Requested {} u32s, got space for {} u32s", 1000, actual_count);
    ///
    /// // The allocation provides at least the requested number of elements
    /// assert!(actual_count >= 1000);
    ///
    /// // Initialize the allocated memory
    /// let slice = unsafe { allocation.as_mut_slice_of::<u32>() };
    /// for i in 0..1000 {
    ///     slice[i] = i as u32;
    /// }
    ///
    /// // Verify initialization
    /// assert_eq!(slice[0], 0);
    /// assert_eq!(slice[999], 999);
    /// ```
    pub fn allocate_for_at_least<T>(&self, min_count: usize) -> Result<AllocationResult> {
        self.allocate_at_least(bytes_for_elements(min_count, core::mem::size_of::<T>())?)
    }
}

// SAFETY: blocks come from `fu_allocate_on_domain_id` and return through `fu_free_on_domain_id`
// at the same size, every copy of an allocator names the same domain, and alignments past the
// core's are refused.
unsafe impl Allocator for DomainAllocator {
    fn allocate(&self, layout: Layout) -> core::result::Result<NonNull<[u8]>, AllocError> {
        if layout.align() > DEFAULT_ALIGNMENT {
            return Err(AllocError);
        }
        if layout.size() == 0 {
            let dangling = NonNull::new(core::ptr::without_provenance_mut(layout.align())).ok_or(AllocError)?;
            return Ok(NonNull::slice_from_raw_parts(dangling, 0));
        }
        let mut memory: *mut c_void = core::ptr::null_mut();
        let status = unsafe { fu_allocate_on_domain_id(self.memory_domain_id.get(), layout.size(), &mut memory) };
        let memory = NonNull::new(memory.cast::<u8>())
            .filter(|_| status == 0)
            .ok_or(AllocError)?;
        Ok(NonNull::slice_from_raw_parts(memory, layout.size()))
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if layout.size() != 0 {
            unsafe { fu_free_on_domain_id(self.memory_domain_id.get(), ptr.as_ptr().cast(), layout.size()) }
        }
    }
}

/// Creates an allocator for memory domain 0, used when the specific domain does not matter.
///
/// # Examples
///
/// ```rust
/// use forkunion::*;
///
/// let topology = Topology::new().unwrap();
/// let allocator = default_pinned_allocator(&topology).expect("No memory domains available");
/// let allocation = allocator.allocate(1024).expect("Failed to allocate");
///
/// // The default allocator uses the first memory domain
/// assert_eq!(allocation.memory_domain_id(), topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap());
///
/// // For more control, pin to a specific domain
/// let domains = topology.memory_domains_count().unwrap();
/// println!("System has {} memory domains available", domains);
///
/// if domains > 1 {
///     let allocator_domain1 = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(1)).unwrap()).expect("domain 1 available");
///     let allocation2 = allocator_domain1.allocate(2048).expect("Failed to allocate on domain 1");
///     assert_eq!(allocation2.memory_domain_id(), topology.memory_domain_id_at_index(MemoryDomain(1)).unwrap());
/// }
/// ```
pub fn default_pinned_allocator(topology: &Topology) -> Result<DomainAllocator> {
    DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0))?)
}

/// The error a [`PinnedVec`] reports when its allocator refuses growth or its length would wrap.
fn refused_growth(_: TryReserveError) -> Error {
    Error::new(Status::BadAlloc, "the domain allocator refused to grow the vector")
}

/// A Vec-like container that uses NUMA-aware pinned memory allocation.
///
/// `PinnedVec<T>` provides a dynamic array that allocates memory on a specific memory domain, which
/// should correspond to a `compute_domain_index` for optimal performance with `ThreadPool`. It
/// automatically manages growth and shrinkage.
///
/// # Examples
///
/// ```rust
/// use forkunion::*;
///
/// // Create a vector on memory domain 0
/// let topology = Topology::new().unwrap();
/// let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap()).expect("Failed to create alloc");
/// let mut vec = PinnedVec::<u64>::new_in(allocator);
///
/// // Add elements
/// vec.push(42).expect("Failed to push");
/// vec.push(100).expect("Failed to push");
///
/// // Access elements
/// assert_eq!(vec.len(), 2);
/// assert_eq!(vec[0], 42);
/// assert_eq!(vec[1], 100);
///
/// // Iterate over elements
/// for (i, &value) in vec.iter().enumerate() {
///     println!("Element {}: {}", i, value);
/// }
/// ```
#[derive(Debug)]
pub struct PinnedVec<T> {
    // Only fallible growth reaches it: `Vec`'s own growing methods abort on a refusal.
    items: Vec<T, DomainAllocator>,
}

impl<T> PinnedVec<T> {
    /// Creates a new empty `PinnedVec` using the specified allocator.
    ///
    /// # Arguments
    ///
    /// - `allocator` - The `DomainAllocator` to use for memory allocation
    ///
    /// # Examples
    ///
    /// ```rust
    /// use forkunion::*;
    ///
    /// let topology = Topology::new().unwrap();
    /// let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap()).expect("Failed to create alloc");
    /// let vec = PinnedVec::<i32>::new_in(allocator);
    /// assert_eq!(vec.len(), 0);
    /// assert_eq!(vec.capacity(), 0);
    /// ```
    #[must_use]
    pub fn new_in(allocator: DomainAllocator) -> Self {
        Self {
            items: Vec::new_in(allocator),
        }
    }

    /// Creates a new `PinnedVec` with the specified capacity using the given allocator.
    ///
    /// # Arguments
    ///
    /// - `allocator` - The `DomainAllocator` to use for memory allocation
    /// - `capacity` - The initial capacity to allocate
    ///
    /// # Errors
    ///
    /// Returns `None` if allocation fails.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use forkunion::*;
    ///
    /// let topology = Topology::new().unwrap();
    /// let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap()).expect("Failed to create alloc");
    /// let vec = PinnedVec::<i32>::with_capacity_in(allocator, 100).expect("Failed to create vec");
    /// assert_eq!(vec.len(), 0);
    /// assert_eq!(vec.capacity(), 100);
    /// ```
    pub fn with_capacity_in(allocator: DomainAllocator, capacity: usize) -> Result<Self> {
        let mut vec = Self::new_in(allocator);
        vec.items.try_reserve_exact(capacity).map_err(refused_growth)?;
        Ok(vec)
    }

    /// Returns the number of elements in the vector.
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` if the vector contains no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Returns the number of elements the vector can hold without reallocating.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.items.capacity()
    }

    /// Returns the OS ID of the memory domain this vector's memory is allocated on.
    #[must_use]
    pub fn memory_domain_id(&self) -> MemoryDomainId {
        self.items.allocator().memory_domain_id()
    }

    /// Reserves capacity for at least `additional` more elements.
    ///
    /// # Arguments
    ///
    /// - `additional` - The number of additional elements to reserve space for
    ///
    /// # Errors
    ///
    /// Returns an error if allocation fails.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use forkunion::*;
    ///
    /// let topology = Topology::new().unwrap();
    /// let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap()).expect("Failed to create alloc");
    /// let mut vec = PinnedVec::<i32>::new_in(allocator);
    /// vec.reserve(10).expect("Failed to reserve");
    /// assert!(vec.capacity() >= 10);
    /// ```
    pub fn reserve(&mut self, additional: usize) -> Result<()> {
        self.items.try_reserve(additional).map_err(refused_growth)
    }

    /// Appends an element to the back of the vector.
    ///
    /// # Arguments
    ///
    /// - `value` - The element to append
    ///
    /// # Errors
    ///
    /// Returns an error if allocation fails when growing the vector.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use forkunion::*;
    ///
    /// let topology = Topology::new().unwrap();
    /// let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap()).expect("Failed to create alloc");
    /// let mut vec = PinnedVec::<i32>::new_in(allocator);
    /// vec.push(42).expect("Failed to push");
    /// assert_eq!(vec.len(), 1);
    /// assert_eq!(vec[0], 42);
    /// ```
    pub fn push(&mut self, value: T) -> Result<()> {
        self.reserve(1)?;
        self.items.push(value); // ? Never reallocates after the reservation above
        Ok(())
    }

    /// Removes the last element from the vector and returns it.
    ///
    /// # Returns
    ///
    /// The last element, or `None` if the vector is empty.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use forkunion::*;
    ///
    /// let topology = Topology::new().unwrap();
    /// let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap()).expect("Failed to create alloc");
    /// let mut vec = PinnedVec::<i32>::new_in(allocator);
    /// vec.push(42).expect("Failed to push");
    /// assert_eq!(vec.pop(), Some(42));
    /// assert_eq!(vec.pop(), None);
    /// ```
    pub fn pop(&mut self) -> Option<T> {
        self.items.pop()
    }

    /// Clears the vector, removing all values.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use forkunion::*;
    ///
    /// let topology = Topology::new().unwrap();
    /// let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap()).expect("Failed to create alloc");
    /// let mut vec = PinnedVec::<i32>::new_in(allocator);
    /// vec.push(42).expect("Failed to push");
    /// vec.clear();
    /// assert_eq!(vec.len(), 0);
    /// ```
    pub fn clear(&mut self) {
        self.items.clear();
    }

    /// Returns a raw pointer to the vector's buffer.
    #[must_use]
    pub fn as_ptr(&self) -> *const T {
        self.items.as_ptr()
    }

    /// Returns a mutable raw pointer to the vector's buffer.
    #[must_use]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.items.as_mut_ptr()
    }

    /// Returns a synchronization-friendly mutable pointer wrapper.
    ///
    /// The pointer may be shared between threads as long as each accesses disjoint indices.
    #[must_use]
    pub fn sync_ptr(&self) -> SyncMutPtr<T> {
        SyncMutPtr::new(self.items.as_ptr().cast_mut())
    }

    /// Returns a slice containing the entire vector.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.items
    }

    /// Returns a mutable slice containing the entire vector.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.items
    }

    /// Returns an iterator over the vector.
    pub fn iter(&self) -> core::slice::Iter<'_, T> {
        self.as_slice().iter()
    }

    /// Returns a mutable iterator over the vector.
    pub fn iter_mut(&mut self) -> core::slice::IterMut<'_, T> {
        self.as_mut_slice().iter_mut()
    }

    /// Creates a read-only parallel slice view over the vector.
    #[must_use]
    pub fn par_iter(&self) -> ParallelSlice<'_, T> {
        ParallelSlice::new(self.as_slice())
    }

    /// Creates a mutable parallel slice view over the vector.
    #[must_use]
    pub fn par_iter_mut(&mut self) -> ParallelSliceMut<'_, T>
    where
        T: Send,
    {
        ParallelSliceMut::new(self.as_mut_slice())
    }

    /// Inserts an element at position `index`, shifting all elements after it to the right.
    ///
    /// # Arguments
    ///
    /// - `index` - The position to insert at
    /// - `element` - The element to insert
    ///
    /// # Panics
    ///
    /// Panics if `index > len`.
    ///
    /// # Errors
    ///
    /// Returns an error if allocation fails when growing the vector.
    pub fn insert(&mut self, index: usize, element: T) -> Result<()> {
        if index > self.items.len() {
            panic!(
                "insertion index (is {}) should be <= len (is {})",
                index,
                self.items.len()
            );
        }
        self.reserve(1)?;
        self.items.insert(index, element); // ? Never reallocates after the reservation above
        Ok(())
    }

    /// Removes and returns the element at position `index`, shifting later elements left.
    ///
    /// # Arguments
    ///
    /// - `index` - The position to remove from
    ///
    /// # Panics
    ///
    /// Panics if `index >= len`.
    #[must_use]
    pub fn remove(&mut self, index: usize) -> T {
        self.items.remove(index)
    }

    /// Extend the vector by cloning elements from a slice.
    ///
    /// # Arguments
    ///
    /// - `other` - The slice to copy elements from
    ///
    /// # Errors
    ///
    /// Returns an error if allocation fails when growing the vector.
    pub fn extend_from_slice(&mut self, other: &[T]) -> Result<()>
    where
        T: Clone,
    {
        self.reserve(other.len())?;
        self.items.extend_from_slice(other); // ? Never reallocates after the reservation above
        Ok(())
    }

    /// Returns a reference to an element or subslice depending on the type of index.
    pub fn get<I>(&self, index: I) -> Option<&<I as core::slice::SliceIndex<[T]>>::Output>
    where
        I: core::slice::SliceIndex<[T]>,
    {
        self.as_slice().get(index)
    }

    /// Returns a mutable reference to an element or subslice depending on the type of index.
    pub fn get_mut<I>(&mut self, index: I) -> Option<&mut <I as core::slice::SliceIndex<[T]>>::Output>
    where
        I: core::slice::SliceIndex<[T]>,
    {
        self.as_mut_slice().get_mut(index)
    }

    /// Returns a reference to the first element of the vector, or `None` if it is empty.
    pub fn first(&self) -> Option<&T> {
        self.as_slice().first()
    }

    /// Returns a mutable reference to the first element of the vector, or `None` if it is empty.
    pub fn first_mut(&mut self) -> Option<&mut T> {
        self.as_mut_slice().first_mut()
    }

    /// Returns a reference to the last element of the vector, or `None` if it is empty.
    pub fn last(&self) -> Option<&T> {
        self.as_slice().last()
    }

    /// Returns a mutable reference to the last element of the vector, or `None` if it is empty.
    pub fn last_mut(&mut self) -> Option<&mut T> {
        self.as_mut_slice().last_mut()
    }

    /// Swaps two elements in the vector.
    pub fn swap(&mut self, a: usize, b: usize) {
        self.as_mut_slice().swap(a, b)
    }

    /// Reverses the order of elements in the vector, in place.
    pub fn reverse(&mut self) {
        self.as_mut_slice().reverse()
    }

    /// Returns `true` if the vector contains an element with the given value.
    #[must_use]
    pub fn contains(&self, x: &T) -> bool
    where
        T: PartialEq,
    {
        self.as_slice().contains(x)
    }

    /// Shortens the vector, keeping the first `len` elements and dropping the rest.
    pub fn truncate(&mut self, len: usize) {
        self.items.truncate(len);
    }

    /// Resizes the vector in-place so that `len` is equal to `new_len`.
    pub fn resize(&mut self, new_len: usize, value: T) -> Result<()>
    where
        T: Clone,
    {
        self.reserve(new_len.saturating_sub(self.items.len()))?;
        self.items.resize(new_len, value); // ? Never reallocates after the reservation above
        Ok(())
    }

    /// Resizes the vector in-place so that `len` is equal to `new_len`.
    pub fn resize_with<F>(&mut self, new_len: usize, f: F) -> Result<()>
    where
        F: FnMut() -> T,
    {
        self.reserve(new_len.saturating_sub(self.items.len()))?;
        self.items.resize_with(new_len, f); // ? Never reallocates after the reservation above
        Ok(())
    }

    /// Fills the vector with copies of the given value.
    ///
    /// # Arguments
    ///
    /// - `value` - The value to fill the vector with
    ///
    /// # Examples
    ///
    /// ```rust
    /// use forkunion::*;
    ///
    /// let topology = Topology::new().unwrap();
    /// let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap()).expect("Failed to create alloc");
    /// let mut vec = PinnedVec::<i32>::with_capacity_in(allocator, 5).expect("Failed to create vec");
    /// vec.resize(5, 0).expect("Failed to resize");
    /// vec.fill(42);
    /// assert_eq!(vec.as_slice(), &[42, 42, 42, 42, 42]);
    /// ```
    pub fn fill(&mut self, value: T)
    where
        T: Clone,
    {
        self.as_mut_slice().fill(value);
    }

    /// Fills the vector with values generated by calling a closure repeatedly.
    ///
    /// # Arguments
    ///
    /// - `f` - A closure that generates values to fill the vector with
    ///
    /// # Examples
    ///
    /// ```rust
    /// use forkunion::*;
    ///
    /// let topology = Topology::new().unwrap();
    /// let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap()).expect("Failed to create alloc");
    /// let mut vec = PinnedVec::<i32>::with_capacity_in(allocator, 5).expect("Failed to create vec");
    /// vec.resize(5, 0).expect("Failed to resize");
    /// vec.fill_with(|| 42);
    /// assert_eq!(vec.as_slice(), &[42, 42, 42, 42, 42]);
    /// ```
    pub fn fill_with<F>(&mut self, f: F)
    where
        F: FnMut() -> T,
    {
        self.as_mut_slice().fill_with(f);
    }
}

impl<T> core::ops::Index<usize> for PinnedVec<T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl<T> core::ops::IndexMut<usize> for PinnedVec<T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.as_mut_slice()[index]
    }
}

/// One symmetric mapping the C allocator stripes across every memory domain and frees as a whole.
///
/// Slice `d` starts at `base + d * stride_bytes` and is bound to its own memory domain. The mapping
/// owns its storage and unmaps it on drop; like [`AllocationResult`] it carries no topology handle.
struct SymmetricAllocation {
    base: NonNull<u8>,
    stride_bytes: usize,
    domains: usize,
    total_bytes: usize,
}

impl SymmetricAllocation {
    /// Allocates one mapping of `bytes_per_domain` per memory domain.
    fn new(topology: &Topology, bytes_per_domain: usize) -> Result<Self> {
        let mut stride_bytes = 0usize;
        let mut domains = 0usize;
        let mut total_bytes = 0usize;
        let mut base: *mut c_void = core::ptr::null_mut();
        Error::check(
            unsafe {
                fu_allocate_symmetric(
                    topology.raw(),
                    bytes_per_domain,
                    &mut stride_bytes,
                    &mut domains,
                    &mut total_bytes,
                    core::ptr::null_mut(),
                    &mut base,
                )
            },
            "fu_allocate_symmetric",
        )?;
        let base =
            NonNull::new(base as *mut u8).ok_or(Error::new(Status::BadAlloc, "fu_allocate_symmetric answered NULL"))?;
        Ok(Self {
            base,
            stride_bytes,
            domains,
            total_bytes,
        })
    }

    /// Base of the slice on `memory_domain`, at `base + memory_domain * stride_bytes`.
    fn slice_base(&self, memory_domain: usize) -> *mut u8 {
        assert!(memory_domain < self.domains, "memory domain out of range");
        unsafe { self.base.as_ptr().add(memory_domain * self.stride_bytes) }
    }
}

impl Drop for SymmetricAllocation {
    fn drop(&mut self) {
        unsafe { fu_free_symmetric(self.base.as_ptr() as *mut c_void, self.total_bytes) };
    }
}

unsafe impl Send for SymmetricAllocation {}
unsafe impl Sync for SymmetricAllocation {}

/// One length-`n` copy of a sequence per memory domain, so every thread reads a node-local replica.
///
/// A thin owner of one symmetric mapping - replica `d` lives at `base + d * stride_bytes()` and
/// holds `n` elements, each starting as `T::default()`: the caller fills every replica and keeps
/// them coherent, mirroring the C++ `replicated_array`.
pub struct ReplicatedArray<T> {
    allocation: Option<SymmetricAllocation>,
    len: usize,
    _phantom: core::marker::PhantomData<T>,
}

impl<T: Copy + Default> ReplicatedArray<T> {
    /// Allocates one length-`n` replica per domain, each element `T::default()`.
    pub fn new_in(topology: &Topology, n: usize) -> Result<Self> {
        if n == 0 {
            return Ok(Self::new());
        }
        let bytes_per_domain = bytes_for_elements(n, core::mem::size_of::<T>())?;
        let mut replicas = Self {
            allocation: Some(SymmetricAllocation::new(topology, bytes_per_domain)?),
            len: n,
            _phantom: core::marker::PhantomData,
        };
        for memory_domain in 0..replicas.memory_domains_count() {
            replicas
                .on_memory_domain_mut(MemoryDomain(memory_domain))
                .fill(T::default());
        }
        Ok(replicas)
    }
}

impl<T: Copy> ReplicatedArray<T> {
    /// An empty array holding no mapping.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            allocation: None,
            len: 0,
            _phantom: core::marker::PhantomData,
        }
    }

    /// The logical length of each replica.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the array holds no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The number of per-domain replicas.
    #[must_use]
    pub fn memory_domains_count(&self) -> usize {
        self.allocation.as_ref().map_or(0, |allocation| allocation.domains)
    }

    /// The page-aligned byte distance between consecutive replicas.
    #[must_use]
    pub fn stride_bytes(&self) -> usize {
        self.allocation.as_ref().map_or(0, |allocation| allocation.stride_bytes)
    }

    /// Raw pointer to the replica start on `memory_domain`, for concurrent first-touch fills.
    #[must_use]
    pub fn replica_ptr(&self, memory_domain: MemoryDomain) -> *mut T {
        let allocation = self.allocation.as_ref().expect("empty ReplicatedArray");
        allocation.slice_base(memory_domain.get()) as *mut T
    }

    /// The whole replica living on `memory_domain`.
    #[must_use]
    pub fn on_memory_domain(&self, memory_domain: MemoryDomain) -> &[T] {
        unsafe { slice::from_raw_parts(self.replica_ptr(memory_domain), self.len) }
    }

    /// The whole replica living on `memory_domain`, mutably.
    #[must_use]
    pub fn on_memory_domain_mut(&mut self, memory_domain: MemoryDomain) -> &mut [T] {
        unsafe { slice::from_raw_parts_mut(self.replica_ptr(memory_domain), self.len) }
    }

    /// One element of the replica on `memory_domain`.
    #[must_use]
    pub fn at(&self, memory_domain: MemoryDomain, local_index: usize) -> &T {
        &self.on_memory_domain(memory_domain)[local_index]
    }
}

impl<T: Copy> Default for ReplicatedArray<T> {
    fn default() -> Self {
        Self::new()
    }
}

unsafe impl<T: Send> Send for ReplicatedArray<T> {}
unsafe impl<T: Sync> Sync for ReplicatedArray<T> {}

/// Where a logical element lives - which memory domain, and its index within that shard.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ShardLocation {
    /// The memory domain holding the element.
    pub memory_domain: MemoryDomain,
    /// The element's index within that domain's shard.
    pub local_index: usize,
}

/// A sequence partitioned across memory domains as contiguous segments, each element stored once.
///
/// Each domain owns a contiguous logical segment of `segment()` elements, so element `i` lives at
/// `{i / segment(), i % segment()}` - see [`location_of`](Self::location_of) - and a scan of a
/// domain's shard is sequential in memory. Backed by one symmetric mapping; the trailing shard may
/// be short, and each element starts as `T::default()`, mirroring [`ReplicatedArray`].
pub struct ShardedArray<T> {
    allocation: Option<SymmetricAllocation>,
    len: usize,
    segment: usize,
    _phantom: core::marker::PhantomData<T>,
}

impl<T: Copy + Default> ShardedArray<T> {
    /// Allocates `n` elements partitioned round-robin across the domains, each `T::default()`.
    pub fn new_in(topology: &Topology, n: usize) -> Result<Self> {
        if n == 0 {
            return Ok(Self::new());
        }
        let domains = topology.memory_domains_count()?;
        if domains == 0 {
            return Err(Error::new(
                Status::TopologyUnavailable,
                "the machine reports no memory domains",
            ));
        }
        let segment = n.div_ceil(domains);
        let bytes_per_domain = bytes_for_elements(segment, core::mem::size_of::<T>())?;
        let mut shards = Self {
            allocation: Some(SymmetricAllocation::new(topology, bytes_per_domain)?),
            len: n,
            segment,
            _phantom: core::marker::PhantomData,
        };
        for memory_domain in 0..domains {
            shards
                .on_memory_domain_mut(MemoryDomain(memory_domain))
                .fill(T::default());
        }
        Ok(shards)
    }
}

impl<T: Copy> ShardedArray<T> {
    /// An empty array holding no mapping.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            allocation: None,
            len: 0,
            segment: 0,
            _phantom: core::marker::PhantomData,
        }
    }

    /// The logical length, summed across the shards.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the array holds no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The number of shards, one per memory domain.
    #[must_use]
    pub fn memory_domains_count(&self) -> usize {
        self.allocation.as_ref().map_or(0, |allocation| allocation.domains)
    }

    /// The page-aligned byte distance between consecutive shards.
    #[must_use]
    pub fn stride_bytes(&self) -> usize {
        self.allocation.as_ref().map_or(0, |allocation| allocation.stride_bytes)
    }

    /// The contiguous logical segment size per domain - `ceil(n / memory_domains_count())`.
    #[must_use]
    pub fn segment(&self) -> usize {
        self.segment
    }

    /// How many elements the shard on `memory_domain` holds - a trailing shard may be shorter.
    #[must_use]
    pub fn length_on_memory_domain(&self, memory_domain: MemoryDomain) -> usize {
        let start = memory_domain.get() * self.segment;
        if start >= self.len {
            0
        } else {
            (self.len - start).min(self.segment)
        }
    }

    /// The memory domain and local index that store logical element `logical_index`.
    ///
    /// Requires a non-empty array - `segment()` is the divisor and is zero when empty.
    #[must_use]
    pub fn location_of(&self, logical_index: usize) -> ShardLocation {
        ShardLocation {
            memory_domain: MemoryDomain(logical_index / self.segment),
            local_index: logical_index % self.segment,
        }
    }

    /// Logical index of the element at `local_index` on `memory_domain` - inverse of `location_of`.
    #[must_use]
    pub fn logical_index_of(&self, memory_domain: MemoryDomain, local_index: usize) -> usize {
        memory_domain.get() * self.segment + local_index
    }

    /// Raw start of the shard on `memory_domain`, for concurrent fills through a raw pointer.
    #[must_use]
    pub fn shard_ptr(&self, memory_domain: MemoryDomain) -> *mut T {
        let allocation = self.allocation.as_ref().expect("empty ShardedArray");
        allocation.slice_base(memory_domain.get()) as *mut T
    }

    /// The whole shard living on `memory_domain`.
    #[must_use]
    pub fn on_memory_domain(&self, memory_domain: MemoryDomain) -> &[T] {
        unsafe {
            slice::from_raw_parts(
                self.shard_ptr(memory_domain),
                self.length_on_memory_domain(memory_domain),
            )
        }
    }

    /// The whole shard living on `memory_domain`, mutably.
    #[must_use]
    pub fn on_memory_domain_mut(&mut self, memory_domain: MemoryDomain) -> &mut [T] {
        let len = self.length_on_memory_domain(memory_domain);
        unsafe { slice::from_raw_parts_mut(self.shard_ptr(memory_domain), len) }
    }

    /// The single home of a logical element.
    #[must_use]
    pub fn at(&self, memory_domain: MemoryDomain, local_index: usize) -> &T {
        &self.on_memory_domain(memory_domain)[local_index]
    }
}

impl<T: Copy> Default for ShardedArray<T> {
    fn default() -> Self {
        Self::new()
    }
}

unsafe impl<T: Send> Send for ShardedArray<T> {}
unsafe impl<T: Sync> Sync for ShardedArray<T> {}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::*;
    use crate::*;

    /// Each replica is an independent length-`n` buffer, so a domain-dependent fill must read back
    /// exactly on its own domain - any aliasing between replicas would corrupt the pattern.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn replicated_array_gives_every_domain_a_copy() {
        let topology = Topology::new().unwrap();
        let n = 4096usize;
        let mut replicas: ReplicatedArray<u32> = ReplicatedArray::new_in(&topology, n).expect("replicated array");
        assert_eq!(replicas.len(), n);
        assert!(
            replicas
                .on_memory_domain(MemoryDomain(0))
                .iter()
                .all(|&value| value == 0)
        );
        assert_eq!(
            replicas.memory_domains_count(),
            topology.memory_domains_count().unwrap()
        );

        let domains = replicas.memory_domains_count();
        for domain in 0..domains {
            let replica = replicas.on_memory_domain_mut(MemoryDomain(domain));
            assert_eq!(replica.len(), n);
            for (index, slot) in replica.iter_mut().enumerate() {
                *slot = (domain * n + index) as u32;
            }
        }

        for domain in 0..domains {
            for index in 0..n {
                assert_eq!(*replicas.at(MemoryDomain(domain), index), (domain * n + index) as u32);
            }
        }
    }

    /// The shards tile the logical range exactly once, and `location_of` is the inverse of
    /// `logical_index_of` - every element has a single home and the two mappings agree.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn sharded_array_round_trips_its_segments() {
        let topology = Topology::new().unwrap();
        let n = 4096usize;
        let mut shards: ShardedArray<u32> = ShardedArray::new_in(&topology, n).expect("sharded array");
        let domains = shards.memory_domains_count();
        let segment = shards.segment();
        assert_eq!(shards.len(), n);

        let footprint: usize = (0..domains)
            .map(|domain| shards.length_on_memory_domain(MemoryDomain(domain)))
            .sum();
        assert_eq!(footprint, n);

        for domain in 0..domains {
            let shard = shards.on_memory_domain_mut(MemoryDomain(domain));
            for (local, slot) in shard.iter_mut().enumerate() {
                *slot = (domain * segment + local) as u32;
            }
        }

        for logical in 0..n {
            let location = shards.location_of(logical);
            assert_eq!(
                shards.logical_index_of(location.memory_domain, location.local_index),
                logical
            );
            assert_eq!(*shards.at(location.memory_domain, location.local_index), logical as u32);
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn domain_allocator_binds_to_an_existing_domain_only() {
        let topology = Topology::new().unwrap();
        let memory_domains = topology.memory_domains_count().unwrap();
        assert!(memory_domains > 0, "system should have at least one memory domain");

        // Valid memory domain
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("memory domain 0 should be available");
        assert_eq!(allocator.memory_domain_id().get(), 0);

        // An index this machine does not have is now a reported refusal rather than a `-1` that a
        // real domain could also carry.
        assert!(
            topology
                .memory_domain_id_at_index(MemoryDomain(memory_domains + 10))
                .is_err(),
            "an out-of-range memory domain must be refused"
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn allocation_is_exact_and_on_its_domain() {
        let topology = Topology::new().unwrap();
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("Failed to create alloc");
        let allocation = allocator.allocate(1024).expect("Failed to allocate 1024 bytes");

        assert_eq!(allocation.allocated_bytes(), 1024);
        assert_eq!(allocation.memory_domain_id().get(), 0);

        // Test that we can write to the memory
        let slice = allocation.as_slice();
        assert_eq!(slice.len(), 1024);
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn zero_byte_allocation_is_refused() {
        let topology = Topology::new().unwrap();
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("Failed to create alloc");
        assert!(
            allocator.allocate(0).is_err(),
            "Allocating 0 bytes is a refused request, not an empty one"
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn allocate_at_least_rounds_up_on_its_domain() {
        let topology = Topology::new().unwrap();
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("Failed to create alloc");
        let allocation = allocator
            .allocate_at_least(1000)
            .expect("Failed to allocate at least 1000 bytes");

        assert!(allocation.allocated_bytes() >= 1000);
        assert_eq!(allocation.memory_domain_id().get(), 0);

        // bytes_per_page should be set to something reasonable
        if allocation.bytes_per_page() > 0 {
            assert!(allocation.bytes_per_page() >= 512); // Reasonable minimum page size
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn pinned_vec_starts_empty_without_capacity() {
        let topology = Topology::new().unwrap();
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("Failed to create alloc");
        let vec = PinnedVec::<i32>::new_in(allocator);
        assert_eq!(vec.len(), 0);
        assert_eq!(vec.capacity(), 0);
        assert_eq!(vec.memory_domain_id().get(), 0);
        assert!(vec.is_empty());
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn pinned_vec_reserves_the_capacity_it_was_given() {
        let topology = Topology::new().unwrap();
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("Failed to create alloc");
        let vec = PinnedVec::<i32>::with_capacity_in(allocator, 10).expect("Failed to create vec");
        assert_eq!(vec.len(), 0);
        assert_eq!(vec.capacity(), 10);
        assert_eq!(vec.memory_domain_id().get(), 0);
        assert!(vec.is_empty());
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn pinned_vec_pops_in_reverse_push_order() {
        let topology = Topology::new().unwrap();
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("Failed to create alloc");
        let mut vec = PinnedVec::<i32>::new_in(allocator);

        // Test push
        vec.push(42).expect("Failed to push");
        assert_eq!(vec.len(), 1);
        assert!(!vec.is_empty());
        assert_eq!(vec[0], 42);

        vec.push(100).expect("Failed to push");
        assert_eq!(vec.len(), 2);
        assert_eq!(vec[1], 100);

        // Test pop
        assert_eq!(vec.pop(), Some(100));
        assert_eq!(vec.len(), 1);
        assert_eq!(vec.pop(), Some(42));
        assert_eq!(vec.len(), 0);
        assert_eq!(vec.pop(), None);
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn pinned_vec_indexes_and_writes_through_indices() {
        let topology = Topology::new().unwrap();
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("Failed to create alloc");
        let mut vec = PinnedVec::<i32>::new_in(allocator);
        vec.push(10).expect("Failed to push");
        vec.push(20).expect("Failed to push");
        vec.push(30).expect("Failed to push");

        // Test indexing
        assert_eq!(vec[0], 10);
        assert_eq!(vec[1], 20);
        assert_eq!(vec[2], 30);

        // Test mutable indexing
        vec[1] = 25;
        assert_eq!(vec[1], 25);
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn pinned_vec_clear_empties_it() {
        let topology = Topology::new().unwrap();
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("Failed to create alloc");
        let mut vec = PinnedVec::<i32>::new_in(allocator);
        vec.push(1).expect("Failed to push");
        vec.push(2).expect("Failed to push");
        vec.push(3).expect("Failed to push");

        assert_eq!(vec.len(), 3);
        vec.clear();
        assert_eq!(vec.len(), 0);
        assert!(vec.is_empty());
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn pinned_vec_inserts_and_removes_in_the_middle() {
        let topology = Topology::new().unwrap();
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("Failed to create alloc");
        let mut vec = PinnedVec::<i32>::new_in(allocator);
        vec.push(1).expect("Failed to push");
        vec.push(3).expect("Failed to push");

        // Insert in the middle
        vec.insert(1, 2).expect("Failed to insert");
        assert_eq!(vec.len(), 3);
        assert_eq!(vec[0], 1);
        assert_eq!(vec[1], 2);
        assert_eq!(vec[2], 3);

        // Remove from the middle
        let removed = vec.remove(1);
        assert_eq!(removed, 2);
        assert_eq!(vec.len(), 2);
        assert_eq!(vec[0], 1);
        assert_eq!(vec[1], 3);
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn pinned_vec_reserve_grows_capacity_alone() {
        let topology = Topology::new().unwrap();
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("Failed to create alloc");
        let mut vec = PinnedVec::<i32>::new_in(allocator);
        assert_eq!(vec.capacity(), 0);

        vec.reserve(10).expect("Failed to reserve");
        assert!(vec.capacity() >= 10);
        assert_eq!(vec.len(), 0);

        // Adding elements shouldn't require new allocation
        for i in 0..10 {
            vec.push(i).expect("Failed to push");
        }
        assert_eq!(vec.len(), 10);
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn pinned_vec_extends_from_a_slice_in_order() {
        let topology = Topology::new().unwrap();
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("Failed to create alloc");
        let mut vec = PinnedVec::<i32>::new_in(allocator);
        let data = [1, 2, 3, 4, 5];

        vec.extend_from_slice(&data).expect("Failed to extend");
        assert_eq!(vec.len(), 5);
        for (i, &value) in data.iter().enumerate() {
            assert_eq!(vec[i], value);
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn pinned_vec_iterates_by_reference_and_mutably() {
        let topology = Topology::new().unwrap();
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("Failed to create alloc");
        let mut vec = PinnedVec::<i32>::new_in(allocator);
        for i in 0..5 {
            vec.push(i).expect("Failed to push");
        }

        // Test immutable iterator
        let collected: Vec<i32> = vec.iter().copied().collect();
        let expected = Vec::from([0, 1, 2, 3, 4]);
        assert_eq!(collected, expected);

        // Test mutable iterator
        for value in vec.iter_mut() {
            *value *= 2;
        }
        assert_eq!(vec[0], 0);
        assert_eq!(vec[1], 2);
        assert_eq!(vec[2], 4);
        assert_eq!(vec[3], 6);
        assert_eq!(vec[4], 8);
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn pinned_vec_views_as_shared_and_mutable_slices() {
        let topology = Topology::new().unwrap();
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("Failed to create alloc");
        let mut vec = PinnedVec::<i32>::new_in(allocator);
        for i in 0..5 {
            vec.push(i).expect("Failed to push");
        }

        // Test as_slice
        let slice = vec.as_slice();
        assert_eq!(slice.len(), 5);
        assert_eq!(slice[2], 2);

        // Test as_mut_slice
        let mut_slice = vec.as_mut_slice();
        mut_slice[2] = 99;
        assert_eq!(vec[2], 99);
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn pinned_vec_grows_past_its_first_allocation() {
        let topology = Topology::new().unwrap();
        let allocator = DomainAllocator::new(topology.memory_domain_id_at_index(MemoryDomain(0)).unwrap())
            .expect("Failed to create alloc");
        let mut vec = PinnedVec::<i32>::new_in(allocator);

        // Push many elements to test growth
        for i in 0..100 {
            vec.push(i).expect("Failed to push");
        }

        assert_eq!(vec.len(), 100);
        for i in 0..100 {
            assert_eq!(vec[i], i as i32);
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn invalid_domain_id_yields_no_allocator() {
        let topology = Topology::new().unwrap();
        let memory_domains = topology.memory_domains_count().unwrap();
        assert!(
            topology
                .memory_domain_id_at_index(MemoryDomain(memory_domains + 1))
                .is_err()
        );
    }

    /// Standard containers keep their storage on the domain, and a growth the allocator refuses
    /// comes back as `BadAlloc` rather than aborting the process, as `Vec::push` itself would.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn domain_allocator_backs_standard_containers() {
        let topology = Topology::new().unwrap();
        let allocator = default_pinned_allocator(&topology).unwrap();
        let boxed = alloc::boxed::Box::new_in(42u64, allocator);
        assert_eq!(*boxed, 42);
        let mut items: Vec<u32, DomainAllocator> = Vec::new_in(allocator);
        items.try_reserve(1024).unwrap();
        items.extend(0..1024);
        assert_eq!(items[1023], 1023);

        #[repr(align(8192))]
        struct OverAligned(#[allow(dead_code)] u8);
        let mut refused = PinnedVec::<OverAligned>::new_in(allocator);
        assert_eq!(refused.push(OverAligned(1)).unwrap_err().status, Status::BadAlloc);
    }

    #[test]
    fn pinned_vec_is_send_and_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}

        assert_send::<PinnedVec<i32>>();
        assert_sync::<PinnedVec<i32>>();
    }
}
