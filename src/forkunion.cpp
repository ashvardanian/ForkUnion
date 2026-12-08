/**
 *  @file src/forkunion.cpp
 *  @author Ash Vardanian
 *  @date June 27, 2025
 *  @brief Low-latency OpenMP-style NUMA-aware cross-platform fine-grained parallelism library.
 */
#define FORKUNION_RUNTIME_DISPATCH 1 // every rung the toolchain builds; `select_pool` admits them at runtime

#include <cstdint> // `std::uint8_t`

#include <algorithm>   // `std::max_element`
#include <atomic>      // `std::atomic`
#include <new>         // placement `new` operator
#include <type_traits> // `std::aligned_storage`
#include <utility>     // `std::in_place_type_t`

#include "forkunion/forkunion.h" // C type aliases
#include "forkunion.hpp"         // C++ core implementation

namespace fu = ashvardanian::forkunion;

using thread_allocator_t = fu::portable_aligned_allocator<std::thread>;

/** The Arm waiter for machines with no @c WFET: @c yield in dispatch loops, @c WFE when napping. */
#if FORKUNION_TARGET_ARM64_WFE
using arm64_nap_t = fu::arm64_wfe_t;
#elif FORKUNION_TARGET_ARM64_YIELD
using arm64_nap_t = fu::arm64_yield_t;
#endif

/** The concrete pool type for a shape, a waiter, an atomic reference and a cache-hints policy - the
 *  reverse map from a pool's @c kind_k and its stored capability bits. */
template <fu::pool_kind_t kind_, typename yield_type_, template <typename> class atomic_ref_template_,
          typename cache_hints_type_>
struct pool_for;
template <typename yield_type_, template <typename> class atomic_ref_template_, typename cache_hints_type_>
struct pool_for<fu::pool_kind_t::flat_k, yield_type_, atomic_ref_template_, cache_hints_type_> {
    using type = fu::flat_pool<thread_allocator_t, yield_type_, atomic_ref_template_, cache_hints_type_>;
};
#if FORKUNION_WITH_OS_THREADS
template <typename yield_type_, template <typename> class atomic_ref_template_, typename cache_hints_type_>
struct pool_for<fu::pool_kind_t::colocated_k, yield_type_, atomic_ref_template_, cache_hints_type_> {
    using type = fu::colocated_pool<yield_type_, atomic_ref_template_, cache_hints_type_>;
};
template <typename yield_type_, template <typename> class atomic_ref_template_, typename cache_hints_type_>
struct pool_for<fu::pool_kind_t::distributed_k, yield_type_, atomic_ref_template_, cache_hints_type_> {
    using type = fu::distributed_pool<yield_type_, atomic_ref_template_, cache_hints_type_>;
};
#endif

/**
 *  @brief Custom variant implementation to avoid MSVC @c std::variant alignment issues.
 *
 *  MSVC cannot handle alignas > 64 when objects are passed by value in @c std::variant, so this
 *  implementation uses a tagged union with manual type management.
 *
 *  @see https://github.com/ashvardanian/ForkUnion/issues/26
 */
struct pool_variants_t {

    /** The largest @c sizeof and strictest @c alignof across @p types_, for the union's storage. */
    template <typename... types_>
    struct max_size_align {
        static constexpr std::size_t sizes_k[] = {sizeof(types_)...};
        static constexpr std::size_t alignments_k[] = {alignof(types_)...};
        static constexpr std::size_t size_k = *std::max_element(std::begin(sizes_k), std::end(sizes_k));
        static constexpr std::size_t alignment_k = *std::max_element(std::begin(alignments_k), std::end(alignments_k));
    };

    /*  Every waiter, atomic reference and cache-hints triple the @c select_pool cascade below may
     *  instantiate, spelled out per shape. A missed entry cannot silently under-size the storage,
     *  since @c construct static-asserts every pool it places against these bounds. */
    using pool_traits_t = max_size_align< //
#if FORKUNION_TARGET_X8664_TPAUSE && FORKUNION_TARGET_X8664_CLDEMOTE
        fu::flat_pool<thread_allocator_t, fu::x86_tpause_t, fu::standard_atomic_ref, fu::x86_cache_hints_t>, //
#endif
#if FORKUNION_TARGET_X8664_TPAUSE
        fu::flat_pool<thread_allocator_t, fu::x86_tpause_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>, //
#endif
#if FORKUNION_TARGET_X8664_PAUSE
        fu::flat_pool<thread_allocator_t, fu::x86_pause_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>, //
#endif
#if FORKUNION_TARGET_ARM64_WFET && FORKUNION_TARGET_ARM64_RCPC
        fu::flat_pool<thread_allocator_t, fu::arm64_wfet_t, fu::arm64_rcpc_atomic_ref, fu::preferred_cache_hints_t>, //
#endif
#if FORKUNION_TARGET_ARM64_YIELD && FORKUNION_TARGET_ARM64_RCPC
        fu::flat_pool<thread_allocator_t, arm64_nap_t, fu::arm64_rcpc_atomic_ref, fu::preferred_cache_hints_t>,
#endif
#if FORKUNION_TARGET_ARM64_YIELD && FORKUNION_TARGET_ARM64_LSE
        fu::flat_pool<thread_allocator_t, arm64_nap_t, fu::arm64_lse_atomic_ref, fu::preferred_cache_hints_t>,
#endif
#if FORKUNION_TARGET_ARM64_YIELD
        fu::flat_pool<thread_allocator_t, arm64_nap_t, fu::standard_atomic_ref, fu::preferred_cache_hints_t>,
#endif
#if FORKUNION_TARGET_RISCV64_WRS && FORKUNION_TARGET_RISCV64_ZICBOM
        fu::flat_pool<thread_allocator_t, fu::riscv64_wrs_t, fu::standard_atomic_ref, fu::riscv64_cbo_cache_hints_t>, //
#endif
#if FORKUNION_TARGET_RISCV64_WRS && FORKUNION_TARGET_RISCV64_ZICBOP
        fu::flat_pool<thread_allocator_t, fu::riscv64_wrs_t, fu::standard_atomic_ref, fu::riscv64_cache_hints_t>, //
#endif
#if FORKUNION_TARGET_RISCV64_PAUSE && FORKUNION_TARGET_RISCV64_ZICBOP
        fu::flat_pool<thread_allocator_t, fu::riscv64_pause_t, fu::standard_atomic_ref, fu::riscv64_cache_hints_t>, //
#endif
#if FORKUNION_TARGET_PPC64_PAUSE
        fu::flat_pool<thread_allocator_t, fu::ppc64_pause_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>,
#endif
#if FORKUNION_TARGET_PPC64_YIELD
        fu::flat_pool<thread_allocator_t, fu::ppc64_yield_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>,
#endif
#if FORKUNION_TARGET_WASM_WAIT
        fu::flat_pool<thread_allocator_t, fu::wasm_wait_t, fu::wasm_atomic_ref, fu::standard_cache_hints_t>, //
#endif

#if FORKUNION_WITH_OS_THREADS
        // Single-compute-domain and whole-machine pools
        fu::colocated_pool<fu::standard_yield_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>,   //
        fu::distributed_pool<fu::standard_yield_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>, //
#if FORKUNION_TARGET_X8664_TPAUSE && FORKUNION_TARGET_X8664_CLDEMOTE
        fu::colocated_pool<fu::x86_tpause_t, fu::standard_atomic_ref, fu::x86_cache_hints_t>,   //
        fu::distributed_pool<fu::x86_tpause_t, fu::standard_atomic_ref, fu::x86_cache_hints_t>, //
#endif
#if FORKUNION_TARGET_X8664_TPAUSE
        fu::colocated_pool<fu::x86_tpause_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>,   //
        fu::distributed_pool<fu::x86_tpause_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>, //
#endif
#if FORKUNION_TARGET_X8664_PAUSE
        fu::colocated_pool<fu::x86_pause_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>,   //
        fu::distributed_pool<fu::x86_pause_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>, //
#endif
#if FORKUNION_TARGET_ARM64_WFET && FORKUNION_TARGET_ARM64_RCPC
        fu::colocated_pool<fu::arm64_wfet_t, fu::arm64_rcpc_atomic_ref, fu::preferred_cache_hints_t>,   //
        fu::distributed_pool<fu::arm64_wfet_t, fu::arm64_rcpc_atomic_ref, fu::preferred_cache_hints_t>, //
#endif
#if FORKUNION_TARGET_ARM64_YIELD && FORKUNION_TARGET_ARM64_RCPC
        fu::colocated_pool<arm64_nap_t, fu::arm64_rcpc_atomic_ref, fu::preferred_cache_hints_t>,
        fu::distributed_pool<arm64_nap_t, fu::arm64_rcpc_atomic_ref, fu::preferred_cache_hints_t>,
#endif
#if FORKUNION_TARGET_ARM64_YIELD && FORKUNION_TARGET_ARM64_LSE
        fu::colocated_pool<arm64_nap_t, fu::arm64_lse_atomic_ref, fu::preferred_cache_hints_t>,
        fu::distributed_pool<arm64_nap_t, fu::arm64_lse_atomic_ref, fu::preferred_cache_hints_t>,
#endif
#if FORKUNION_TARGET_ARM64_YIELD
        fu::colocated_pool<arm64_nap_t, fu::standard_atomic_ref, fu::preferred_cache_hints_t>,
        fu::distributed_pool<arm64_nap_t, fu::standard_atomic_ref, fu::preferred_cache_hints_t>,
#endif
#if FORKUNION_TARGET_RISCV64_WRS && FORKUNION_TARGET_RISCV64_ZICBOM
        fu::colocated_pool<fu::riscv64_wrs_t, fu::standard_atomic_ref, fu::riscv64_cbo_cache_hints_t>,   //
        fu::distributed_pool<fu::riscv64_wrs_t, fu::standard_atomic_ref, fu::riscv64_cbo_cache_hints_t>, //
#endif
#if FORKUNION_TARGET_RISCV64_WRS && FORKUNION_TARGET_RISCV64_ZICBOP
        fu::colocated_pool<fu::riscv64_wrs_t, fu::standard_atomic_ref, fu::riscv64_cache_hints_t>,   //
        fu::distributed_pool<fu::riscv64_wrs_t, fu::standard_atomic_ref, fu::riscv64_cache_hints_t>, //
#endif
#if FORKUNION_TARGET_RISCV64_PAUSE && FORKUNION_TARGET_RISCV64_ZICBOP
        fu::colocated_pool<fu::riscv64_pause_t, fu::standard_atomic_ref, fu::riscv64_cache_hints_t>,   //
        fu::distributed_pool<fu::riscv64_pause_t, fu::standard_atomic_ref, fu::riscv64_cache_hints_t>, //
#endif
#if FORKUNION_TARGET_PPC64_PAUSE
        fu::colocated_pool<fu::ppc64_pause_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>,
        fu::distributed_pool<fu::ppc64_pause_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>,
#endif
#if FORKUNION_TARGET_PPC64_YIELD
        fu::colocated_pool<fu::ppc64_yield_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>,
        fu::distributed_pool<fu::ppc64_yield_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>,
#endif
#if FORKUNION_TARGET_WASM_WAIT
        fu::colocated_pool<fu::wasm_wait_t, fu::wasm_atomic_ref, fu::standard_cache_hints_t>,   //
        fu::distributed_pool<fu::wasm_wait_t, fu::wasm_atomic_ref, fu::standard_cache_hints_t>, //
#endif
#endif // FORKUNION_WITH_OS_THREADS

        fu::flat_pool<thread_allocator_t, fu::standard_yield_t, fu::standard_atomic_ref, fu::standard_cache_hints_t> //
        >;

    /** Raw aligned storage for the one live pool, read per @c kind_ and @c capabilities_. */
    alignas(pool_traits_t::alignment_k) std::uint8_t storage_[pool_traits_t::size_k];

    /** The stored pool's shape, or @c unknown_k when the storage is empty - no pool spawned yet. */
    fu::pool_kind_t kind_ {fu::pool_kind_t::unknown_k};

    /** The waiter, reference and hints bits the stored pool uses; with @c kind_, its type. */
    fu::capabilities_t capabilities_ {fu::capabilities_unknown_k};

    pool_variants_t() = default;
    ~pool_variants_t() = default;

    template <typename pool_type_, typename... args_types_>
    pool_variants_t(std::in_place_type_t<pool_type_>, args_types_ &&...args) noexcept {
        construct<pool_type_>(std::forward<args_types_>(args)...);
    }

    template <typename pool_type_, typename... args_types_>
    void construct(args_types_ &&...args) noexcept {
        // The drift guard: a pool type missing from `pool_traits_t`'s explicit list fails here at
        // compile time, instead of silently under-sizing the storage.
        static_assert(sizeof(pool_type_) <= pool_traits_t::size_k,
                      "The C handle stores pools in place, in storage `pool_traits_t` sizes, so list this pool there");
        static_assert(alignof(pool_type_) <= pool_traits_t::alignment_k,
                      "The C handle stores pools in place, in storage `pool_traits_t` aligns, so list this pool there");
        new (storage_) pool_type_(std::forward<args_types_>(args)...);
        kind_ = pool_type_::kind_k;
        // The waiter, the reference and the hints declare distinct bits, so their union names the
        // combination unambiguously, and `select_pool` decodes the exact type back.
        capabilities_ = static_cast<fu::capabilities_t>(pool_type_::micro_yield_t::capability_k |
                                                        pool_type_::template atomic_ref<std::size_t>::capabilities_k |
                                                        pool_type_::cache_hints_t::capability_k);
    }
};

/** Carries a concrete pool type into a generic action through overload resolution. */
template <typename pool_type_>
struct pool_type_tag {
    using type = pool_type_;
};

/** Whether every capability bit the @p yield_type_, @p atomic_ref_template_ and @p hints_type_
 *  declare is in @p bits. */
template <typename yield_type_, template <typename> class atomic_ref_template_, typename hints_type_>
[[maybe_unused]] static bool selects(fu::capabilities_t const bits) noexcept {
    auto const required =
        yield_type_::capability_k | atomic_ref_template_<std::size_t>::capabilities_k | hints_type_::capability_k;
    return (bits & required) == static_cast<fu::capabilities_t>(required);
}

/**
 *  @brief The one capability → type cascade: walks the silicon-real waiter, atomic reference and
 *      cache-hints triples, most capable first, and invokes @p action with the tag of the first
 *      triple whose every declared bit is in @p bits.
 *
 *  Anything unexpected degrades to the nearest triple that only drops capabilities, down to the
 *  portable @b (standard_yield_t,standard_atomic_ref,standard_cache_hints_t) fallback.
 *
 *  Serves both directions - @c construct_pool passes the probed machine capabilities, @c visit_kind
 *  passes the bits stored at construction - so selection and decoding can never disagree.
 */
template <fu::pool_kind_t kind_, typename action_type_>
static auto select_pool([[maybe_unused]] fu::capabilities_t const bits, action_type_ &&action) {
    // WAITPKG ships in Tremont, Alder Lake, and Sapphire Rapids onward; CLDEMOTE only ever shipped
    // alongside it (Tremont, SPR, GNR - fused off on Alder/Raptor/Meteor client parts), so the
    // (pause + cldemote) cell has no silicon and is deliberately not offered. The newer x86
    // references change none of the pool's operations, so every x86 pool keeps the standard one.
#if FORKUNION_TARGET_X8664_TPAUSE && FORKUNION_TARGET_X8664_CLDEMOTE
    if (selects<fu::x86_tpause_t, fu::standard_atomic_ref, fu::x86_cache_hints_t>(bits))
        return action(
            pool_type_tag<
                typename pool_for<kind_, fu::x86_tpause_t, fu::standard_atomic_ref, fu::x86_cache_hints_t>::type> {});
#endif
#if FORKUNION_TARGET_X8664_TPAUSE
    if (selects<fu::x86_tpause_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>(bits))
        return action(pool_type_tag<typename pool_for<kind_, fu::x86_tpause_t, fu::standard_atomic_ref,
                                                      fu::standard_cache_hints_t>::type> {});
#endif
#if FORKUNION_TARGET_X8664_PAUSE
    if (selects<fu::x86_pause_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>(bits))
        return action(pool_type_tag<typename pool_for<kind_, fu::x86_pause_t, fu::standard_atomic_ref,
                                                      fu::standard_cache_hints_t>::type> {});
#endif
    // `DC CVAC` legality is an OS property (`SCTLR_EL1.UCI`), so the hints half is decided at
    // compile time by `preferred_cache_hints_t` - the clean on Linux, a no-op elsewhere - and the
    // runtime axis stays the waiter and the atomics. WFxT is Armv8.7, where LSE (8.1) and RCpc
    // (8.3) are mandatory, so it only ever pairs with RCpc; the spin serves the Armv8.0-8.6 cores.
#if FORKUNION_TARGET_ARM64_WFET && FORKUNION_TARGET_ARM64_RCPC
    if (selects<fu::arm64_wfet_t, fu::arm64_rcpc_atomic_ref, fu::preferred_cache_hints_t>(bits))
        return action(pool_type_tag<typename pool_for<kind_, fu::arm64_wfet_t, fu::arm64_rcpc_atomic_ref,
                                                      fu::preferred_cache_hints_t>::type> {});
#endif
#if FORKUNION_TARGET_ARM64_YIELD && FORKUNION_TARGET_ARM64_RCPC
    if (selects<arm64_nap_t, fu::arm64_rcpc_atomic_ref, fu::preferred_cache_hints_t>(bits))
        return action(pool_type_tag<typename pool_for<kind_, arm64_nap_t, fu::arm64_rcpc_atomic_ref,
                                                      fu::preferred_cache_hints_t>::type> {});
#endif
#if FORKUNION_TARGET_ARM64_YIELD && FORKUNION_TARGET_ARM64_LSE
    if (selects<arm64_nap_t, fu::arm64_lse_atomic_ref, fu::preferred_cache_hints_t>(bits))
        return action(
            pool_type_tag<
                typename pool_for<kind_, arm64_nap_t, fu::arm64_lse_atomic_ref, fu::preferred_cache_hints_t>::type> {});
#endif
#if FORKUNION_TARGET_ARM64_YIELD
    if (selects<arm64_nap_t, fu::standard_atomic_ref, fu::preferred_cache_hints_t>(bits))
        return action(
            pool_type_tag<
                typename pool_for<kind_, arm64_nap_t, fu::standard_atomic_ref, fu::preferred_cache_hints_t>::type> {});
#endif
    // RVA23 mandates Zawrs and Zicbom together, so the monitored waiter travels with the
    // `cbo.clean` demote where the kernel attested it; older parts keep the hint-space `prefetch.w`
    // promotion that can never fault. The RISC-V references emit no better code than the standard
    // one for the pool's operations, so every RISC-V pool keeps it.
#if FORKUNION_TARGET_RISCV64_WRS && FORKUNION_TARGET_RISCV64_ZICBOM
    if (selects<fu::riscv64_wrs_t, fu::standard_atomic_ref, fu::riscv64_cbo_cache_hints_t>(bits))
        return action(pool_type_tag<typename pool_for<kind_, fu::riscv64_wrs_t, fu::standard_atomic_ref,
                                                      fu::riscv64_cbo_cache_hints_t>::type> {});
#endif
#if FORKUNION_TARGET_RISCV64_WRS && FORKUNION_TARGET_RISCV64_ZICBOP
    if (selects<fu::riscv64_wrs_t, fu::standard_atomic_ref, fu::riscv64_cache_hints_t>(bits))
        return action(pool_type_tag<typename pool_for<kind_, fu::riscv64_wrs_t, fu::standard_atomic_ref,
                                                      fu::riscv64_cache_hints_t>::type> {});
#endif
#if FORKUNION_TARGET_RISCV64_PAUSE && FORKUNION_TARGET_RISCV64_ZICBOP
    if (selects<fu::riscv64_pause_t, fu::standard_atomic_ref, fu::riscv64_cache_hints_t>(bits))
        return action(pool_type_tag<typename pool_for<kind_, fu::riscv64_pause_t, fu::standard_atomic_ref,
                                                      fu::riscv64_cache_hints_t>::type> {});
#endif
    // Every pool word is read back by spinning workers, where a Power store atomic would only evict
    // the line from each reader, so the Power pools keep the standard reference.
#if FORKUNION_TARGET_PPC64_PAUSE
    if (selects<fu::ppc64_pause_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>(bits))
        return action(pool_type_tag<typename pool_for<kind_, fu::ppc64_pause_t, fu::standard_atomic_ref,
                                                      fu::standard_cache_hints_t>::type> {});
#endif
#if FORKUNION_TARGET_PPC64_YIELD
    if (selects<fu::ppc64_yield_t, fu::standard_atomic_ref, fu::standard_cache_hints_t>(bits))
        return action(pool_type_tag<typename pool_for<kind_, fu::ppc64_yield_t, fu::standard_atomic_ref,
                                                      fu::standard_cache_hints_t>::type> {});
#endif
    // WebAssembly threads declare no bit, so the sleeping waiter, woken by its notifying reference,
    // stands in for the portable pair wherever the module is built with them.
#if FORKUNION_TARGET_WASM_WAIT
    if (selects<fu::wasm_wait_t, fu::wasm_atomic_ref, fu::standard_cache_hints_t>(bits))
        return action(
            pool_type_tag<
                typename pool_for<kind_, fu::wasm_wait_t, fu::wasm_atomic_ref, fu::standard_cache_hints_t>::type> {});
#endif
    return action(pool_type_tag<typename pool_for<kind_, fu::standard_yield_t, fu::standard_atomic_ref,
                                                  fu::standard_cache_hints_t>::type> {});
}

/**
 *  @brief Dispatches to the stored pool of a known @p kind_, decoding the stored capability bits
 *      through the same @c select_pool cascade that chose them at construction.
 *  @sa visit, which selects the kind first. There is no bitmask overlap: the shape is the tag, and
 *      the waiter and hints bits together name the concrete type.
 */
template <fu::pool_kind_t kind_, typename visitor_type_>
auto visit_kind(visitor_type_ &&visitor, pool_variants_t &variants) {
    return select_pool<kind_>(variants.capabilities_, [&](auto tag) {
        using pool_t = typename decltype(tag)::type;
        // `void *` hides the alignment from `-Wcast-align`; `std::launder` reaches the pool in it.
        return visitor(*std::launder(static_cast<pool_t *>(static_cast<void *>(variants.storage_))));
    });
}

/**
 *  @brief What a failed call leaves in a @c size_t output.
 *
 *  Not part of the contract - the contract is that the output holds nothing meaningful unless the
 *  status is @c fu_success_k. This just makes a caller who ignores the status read something
 *  obviously wrong instead of a plausible zero.
 */
static constexpr std::size_t poisoned_size_k = static_cast<std::size_t>(-1);

/** Lowers a C++ status onto the C vocabulary; the values agree, so this only retypes. */
inline fu_status_t lower(fu::status_t status) noexcept { return static_cast<fu_status_t>(status); }

/** Joins @p broadcast and reports it: a refused one ran nothing and keeps the zero token. */
template <typename broadcast_type_>
fu_status_t join_status(broadcast_type_ &&broadcast) noexcept {
    broadcast.join();
    return broadcast.generation() != 0 ? fu_success_k : fu_contended_k;
}

/** Runs @p visitor on the live pool and returns its result, or @p empty on empty storage. */
template <typename visitor_type_, typename result_type_>
result_type_ visit(visitor_type_ &&visitor, pool_variants_t &variants, result_type_ empty) {
    switch (variants.kind_) {
#if FORKUNION_WITH_OS_THREADS
    case fu::pool_kind_t::colocated_k: return visit_kind<fu::pool_kind_t::colocated_k>(visitor, variants);
    case fu::pool_kind_t::distributed_k: return visit_kind<fu::pool_kind_t::distributed_k>(visitor, variants);
#else
    case fu::pool_kind_t::colocated_k:
    case fu::pool_kind_t::distributed_k: return empty;
#endif
    case fu::pool_kind_t::flat_k: return visit_kind<fu::pool_kind_t::flat_k>(visitor, variants);
    case fu::pool_kind_t::unknown_k: return empty;
    }
    return empty; // An out-of-enum `kind_` is undefined behavior upstream; stay total for `-Wreturn-type`.
}

/** Runs @p visitor on the live pool for its side effects; a no-op on empty storage. */
template <typename visitor_type_>
void visit(visitor_type_ &&visitor, pool_variants_t &variants) {
    switch (variants.kind_) {
#if FORKUNION_WITH_OS_THREADS
    case fu::pool_kind_t::colocated_k: visit_kind<fu::pool_kind_t::colocated_k>(visitor, variants); break;
    case fu::pool_kind_t::distributed_k: visit_kind<fu::pool_kind_t::distributed_k>(visitor, variants); break;
#else
    case fu::pool_kind_t::colocated_k:
    case fu::pool_kind_t::distributed_k: break;
#endif
    case fu::pool_kind_t::flat_k: visit_kind<fu::pool_kind_t::flat_k>(visitor, variants); break;
    case fu::pool_kind_t::unknown_k: break; // No pool spawned yet
    }
}

/**
 *  @brief Constructs into @p variants the pool of the requested @p kind_k, picking the best waiter
 *      and cache-hints pair the @p effective capabilities allow.
 *      Forwards @p args to that pool's constructor.
 *
 *  One cascade for every pool shape - @c select_pool is the sole place the C ABI turns a capability
 *  mask into a concrete @c flat_pool, @c colocated_pool or @c distributed_pool instantiation.
 */
template <fu::pool_kind_t pool_kind_, typename... args_types_>
static void construct_pool(pool_variants_t &variants, fu::capabilities_t effective, args_types_ &&...args) noexcept {
    select_pool<pool_kind_>(effective, [&](auto tag) {
        using pool_t = typename decltype(tag)::type;
        variants.construct<pool_t>(std::forward<args_types_>(args)...);
    });
}

/**
 *  @brief What a @c fu_pool_t actually points at: a pool, plus the state the C callbacks need.
 *
 *  The C ABI passes a lambda as a context pointer and a function pointer, and the unsafe dispatch
 *  APIs return before the callback runs - so both must outlive the call and live here rather than
 *  on the caller's stack.
 */
struct opaque_pool_t {

    /** The one live pool - flat, colocated, or distributed - or empty before the first spawn. */
    pool_variants_t variants;

    /** The capability envelope <tt>runtime_capabilities() & allowed</tt>, fixed at creation. */
    fu::capabilities_t effective {fu::capabilities_unknown_k};

    /** Context held across a non-blocking @c fu_pool_unsafe_for_threads until its join. */
    fu_lambda_context_t current_context {nullptr};

    /** Callback held across a non-blocking @c fu_pool_unsafe_for_threads until its join; claimed
     *  from @c nullptr, so one split dispatch at a time owns this slot and @c current_context. */
    std::atomic<fu_for_threads_t> current_callback {nullptr};

    /** The generation the held callback went out as; joining any other token leaves it alone. */
    fu_generation_t current_generation {0};

    /** The caller's pool name, kept so a re-spawn can rebuild the variant without losing it. */
    char name[FORKUNION_POOL_NAME_CAPACITY] {};

    opaque_pool_t(char const *pool_name, fu::capabilities_t pool_capabilities) noexcept : effective(pool_capabilities) {
        char const *const source = pool_name ? pool_name : fu::default_pool_name_k;
        size_t i = 0;
        for (; i + 1 < sizeof(name) && source[i]; ++i) name[i] = source[i];
        name[i] = '\0';
        // `variants` starts empty, kind `unknown_k`;
        // the first spawn builds the pool the topology dictates.
    }

    /** A shim to redirect unsafe callbacks to the current context. */
    void operator()(fu::thread_in_domain_t pinned) const noexcept {
        current_callback.load(std::memory_order_relaxed)(current_context, pinned.thread, pinned.compute_domain);
    }
};

/** Terminates and destroys the pool in @p variants, resetting it to the empty @c unknown_k one. */
static void destroy_variant(pool_variants_t &variants) noexcept {
    visit(
        [](auto &variant) {
            using variant_t = std::remove_reference_t<decltype(variant)>;
            variant.terminate();
            variant.~variant_t();
        },
        variants);
    variants.kind_ = fu::pool_kind_t::unknown_k;
}

using machine_topology_t = fu::machine_topology_t;

/** Recovers the @c machine_topology_t behind an opaque @c fu_topology_t handle. */
static fu::machine_topology_t *upcast_topology(fu_topology_t topology) noexcept {
    return std::launder(reinterpret_cast<fu::machine_topology_t *>(topology));
}

/** Whether any compute domain is local to @p memory_domain_id. */
static bool any_compute_domain_near(fu::machine_topology_t const &machine,
                                    fu::memory_domain_id_t const memory_domain_id) noexcept {
    for (std::size_t domain_index = 0; domain_index != machine.compute_domains_count(); ++domain_index)
        if (machine.compute_domain_at(static_cast<fu::compute_domain_index_t>(domain_index)).memory_domain_id ==
            memory_domain_id)
            return true;
    return false;
}

/*  `CXX_VISIBILITY_PRESET hidden` keeps the pool templates out of the dynamic symbol table, but
 *  alone it exports nothing, so this re-opens the C ABI below. Guarded on @c __GNUC__, not on
 *  @c __clang__: clang-cl defines the latter, rejects the pragma, and takes exports from `.def`. */
#if defined(__GNUC__)
#pragma GCC visibility push(default)
#endif

extern "C" {

#pragma region Metadata

/** The C enum and the C++ one are spelled out separately - one for callers who have no C++, one for
 *  callers who want it @c constexpr. Only these assertions keep them from drifting apart.  */
#define fu_assert_same_bit_(c_name, cpp_name)                                           \
    static_assert(static_cast<unsigned>(c_name) == static_cast<unsigned>(fu::cpp_name), \
                  #c_name " drifted from " #cpp_name)

fu_assert_same_bit_(fu_capability_x86_pause_k, capability_x86_pause_k);
fu_assert_same_bit_(fu_capability_x86_tpause_k, capability_x86_tpause_k);
fu_assert_same_bit_(fu_capability_arm64_yield_k, capability_arm64_yield_k);
fu_assert_same_bit_(fu_capability_arm64_wfet_k, capability_arm64_wfet_k);
fu_assert_same_bit_(fu_capability_riscv64_pause_k, capability_riscv64_pause_k);
fu_assert_same_bit_(fu_capability_riscv64_wrs_k, capability_riscv64_wrs_k);
fu_assert_same_bit_(fu_capability_x86_cldemote_k, capability_x86_cldemote_k);
fu_assert_same_bit_(fu_capability_arm64_dc_cvac_k, capability_arm64_dc_cvac_k);
fu_assert_same_bit_(fu_capability_riscv64_zicbom_k, capability_riscv64_zicbom_k);
fu_assert_same_bit_(fu_capability_x86_cmpccxadd_k, capability_x86_cmpccxadd_k);
fu_assert_same_bit_(fu_capability_x86_raoint_k, capability_x86_raoint_k);
fu_assert_same_bit_(fu_capability_arm64_lse_k, capability_arm64_lse_k);
fu_assert_same_bit_(fu_capability_arm64_rcpc_k, capability_arm64_rcpc_k);
fu_assert_same_bit_(fu_capability_riscv64_zacas_k, capability_riscv64_zacas_k);
fu_assert_same_bit_(fu_capability_riscv64_atomic_k, capability_riscv64_atomic_k);
fu_assert_same_bit_(fu_capability_arm64_prfm_k, capability_arm64_prfm_k);
fu_assert_same_bit_(fu_capability_riscv64_zicbop_k, capability_riscv64_zicbop_k);
fu_assert_same_bit_(fu_capability_riscv64_zabha_k, capability_riscv64_zabha_k);
fu_assert_same_bit_(fu_capability_ppc64_yield_k, capability_ppc64_yield_k);
fu_assert_same_bit_(fu_capability_ppc64_pause_k, capability_ppc64_pause_k);
fu_assert_same_bit_(fu_capability_ppc64_amo_k, capability_ppc64_amo_k);
fu_assert_same_bit_(fu_capability_any_yield_k, capability_any_yield_k);
fu_assert_same_bit_(fu_capability_os_threads_k, capability_os_threads_k);
fu_assert_same_bit_(fu_capability_topology_k, capability_topology_k);
fu_assert_same_bit_(fu_capability_place_threads_by_affinity_k, capability_place_threads_by_affinity_k);
fu_assert_same_bit_(fu_capability_place_threads_by_core_class_k, capability_place_threads_by_core_class_k);
fu_assert_same_bit_(fu_capability_reschedule_threads_by_class_k, capability_reschedule_threads_by_class_k);
fu_assert_same_bit_(fu_capability_place_memory_on_domain_k, capability_place_memory_on_domain_k);
fu_assert_same_bit_(fu_capability_place_huge_pages_on_domain_k, capability_place_huge_pages_on_domain_k);
fu_assert_same_bit_(fu_capability_huge_transparent_pages_k, capability_huge_transparent_pages_k);
fu_assert_same_bit_(fu_capability_colocate_pools_on_domain_k, capability_colocate_pools_on_domain_k);

#undef fu_assert_same_bit_

char const *fu_status_to_string(fu_status_t status) { return fu::status_to_string(static_cast<fu::status_t>(status)); }

int fu_version_major(void) { return FORKUNION_VERSION_MAJOR; }
int fu_version_minor(void) { return FORKUNION_VERSION_MINOR; }
int fu_version_patch(void) { return FORKUNION_VERSION_PATCH; }

fu_capabilities_t fu_comptime_capabilities(void) { return static_cast<fu_capabilities_t>(fu::comptime_capabilities()); }

fu_capabilities_t fu_runtime_capabilities(void) { return static_cast<fu_capabilities_t>(fu::runtime_capabilities()); }

fu_status_t fu_name_capabilities(fu_capabilities_t capabilities, char *name_buffer, size_t name_buffer_length,
                                 size_t *written_out) {
    if (!written_out) return fu_invalid_argument_k;
    *written_out = poisoned_size_k;
    if (!name_buffer || name_buffer_length == 0) return fu_invalid_argument_k;
    char *pos = name_buffer;
    char *const end = name_buffer + name_buffer_length - 1;
    for (unsigned bit = 1; bit != 0 && pos < end; bit <<= 1) {
        if ((capabilities & static_cast<fu_capabilities_t>(bit)) == 0) continue;
        char const *const name = fu::capability_name(static_cast<fu::capabilities_t>(bit));
        if (!name) continue; // A bit we set, but do not name
        int const written = std::snprintf(pos, static_cast<size_t>(end - pos), pos == name_buffer ? "%s" : ",%s", name);
        if (written <= 0 || written >= end - pos) break; // ? A name that doesn't fit is left out whole
        pos += written;
    }
    *pos = '\0';
    *written_out = static_cast<size_t>(pos - name_buffer);
    return fu_success_k;
}

/** Defined below with the pool allocator; declared here for @c fu_topology_new. */
void *fu_aligned_malloc(std::size_t size, std::size_t alignment) noexcept;
void fu_aligned_free(void *ptr, std::size_t alignment) noexcept;

fu_status_t fu_topology_new(fu_topology_t *topology_out) {
    if (!topology_out) return fu_invalid_argument_k;
    *topology_out = nullptr;
    void *raw = fu_aligned_malloc(sizeof(fu::machine_topology_t), alignof(fu::machine_topology_t));
    if (!raw) return fu_bad_alloc_k;
    fu::machine_topology_t *topology = new (raw) fu::machine_topology_t();
    // An allocation failure and a machine that will not describe itself are different problems, and
    // the caller can now tell them apart.
    if (fu::status_t const harvested = topology->harvest(); fu::failed(harvested)) {
        topology->~machine_topology_t();
        fu_aligned_free(raw, alignof(fu::machine_topology_t));
        return lower(harvested);
    }
    *topology_out = reinterpret_cast<fu_topology_t>(topology);
    return fu_success_k;
}

void fu_topology_delete(fu_topology_t handle) {
    if (!handle) return;
    fu::machine_topology_t *topology = upcast_topology(handle);
    topology->~machine_topology_t();
    fu_aligned_free(topology, alignof(fu::machine_topology_t));
}

fu_status_t fu_logical_cores_count_in(fu_topology_t topology, size_t compute_domain_index, size_t *cores_out) {
    if (!cores_out) return fu_invalid_argument_k;
    *cores_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    if (compute_domain_index >= (*upcast_topology(topology)).compute_domains_count()) return fu_invalid_argument_k;
    *cores_out = (*upcast_topology(topology))
                     .compute_domain_at(static_cast<fu::compute_domain_index_t>(compute_domain_index))
                     .core_ids.size();
    return fu_success_k;
}

fu_status_t fu_logical_cores_count(fu_topology_t topology, size_t *cores_out) {
    if (!cores_out) return fu_invalid_argument_k;
    *cores_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    *cores_out = (*upcast_topology(topology)).logical_cores_count();
    return fu_success_k;
}

fu_status_t fu_compute_domains_count(fu_topology_t topology, size_t *count_out) {
    if (!count_out) return fu_invalid_argument_k;
    *count_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    *count_out = (*upcast_topology(topology)).compute_domains_count();
    return fu_success_k;
}

fu_status_t fu_compute_level_in(fu_topology_t topology, size_t compute_domain_index, size_t *level_out) {
    if (!level_out) return fu_invalid_argument_k;
    *level_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    if (compute_domain_index >= (*upcast_topology(topology)).compute_domains_count()) return fu_invalid_argument_k;
    *level_out = (*upcast_topology(topology))
                     .compute_domain_at(static_cast<fu::compute_domain_index_t>(compute_domain_index))
                     .compute_level;
    return fu_success_k;
}

fu_status_t fu_compute_levels_count(fu_topology_t topology, size_t *count_out) {
    if (!count_out) return fu_invalid_argument_k;
    *count_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    *count_out = (*upcast_topology(topology)).compute_levels_count();
    return fu_success_k;
}

fu_status_t fu_compute_capacity_in(fu_topology_t topology, size_t compute_domain_index, size_t *capacity_out) {
    if (!capacity_out) return fu_invalid_argument_k;
    *capacity_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    if (compute_domain_index >= (*upcast_topology(topology)).compute_domains_count()) return fu_invalid_argument_k;
    *capacity_out = (*upcast_topology(topology))
                        .compute_domain_at(static_cast<fu::compute_domain_index_t>(compute_domain_index))
                        .capacity;
    return fu_success_k;
}

fu_status_t fu_compute_cache_bytes_per_core_in(fu_topology_t topology, size_t compute_domain_index, size_t *bytes_out) {
    if (!bytes_out) return fu_invalid_argument_k;
    *bytes_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    if (compute_domain_index >= (*upcast_topology(topology)).compute_domains_count()) return fu_invalid_argument_k;
    *bytes_out = (*upcast_topology(topology))
                     .compute_domain_at(static_cast<fu::compute_domain_index_t>(compute_domain_index))
                     .cache_bytes_per_core;
    return fu_success_k;
}

fu_status_t fu_memory_domains_count(fu_topology_t topology, size_t *count_out) {
    if (!count_out) return fu_invalid_argument_k;
    *count_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    *count_out = (*upcast_topology(topology)).memory_domains_count();
    return fu_success_k;
}

fu_status_t fu_local_memory_of(fu_topology_t topology, size_t compute_domain_index, size_t *memory_domain_out) {
    if (!memory_domain_out) return fu_invalid_argument_k;
    *memory_domain_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    // Never bounds-checked before, because there was no way to report the refusal - an out-of-range
    // domain silently answered memory domain 0, which is a real answer elsewhere.
    if (compute_domain_index >= (*upcast_topology(topology)).compute_domains_count()) return fu_invalid_argument_k;
    *memory_domain_out =
        (*upcast_topology(topology)).local_memory_of(static_cast<fu::compute_domain_index_t>(compute_domain_index));
    return fu_success_k;
}

fu_status_t fu_memory_domain_id_of_pci(char const *pci_bus_id, fu_memory_domain_id_t *memory_domain_id_out) {
    if (!memory_domain_id_out) return fu_invalid_argument_k;
    *memory_domain_id_out = -1;
    if (!pci_bus_id) return fu_invalid_argument_k;
    fu::memory_domain_id_t memory_domain_id {-1};
    if (fu::status_t const read = fu::memory_domain_id_of_pci(pci_bus_id, memory_domain_id); fu::failed(read))
        return lower(read);
    *memory_domain_id_out = memory_domain_id;
    return fu_success_k;
}

fu_status_t fu_volume_ram_in(fu_topology_t topology, size_t memory_domain_index, size_t *bytes_out) {
    if (!bytes_out) return fu_invalid_argument_k;
    *bytes_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    if (memory_domain_index >= (*upcast_topology(topology)).memory_domains_count()) return fu_invalid_argument_k;
    *bytes_out = (*upcast_topology(topology))
                     .memory_domain_at(static_cast<fu::memory_domain_index_t>(memory_domain_index))
                     .volume_ram;
    return fu_success_k;
}

fu_status_t fu_volume_ram(fu_topology_t topology, size_t *bytes_out) {
    if (!bytes_out) return fu_invalid_argument_k;
    *bytes_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    *bytes_out = fu::volume_ram();
    return fu_success_k;
}

fu_status_t fu_volume_huge_pages_in(fu_topology_t topology, size_t memory_domain_index, size_t *bytes_out) {
    if (!bytes_out) return fu_invalid_argument_k;
    *bytes_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    if (memory_domain_index >= (*upcast_topology(topology)).memory_domains_count()) return fu_invalid_argument_k;
    size_t total_volume = 0;
    auto const &node =
        (*upcast_topology(topology)).memory_domain_at(static_cast<fu::memory_domain_index_t>(memory_domain_index));
    for (auto const &page_size : node.page_sizes) total_volume += page_size.bytes_per_page * page_size.free_pages;
    *bytes_out = total_volume;
    return fu_success_k;
}

fu_status_t fu_volume_huge_pages(fu_topology_t topology, size_t *bytes_out) {
    if (!bytes_out) return fu_invalid_argument_k;
    *bytes_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    size_t total_volume = 0;
    for (size_t memory_domain = 0; memory_domain < (*upcast_topology(topology)).memory_domains_count();
         ++memory_domain) {
        size_t domain_volume = 0;
        if (fu_status_t const got = fu_volume_huge_pages_in(topology, memory_domain, &domain_volume);
            got != fu_success_k)
            return got;
        total_volume += domain_volume;
    }
    *bytes_out = total_volume;
    return fu_success_k;
}

fu_status_t fu_huge_pages_count_in(fu_topology_t topology, size_t memory_domain_index, size_t *pages_out) {
    if (!pages_out) return fu_invalid_argument_k;
    *pages_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    if (memory_domain_index >= (*upcast_topology(topology)).memory_domains_count()) return fu_invalid_argument_k;
    size_t total_pages = 0;
    auto const &node =
        (*upcast_topology(topology)).memory_domain_at(static_cast<fu::memory_domain_index_t>(memory_domain_index));
    for (auto const &page_size : node.page_sizes) total_pages += page_size.free_pages;
    *pages_out = total_pages;
    return fu_success_k;
}

fu_status_t fu_huge_pages_count(fu_topology_t topology, size_t *pages_out) {
    if (!pages_out) return fu_invalid_argument_k;
    *pages_out = poisoned_size_k;
    if (!topology) return fu_invalid_argument_k;
    size_t total_pages = 0;
    for (size_t memory_domain = 0; memory_domain < (*upcast_topology(topology)).memory_domains_count();
         ++memory_domain) {
        size_t domain_pages = 0;
        if (fu_status_t const got = fu_huge_pages_count_in(topology, memory_domain, &domain_pages); got != fu_success_k)
            return got;
        total_pages += domain_pages;
    }
    *pages_out = total_pages;
    return fu_success_k;
}

#pragma endregion Metadata

#pragma region Memory

fu_status_t fu_memory_domain_id_at_index(fu_topology_t topology, size_t memory_domain_index,
                                         fu_memory_domain_id_t *memory_domain_id_out) {
    if (!memory_domain_id_out) return fu_invalid_argument_k;
    // A real domain may carry -1 where the OS names none, so it cannot double as a refusal.
    *memory_domain_id_out = -1;
    if (!topology) return fu_invalid_argument_k;
    if (memory_domain_index >= (*upcast_topology(topology)).memory_domains_count()) return fu_invalid_argument_k;
    *memory_domain_id_out = (*upcast_topology(topology))
                                .memory_domain_at(static_cast<fu::memory_domain_index_t>(memory_domain_index))
                                .memory_domain_id;
    return fu_success_k;
}

fu_status_t fu_allocate_at_least_on_domain_id(fu_memory_domain_id_t memory_domain_id, size_t minimum_bytes,
                                              size_t *allocated_bytes, size_t *bytes_per_page, void **memory_out) {
    if (!memory_out || !allocated_bytes || !bytes_per_page) return fu_invalid_argument_k;
    *memory_out = nullptr;
    *allocated_bytes = poisoned_size_k;
    *bytes_per_page = poisoned_size_k;
    fu::domain_allocator_t allocator(static_cast<fu::memory_domain_id_t>(memory_domain_id));
    auto result = allocator.allocate_at_least(minimum_bytes);
    if (!result) return fu_bad_alloc_k;
    *allocated_bytes = result.bytes;
    *bytes_per_page = result.bytes_per_page();
    *memory_out = result.ptr;
    return fu_success_k;
}

fu_status_t fu_allocate_on_domain_id(fu_memory_domain_id_t memory_domain_id, size_t bytes, void **memory_out) {
    if (!memory_out) return fu_invalid_argument_k;
    *memory_out = nullptr;
    fu::domain_allocator_t allocator(static_cast<fu::memory_domain_id_t>(memory_domain_id));
    void *const memory = allocator.allocate(bytes);
    if (!memory) return fu_bad_alloc_k;
    *memory_out = memory;
    return fu_success_k;
}

void fu_free_on_domain_id(fu_memory_domain_id_t memory_domain_id, void *pointer, [[maybe_unused]] size_t bytes) {
    fu::domain_allocator_t allocator(static_cast<fu::memory_domain_id_t>(memory_domain_id));
    allocator.deallocate(reinterpret_cast<char *>(pointer), bytes);
}

fu_status_t fu_allocate_symmetric(fu_topology_t topology, size_t bytes_per_domain, size_t *stride_bytes,
                                  size_t *memory_domains_count, size_t *total_bytes, size_t *bytes_per_page,
                                  void **memory_out) {
    if (!memory_out) return fu_invalid_argument_k;
    *memory_out = nullptr;
    if (!topology) return fu_invalid_argument_k;
    fu::symmetric_memory_allocator_t allocator(*upcast_topology(topology));
    auto result = allocator.allocate_at_least(bytes_per_domain);
    if (!result) return fu_bad_alloc_k;
    if (stride_bytes) *stride_bytes = result.stride_bytes;
    if (memory_domains_count) *memory_domains_count = result.domains;
    if (total_bytes) *total_bytes = result.bytes;
    if (bytes_per_page) *bytes_per_page = result.bytes_per_page();
    *memory_out = result.ptr;
    return fu_success_k;
}

void fu_free_symmetric(void *base, size_t total_bytes) {
    fu::symmetric_memory_allocator_t::allocation_type allocation {};
    allocation.ptr = reinterpret_cast<char *>(base);
    allocation.bytes = total_bytes;
    fu::symmetric_memory_allocator_t {}.deallocate(allocation);
}

#pragma endregion Memory

#pragma region Lifetime

/**
 *  @brief Cross-platform aligned memory allocation via C++17 over-aligned <tt>operator new</tt>.
 *  @note Returns nullptr on failure, never throws exceptions.
 */
inline void *fu_aligned_malloc(std::size_t size, std::size_t alignment) noexcept {
    return ::operator new(size, std::align_val_t {alignment}, std::nothrow);
}

/**
 *  @brief Cross-platform aligned memory deallocation.
 *  @note Matches @c fu_aligned_malloc - must use the same alignment value.
 */
inline void fu_aligned_free(void *ptr, std::size_t alignment) noexcept {
    ::operator delete(ptr, std::align_val_t {alignment}, std::nothrow);
}

fu_status_t fu_pool_new(char const *name, fu_capabilities_t allowed, fu_pool_t *pool_out) {
    if (!pool_out) return fu_invalid_argument_k;
    *pool_out = nullptr;
    fu::capabilities_t const effective = static_cast<fu::capabilities_t>(
        (fu::cpu_capabilities() | fu::ram_capabilities()) & static_cast<fu::capabilities_t>(allowed));
    opaque_pool_t *opaque =
        static_cast<opaque_pool_t *>(fu_aligned_malloc(sizeof(opaque_pool_t), alignof(opaque_pool_t)));
    if (!opaque) return fu_bad_alloc_k;
    new (opaque) opaque_pool_t(name, effective);
    *pool_out = reinterpret_cast<fu_pool_t>(opaque);
    return fu_success_k;
}

/** Safely cast <tt>fu_pool_t*</tt> to <tt>opaque_pool_t*</tt> avoiding alignment violation warnings. */
inline opaque_pool_t *upcast_pool(fu_pool_t pool) noexcept {
    return std::launder(reinterpret_cast<opaque_pool_t *>(pool));
}

void fu_pool_delete(fu_pool_t pool) {
    // The header documents NULL as a no-op, and `fu_topology_delete` honours that with a runtime
    // check. An `assert` vanishes under NDEBUG, so this one segfaulted where its siblings did not.
    if (!pool) return;

    opaque_pool_t *opaque = upcast_pool(pool);
    destroy_variant(opaque->variants);

    // Call the object's destructor and deallocate the memory
    opaque->~opaque_pool_t();
    fu_aligned_free(opaque, alignof(opaque_pool_t));
}

fu_status_t fu_pool_capabilities(fu_pool_t pool, fu_capabilities_t *capabilities_out) {
    if (!capabilities_out) return fu_invalid_argument_k;
    *capabilities_out = fu_capabilities_unknown_k;
    if (!pool) return fu_invalid_argument_k;
    pool_variants_t const &variants = upcast_pool(pool)->variants;
    // The only query no sentinel can serve: a portable-fallback pool reports an empty mask, and
    // `fu_capabilities_unknown_k` is that same zero.
    if (variants.kind_ == fu::pool_kind_t::unknown_k) return fu_not_spawned_k;
    *capabilities_out = static_cast<fu_capabilities_t>(variants.capabilities_);
    return fu_success_k;
}

/** Rebuilds @p opaque as a flat pool if it holds another shape, then spawns it. */
static fu_status_t spawn_flat(opaque_pool_t *opaque, size_t threads, fu::caller_exclusivity_t exclusivity) {
    if (opaque->variants.kind_ != fu::pool_kind_t::flat_k) {
        destroy_variant(opaque->variants);
        construct_pool<fu::pool_kind_t::flat_k>(opaque->variants, opaque->effective);
    }
    return lower(visit_kind<fu::pool_kind_t::flat_k>([&](auto &variant) { return variant.spawn(threads, exclusivity); },
                                                     opaque->variants));
}

#if FORKUNION_WITH_OS_THREADS

/** Rebuilds @p opaque distributed if it holds another shape, then spawns across the machine. */
static fu_status_t spawn_distributed(opaque_pool_t *opaque, fu::machine_topology_t const &machine, size_t threads,
                                     fu::caller_exclusivity_t exclusivity) {
    if (opaque->variants.kind_ != fu::pool_kind_t::distributed_k) {
        destroy_variant(opaque->variants);
        construct_pool<fu::pool_kind_t::distributed_k>(opaque->variants, opaque->effective, opaque->name);
    }
    return lower(visit_kind<fu::pool_kind_t::distributed_k>(
        [&](auto &variant) { return variant.spawn(machine, threads, exclusivity); }, opaque->variants));
}

/** Rebuilds @p opaque colocated if it holds another shape, then spawns on one compute domain. */
static fu_status_t spawn_colocated(opaque_pool_t *opaque, fu::machine_topology_t const &machine,
                                   fu::compute_domain_index_t compute_domain_index, size_t threads,
                                   fu::caller_exclusivity_t exclusivity) {
    if (opaque->variants.kind_ != fu::pool_kind_t::colocated_k) {
        destroy_variant(opaque->variants);
        construct_pool<fu::pool_kind_t::colocated_k>(opaque->variants, opaque->effective, opaque->name);
    }
    return lower(visit_kind<fu::pool_kind_t::colocated_k>(
        [&](auto &variant) {
            return variant.spawn(machine.compute_domain_at(compute_domain_index), threads, exclusivity,
                                 fu::pin_to_core_k, compute_domain_index, machine.compute_levels_count());
        },
        opaque->variants));
}

/** Rebuilds @p opaque distributed if it holds another shape, then spawns near one memory domain. */
static fu_status_t spawn_distributed_near(opaque_pool_t *opaque, fu::machine_topology_t const &machine,
                                          fu::memory_domain_id_t memory_domain_id, size_t threads,
                                          fu::caller_exclusivity_t exclusivity) {
    if (opaque->variants.kind_ != fu::pool_kind_t::distributed_k) {
        destroy_variant(opaque->variants);
        construct_pool<fu::pool_kind_t::distributed_k>(opaque->variants, opaque->effective, opaque->name);
    }
    return lower(visit_kind<fu::pool_kind_t::distributed_k>(
        [&](auto &variant) {
            return variant.spawn_near_memory_domain(machine, memory_domain_id, threads, exclusivity);
        },
        opaque->variants));
}

#else

/* Without OS threads the whole machine is one compute domain over one memory domain. */
static fu_status_t spawn_distributed(opaque_pool_t *opaque, fu::machine_topology_t const &, size_t threads,
                                     fu::caller_exclusivity_t exclusivity) {
    return spawn_flat(opaque, threads, exclusivity);
}
static fu_status_t spawn_colocated(opaque_pool_t *opaque, fu::machine_topology_t const &, fu::compute_domain_index_t,
                                   size_t threads, fu::caller_exclusivity_t exclusivity) {
    return spawn_flat(opaque, threads, exclusivity);
}
static fu_status_t spawn_distributed_near(opaque_pool_t *opaque, fu::machine_topology_t const &, fu::memory_domain_id_t,
                                          size_t threads, fu::caller_exclusivity_t exclusivity) {
    return spawn_flat(opaque, threads, exclusivity);
}

#endif

fu_status_t fu_pool_spawn(fu_topology_t topology, fu_pool_t pool, size_t threads,
                          fu_caller_exclusivity_t c_exclusivity) {
    if (!pool || !topology) return fu_invalid_argument_k;
    if (c_exclusivity != fu_caller_inclusive_k && c_exclusivity != fu_caller_exclusive_k) return fu_invalid_argument_k;
    opaque_pool_t *opaque = upcast_pool(pool);
    auto const exclusivity = static_cast<fu::caller_exclusivity_t>(c_exclusivity);

    // Whole-machine pool is distributed when the mask allows placing memory on domains, else flat.
    if (opaque->effective & fu::capability_place_memory_on_domain_k)
        return spawn_distributed(opaque, *upcast_topology(topology), threads, exclusivity);
    return spawn_flat(opaque, threads, exclusivity);
}

fu_status_t fu_pool_spawn_on(fu_topology_t topology, fu_pool_t pool, size_t compute_domain_index, size_t threads,
                             fu_caller_exclusivity_t c_exclusivity) {
    if (!pool || !topology) return fu_invalid_argument_k;
    if (c_exclusivity != fu_caller_inclusive_k && c_exclusivity != fu_caller_exclusive_k) return fu_invalid_argument_k;
    opaque_pool_t *opaque = upcast_pool(pool);
    auto const exclusivity = static_cast<fu::caller_exclusivity_t>(c_exclusivity);

    fu::machine_topology_t const &machine = *upcast_topology(topology);
    // A refused spawn and an out-of-range domain are distinct answers here.
    if (compute_domain_index >= machine.compute_domains_count()) return fu_invalid_argument_k;

    return spawn_colocated(opaque, machine, static_cast<fu::compute_domain_index_t>(compute_domain_index), threads,
                           exclusivity);
}

fu_status_t fu_pool_spawn_near_memory_domain(fu_topology_t topology, fu_pool_t pool,
                                             fu_memory_domain_id_t memory_domain_id, size_t threads,
                                             fu_caller_exclusivity_t c_exclusivity) {
    if (!pool || !topology) return fu_invalid_argument_k;
    if (c_exclusivity != fu_caller_inclusive_k && c_exclusivity != fu_caller_exclusive_k) return fu_invalid_argument_k;
    opaque_pool_t *opaque = upcast_pool(pool);
    auto const exclusivity = static_cast<fu::caller_exclusivity_t>(c_exclusivity);
    fu::machine_topology_t const &machine = *upcast_topology(topology);

    // Reject an unknown domain id before deciding how to spawn.
    if (!any_compute_domain_near(machine, static_cast<fu::memory_domain_id_t>(memory_domain_id)))
        return fu_invalid_argument_k;

    // Spanning several pinned compute domains needs the distributed shape; without the placement
    // capability the fallback is honest only where one memory domain is the whole machine.
    if (!(opaque->effective & fu::capability_place_memory_on_domain_k)) {
        if (machine.memory_domains_count() > 1) return fu_unsupported_k;
        return fu_pool_spawn(topology, pool, threads, c_exclusivity);
    }
    return spawn_distributed_near(opaque, machine, static_cast<fu::memory_domain_id_t>(memory_domain_id), threads,
                                  exclusivity);
}

/** Safely cast @c fu_fabric_t to <tt>fu::measured_fabric_t*</tt> avoiding alignment violation warnings. */
inline fu::measured_fabric_t *upcast_fabric(fu_fabric_t fabric) noexcept {
    return std::launder(reinterpret_cast<fu::measured_fabric_t *>(fabric));
}

fu_status_t fu_fabric_new(fu_fabric_t *fabric_out) {
    if (!fabric_out) return fu_invalid_argument_k;
    *fabric_out = nullptr;
    void *raw = fu_aligned_malloc(sizeof(fu::measured_fabric_t), alignof(fu::measured_fabric_t));
    if (!raw) return fu_bad_alloc_k;
    *fabric_out = reinterpret_cast<fu_fabric_t>(new (raw) fu::measured_fabric_t());
    return fu_success_k;
}

void fu_fabric_delete(fu_fabric_t fabric) {
    if (!fabric) return;
    fu::measured_fabric_t *upcast = upcast_fabric(fabric);
    upcast->~measured_fabric();
    fu_aligned_free(upcast, alignof(fu::measured_fabric_t));
}

fu_status_t fu_fabric_harvest(fu_topology_t topology, fu_pool_t pool, fu_fabric_t fabric) {
    if (!pool || !fabric || !topology) return fu_invalid_argument_k;
    return lower(
        visit([&](auto &variant) { return upcast_fabric(fabric)->harvest(*upcast_topology(topology), variant); },
              upcast_pool(pool)->variants, fu::status_t::config_mismatch_k));
}

fu_status_t fu_fabric_memory_latency(fu_fabric_t fabric, size_t compute_domain_index, size_t memory_domain_index,
                                     size_t *nanoseconds_out) {
    if (!nanoseconds_out) return fu_invalid_argument_k;
    *nanoseconds_out = poisoned_size_k;
    if (!fabric) return fu_invalid_argument_k;
    *nanoseconds_out =
        upcast_fabric(fabric)->memory_latency(static_cast<fu::compute_domain_index_t>(compute_domain_index),
                                              static_cast<fu::memory_domain_index_t>(memory_domain_index));
    return fu_success_k;
}

fu_status_t fu_fabric_memory_bandwidth(fu_fabric_t fabric, size_t compute_domain_index, size_t memory_domain_index,
                                       size_t *megabytes_per_second_out) {
    if (!megabytes_per_second_out) return fu_invalid_argument_k;
    *megabytes_per_second_out = poisoned_size_k;
    if (!fabric) return fu_invalid_argument_k;
    *megabytes_per_second_out =
        upcast_fabric(fabric)->memory_bandwidth(static_cast<fu::compute_domain_index_t>(compute_domain_index),
                                                static_cast<fu::memory_domain_index_t>(memory_domain_index));
    return fu_success_k;
}

fu_status_t fu_fabric_memory_distance(fu_fabric_t fabric, size_t compute_domain_index, size_t memory_domain_index,
                                      size_t *distance_out) {
    if (!distance_out) return fu_invalid_argument_k;
    *distance_out = poisoned_size_k;
    if (!fabric) return fu_invalid_argument_k;
    *distance_out =
        upcast_fabric(fabric)->memory_distance(static_cast<fu::compute_domain_index_t>(compute_domain_index),
                                               static_cast<fu::memory_domain_index_t>(memory_domain_index));
    return fu_success_k;
}

fu_status_t fu_fabric_memory_level_in(fu_fabric_t fabric, size_t memory_domain_index, size_t *level_out) {
    if (!level_out) return fu_invalid_argument_k;
    *level_out = poisoned_size_k;
    if (!fabric) return fu_invalid_argument_k;
    // Tier 0 is the fastest medium, so it is a real answer rather than a refusal.
    *level_out = upcast_fabric(fabric)->memory_level_in(static_cast<fu::memory_domain_index_t>(memory_domain_index));
    return fu_success_k;
}

fu_status_t fu_fabric_memory_levels_count(fu_fabric_t fabric, size_t *levels_out) {
    if (!levels_out) return fu_invalid_argument_k;
    *levels_out = poisoned_size_k;
    if (!fabric) return fu_invalid_argument_k;
    *levels_out = upcast_fabric(fabric)->memory_levels_count();
    return fu_success_k;
}

fu_status_t fu_pool_caller_exclusivity(fu_pool_t pool, fu_caller_exclusivity_t *exclusivity_out) {
    if (!exclusivity_out) return fu_invalid_argument_k;
    // `fu_caller_inclusive_k` is zero, and was also what an unspawned pool answered.
    *exclusivity_out = fu_caller_inclusive_k;
    if (!pool) return fu_invalid_argument_k;
    opaque_pool_t *opaque = upcast_pool(pool);
    if (opaque->variants.kind_ == fu::pool_kind_t::unknown_k) return fu_not_spawned_k;
    *exclusivity_out =
        visit([](auto &variant) { return static_cast<fu_caller_exclusivity_t>(variant.caller_exclusivity()); },
              opaque->variants, fu_caller_inclusive_k);
    return fu_success_k;
}

/** The compute domains the pool in @p variants spans, or zero for an empty one. */
static std::size_t compute_domains_count(pool_variants_t &variants) noexcept {
    return visit([](auto &variant) { return variant.compute_domains_count(); }, variants, std::size_t {0});
}

/** Whether @p variants holds workers; neither a never-spawned nor a terminated pool does. */
static bool spawned(pool_variants_t &variants) noexcept {
    return visit([](auto &variant) { return variant.threads_count() != 0; }, variants, false);
}

fu_status_t fu_pool_compute_domains_count(fu_pool_t pool, size_t *count_out) {
    if (!count_out) return fu_invalid_argument_k;
    *count_out = poisoned_size_k;
    if (!pool) return fu_invalid_argument_k;
    opaque_pool_t *opaque = upcast_pool(pool);
    if (opaque->variants.kind_ == fu::pool_kind_t::unknown_k) return fu_not_spawned_k;
    *count_out = compute_domains_count(opaque->variants);
    return fu_success_k;
}

fu_status_t fu_pool_threads_count_in(fu_pool_t pool, size_t compute_domain_index, size_t *threads_out) {
    if (!threads_out) return fu_invalid_argument_k;
    *threads_out = poisoned_size_k;
    if (!pool) return fu_invalid_argument_k;
    opaque_pool_t *opaque = upcast_pool(pool);
    if (opaque->variants.kind_ == fu::pool_kind_t::unknown_k) return fu_not_spawned_k;
    // The pools check the domain with an `assert` alone, which vanishes under NDEBUG.
    if (compute_domain_index >= compute_domains_count(opaque->variants)) return fu_invalid_argument_k;
    *threads_out = visit([=](auto &variant) { return variant.threads_count(compute_domain_index); }, opaque->variants,
                         std::size_t {0});
    return fu_success_k;
}

fu_status_t fu_pool_threads_count(fu_pool_t pool, size_t *threads_out) {
    if (!threads_out) return fu_invalid_argument_k;
    *threads_out = poisoned_size_k;
    if (!pool) return fu_invalid_argument_k;
    opaque_pool_t *opaque = upcast_pool(pool);
    if (opaque->variants.kind_ == fu::pool_kind_t::unknown_k) return fu_not_spawned_k;
    *threads_out = visit([](auto &variant) { return variant.threads_count(); }, opaque->variants, std::size_t {0});
    return fu_success_k;
}

fu_status_t fu_pool_locate_thread_in(fu_pool_t pool, size_t global_thread_index, size_t compute_domain_index,
                                     size_t *local_index_out) {
    if (!local_index_out) return fu_invalid_argument_k;
    *local_index_out = poisoned_size_k;
    if (!pool) return fu_invalid_argument_k;
    opaque_pool_t *opaque = upcast_pool(pool);
    if (opaque->variants.kind_ == fu::pool_kind_t::unknown_k) return fu_not_spawned_k;
    if (compute_domain_index >= compute_domains_count(opaque->variants)) return fu_invalid_argument_k;
    // Local index 0 is the first thread of every domain, so it is a real answer.
    *local_index_out =
        visit([=](auto &variant) { return variant.thread_local_index(global_thread_index, compute_domain_index); },
              opaque->variants, std::size_t {0});
    return fu_success_k;
}

void fu_pool_nap(fu_pool_t pool) {
    assert(pool != nullptr);
    opaque_pool_t *opaque = upcast_pool(pool);
    visit([](auto &variant) { variant.nap(); }, opaque->variants);
}

void fu_pool_sleep(fu_pool_t pool, size_t micros) {
    assert(pool != nullptr);
    opaque_pool_t *opaque = upcast_pool(pool);
    visit([=](auto &variant) { variant.sleep(micros); }, opaque->variants);
}

void fu_pool_terminate(fu_pool_t pool) {
    assert(pool != nullptr);
    opaque_pool_t *opaque = upcast_pool(pool);
    visit([](auto &variant) { variant.terminate(); }, opaque->variants);
}

#pragma endregion Lifetime

#pragma region Primary API

fu_status_t fu_pool_for_threads(fu_pool_t pool, fu_for_threads_t callback, fu_lambda_context_t context) {
    if (!pool || !callback) return fu_invalid_argument_k;
    opaque_pool_t *opaque = upcast_pool(pool);
    // Without this an unspawned pool runs zero callbacks and returns normally, which a caller
    // cannot tell from a completed dispatch, and a terminated one divides by its zero threads.
    if (!spawned(opaque->variants)) return fu_not_spawned_k;
    return visit(
        [&](auto &variant) {
            return join_status(variant.for_threads([=](fu::thread_in_domain_t pinned) noexcept { //
                callback(context, pinned.thread, pinned.compute_domain);
            }));
        },
        opaque->variants, fu_not_spawned_k);
}

fu_status_t fu_pool_for_slices(fu_pool_t pool, size_t n, fu_for_range_t callback, fu_lambda_context_t context) {
    if (!pool || !callback) return fu_invalid_argument_k;
    opaque_pool_t *opaque = upcast_pool(pool);
    // Without this an unspawned pool runs zero callbacks and returns normally, which a caller
    // cannot tell from a completed dispatch, and a terminated one divides by its zero threads.
    if (!spawned(opaque->variants)) return fu_not_spawned_k;
    return visit(
        [&](auto &variant) {
            return join_status(variant.for_slices(n, [=](fu::tasks_range_t range, fu::thread_in_domain_t at) noexcept {
                callback(context, range.first, range.count, at.thread, at.compute_domain);
            }));
        },
        opaque->variants, fu_not_spawned_k);
}

fu_status_t fu_pool_for_n(fu_pool_t pool, size_t n, fu_for_task_t callback, fu_lambda_context_t context) {
    if (!pool || !callback) return fu_invalid_argument_k;
    opaque_pool_t *opaque = upcast_pool(pool);
    // Without this an unspawned pool runs zero callbacks and returns normally, which a caller
    // cannot tell from a completed dispatch, and a terminated one divides by its zero threads.
    if (!spawned(opaque->variants)) return fu_not_spawned_k;
    return visit(
        [&](auto &variant) {
            return join_status(variant.for_n(n, [=](std::size_t task, fu::thread_in_domain_t at) noexcept { //
                callback(context, task, at.thread, at.compute_domain);
            }));
        },
        opaque->variants, fu_not_spawned_k);
}

fu_status_t fu_pool_for_n_dynamic(fu_pool_t pool, size_t n, fu_for_task_t callback, fu_lambda_context_t context) {
    if (!pool || !callback) return fu_invalid_argument_k;
    opaque_pool_t *opaque = upcast_pool(pool);
    // Without this an unspawned pool runs zero callbacks and returns normally, which a caller
    // cannot tell from a completed dispatch, and a terminated one divides by its zero threads.
    if (!spawned(opaque->variants)) return fu_not_spawned_k;
    return visit(
        [&](auto &variant) {
            return join_status(variant.for_n_dynamic(n, [=](std::size_t task, fu::thread_in_domain_t at) noexcept { //
                callback(context, task, at.thread, at.compute_domain);
            }));
        },
        opaque->variants, fu_not_spawned_k);
}

#pragma endregion Primary API

#pragma region Flexible API

/** Whether @p opaque spawned without its caller, so its thread 0 may fork and advance the epoch. */
static bool runs_exclusive(opaque_pool_t &opaque) noexcept {
    return visit([](auto &variant) { return variant.caller_exclusivity() == fu::caller_exclusive_k; }, opaque.variants,
                 false);
}

/** Whether the calling thread is thread 0 of @p opaque, whose forks finish inside the dispatch
 *  enclosing its slice, so they never take or free the split-dispatch slot. */
static bool called_on_thread_zero(opaque_pool_t &opaque) noexcept {
    return visit([](auto &variant) { return variant.called_on_thread_zero(); }, opaque.variants, false);
}

fu_status_t fu_pool_unsafe_for_threads(fu_pool_t pool, fu_for_threads_t callback, fu_lambda_context_t context,
                                       fu_generation_t *generation_out) {
    if (!generation_out) return fu_invalid_argument_k;
    *generation_out = 0;
    if (!pool || !callback) return fu_invalid_argument_k;
    opaque_pool_t *opaque = upcast_pool(pool);
    if (!spawned(opaque->variants)) return fu_not_spawned_k;
    // ? Thread 0's fork ends inside this call, leaving the slot to the dispatch enclosing its slice
    if (called_on_thread_zero(*opaque)) {
        auto fork = [=](fu::thread_in_domain_t pinned) noexcept {
            callback(context, pinned.thread, pinned.compute_domain);
        };
        *generation_out = visit([&](auto &variant) -> fu_generation_t { return variant.unsafe_for_threads(fork); },
                                opaque->variants, fu_generation_t {0});
        return *generation_out ? fu_success_k : fu_contended_k;
    }
    // The slot is claimed before the pool, so a refused caller never overwrites a live callback
    fu_for_threads_t idle = nullptr;
    if (!opaque->current_callback.compare_exchange_strong(idle, callback, std::memory_order_acquire,
                                                          std::memory_order_relaxed))
        return fu_contended_k;
    opaque->current_context = context;
    // Read before publishing: on an exclusive pool the dispatch may finish, and its pool be freed,
    // before this returns
    bool const exclusive = runs_exclusive(*opaque);
    *generation_out = visit([&](auto &variant) -> fu_generation_t { return variant.unsafe_for_threads(*opaque); },
                            opaque->variants, fu_generation_t {0});
    if (*generation_out == 0) {
        opaque->current_callback.store(nullptr, std::memory_order_release);
        return fu_contended_k;
    }
    // An exclusive pool's join reads no token, so none is kept to race the next dispatch over
    if (!exclusive) opaque->current_generation = *generation_out;
    return fu_success_k;
}

fu_status_t fu_pool_is_complete(fu_pool_t pool, fu_generation_t generation, fu_bool_t *complete_out) {
    if (!complete_out) return fu_invalid_argument_k;
    *complete_out = 0;
    if (!pool) return fu_invalid_argument_k;
    opaque_pool_t *opaque = upcast_pool(pool);
    if (opaque->variants.kind_ == fu::pool_kind_t::unknown_k) return fu_not_spawned_k;
    *complete_out = visit(
        [generation](auto &variant) -> fu_bool_t {
            return variant.is_complete(
                       static_cast<typename std::remove_reference_t<decltype(variant)>::generation_t>(generation))
                       ? 1
                       : 0;
        },
        opaque->variants, fu_bool_t {0});
    return fu_success_k;
}

void fu_pool_unsafe_join(fu_pool_t pool, fu_generation_t generation) {
    assert(pool != nullptr);
    opaque_pool_t *opaque = upcast_pool(pool);
    // Acquired, so a joiner finding the slot already cleared still follows the dispatch it joined
    if (opaque->current_callback.load(std::memory_order_acquire) == nullptr) return; // ? Nothing split-dispatched
    // ? Thread 0's forks ended inside them, and the slot belongs to the dispatch around its slice
    if (called_on_thread_zero(*opaque)) return;
    if (runs_exclusive(*opaque)) {
        // Thread 0 may finish a dispatch before its submitter stores the token, so on an exclusive
        // pool a join waits for whatever dispatch runs and reads no token at all
        visit([](auto &variant) { variant.unsafe_join(); }, opaque->variants);
    }
    else {
        // A refusal's zero token joins nothing, whoever holds the slot meanwhile
        if (generation == 0 || generation != opaque->current_generation) return; // ? Refused or stale
        visit(
            [generation](auto &variant) {
                variant.unsafe_join(
                    static_cast<typename std::remove_reference_t<decltype(variant)>::generation_t>(generation));
            },
            opaque->variants);
    }
    opaque->current_context = nullptr;
    // Last and released, so the next claimer of the slot follows everything this dispatch did
    opaque->current_callback.store(nullptr, std::memory_order_release);
}

#pragma endregion Flexible API
}

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
