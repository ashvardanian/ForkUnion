/**
 *  @file verification/lifetime.cpp
 *  @author Ash Vardanian
 *  @date December 8, 2026
 *  @brief GenMC client for the word of @c lifetime_t in <tt>include/forkunion/locks.hpp</tt>.
 *
 *  The enter, leave, child, close and claim steps, each spelled line for line over
 *  @c std::atomic_ref. A caller makes one call that writes the handle's contents, a child opens,
 *  writes them and is freed, and a closer closes, or two closers race beside the call or the child;
 *  then the free closes again. The contents are a heap block the one releaser frees, so an access
 *  after the release is a use after free.
 *
 *  - Exactly one release, after every admitted call and child wrote the contents.
 *  - A close that returns with no child open returns after the release finished.
 *
 *  @verify pass sc,rc11,imm lifetime
 *  @verify fail rc11,imm lifetime_leave_order_relaxed: relaxed, the release frees the contents
 *      racing with the admitted call's write
 *  @verify fail rc11,imm lifetime_child_leave_order_relaxed: relaxed, the release frees the
 *      contents racing with the freed child's write
 *  @verify fail rc11,imm lifetime_wait_order_relaxed: relaxed, a closer that finds the release
 *      taken reads the calls drained without the releaser's writes
 *  @verify fail rc11,imm lifetime_claimed_wait_order_relaxed: relaxed, the claimer's relaxed add
 *      and wait read the last leave without its writes, and free the contents racing with them
 *  @verify fail sc,rc11,imm lifetime_claimer_counted_false: uncounted, a closer whose child took
 *      the release returns before that release finished
 *  @verify pass sc,rc11,imm closers_beside_a_call
 *  @verify pass sc,rc11,imm closers_beside_a_child
 *  @verify fail sc,rc11,imm closers_beside_a_call_repeat_waits_false: a closer that finds the word
 *      closed and returns at once does so before the first one released
 */
#include <cstdint> // `std::uint32_t` - the word

#include <atomic> // `std::atomic_ref`, `std::memory_order`

#include <genmc.hpp>

/** The header's choices; each mutant entry changes one. */
struct knobs_t {
    std::memory_order leave_order = std::memory_order_release;
    std::memory_order child_leave_order = std::memory_order_release;
    std::memory_order wait_order = std::memory_order_acquire;
    std::memory_order claimed_wait_order = std::memory_order_acquire;
    bool claimer_counted = true;
    bool repeat_waits = true;
};

constexpr knobs_t header_k {};
constexpr knobs_t leave_order_relaxed_k {.leave_order = std::memory_order_relaxed};
constexpr knobs_t child_leave_order_relaxed_k {.child_leave_order = std::memory_order_relaxed};
constexpr knobs_t wait_order_relaxed_k {.wait_order = std::memory_order_relaxed};
constexpr knobs_t claimed_wait_order_relaxed_k {.claimed_wait_order = std::memory_order_relaxed};
constexpr knobs_t claimer_counted_false_k {.claimer_counted = false};
constexpr knobs_t repeat_waits_false_k {.repeat_waits = false};

constexpr std::uint32_t closed_k = std::uint32_t {1} << 31;
constexpr std::uint32_t released_k = std::uint32_t {1} << 30;
constexpr std::uint32_t child_k = std::uint32_t {1} << 16;
constexpr std::uint32_t children_mask_k = released_k - child_k;
constexpr std::uint32_t calls_mask_k = child_k - 1;
constexpr std::uint32_t child_limit_k = released_k - 1;
constexpr std::uint32_t claim_limit_k = closed_k | released_k | calls_mask_k;

std::uint32_t word_storage = 0;
std::atomic_ref<std::uint32_t> const word {word_storage};
std::uint32_t *contents = nullptr; // the call writes the first field, the child the second
std::atomic<std::uint32_t> releases {0};
bool release_finished = false; // plain: the releaser writes it, a returning closer reads it

/** @c fu::atomic_fetch_add_if_at_most as the one relaxed read-modify-write the header asks for.
 *  Its portable loop is <tt>standard_atomic_ref.cpp</tt>'s; this one reads inside the loop, since
 *  GenMC takes a turn that only fails its exchange for a spin that never ends. */
std::uint32_t fetch_add_if_at_most(std::uint32_t operand, std::uint32_t limit) noexcept {
    for (;;) {
        std::uint32_t observed = word.load(std::memory_order_relaxed);
        if (observed > limit || limit - observed < operand) return observed;
        if (word.compare_exchange_strong(observed, observed + operand, std::memory_order_relaxed)) return observed;
    }
}

/** Waits until at most @p allowed calls are inside: @c lifetime_t::wait_for_calls_. */
void wait_for_calls(std::uint32_t allowed, std::memory_order order) noexcept {
    while ((word.load(order) & calls_mask_k) > allowed) {}
}

/** Why a claim ended: it took the release, found it taken and waited it out, or a child is open. */
enum class claim_t { claimed_k, waited_k, children_open_k };

/** Takes the release with one conditional add, then waits to be alone; finding it taken, waits
 *  for the claimer to finish: @c lifetime_t::claimed_. */
template <knobs_t const &knobs_>
claim_t claimed() noexcept {
    std::uint32_t const counted = knobs_.claimer_counted ? 1 : 0;
    std::uint32_t const observed = fetch_add_if_at_most(released_k + counted, claim_limit_k);
    if (observed & released_k) return wait_for_calls(0, knobs_.wait_order), claim_t::waited_k;
    if (observed & children_mask_k) return claim_t::children_open_k;
    wait_for_calls(counted, knobs_.claimed_wait_order);
    return claim_t::claimed_k;
}

/** Frees the contents once, then lets the waiters go: the caller's release and
 *  @c lifetime_t::settle. */
template <knobs_t const &knobs_>
void release_and_settle() noexcept {
    releases.fetch_add(1, std::memory_order_relaxed);
    deallocate(contents);
    release_finished = true;
    if (knobs_.claimer_counted) word.fetch_sub(1, knobs_.leave_order);
}

/** One call: @c lifetime_t::enter, a write to the contents if admitted, @c lifetime_t::leave. */
template <knobs_t const &knobs_>
void *call(void *) noexcept {
    if (word.fetch_add(1, std::memory_order_relaxed) & closed_k) {
        word.fetch_sub(1, knobs_.leave_order);
        return nullptr;
    }
    contents[0] += 1;
    word.fetch_sub(1, knobs_.leave_order);
    return nullptr;
}

/** One child: @c lifetime_t::enter_child, a write to the contents, @c lifetime_t::leave_child. */
template <knobs_t const &knobs_>
void *child(void *) noexcept {
    std::uint32_t const opened = fetch_add_if_at_most(child_k, child_limit_k);
    if (opened + child_k > child_limit_k) return nullptr;
    contents[1] += 1;
    std::uint32_t const observed = word.fetch_sub(child_k, knobs_.child_leave_order);
    if ((observed & closed_k) && (observed & children_mask_k) == child_k && claimed<knobs_>() == claim_t::claimed_k)
        release_and_settle<knobs_>();
    return nullptr;
}

/** @c lifetime_t::close, and the release if it claimed it. */
template <knobs_t const &knobs_>
void *closer(void *) noexcept {
    std::uint32_t const observed = word.fetch_or(closed_k, std::memory_order_relaxed);
    if (!knobs_.repeat_waits && (observed & closed_k)) return verify(release_finished), nullptr;
    wait_for_calls(0, knobs_.wait_order);
    switch (claimed<knobs_>()) {
    case claim_t::claimed_k: release_and_settle<knobs_>(); break;
    case claim_t::waited_k: verify(release_finished); break;
    case claim_t::children_open_k: break;
    }
    return nullptr;
}

template <knobs_t const &knobs_>
int close_beside_a_call_and_a_child() noexcept {
    contents = static_cast<std::uint32_t *>(allocate(2 * sizeof(std::uint32_t)));
    contents[0] = contents[1] = 0;
    // Joined one by one: a loop of three turns meets GenMC's unroll bound and kills this thread
    thread_t const caller = spawn(call<knobs_>), opener = spawn(child<knobs_>), closing = spawn(closer<knobs_>);
    join(caller), join(opener), join(closing);
    // The free, after every other call and close returned: a repeated close, then the delete
    closer<knobs_>(nullptr);
    verify(releases.load(std::memory_order_relaxed) == 1);
    return 0;
}

/** Two closers race beside one @p beside_, a call or a child, and then the free. */
template <knobs_t const &knobs_, auto beside_>
int close_twice() noexcept {
    contents = static_cast<std::uint32_t *>(allocate(2 * sizeof(std::uint32_t)));
    contents[0] = contents[1] = 0;
    thread_t const other = spawn(beside_), first = spawn(closer<knobs_>), second = spawn(closer<knobs_>);
    join(other), join(first), join(second);
    closer<knobs_>(nullptr);
    verify(releases.load(std::memory_order_relaxed) == 1);
    return 0;
}

extern "C" int lifetime() { return close_beside_a_call_and_a_child<header_k>(); }
extern "C" int lifetime_leave_order_relaxed() { return close_beside_a_call_and_a_child<leave_order_relaxed_k>(); }
extern "C" int lifetime_child_leave_order_relaxed() {
    return close_beside_a_call_and_a_child<child_leave_order_relaxed_k>();
}
extern "C" int lifetime_wait_order_relaxed() { return close_beside_a_call_and_a_child<wait_order_relaxed_k>(); }
extern "C" int lifetime_claimed_wait_order_relaxed() {
    return close_beside_a_call_and_a_child<claimed_wait_order_relaxed_k>();
}
extern "C" int lifetime_claimer_counted_false() { return close_beside_a_call_and_a_child<claimer_counted_false_k>(); }
extern "C" int closers_beside_a_call() { return close_twice<header_k, call<header_k>>(); }
extern "C" int closers_beside_a_child() { return close_twice<header_k, child<header_k>>(); }
extern "C" int closers_beside_a_call_repeat_waits_false() {
    return close_twice<repeat_waits_false_k, call<repeat_waits_false_k>>();
}
