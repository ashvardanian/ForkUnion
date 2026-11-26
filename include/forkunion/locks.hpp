/**
 *  @file include/forkunion/locks.hpp
 *  @author Ash Vardanian
 *  @date November 26, 2026
 *  @brief The two locks: @c spin_mutex for try-only claims, @c fair_mutex for anything that waits.
 *  @note Included by <tt>\<forkunion.hpp\></tt>, @c flat.hpp and @c distributed.hpp.
 */
#pragma once
#include <cstddef> // `std::size_t`
#include <cstdint> // `std::uint32_t`

#include <atomic> // `std::atomic`

#include "forkunion/types.hpp"        // `standard_yield_t`, `default_alignment_k`, the kernel waits on a word
#include "forkunion/capabilities.hpp" // `preferred_yield_t`, the waiter `fair_mutex_t` spins through
#include "forkunion/atomics.hpp"      // `standard_atomic_ref`, `preferred_atomic_ref`

namespace ashvardanian {
namespace forkunion {

/**
 *  @brief A trivial minimalistic lock-free "mutex" implementation over a single
 *      @c std::atomic<bool>.
 *  @tparam micro_yield_type_ The type of the waiter to be used for busy-waiting.
 *  @tparam alignment_ The alignment of the mutex. Defaults to @c default_alignment_k.
 *
 *  The C++ standard would recommend using @c std::hardware_destructive_interference_size alignment,
 *  as well as @c std::atomic_flag::notify_one and @c std::this_thread::yield APIs, but our solution
 *  is better despite being more primitive.
 *
 *  A @c std::atomic<bool> is used rather than @c std::atomic_flag so the flag has an @b address a
 *  monitored waiter can arm: the lock loop is test-and-test-and-set, spinning on a plain load, so a
 *  monitored @c micro_yield sleeps the core until @c unlock's store to that line wakes it. On every
 *  platform we target @c std::atomic<bool> is lock-free, so the @c atomic_flag guarantee buys
 *  nothing. Compatible with STL unique locks.
 *
 *  @see Compatible with STL unique locks: https://en.cppreference.com/w/cpp/thread/unique_lock.html
 */
template <typename micro_yield_type_ = standard_yield_t, std::size_t alignment_ = default_alignment_k>
class spin_mutex {
    using micro_yield_t = micro_yield_type_;
    static constexpr std::size_t alignment_k = alignment_;
    alignas(alignment_k) std::atomic<bool> flag_ {false};

  public:
    void lock() noexcept {
        micro_yield_t micro_yield;
        while (true) {
            // Claim the lock with the only store in the loop, so a monitored waiter is woken once
            // per `unlock` rather than by every contender's attempt.
            if (!flag_.exchange(true, std::memory_order_acquire)) return;
            // Contended: spin on a non-writing load until the line looks free, sleeping meanwhile.
            while (flag_.load(std::memory_order_relaxed)) micro_yield(flag_, true, static_cast<std::size_t>(0));
        }
    }

    /** @return true when the lock was free and is now held; contention, never an error. */
    bool lock_if_free() noexcept { return !flag_.exchange(true, std::memory_order_acquire); }
    void unlock() noexcept { flag_.store(false, std::memory_order_release); }
};

using spin_mutex_t = spin_mutex<>;

#if defined(__cpp_lib_atomic_ref) && defined(__cpp_lib_bit_cast)

/**
 *  @brief A fair mutex: callers enter in the order they arrived, each waiting through
 *      @p micro_yield_type_ and parking in the OS once its spin budget runs out, so a long hold
 *      costs no cores.
 *  @tparam micro_yield_type_ The waiter a caller spins through before it parks.
 *  @tparam atomic_ref_template_ The reference every access to the words goes through, so a CPU
 *      class takes its tickets with @c ldadd, @c amoadd or <tt>lock xadd</tt>.
 *  @tparam alignment_ The alignment of the mutex. Defaults to @c default_alignment_k.
 *
 *  A ticket lock: @c lock draws the next ticket and waits until the served ticket reaches it, and
 *  @c unlock serves the next one, so no caller is overtaken and none starves. Tickets are compared
 *  for equality alone, so their 32-bit wrap is harmless while fewer than 2^32 callers wait at once.
 *  A waiter parks on the served ticket, one 32-bit word for @c os_wait_on_word, and @c unlock wakes
 *  every parked waiter, as a kernel wait cannot target one ticket; those whose turn hasn't come
 *  park again. @c spin_mutex stays for try-only claims, which never wait. Works with
 *  @c std::lock_guard and @c std::unique_lock.
 */
template <typename micro_yield_type_ = standard_yield_t,
          template <typename> class atomic_ref_template_ = standard_atomic_ref,
          std::size_t alignment_ = default_alignment_k>
class fair_mutex {
    using micro_yield_t = micro_yield_type_;
    using atomic_ref_t = atomic_ref_template_<std::uint32_t>;

    /** Capped waits a caller spins through without the queue moving before it parks. A capped turn
     *  of a monitored waiter - @c x86_tpause_t, @c arm64_wfet_t, @c wasm_wait_t - sleeps at most
     *  about a microsecond, so the budget spins up to about 64 microseconds, the order of a park: a
     *  kernel wait, its wake and two context switches. Spinning as long as parking costs at most
     *  doubles the price of a hold that turns out long. A spin waiter's turn is one hint of tens of
     *  nanoseconds, so it parks after a few microseconds instead. */
    static constexpr std::size_t spin_budget_turns_k = 64;

    /** The ticket handed to the next caller. */
    alignas(alignment_) std::uint32_t next_ = 0;

    /** The ticket allowed in: the word waiters watch and park on. */
    std::uint32_t serving_ = 0;

    /** How many waiters sleep in the OS, so @c unlock wakes them only when one does. */
    std::uint32_t parked_ = 0;

  public:
    fair_mutex() noexcept = default;
    fair_mutex(fair_mutex const &) = delete;
    fair_mutex &operator=(fair_mutex const &) = delete;

    void lock() noexcept {
        std::uint32_t const mine = atomic_ref_t(next_).fetch_add(1, std::memory_order_relaxed);
        atomic_ref_t const serving(serving_);
        micro_yield_t micro_yield;
        std::uint32_t seen = serving.load(std::memory_order_acquire), moved_from = seen;
        for (std::size_t turns = 0; seen != mine; seen = serving.load(std::memory_order_acquire)) {
            // The queue moved, so holds may be short again: spin a fresh budget before parking.
            if (seen != moved_from) moved_from = seen, turns = 0;
            if (!os_waits_on_words_k || turns++ != spin_budget_turns_k) {
                micro_yield(&serving_, seen, std::size_t {0});
                continue;
            }
            // ! Acquires what `unlock` released into `parked_`, its move of `serving_` among it, so
            // ! either `unlock` reads this waiter counted and wakes it, or the kernel's re-check of
            // ! `serving_` sees the move and never sleeps.
            atomic_ref_t(parked_).fetch_add(1, std::memory_order_acquire);
            os_wait_on_word(&serving_, seen, 0);
            atomic_ref_t(parked_).store_sub(1, std::memory_order_relaxed);
            turns = 0;
        }
    }

    /** @return true when nobody held or awaited the mutex and the caller now holds it. */
    bool try_lock() noexcept {
        std::uint32_t free = atomic_ref_t(serving_).load(std::memory_order_acquire);
        return atomic_ref_t(next_).compare_exchange_strong(free, free + 1, std::memory_order_relaxed,
                                                           std::memory_order_relaxed);
    }

    void unlock() noexcept {
        atomic_ref_t const serving(serving_);
        serving.store(serving.load(std::memory_order_relaxed) + 1, std::memory_order_release);
        // ! A read-modify-write, not a load: a load may still read a waiter's count as zero after
        // ! the store above, and that waiter's kernel re-check may still read the old ticket, which
        // ! loses its wake. The read-modify-write reads the newest count, and its release hands the
        // ! store above to any waiter counted after it.
        if (atomic_ref_t(parked_).fetch_add(0, std::memory_order_release) != 0) os_wake_all_on_word(&serving_);
    }
};

/** The fair mutex on the waiter and reference this unit may run with no runtime probe; a unit that
 *  dispatches per CPU class names @c fair_mutex with that class's waiter and reference instead. */
using fair_mutex_t = fair_mutex<preferred_yield_t, preferred_atomic_ref>;

#endif // __cpp_lib_atomic_ref && __cpp_lib_bit_cast

} // namespace forkunion
} // namespace ashvardanian
