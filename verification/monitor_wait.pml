/**
 *  @file verification/monitor_wait.pml
 *  @author Ash Vardanian
 *  @date October 10, 2026
 *  @brief A wait that blocks until a write wakes it, so a lost wake-up leaves its waiter blocked
 *      forever and the search reports an invalid end state.
 *
 *  A waiting loop loads its word and leaves once the word moved; otherwise it calls @c wait_on with
 *  the value it read. The wait arms the thread on the word, re-checks the newest write when
 *  @c recheck holds, and then blocks until a write wakes it or its cap lets it go. A write wakes
 *  every thread armed on its word only where the model calls @c wake after it, in the same step.
 *  Include after <tt>weak_memory.pml</tt>, whose @c thread_count, @c newest_value and @c wrote_released
 *  this file uses.
 *
 *  - Without the re-check, a write that lands between the caller's load and the arming wakes
 *    nobody.
 *  - A monitor that wakes on releasing writes alone, under @c wake_on_release_only, leaves a waiter
 *    that a relaxed write would wake blocked.
 *  - A re-check of fewer bits than the word holds misses a write that moves only the others.
 *  - A capped wait also returns once its cap condition holds.
 *  - No wait ever returns spuriously, so a protocol that relies on a spurious wake-up
 *    shows as blocked.
 */

/** The knob: the waiter's re-check after arming, which every monitored waiter and every futex
 *  makes; overridden by a `@verify` line. */
#ifndef recheck
#define recheck true
#endif

/** The knob: the bits of the word the re-check compares, every one by default; a waiter that arms a
 *  word wider than its load compares the low ones alone. */
#ifndef recheck_mask
#define recheck_mask -1
#endif

/** The knob: whether only a releasing write wakes a monitor; a location past the words, as a
 *  kernel's queue, still wakes on its notify alone. */
#ifndef wake_on_release_only
#define wake_on_release_only false
#endif

byte armed[thread_count]; // one past the location the thread's wait is armed on, or zero
bool event[thread_count]; // a write to the armed location woke the thread since it armed
hidden byte woken;        // scratch for the wake loop

/** Wakes every thread whose wait is armed on location @p l: a store to a monitored line, or the
 *  notify after a futex-style write, in the step of that write. */
inline wake(l) {
    atomic {
        for (woken : 0 .. thread_count - 1) {
            if
            :: armed[woken] == (l) + 1 && ((l) >= location_count || !wake_on_release_only || wrote_released) ->
                event[woken] = true
            :: else
            fi
        };
        wrote_released = false
    }
}

/** Thread @p t waits on location @p l, which its loop read as @p observed: arms, re-checks the
 *  newest write if @c recheck, and blocks until a @c wake or until @p capped holds. One step when
 *  it does not block; when it does, others run while it waits, armed. The re-check reads the
 *  newest write rather than any write in the thread's view: arming takes the line, so the load
 *  after it is as new as the arming. */
inline wait_on(t, l, observed, capped) {
    atomic {
        armed[t] = (l) + 1;
        event[t] = recheck && (newest_value(l) & (recheck_mask)) != ((observed) & (recheck_mask));
        (event[t] || (capped));
        armed[t] = 0;
        event[t] = false
    }
}
