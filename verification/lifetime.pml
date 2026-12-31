/**
 *  @file verification/lifetime.pml
 *  @author Ash Vardanian
 *  @date December 8, 2026
 *  @brief Spin model of the waits of @c lifetime_t in <tt>include/forkunion/locks.hpp</tt>: a closer
 *      and a claimer park on the word, and a leave wakes them only once the word is closed.
 *
 *  A caller makes one call, a child opens and is freed, and two closers close. Each wait for the
 *  calls to drain spins through capped monitored waits and, once its budget runs out, parks in the
 *  kernel on the word it read; a leave that observes the word closed wakes the kernel's queue after
 *  its subtract. The word is scaled down: three bits of calls, two of children. The GenMC client
 *  <tt>lifetime.cpp</tt> checks the same steps beside the free, which is a repeated close.
 *
 *  - No closer or claimer sleeps through the leave that lets it go.
 *  - Exactly one release, after the admitted call and child wrote their fields.
 *  - No closer returns before the release finished, unless a child is open.
 *
 *  @budget 6144
 *  @verify pass sc,rc11
 *  @verify stuck sc wake_every_closed_leave=false: a leave that wakes only when it empties the
 *      calls never wakes a claimer, which waits to be the last call inside, so a claimer parked
 *      beside a refused call sleeps through that call's undo
 *  @verify stuck sc recheck=false: without the kernel's re-check, a closer that parks after the
 *      leave that drained the calls woke nobody sleeps forever
 *  @verify fail sc repeat_waits=false: a closer that finds the word closed and returns at once
 *      slips in before the first one claimed the release
 */
#define thread_count 4
#define location_count 3
#define history_depth 10
#include <weak_memory.pml>
#include <monitor_wait.pml>

/** The words: the lifetime word, and the fields of the contents the call and the child write. */
#define word 0
#define call_field 1
#define child_field 2

/** Not a word but the kernel's queue of threads parked on @c word: a store to the word wakes a
 *  monitor, while only an explicit @c os_wake_all_on_word wakes a thread in this queue. */
#define kernel_queue location_count

/** The word's fields, scaled down from bits 31, 30, 16 and 0, and the limits of its two
 *  conditional adds. */
#define closed 64
#define released 32
#define child_unit 8
#define children_mask 24
#define calls_mask 7
#define child_limit 31
#define claim_limit 103
#define calls_of(w) ((w) & calls_mask)
#define children_of(w) ((w) & children_mask)
#define closed_of(w) (((w) & closed) != 0)
#define released_of(w) (((w) & released) != 0)

/** How a claim ended: it took the release, found it taken and waited it out, or a child is open. */
#define took 0
#define waited 1
#define children_open 2

/** No word parked on yet: a waiter's last park, before its first. */
#define never_parked 255

/** The knob: every leave that observes the word closed wakes the kernel's queue, the header's
 *  choice, overridden by a <tt>@verify</tt> line. */
#ifndef wake_every_closed_leave
#define wake_every_closed_leave true
#endif

/** The knob: a closer finding the word closed goes on to the claim, the header's choice. */
#ifndef repeat_waits
#define repeat_waits true
#endif

bool call_wrote, child_wrote; // the call and the child wrote their fields
bool freed;                   // the release freed the contents
bool release_finished;        // the releaser is done, before it leaves
byte releases;
byte finished; // roles returned, so the last one checks the tally

/** Thread @p t blocks in the kernel while @c word holds @p observed: @c os_wait_on_word, with no
 *  period, so only an explicit wake or the re-check lets it go. */
inline kernel_wait(t, observed) {
    atomic {
        armed[t] = kernel_queue + 1;
        event[t] = recheck && newest_value(word) != (observed);
        (event[t]);
        armed[t] = 0;
        event[t] = false
    }
}

/** Thread @p t waits until at most @p allowed calls are inside: @c lifetime_t::wait_for_calls_.
 *  Each turn either spins through a capped monitored wait or, the budget spent, parks in the
 *  kernel, at most once per word it reads, since no wait returns spuriously here. */
inline wait_for_calls(t, allowed, seen, parked_on) {
    parked_on = never_parked;
    do
    :: load(t, word, order_acquire, seen);
       if
       :: calls_of(seen) <= (allowed) -> break
       :: else ->
           if
           :: true -> wait_on(t, word, seen, newest_value(word) != seen)
           :: parked_on != seen ->
               parked_on = seen;
               kernel_wait(t, seen)
           fi
       fi
    od
}

/** A call or the claimer goes out with a release subtract, then wakes the kernel's queue if the
 *  word it observed was closed: @c lifetime_t::leave. */
inline leave(t, left) {
    read_modify_write(t, word, order_release, left, left - 1);
    if
    :: closed_of(left) && (wake_every_closed_leave || calls_of(left) == 1) -> wake(kernel_queue)
    :: else
    fi
}

/** Thread @p t takes the release with one relaxed conditional add that counts it as a call, then
 *  waits to be the only call inside; finding it taken, waits for the claimer to finish:
 *  @c lifetime_t::claimed_. */
inline claimed(t, observed, outcome, seen, parked_on) {
    read_modify_write_if(t, word, order_relaxed, observed + released + 1 <= claim_limit, observed,
                         observed + released + 1);
    if
    :: released_of(observed) ->
        wait_for_calls(t, 0, seen, parked_on);
        outcome = waited
    :: !released_of(observed) && children_of(observed) != 0 -> outcome = children_open
    :: else ->
        wait_for_calls(t, 1, seen, parked_on);
        outcome = took
    fi
}

/** Thread @p t reads both fields, frees the contents once, and leaves as the claimer: the caller's
 *  release and @c lifetime_t::settle. */
inline release_and_settle(t, call_seen, child_seen, observed) {
    load(t, call_field, order_relaxed, call_seen);
    load(t, child_field, order_relaxed, child_seen);
    atomic {
        assert(call_seen == call_wrote && child_seen == child_wrote);
        releases++;
        freed = true;
        release_finished = true
    };
    leave(t, observed)
}

/** The last role to return checks that the contents were released exactly once. */
inline finish() {
    atomic {
        finished++;
        if
        :: finished == thread_count -> assert(releases == 1)
        :: else
        fi
    }
}

/** One call: @c lifetime_t::enter, a write to its field if admitted, @c lifetime_t::leave. */
proctype caller(byte t) {
    int observed;
    read_modify_write(t, word, order_relaxed, observed, observed + 1);
    if
    :: closed_of(observed)
    :: else -> atomic { assert(!freed); store(t, call_field, order_relaxed, 1); call_wrote = true }
    fi;
    leave(t, observed);
    finish()
}

/** One child: @c lifetime_t::enter_child, a write to its field, @c lifetime_t::leave_child, and the
 *  release if it was the last child of a closed handle and claimed it. */
proctype child(byte t) {
    int observed, seen, call_seen, child_seen;
    byte outcome, parked_on;
    read_modify_write_if(t, word, order_relaxed, observed + child_unit <= child_limit, observed,
                         observed + child_unit);
    if
    :: observed + child_unit <= child_limit ->
        atomic { assert(!freed); store(t, child_field, order_relaxed, 1); child_wrote = true };
        read_modify_write(t, word, order_release, observed, observed - child_unit);
        if
        :: closed_of(observed) && children_of(observed) == child_unit ->
            claimed(t, observed, outcome, seen, parked_on);
            if
            :: outcome == took -> release_and_settle(t, call_seen, child_seen, observed)
            :: else
            fi
        :: else
        fi
    :: else
    fi;
    finish()
}

/** A closer: @c lifetime_t::close, and the release if it claimed it; a close that finds the
 *  release taken returns after it finished. */
proctype closer(byte t) {
    int observed, seen, call_seen, child_seen;
    byte outcome, parked_on;
    read_modify_write(t, word, order_relaxed, observed, observed | closed);
    if
    :: !repeat_waits && closed_of(observed) -> assert(release_finished || children_of(newest_value(word)) != 0)
    :: else ->
        wait_for_calls(t, 0, seen, parked_on);
        claimed(t, observed, outcome, seen, parked_on);
        if
        :: outcome == took -> release_and_settle(t, call_seen, child_seen, observed)
        :: outcome == waited -> assert(release_finished)
        :: else
        fi
    fi;
    finish()
}

init { atomic { run caller(0); run child(1); run closer(2); run closer(3) } }
