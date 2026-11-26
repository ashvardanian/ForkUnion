/**
 *  @file verification/fair_mutex.pml
 *  @author Ash Vardanian
 *  @date November 26, 2026
 *  @brief Spin model of @c fair_mutex in <tt>include/forkunion/locks.hpp</tt>: its tickets, the
 *      served ticket and the parked waiters, under @c lock, @c try_lock and @c unlock.
 *
 *  @c lock draws a ticket and waits until the served ticket reaches it, through capped monitored
 *  waits and, once its budget runs out, a kernel wait it counts itself into; @c try_lock draws one
 *  only where it would be served at once; @c unlock serves the next ticket with a release, then
 *  reads the parked count and wakes the kernel's queue when it is not zero. Two threads lock and a
 *  third tries once, each holder reading and bumping a tally of the holders before it.
 *
 *  - One holder at a time, and holders enter in ticket order, so no ticket bypasses an earlier one.
 *  - Each holder reads every earlier holder's increment.
 *  - No waiter sleeps through the unlock that serves it.
 *
 *  @verify pass sc,rc11
 *  @verify fail rc11 serving_order=order_relaxed: relaxed, a waiter served its ticket reads the
 *      tally from before the last holder's increment
 *  @verify fail rc11 try_order=order_relaxed: relaxed, the try that takes the free mutex reads the
 *      tally from before the last holder's increment
 *  @verify fail rc11 unlock_order=order_relaxed: relaxed, the next holder reads the tally from
 *      before the last holder's increment
 *  @verify pass sc parked_read_modify_write=false: one copy of every word, so the load after the
 *      serving store reads the count of any waiter whose kernel re-check missed that store
 *  @verify stuck rc11 parked_read_modify_write=false: a load of the parked count still reads zero
 *      after a waiter counted itself and re-checked the served ticket before the store, so that
 *      waiter sleeps through its turn
 *  @verify stuck sc recheck=false: without the kernel's re-check, a waiter that counted itself
 *      after the wake sleeps through it
 */
#define thread_count 3
#define location_count 4
#define history_depth 12
#include <weak_memory.pml>
#include <monitor_wait.pml>

/** The words: the next ticket to draw, the ticket served, the parked waiters, and the tally its
 *  holders add to. */
#define next 0
#define serving 1
#define parked 2
#define tally 3

/** Not a word but the kernel's queue of threads blocked on @c serving: a store to the word wakes a
 *  monitor, while only an explicit @c os_wake_all_on_word wakes a thread in this queue. */
#define kernel_queue location_count

/** No served ticket yet: a waiter's last park, before its first. */
#define never_parked 255

/** The knobs: the header's choices, each overridden by a <tt>@verify</tt> line. */
#ifndef serving_order
#define serving_order order_acquire
#endif
#ifndef try_order
#define try_order order_acquire
#endif
#ifndef unlock_order
#define unlock_order order_release
#endif
#ifndef parked_read_modify_write
#define parked_read_modify_write true
#endif

byte holders; // threads between a lock and its unlock
byte entries; // holders so far, the ticket the next one must hold

/** Thread @p t blocks in the kernel while @c serving holds @p observed: @c os_wait_on_word, with no
 *  period, so only an explicit wake or the re-check lets it go. */
inline kernel_wait(t, observed) {
    atomic {
        armed[t] = kernel_queue + 1;
        event[t] = recheck && newest_value(serving) != (observed);
        (event[t]);
        armed[t] = 0;
        event[t] = false
    }
}

/** Draws @p mine and waits until it is served: @c fair_mutex::lock. Each turn either spins through
 *  a capped monitored wait or, the budget spent, parks in the kernel, at most once per served
 *  ticket it reads, since no wait returns spuriously here. */
inline lock(t, mine, seen, parked_on, counted) {
    read_modify_write(t, next, order_relaxed, mine, mine + 1);
    parked_on = never_parked;
    do
    :: load(t, serving, serving_order, seen);
       if
       :: seen == mine -> break
       :: else ->
           if
           :: true -> wait_on(t, serving, seen, newest_value(serving) != seen)
           :: parked_on != seen ->
               parked_on = seen;
               read_modify_write(t, parked, order_acquire, counted, counted + 1);
               kernel_wait(t, seen);
               read_modify_write(t, parked, order_relaxed, counted, counted - 1)
           fi
       fi
    od
}

/** Draws a ticket only where it is the one served: @c fair_mutex::try_lock, over the caller's
 *  @p free and @p took. */
inline try_lock(t, free, took) {
    load(t, serving, try_order, free);
    compare_exchange(t, next, order_relaxed, free, free + 1, took)
}

/** Serves the next ticket, then wakes the kernel's queue if anyone is counted in it:
 *  @c fair_mutex::unlock. */
inline unlock(t, held, counted) {
    load(t, serving, order_relaxed, held);
    atomic { store(t, serving, unlock_order, held + 1); wake(serving) };
    if
    :: parked_read_modify_write -> read_modify_write(t, parked, order_release, counted, counted)
    :: else -> load(t, parked, order_relaxed, counted)
    fi;
    if
    :: counted != 0 -> wake(kernel_queue)
    :: else
    fi
}

/** The holder of ticket @p mine enters in its turn, alone, and reads every earlier holder's
 *  increment of the tally. */
inline enter(t, mine, seen_tally) {
    atomic { holders++; assert(holders == 1 && entries == mine); entries++ };
    load(t, tally, order_relaxed, seen_tally);
    assert(seen_tally == mine);
    store(t, tally, order_relaxed, seen_tally + 1);
    holders--
}

/** A thread that takes the lock, adds one, and lets it go. */
proctype locker(byte t) {
    int mine, seen, parked_on, counted, seen_tally;
    lock(t, mine, seen, parked_on, counted);
    enter(t, mine, seen_tally);
    unlock(t, seen, counted)
}

/** A thread that tries the lock once, and adds one only if it got it. */
proctype trier(byte t) {
    int free, counted, seen_tally;
    byte took;
    try_lock(t, free, took);
    if
    :: took ->
        enter(t, free, seen_tally);
        unlock(t, free, counted)
    :: else
    fi
}

init { atomic { run locker(0); run locker(1); run trier(2) } }
