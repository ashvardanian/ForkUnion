/**
 *  @file verification/colocated_pool.pml
 *  @author Ash Vardanian
 *  @date September 11, 2026
 *  @brief Spin model of @c colocated_pool from <tt>include/forkunion/distributed.hpp</tt>: its spawn,
 *      the startup wait before a worker finds its handle, and the IDs a nap demotes by.
 *
 *  The spawn arms the count with its workers, stores nap with a release, starts the workers, writes
 *  their handles, stores grind with a release, and waits for the count to reach zero. A fresh
 *  worker waits out the nap, finds its handle, publishes its ID, counts down, and then runs the
 *  worker loop, which @c colocated_pool shares with @c flat_pool. The dispatcher may nap or sleep
 *  between dispatches, joins every generation, and terminates.
 *
 *  - Every worker leaves its startup wait and reads the handles the spawn wrote.
 *  - No worker waits out a sleep in its startup wait, where it would spin instead of blocking.
 *  - A nap reads every worker's ID, so it demotes them all.
 *
 *  @budget 4096
 *  @verify pass sc,rc11
 *  @verify fail sc spawn_waits=false: the spawn returns while a worker is still in its startup
 *      wait, so a sleep leaves it spinning there, and a nap reads no ID to demote it by
 *  @verify fail rc11 nap_at_spawn=false: without the nap, a fresh worker leaves its startup wait
 *      at once and reads no handle
 *  @verify pass rc11 wake_order=order_relaxed: no worker is in its startup wait once the spawn
 *      returns, so the store back to grind carries no handle
 *  @verify stuck sc recheck=false: without it, a write that lands between a waiter's load and its
 *      arming wakes nobody, and the uncapped waiter waits forever
 */
#define thread_count 3
#define location_count 11
#define history_depth 13
#define through_c_shim false
#include <flat_pool/protocol.pml>

/** The handles the spawn writes, past the words of the flat pool. */
#define handles 10

/** The IDs the workers publish, each read by a nap after the release that counts its worker down
 *  and the acquire that sees the count reach zero, so a ghost stands for the word. */
bool published[thread_count];

/** The knobs: the header's choices, each overridden by a <tt>@verify</tt> line. */
#ifndef nap_at_spawn
#define nap_at_spawn true
#endif
#ifndef spawn_waits
#define spawn_waits true
#endif

/** The count, nap, the workers, their handles, grind with a release, then the wait for the count:
 *  @c colocated_pool::spawn_ in <tt>distributed.hpp</tt>, over the caller's @p observed. */
inline spawn_colocated(t, observed) {
    if
    :: spawn_waits -> store(t, threads_to_sync, order_relaxed, 2)
    :: else
    fi;
    if
    :: nap_at_spawn -> atomic { store(t, mood, order_release, nap); wake(mood) }
    :: else
    fi;
    store(t, spawned, order_release, 1);
    run worker(1);
    run worker(2);
    store(t, handles, order_relaxed, 1);
    atomic { store(t, mood, order_release, grind); wake(mood) };
    if
    :: spawn_waits ->
        do
        :: load(t, threads_to_sync, order_acquire, observed);
           if
           :: observed == 0 -> break
           :: else -> wait_on(t, threads_to_sync, observed, false)
           fi
        od
    :: else
    fi
}

/** Parks the workers, then reads every worker's ID to demote it by: @c colocated_pool::nap in
 *  <tt>distributed.hpp</tt>, over the caller's @p observed. */
inline nap_colocated(t, observed) {
    nap_workers(t, observed);
    assert(published[1] && published[2])
}

/** A worker acquires the spawn, waits out the nap, finds its handle, publishes its ID, counts down,
 *  and runs the worker loop: @c colocated_pool::worker_loop_body_ in <tt>distributed.hpp</tt>. */
proctype worker(byte t) {
    int startup_mood, seen_handles, remaining;
    start(t);
    do
    :: load(t, mood, order_acquire, startup_mood);
       if
       :: startup_mood == grind || startup_mood == die -> break
       :: else ->
           assert(startup_mood == nap);
           wait_on(t, mood, startup_mood, false)
       fi
    od;
    if
    :: startup_mood == grind ->
        load(t, handles, order_relaxed, seen_handles);
        assert(seen_handles == 1);
        published[t] = true;
        if
        :: spawn_waits ->
            atomic {
                read_modify_write(t, threads_to_sync, order_release, remaining, remaining - 1);
                wake(threads_to_sync)
            }
        :: else
        fi
    :: else
    fi;
    serve(t)
}

/** The caller: spawns, may nap or sleep before each dispatch, joins every generation, and
 *  terminates. */
proctype dispatcher(byte t) {
    int round, observed, generation, seen_epoch, before, seen_fork, seen_callback;
    bool exchanged;
    spawn_colocated(t, observed);
    for (round : 1 .. generations) {
        // Park, between the tasks and from the thread running them: `colocated_pool::nap`, `sleep`
        if
        :: nap_colocated(t, observed)
        :: sleep_workers(t)
        :: nap_colocated(t, observed); sleep_workers(t)
        :: sleep_workers(t); nap_colocated(t, observed)
        :: skip
        fi;
        dispatch(t, round, generation, observed, exchanged);
        join(t, generation, seen_epoch, seen_fork, seen_callback, before, observed);
        check_results(t, generation, observed)
    };
    terminate(t, observed)
}

init { atomic { run dispatcher(caller) } }
