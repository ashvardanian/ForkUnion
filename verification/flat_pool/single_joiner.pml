/**
 *  @file verification/flat_pool/single_joiner.pml
 *  @author Ash Vardanian
 *  @date November 25, 2026
 *  @brief Token-less joins of a caller-exclusive pool through the C shim, by one thread or by two,
 *      racing the next dispatch through the shim.
 *
 *  The dispatcher hands the pool a dispatch through the shim, joins it as @c fu_pool_unsafe_join
 *  does there, waiting for whatever dispatch runs and then clearing the slot, and dispatches once
 *  more. With @c joiners at two, a second thread joins the same dispatch the same way, as the
 *  header forbids: each split dispatch has exactly one joiner.
 *
 *  - Every contributor reads the callback its dispatch went out as, never an empty slot.
 *
 *  @budget 2048
 *  @verify pass sc,rc11
 *  @verify fail sc,rc11 joiners=2: the second joiner clears the slot after the first one's next
 *      dispatch claimed it, and a contributor of that dispatch reads an empty slot
 */
#ifndef joiners
#define joiners 1
#endif
#define thread_count (3 + joiners)
#define location_count 10
#define history_depth 11
#define through_c_shim true
#include <flat_pool/protocol.pml>

/** The thread that dispatches, past the pool's three, the second joiner past it, and the two
 *  dispatches' forks. */
#define dispatcher_thread 3
#define joiner_thread 4
#define first_round 1
#define second_round 2

/** A worker of the caller-exclusive pool, thread 0 among them: contributes to every dispatch until
 *  die. */
proctype worker(byte t) { serve(t) }

/** The dispatcher: a dispatch through the shim, joined without a token, then one more, and the
 *  workers let go once it ended. */
proctype dispatcher(byte t) {
    int observed, generation, second_generation, joined, seen_callback, seen_dispatched;
    bool exchanged, complete;
    c_dispatch(t, first_round, generation, observed, exchanged);
    assert(generation != 0);
    c_join_exclusive(t, joined, seen_callback, observed, seen_dispatched, complete);
    c_dispatch(t, second_round, second_generation, observed, exchanged);
    assert(second_generation != 0);
    await_completion(t, second_generation, observed);
    signal_die(t, observed)
}

/** A second joiner of the first dispatch, once it is published. */
proctype joiner(byte t) {
    int observed, joined, seen_callback, seen_dispatched;
    bool complete;
    (newest_value(epoch) != 0);
    c_join_exclusive(t, joined, seen_callback, observed, seen_dispatched, complete)
}

init {
    atomic {
        run worker(0);
        run worker(1);
        run worker(2);
        run dispatcher(dispatcher_thread);
        if :: joiners == 2 -> run joiner(joiner_thread) :: else fi
    }
}
