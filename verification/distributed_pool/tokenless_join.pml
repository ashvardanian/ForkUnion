/**
 *  @file verification/distributed_pool/tokenless_join.pml
 *  @author Ash Vardanian
 *  @date November 25, 2026
 *  @brief The token-less join of a caller-exclusive pool of two colocations, while thread 0 forks
 *      from the slice of the dispatch it joins, then the next dispatch.
 *
 *  The dispatcher hands the pool a dispatch whose slice on thread 0 forks, which steps both epochs
 *  past it, and joins it as @c distributed_pool::unsafe_join does without a token: each colocation
 *  in turn, the first one first, from its recorded generation. Once that join returns, the next
 *  dispatch must find both countdowns free.
 *
 *  - A token-less join returns only once the dispatch, thread 0's forks and the hold included,
 *    ended on every colocation.
 *  - The dispatch after it is admitted, and sees every result of the first.
 *
 *  @verify pass sc,rc11
 *  @verify fail sc,rc11 join_dispatched_generation=false: the join reads a fork's odd epoch as its
 *      token, which reads complete at once, so it returns while thread 0 still holds its unit, and
 *      the next dispatch is refused
 */
#define thread_count 4
#define location_count 9
#define history_depth 13
#define remote_lags false
#include <distributed_pool/protocol.pml>

/** The thread that dispatches, past the pool's three. */
#define dispatcher_thread 3

/** A worker on its own colocation, thread 0 among them, until the dispatcher terminates. */
proctype worker(byte t; byte colocation) { serve(t, colocation) }

/** The dispatcher: a dispatch whose slice on thread 0 forks, joined without a token, then a plain
 *  dispatch polled by its token, and the workers let go. */
proctype dispatcher(byte t) {
    int observed, generation, remote_generation, second_generation, joined, seen_dispatched;
    byte published;
    bool claimed, complete;
    fork_next = true;
    dispatch(t, generation, remote_generation, observed, claimed, published);
    assert(generation != 0);
    join_running(t, 0, joined, observed, seen_dispatched, complete);
    join_running(t, 1, joined, observed, seen_dispatched, complete);
    dispatch(t, second_generation, remote_generation, observed, claimed, published);
    assert(second_generation != 0);
    check_results(t, generation + 6, observed);
    await_token(t, 0, second_generation, observed, seen_dispatched, complete);
    await_token(t, 1, second_generation, observed, seen_dispatched, complete);
    check_results(t, second_generation, observed);
    signal_die(t, observed)
}

init { atomic { run worker(0, 0); run worker(1, 0); run worker(2, 1); run dispatcher(dispatcher_thread) } }
