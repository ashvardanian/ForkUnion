/**
 *  @file verification/flat_pool/exclusive_polling.pml
 *  @author Ash Vardanian
 *  @date November 25, 2026
 *  @brief A poller holding the first token of a caller-exclusive pool, which the next dispatch's
 *      record completes: @c is_complete by @c dispatched_generation.
 *
 *  The dispatcher hands the first token over with a release and dispatches once more as soon as
 *  the pool admits it. Once that one is recorded, the poller polls the token rule, which reads
 *  complete once the epoch is even or another dispatch is recorded, and then reads every result of
 *  the first dispatch.
 *
 *  - A token that reads complete through the next dispatch's record carries the results of its own.
 *
 *  @budget 12288: five threads take 138M states under rc11, in 14 minutes
 *  @verify pass sc,rc11
 *  @verify pass sc dispatched_order=order_relaxed
 *  @verify fail rc11 dispatched_order=order_relaxed: relaxed, the poller that read the first
 *      dispatch's odd epoch and then the second dispatch's record acquires nothing of the first's
 *      completion, and reads a stale result
 */
#define thread_count 5
#define location_count 10
#define history_depth 11
#define through_c_shim false
#include <flat_pool/protocol.pml>

/** The thread that dispatches, past the pool's three, the poller past it, and the two dispatches'
 *  forks. */
#define dispatcher_thread 3
#define poller_thread 4
#define first_round 1
#define second_round 2

/** A worker of the caller-exclusive pool, thread 0 among them: contributes to every dispatch until
 *  die. */
proctype worker(byte t) { serve(t) }

/** The dispatcher: hands out the first dispatch's token, dispatches once more as soon as the claim
 *  is free, as a submitter that learned of the first call's end from the call does, and lets the
 *  workers go once that one ended. */
proctype dispatcher(byte t) {
    int observed, generation, second_generation;
    bool exchanged;
    dispatch(t, first_round, generation, observed, exchanged);
    assert(generation != 0);
    store(t, token, order_release, generation);
    (newest_value(threads_to_sync) == 0);
    dispatch(t, second_round, second_generation, observed, exchanged);
    assert(second_generation != 0);
    await_completion(t, second_generation, observed);
    signal_die(t, observed)
}

/** A second holder of the first token: @c flat_pool::is_complete polled once the second dispatch
 *  is recorded, then the results. */
proctype poller(byte t) {
    int watched, observed, seen_dispatched;
    bool complete;
    (newest_value(token) != 0 && newest_value(dispatched_generation) != newest_value(token));
    do
    :: load(t, token, order_acquire, watched);
       if :: watched != 0 -> break :: else fi
    od;
    await_token(t, watched, observed, seen_dispatched, complete);
    check_results(t, watched, observed)
}

init { atomic { run worker(0); run worker(1); run worker(2); run dispatcher(dispatcher_thread); run poller(poller_thread) } }
