/**
 *  @file verification/flat_pool/tokenless_join.pml
 *  @author Ash Vardanian
 *  @date November 25, 2026
 *  @brief The C shim's token-less join on a caller-exclusive pool, while thread 0 forks from the
 *      slice of the dispatch it joins, then the next dispatch through the shim.
 *
 *  The dispatcher hands the pool a fork whose slice on thread 0 forks once, which steps the epoch
 *  past the dispatch, and joins it as @c fu_pool_unsafe_join does there: with no token, from the
 *  epoch. Once that join returns and clears the callback slot, the next dispatch must find both the
 *  slot and the countdown free, as UStore's executors assume. With @c thread_zero_joins, thread 0
 *  joins token-less too, from its slice, past its fork.
 *
 *  - A token-less join returns only once the dispatch, thread 0's forks included, ended.
 *  - A token-less join on thread 0 returns at once, and the shim's leaves the slot held.
 *  - The dispatch after it is admitted, and sees every result of the first.
 *
 *  @budget 3072
 *  @verify pass sc,rc11
 *  @verify fail sc,rc11 join_dispatched_generation=false: the join reads the fork's odd epoch as
 *      its token, which reads complete at once, so it clears the slot while thread 0 still holds
 *      its unit, and the next dispatch is refused
 *  @verify pass sc,rc11 thread_zero_joins=1
 *  @verify stuck sc thread_zero_joins=1 join_returns_on_thread_zero=false: thread 0 joins the
 *      dispatch enclosing its own slice, which ends only once that slice does
 *  @verify pass sc,rc11 thread_zero_joins=2
 *  @verify fail sc thread_zero_joins=2 shim_keeps_slot_on_thread_zero=false: the shim's join
 *      returns on thread 0 and then clears the slot while thread 0 still holds its unit, so the
 *      dispatcher's join finds it empty and returns at once, and the next dispatch is refused
 */
#define thread_count 4
#define location_count 10
#define history_depth 13
#define through_c_shim false
#include <flat_pool/protocol.pml>

/** The thread that dispatches, past the pool's three, the fork of its second dispatch, and that of
 *  its first. */
#define dispatcher_thread 3
#define plain_fork 1
#if thread_zero_joins == 0
#define first_value forking_once
#else
#define first_value forking_then_joining
#endif

/** A worker of the caller-exclusive pool, thread 0 among them: contributes to every dispatch until
 *  die, and forks once from its slice of @c forking_once or @c forking_then_joining. */
proctype worker(byte t) { serve(t) }

/** The dispatcher: hands out @c forking_once, or @c forking_then_joining when thread 0 joins too,
 *  through the shim, joins it without a token, then dispatches once more through the shim and lets
 *  the workers go. */
proctype dispatcher(byte t) {
    int observed, generation, second_generation, joined, seen_callback, seen_dispatched;
    bool exchanged, complete;
    c_dispatch(t, first_value, generation, observed, exchanged);
    assert(generation != 0);
    c_join_exclusive(t, joined, seen_callback, observed, seen_dispatched, complete);
    c_dispatch(t, plain_fork, second_generation, observed, exchanged);
    assert(second_generation != 0);
    check_results(t, generation + 2, observed);
    await_token(t, second_generation, observed, seen_dispatched, complete);
    check_results(t, second_generation, observed);
    signal_die(t, observed)
}

init { atomic { run worker(0); run worker(1); run worker(2); run dispatcher(dispatcher_thread) } }
