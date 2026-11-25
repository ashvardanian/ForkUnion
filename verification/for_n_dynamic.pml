/**
 *  @file verification/for_n_dynamic.pml
 *  @author Ash Vardanian
 *  @date September 11, 2026
 *  @brief Spin model of @c invoke_for_n_dynamic from `include/forkunion/types.hpp`.
 *
 *  Behind @c flat_pool::for_n_dynamic in `flat.hpp`: one private cursor per thread, rewound by the
 *  caller once its claim admitted the dispatch. Each thread runs one static prong from the trailing
 *  tasks, drains its own slice with relaxed adds, then walks its neighbours' slices in a coprime
 *  order and drains them too, one task per claim. A dispatcher and three workers on a
 *  caller-exclusive pool, over @c tasks tasks, four by default.
 *
 *  - Every worker reads the ends the dispatch published, and every task runs exactly once.
 *  - The result the join reads is the task count.
 *  - No cursor passes <tt>max(tasks, threads)</tt>, the bound @c invoke_for_n_dynamic documents.
 *  - A prong that calls @c for_n_dynamic on its own pool is refused.
 *  - A task of thread 0 that calls it re-arms the pool its slice holds, and the walk it returns to
 *    reads the nested call's drained cursors and runs no task twice.
 *
 *  @verify pass sc,rc11
 *  @verify pass rc11 tasks=3: the regime with no dynamic task, where every slice is empty and only
 *      the prongs run
 *  @verify pass sc,rc11 tasks=2: fewer tasks than threads, where the third thread has no prong
 *  @verify fail rc11 dispatch_order=order_relaxed: relaxed, a worker reads a slice's end from
 *      before the dispatch, which skips its tasks
 *  @verify fail rc11 completion_order=order_relaxed: relaxed, it reads the result after the wait
 *      and sees a stale sum
 *  @verify fail sc claim_guard=false: without the check, it runs the task the claim returns, and
 *      the cursor runs into the next slice and past the bound
 *  @verify pass sc probe=false: without the probe, the walk still visits each slice once, which
 *      bounds the overshoot on its own
 *  @verify pass sc visits=2: walking every slice twice, the probe still skips a drained slice,
 *      which bounds the overshoot on its own
 *  @verify fail sc probe=false visits=2: without both, every visit adds past the end, and a cursor
 *      passes <tt>max(tasks, threads)</tt>
 *  @verify pass sc nested=true: a nested @c for_n_dynamic is refused, and the pool rewinds the
 *      cursors only once its claim admitted a dispatch, so the refused call writes nothing
 *  @verify fail sc nested=true rewind_after_claim=false: the refused nested call rewinds the
 *      cursors under the live dispatch, and the tasks behind them run twice
 *  @verify pass sc thread_zero_nests=true
 */
#define thread_count 4
#define location_count 9
#ifdef thread_zero_nests // ? Set only by its `@verify` line, whose second dispatch writes every word again
#define history_depth 12
#else
#define history_depth 6
#endif
#include <weak_memory.pml>
#include <monitor_wait.pml>

/** The workers beside the caller, and the generation the one dispatch runs. */
#define threads 3
#define generation 1

/** The words, by the member each stands for: the pool's clock and countdown, each thread's cursor
 *  and end, and the result. */
#define epoch 0
#define threads_to_sync 1
#define next(slice) (2 + (slice))
#define end(slice) (5 + (slice))
#define result 8

/** The knobs: the header's choices and the tasks, each overridden by a `@verify` line. */
#ifndef tasks
#define tasks 4
#endif
#ifndef dispatch_order
#define dispatch_order order_release
#endif
#ifndef completion_order
#define completion_order order_acquire
#endif
#ifndef claim_guard
#define claim_guard true
#endif
#ifndef probe
#define probe true
#endif
#ifndef visits
#define visits 1
#endif
#ifndef nested
#define nested false
#endif
#ifndef rewind_after_claim
#define rewind_after_claim true
#endif
#ifndef thread_zero_nests
#define thread_zero_nests false
#endif

/** The dynamic tasks ahead of the trailing prongs, their split as @c indexed_split makes it, and
 *  the bound no cursor passes, spelled with comparisons as factors, since Spin parses no
 *  conditional nested in another. */
#define dynamic_tasks ((tasks - threads) * (tasks > threads))
#define slice_larger(slice) ((slice) < dynamic_tasks % threads)
#define slice_first(slice) \
    ((dynamic_tasks / threads) * (slice) + (slice) * slice_larger(slice) + (dynamic_tasks % threads) * !slice_larger(slice))
#define slice_end(slice) (slice_first(slice) + dynamic_tasks / threads + slice_larger(slice))
#define bound (tasks * (tasks > threads) + threads * (tasks <= threads))

byte ran[2 * tasks]; // each task's runs, by the dispatch that ran it: 0 the outer, 1 the nested
bool nested_ran;     // thread 0 published a nested dispatch

/** One task of dispatch @p round: its effect on the shared result through @p sum, and the ghost
 *  that counts its runs. */
inline perform(t, round, task, sum) {
    ran[(round) * tasks + task]++;
    read_modify_write(t, result, order_relaxed, sum, sum + 1)
}

/** The relaxed probe, then one task of dispatch @p round per relaxed add until the claim is past
 *  the end, as @c drain_claim in <tt>types.hpp</tt> does, over the caller's scratch. */
inline drain(t, round, slice, cursor, slice_last, sum) {
    load(t, next(slice), order_relaxed, cursor);
    load(t, end(slice), order_relaxed, slice_last);
    assert(slice_last == slice_end(slice));
    if
    :: probe && cursor >= slice_last
    :: else ->
        do
        :: read_modify_write(t, next(slice), order_relaxed, cursor, cursor + 1);
           assert(cursor + 1 <= bound);
           if :: claim_guard && cursor >= slice_last -> break :: else fi;
           if :: cursor >= tasks -> break :: else fi;
           perform(t, round, cursor, sum)
        od
    fi
}

/** Each end and each cursor relaxed, as @c invoke_for_n_dynamic::rewind in `types.hpp` does. */
inline rewind(t) {
    store(t, end(0), order_relaxed, slice_end(0));
    store(t, next(0), order_relaxed, slice_first(0));
    store(t, end(1), order_relaxed, slice_end(1));
    store(t, next(1), order_relaxed, slice_first(1));
    store(t, end(2), order_relaxed, slice_end(2));
    store(t, next(2), order_relaxed, slice_first(2))
}

/** The caller: claims, rewinds the slices, dispatches, joins, and checks every task ran once. */
proctype dispatcher(byte t) {
    byte task;
    int observed, seen, summed_before;
    bool claimed;
    if :: !rewind_after_claim -> rewind(t) :: else fi;
    // The claim from zero, the rewind and the epoch step of `flat_pool::unsafe_for_threads`
    compare_exchange(t, threads_to_sync, order_acquire, observed, threads, claimed);
    assert(claimed);
    if :: rewind_after_claim -> rewind(t) :: else fi;
    atomic { store(t, epoch, dispatch_order, generation); wake(epoch) };
    // The wait for the completion step, an even epoch past any nested one, then the results:
    // `flat_pool::unsafe_join` in `flat.hpp`
    do
    :: load(t, epoch, completion_order, seen);
       if :: (seen % 2) == 0 -> break :: else -> wait_on(t, epoch, seen, false) fi
    od;
    load(t, result, order_relaxed, summed_before);
    assert(summed_before == tasks * (1 + nested_ran));
    for (task : 0 .. tasks - 1) { assert(ran[task] == 1 && ran[tasks + task] == nested_ran) }
}

/** One slice of the nested dispatch: the prong, then every slice once. */
inline nested_slice(t, cursor, slice_last, sum) {
    if :: dynamic_tasks + t - 1 < tasks -> perform(t, 1, dynamic_tasks + t - 1, sum) :: else fi;
    drain(t, 1, (t - 1) % threads, cursor, slice_last, sum);
    drain(t, 1, t % threads, cursor, slice_last, sum);
    drain(t, 1, (t + 1) % threads, cursor, slice_last, sum)
}

/** Thread 0 waits, over its @p observed, until only its own unit remains in the countdown:
 *  @c flat_pool::wait_for_other_slices_ in <tt>flat.hpp</tt>. */
inline await_other_slices(t, observed) {
    do
    :: load(t, threads_to_sync, order_acquire, observed);
       if :: observed == 1 -> break :: else -> wait_on(t, threads_to_sync, observed, false) fi
    od
}

/** Thread 0 claims a task of its own slice, whose call to @c for_n_dynamic re-arms the pool its
 *  slice holds: the other slices waited out, the rewind, the countdown, the epoch two past, its own
 *  nested slice in place and the wait again, as @c flat_pool::fork_from_thread_zero_ in <tt>flat.hpp</tt>
 *  runs them. Back in its claim loop, the next add reads the end the nested call left. */
inline nest_from_thread_zero(t, cursor, slice_last, sum, observed) {
    load(t, next(0), order_relaxed, cursor);
    if
    :: cursor < slice_end(0) ->
        read_modify_write(t, next(0), order_relaxed, cursor, cursor + 1);
        if
        :: cursor < slice_end(0) ->
            perform(t, 0, cursor, sum);
            await_other_slices(t, observed);
            rewind(t);
            store(t, threads_to_sync, order_relaxed, threads);
            atomic { store(t, epoch, dispatch_order, generation + 2); nested_ran = true; wake(epoch) };
            nested_slice(t, cursor, slice_last, sum);
            await_other_slices(t, observed);
            read_modify_write(t, next(0), order_relaxed, cursor, cursor + 1);
            load(t, end(0), order_relaxed, slice_last);
            assert(cursor >= slice_last)
        :: else
        fi
    :: else
    fi
}

/** A worker on slice `t - 1`: acquires the dispatch, runs its prong, drains every slice, and counts
 *  down. */
proctype worker(byte t) {
    byte visit;
    int seen_epoch, cursor, slice_last, sum, before, observed;
    bool claimed;
    // The worker loop's acquire of the dispatch: `flat_pool::worker_loop_` in `flat.hpp`
    do
    :: load(t, epoch, order_acquire, seen_epoch);
       if :: seen_epoch == generation -> break :: else -> wait_on(t, epoch, seen_epoch, false) fi
    od;
    // The static prong, then the slices in coprime order, its own first:
    // `invoke_for_n_dynamic::operator()` in `types.hpp`
    if :: dynamic_tasks + t - 1 < tasks -> perform(t, 0, dynamic_tasks + t - 1, sum) :: else fi;
    // A nested prong dispatches on its own pool and is refused at the claim, but thread 0's nests
    if
    :: nested && t == 2 ->
        if :: !rewind_after_claim -> rewind(t) :: else fi;
        observed = 0;
        compare_exchange(t, threads_to_sync, order_acquire, observed, threads, claimed);
        assert(!claimed)
    :: thread_zero_nests && t == 1 -> nest_from_thread_zero(t, cursor, slice_last, sum, observed)
    :: else
    fi;
    for (visit : 1 .. visits) {
        drain(t, 0, (t - 1) % threads, cursor, slice_last, sum);
        drain(t, 0, t % threads, cursor, slice_last, sum);
        drain(t, 0, (t + 1) % threads, cursor, slice_last, sum)
    };
    // The countdown with `acq_rel`, and the completion step by the last contributor from the
    // current epoch: `flat_pool::worker_loop_` in `flat.hpp`
    atomic { read_modify_write(t, threads_to_sync, order_acq_rel, before, before - 1); wake(threads_to_sync) };
    if
    :: before == 1 ->
        load(t, epoch, order_relaxed, observed);
        atomic { store(t, epoch, order_release, observed + 1); wake(epoch) }
    :: else
    fi;
    // The other workers pick up a nested dispatch of thread 0's, never counting its unit down
    if
    :: thread_zero_nests && t != 1 ->
        do
        :: load(t, epoch, order_acquire, seen_epoch);
           if :: seen_epoch != generation -> break :: else -> wait_on(t, epoch, seen_epoch, false) fi
        od;
        if
        :: seen_epoch == generation + 2 ->
            nested_slice(t, cursor, slice_last, sum);
            atomic { read_modify_write(t, threads_to_sync, order_acq_rel, before, before - 1); wake(threads_to_sync) };
            assert(before > 1)
        :: else
        fi
    :: else
    fi
}

init { atomic { run dispatcher(0); run worker(1); run worker(2); run worker(3) } }
