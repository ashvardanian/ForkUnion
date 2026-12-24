# Contributing to ForkUnion

The [Testing & Benchmarking](https://github.com/ashvardanian/ForkUnion/blob/main/README.md#testing--benchmarking) section of the README lists the commands CI runs for C, C++, Rust, Zig and Mojo.
Configuring the CMake build points `core.hooksPath` at `.githooks`, which arms the hooks below.
`FORKUNION_BUILD_LIBRARIES` names the libraries: `forkunion_static` and `forkunion_shared` are always declared; on, the default for a top-level build, it builds them by default and installs them, and off, it builds them only for a target that links them.

## Bugs First

The most useful contributions, in order:

- __A reproducible bug report:__ the smallest input that fails, the exact version and build, the hardware, and what you expected.
- __A bug fix__ with the test that catches it.
- __A feature request__ that describes the problem you face.

Features, refactors and "improvements" come last, and only after we agree on a design in an issue.
ForkUnion keeps one design language across its C++ core, C interface and bindings, and code written before that conversation rarely fits it.

## Test Suites

### Principles

Every language binding has one suite: `test/main.cpp` for the header, `test/main.c` for the `fu_*` C ABI, the `mod tests` blocks under `rust/forkunion/`, `test/main.mojo` for the Mojo binding, and `zig/` for Zig.
A behaviour that several bindings check carries one stem in all of them: the Rust test name, `test_<stem>` in C, C++ and Mojo.
Tests reach the library through its public surface; the one exception is listed under [Private Surface Waivers](#private-surface-waivers).
Tests never read a library's internal layouts, and each family's oracle is the `<verb>_reference` beside it, never a serial kernel or a helper named `_oracle`, `_naive` or `_golden`.
Checks never compile out: the C++ and C suites check with `expect_*`, never `assert`, and both open with `#undef NDEBUG // ! A test's oracle must stay live in every build`.
The benchmarks never include `test/`, and neither tree uses a test or benchmark framework.
The harness owns stdout; a case writes its diagnostics to stderr.
Settings are read once at start, and a value that does not parse prints one line and exits with 1.
Skips are honest: a case that cannot run says why, and a run whose filter selects nothing fails.

The C++ suite has one mutable global, `test_run`, the run in progress.
Checks fire on worker threads and inside helpers as well as in a case's own body, so the run counts failed checks in one place and `run_test_case` diffs that count around each case.
After a crash, `p test_run` in a core dump names the case in progress and the last failed check, and the crash handler prints the case too.

### Running

Configure, build and test the `debug` preset, then run each binding suite from the repository root:

```bash
cmake --preset debug                    # with the tests and benchmarks
cmake --build --preset debug
ctest --preset debug                    # or `ctest --test-dir build_debug --output-on-failure`
cargo test                              # Rust, as CI runs it; add `--features place-memory-on-domain` or
                                        # `--no-default-features --features portable,std` for the other feature sets
pixi run test                           # Mojo
zig build test --summary all            # Zig
```

The C++ suite builds as `forkunion_test` and the C suite as `forkunion_test_c11`, plus a GCC nested-functions or Clang blocks variant where the compiler offers one.
The WebAssembly presets build through `cmake/toolchain-wasm*.cmake`, each opening with the commands that set up its SDK and runner.
Every case has a label that names the code under test, spelled as the code spells it:

- a case over a runtime or template choice reads as a call with that choice, as `test_for_n_visits_each_task_once_and_again<make_distributed_pool_t>`;
- C labels are the test function plus the capability mask the battery ran it under, as `test_spawn_rejects_zero_threads(fu_capability_arm64_yield_k | fu_capability_os_threads_k)`;
- the epoch-wrap stress cases carry their arguments, as `test_mixed_dispatch_survives_epoch_wraps<fu8_t>(7, max_stress_threads, 1)`, and scale their cycles by `FORKUNION_SCALE`, never below one wrap, which the emulated presets set to `0.01`.

The filter is a regular expression:

```bash
FORKUNION_FILTER='<make_distributed_pool_t>$' build_debug/forkunion_test # every case on the distributed pool
FORKUNION_FILTER='^test_for_n_dynamic' build_debug/forkunion_test        # one subject on every pool
```

Each case prints one verdict line, and the run ends with a summary:

```text
- Seed: 42, scale: 1, filter: none
- test_spawn_succeeds_at_full_width<> ... ok (0.05 s)
- test_for_n_dynamic_covers_every_regime_across_domains ... skipped: needs 2+ compute domains
103 passed, 0 failed, 1 skipped, seed 42
```

A failed check prints where it failed, with both operands for `expect_equal`, and the case goes on, so one run lists every mismatch it reaches.
A case with a failed check prints a `rerun:` line naming the binary, the seed, and a filter that selects only that case:

```text
  check failed at /path/to/ForkUnion/test/main.cpp:1004
    expected 10000, got 9999
- test_for_n_visits_each_task_once_and_again<make_colocated_pool_t> ... FAILED: 1 failed check(s)
  rerun: build_debug/forkunion_test --seed 42 --filter '^test_for_n_visits_each_task_once_and_again<make_colocated_pool_t>$'
```

The run exits with 1 when a case failed or none ran, with 3 when `FORKUNION_NO_SKIPS` is set and a case skipped, and with 0 otherwise.
`FORKUNION_TRAP_ON_FAILURE=1` raises `SIGTRAP` at the first failed check, which stops a debugger there, or dumps a core without one:

```bash
FORKUNION_TRAP_ON_FAILURE=1 FORKUNION_FILTER='^test_forks_' gdb -ex run --args build_debug/forkunion_test
```

A crash prints `*** SIGSEGV in case '<label>' - backtrace follows ***`, then a backtrace where the C library offers one.

### Environment

The C++ and C suites read these settings, each from a flag or else its variable:

| Variable                    | Flag                | Default | Meaning                                                                  |
| :-------------------------- | :------------------ | :------ | :----------------------------------------------------------------------- |
| `FORKUNION_SEED`            | `--seed`            | `42`    | Seed of the run, or `random`; it names the run in every `rerun:` line    |
| `FORKUNION_SCALE`           | `--scale`           | `1`     | Multiplier for the repetition counts, like `0.1` or `10`                 |
| `FORKUNION_FILTER`          | `--filter`          | unset   | C++ only: ECMAScript regex over case labels and benchmark rows           |
| `FORKUNION_TRAP_ON_FAILURE` | `--trap-on-failure` | unset   | C++ only: raises `SIGTRAP` at the first failed check                     |
| `FORKUNION_NO_SKIPS`        | `--no-skips`        | unset   | Exits with 3 when any case skipped                                       |

A switch is off when unset, empty, `0`, `false`, `off` or `no`, and on otherwise.
No case draws random inputs yet, so the seed reproduces nothing beyond itself; a case that draws takes `split_mix_generator_t {case_stream_key()}`, keyed by its own label, so a filtered run draws what an unfiltered one did.
`FORKUNION_SCALE` scales the generation, churn and epoch-wrap cases in C++ and the refusal rounds in C, never below the counts a case needs to reach a boundary, like one wrap of a `uint8` clock.
The Rust and Mojo suites filter through `cargo test <name>` and their own runner, and read none of these.

### Writing a Test

A C++ case is a `static` function named `test_<behaviour>`, registered in `main` as `run_test_case("<area>.<case>", test_<behaviour>, arguments...)`.
A case that runs on every pool is a template over its pool maker, registered once per pool with the `.flat`, `.colocated` and `.distributed` variant.
It checks with `expect_true(held)` or `expect_equal(actual, wanted)`, each of which counts a failed check, lets the case go on, and returns whether it held.
Where the next step would index or dereference past what it checked, the case stops on the answer, as in `if (!expect_true(fu::succeeded(pool.spawn(threads)))) return;`.
A case that cannot run returns `case_result_t::skipped(reason)`, a case that ran returns nothing or `{}`, and a reason takes one of four forms:

- `needs <resource>`, as `needs 2+ compute domains`;
- `built without <SWITCH>`, as `built without FORKUNION_WITH_OS_THREADS`;
- `<facility> is refused on this machine`, as `thread affinity is refused on this machine`;
- `no <device>`.

A wait on another thread goes through `spin_until(predicate)`, whose `wait_limit_k` bounds a hang without timing anything, and a repetition count goes through `scaled_iterations(baseline)`.
A reusable checking helper is named `check_<what>`, a builder `make_<what>`, and a trailing underscore marks the harness's own helpers alone.
A C case takes the capability mask, checks with `expect_(condition)`, or `expect_at(held, __FILE__, __LINE__, "message")` for a message, and joins the `run_battery` table.
A Rust test is named as a behaviour sentence, skips with `return skipped("reason")` from `rust/testing.rs`, and carries `#[cfg_attr(miri, ignore)]` when it reaches the C core, which Miri cannot call.
A Mojo test is `test_<stem>`, registered in `main` with `suite.test[...]()`, and skips with `_skipped("reason")`.

The pinned regions, `Shared Settings` and `Shared Run` in `test/main.cpp`, `Shared Settings` in `bench/harness.hpp`, `Shared C Checks` in `test/main.c`, and `Shared Testing` in `rust/testing.rs` and `test/main.mojo`, are identical across the projects this one shares a harness with.
Edit them nowhere but at their source; a formatter may lay them out its own way.

### Benchmarks

`bench/nbody.*` and `bench/propagation.*` share a harness per language: `bench/harness.hpp`, `harness.rs`, `harness.zig` and `harness.mojo`.
Every port reads the same variables once at start; the C++ ones also take each as a flag, which overrides the variable:

| Variable                            | Flag                        | Default                   | Meaning                              |
| :---------------------------------- | :-------------------------- | :------------------------ | :----------------------------------- |
| `FORKUNION_SEED`                    | `--seed`                    | `42`                      | Seed of every draw, or `random`      |
| `FORKUNION_WARMUP`                  | `--warmup`                  | `1s`                      | Untimed run before timing            |
| `FORKUNION_TIME_LIMIT`              | `--time-limit`              | `10s`                     | Timed window, like `500ms`           |
| `FORKUNION_THREADS`                 | `--threads`                 | all cores                 | Threads; `0` also means all cores    |
| `FORKUNION_BACKEND`                 | `--backend`                 | `forkunion_static_shared` | Backend, per benchmark header        |
| `FORKUNION_NBODY_COUNT`             | `--nbody-count`             | the thread count          | Bodies to simulate                   |
| `FORKUNION_PROPAGATION_SCALE`       | `--propagation-scale`       | `14`                      | `2^scale` vertices per community     |
| `FORKUNION_PROPAGATION_COMMUNITIES` | `--propagation-communities` | `64`                      | Communities strung on the ring       |
| `FORKUNION_PROPAGATION_EDGE_FACTOR` | `--propagation-edge-factor` | `16`                      | Raw edges per vertex                 |
| `FORKUNION_PROPAGATION_CHECK`       | `--propagation-check`       | `0`                       | `1` also converges serially to check |

Leaving a setting unset or empty keeps its default, and a value that does not parse prints one line and exits with status 1.

```bash
FORKUNION_NBODY_COUNT=512 build_release/forkunion_nbody --backend forkunion_dynamic_shared --time-limit 30s
FORKUNION_PROPAGATION_CHECK=1 build_release/forkunion_propagation
```

### Devices

ForkUnion has no device backends, so every suite runs on the host CPU alone.

### Private Surface Waivers

`test/main.cpp` calls `fu::derive_memory_levels_` in `fabric.ranks_bandwidth_before_latency`, because ranking a synthetic edge log is the only way to reach every tier boundary; the public `measured_fabric_t::harvest` feeds it only from the machine it runs on.

## Lean State

A type holds only what it cannot recompute, and names each part for what it holds.
These rules are shared by every sibling library, and the pre-commit hook enforces each rule that names a check.

- Members are named for what they hold, never for their type.
  Write `request->call` or `call->kept`, never `call->call` or `file.file`.
  Checked by `check_self_repeat_access`.
- Derived state is a method, not a field.
  A count, mask or capacity that follows from other members is computed when asked, so it can never disagree with them.
- One fact, one constant.
  Every `_k` constant states its derivation in its docblock, or says "measured" and where, and no other constant restates it.
- An owner that never moves holds its parts by value.
  A pointer is for a part that outlives its owner, moves apart from it, or is shared beyond it.
- Empty allocators take no bytes.
  An allocator member is declared `[[no_unique_address]]`, so a container over a stateless allocator is no larger than its own state.
  Checked by `check_empty_member_bytes`.
- No wrapper without its own state or invariant.
  A type that only forwards to one member is a name for that member, so use an alias or a function instead.
- Concepts are `a_`/`an_` noun phrases.
  A concept names what satisfies it, as `an_allocator` or `a_task_callback`: `an_` before a vowel sound, singular, with no `is_` or `has_` prefix and no `_concept` or `_t` suffix.
  Checked by `check_concept_names`.

## Macros

The README lists the public macro families; the internal ones, which end in `_`, are listed here.

| Family                | Form                       | Example                     |
| :-------------------- | :------------------------- | :-------------------------- |
| Architecture fact     | `FORKUNION_ARCH_<ARCH>_`   | `FORKUNION_ARCH_X8664_`     |
| Operating-system fact | `FORKUNION_OS_<OS>_`       | `FORKUNION_OS_LINUX_`       |
| Toolchain fact        | `FORKUNION_HAS_<FEATURE>_` | `FORKUNION_HAS_INLINE_ASM_` |

Architectures are spelled `X8664`, `ARM64`, `RISCV64`, `PPC64` and `WASM`.
Only `include/forkunion/types.hpp` reads the operating-system predefines, like `__linux__` or `_WIN32`; compiler predefines, like `__clang__` or `_MSC_VER`, are tested directly.
`defined(...)` appears only in a `!defined` default and in a guard that an `#error` follows.

## Layers

A file never includes both a library's SDK umbrella `<X/X.hpp>` and its native umbrella `<X.hpp>`, for this library and every sibling, and nothing under `include/` includes a header that resolves under `cpp/`; C headers are the ABI every SDK sits on, so they are free everywhere. `.githooks/pre-commit` refuses both.
A try-only claim is an atomic bit or `fu::spin_mutex_t`, anything that waits is `fu::fair_mutex_t` from `<forkunion/locks.hpp>`, and ForkUnion holds no reader-writer gate yet; `.githooks/pre-commit` refuses any other new lock, so ask first.

Each kernel library, such as NumKong or StringZilla, keeps its containers in `include/<lib>/*.hpp` behind its `::types` target, which links only the C ABI, carries no define, includes no kernel and calls nothing the library exports.
Each engine keeps its templates in `include/<lib>/`, which its `::header` target names.
ForkUnion and SmashTable define nothing for header-only builds, so their `::header` is also their container layer.
Every operation one of a library's kernels backs is a verb under `cpp/`, which links the library, calls only `_best` exports and includes only C and `::types` headers.
No relative header path sits in two of `c/`, `include/` and `cpp/`.
A product's `include/` takes a sibling's `::types` and C headers, never its `cpp/` verbs, and no binding calls a `_serial` kernel.
`.githooks/pre-commit` refuses each of these.

## Pointers and Types

The C layer trusts its caller, and the SDKs above it keep callers from passing the wrong thing.
Each rule below is judged by the shared hooks where a pattern can see it, and by review everywhere else.

- __No validation tags.__
  A record never carries a head, magic number, capability mask or vendor tag that exists to check the pointer it came through.
  Passing a handle of another kind, device or lifetime is undefined behavior, and the docs say so instead of a check.
  A verb still refuses, once, what one call shows is wrong: a null handle, a missing output, or a bad size or enumerator.
  The `handle_records_carry_no_tags` hook refuses such members.
- __One opaque type per handle.__
  Every C handle is `typedef struct x_handle_t *x_t;`, left incomplete in the public header, never `typedef void *x_t;`.
  The compiler then refuses a pool passed where a stream belongs, and the `handles_are_opaque_structs` hook refuses `void *` handles.
  A callback's user context stays `void *`, since it is the caller's own data.
- __Type erasure only at dispatch.__
  An entry point that takes punned pointers also takes the explicit tag that names their type, such as a dtype or a capability mask, and typed entries sit beside it.
- __Data describes itself only for reading.__
  Packed layouts and saved files keep the strides, padded sizes, offsets and format versions a reader needs, never a tag that second-guesses the caller.
- __Tagged unions only for representations.__
  A union holds several encodings of one thing, like a tape with 32-bit or 64-bit offsets, and never a safety flag.
- __The SDKs own safety.__
  C++ templates and concepts, Rust owning types, and Python classes carry the device and type a handle belongs to, one stream or executor type per vendor, and check arguments in the binding.
- __Casts go through views.__
  Implementation code converts pointers through typed views and byte helpers rather than raw `reinterpret_cast` or C casts.
  The `pointer_casts_through_views` hook warns at each new cast outside the helpers the project lists in `pointer_view_helpers`.

## Commits

`.githooks/commit-msg` checks every message:

- The title reads `<Verb>: <Summary>`, where the verb is one of `Add`, `Break`, `Chore`, `Docs`, `Fix`, `Improve` or `Make`.
- The summary opens with a capital letter, unless it opens with a code identifier, which keeps its own case.
- The title runs to at most 80 characters, and a body line to at most 100 columns, unless it holds a URL or is indented code.
- The message carries no AI-assistant attribution, since authorship is the human who committed.

Git's merge, `fixup!` and `squash!` titles are exempt from the title rules.
A `Release: vX.Y.Z` title is exempt too, but its commit must stamp every version site, and no other commit may change `VERSION`.
`.githooks/pre-commit` formats and judges the staged lines, and `.githooks/selftest` runs both hooks against their fixtures.
Markdown and Rust doc comments never set two code spans side by side; name one in prose and keep one span, as `.githooks/pre-commit` checks.
On a pull request, `.github/scripts/check-commits.sh` replays `commit-msg` over every commit and runs `pre-commit` over the whole range.

## Releases

`.github/scripts/mint-release.sh X.Y.Z` cuts a release from a clean checkout of the branch it ships.
It stamps every version site and commits `Release: vX.Y.Z`.
`.github/scripts/check-release.sh` then checks that commit, even in a clone where `core.hooksPath` is unset, before the script tags it and pushes both.
Then it publishes the GitHub release, marking `X.Y.Z-rc.N` candidates as prereleases.
Publishing starts every `release-<binding>.yml` at once, and each runs `check-release.sh` before it builds anything, so each registry trusts only its own binding's file.

## Continuous Integration

CI rows run inside the FatWheels images, pinned by digest, which carry every toolchain: see FatWheels' Scope for the vocabulary.
A row chooses its compiler once, through the image default or `CC` and `CXX`, and never installs a compiler, edits `PATH` or `LD_LIBRARY_PATH` for one, or repeats it as `-D CMAKE_*_COMPILER`.
CMake stops below GCC 15, Clang 22 or Visual Studio 2026, so no build file names a compiler version.
A toolchain file states one target for any project: target facts, inputs through standard names such as `CC`, `CXX`, `CMAKE_SYSROOT` and one SDK root variable, limits and a runner.
Presets set this project's options and cache knobs, never raw compiler or linker flags, and `cmake/forkunion_flags.cmake` turns those options into target flags.
It also defines the `Check` build type that the `check` preset names, and keeps build paths out of every Release build.
The hooks refuse a compiler version in a build file, raw flags in a preset, and a toolchain file that lacks its usage block or names a `FORKUNION_` option.
This project's own dependencies, such as the benchmarks' Taskflow and the bindings' Rust and Mojo packages, install in its CI or vendor in its build, never in an image.
