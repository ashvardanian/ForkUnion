# ForkUnion's own checks, behind the settings the shared checks read.

settings(
    shared_sha256 = "7e3609335d6254dfb871bcb83d52daba73d75f797338d9f9877fc88081ac1ad4",
    project_name = "ForkUnion",
    project_namespace = "ashvardanian::forkunion",
    project_include_prefix = "forkunion",
    sibling_projects = ["numkong", "stringzilla", "usearch", "smashtable", "ucall", "ustore", "uform"],
    abbreviations_refused = ["hi", "lo", "bot", "acc", "accum", "tmp", "temp", "res", "bcast", "ext", "idx", "cnt", "ptr", "buf", "len", "str", "val", "obj", "elem", "iter"],
    # Words no library C or C++ name carries as a whole snake_case word; the Vocabulary table in CONTRIBUTING.md
    # names the word that replaces each.
    identifier_words_refused = [],
    # Hand-over words no name carries in any language, split at camelCase too: say who owns a thing and until when.
    ownership_words_refused = [],
    # Names no library record member carries, trailing underscore stripped: say what it holds and when.
    member_names_refused = [],
    # Names the word lists above let pass: spellings of the languages and libraries called, qualified as `fu::pool_t`
    # or ending in `*` for a prefix.
    identifier_words_exempt = [],
    # Words a member access may repeat beyond the shared idioms, such as a symmetric link `rival->rival`.
    self_repeat_words_kept = [],
    # Patterns that start the names of the third-party APIs the code calls: no vocabulary check judges such a name, nor
    # a member of a value declared with its type.
    third_party_identifier_prefixes = [],
    rustfmt_command = "cargo fmt",
    std_collections_baseline_paths = [],
    # Uppercase non-cache CMake names this project publishes, and the third-party and toolchain inputs it sets.
    cmake_published_variables = [],
    cmake_third_party_variables = ["EMSCRIPTEN_SYSTEM_PROCESSOR", "WASI_SDK_PREFIX"],
    codegen_macro_prefix = "",
    # Its macro prefix, the headers that alone read the compiler's platform predefines, and the predefines beyond
    # the operating systems that its identity also answers.
    macro_prefix = "FORKUNION",
    identity_headers = ["include/forkunion/types.hpp"],
    platform_predefines_refused = ["__gnu_linux__", "__unix__", "__unix", "unix", "__GLIBC__", "__GLIBC_PREREQ", "__aarch64__", "__arm64__", "_M_ARM64", "__x86_64__", "__amd64__", "_M_X64", "_M_AMD64", "__riscv", "__WAITPKG__", "__CLDEMOTE__", "__CMPCCXADD__", "__RAOINT__", "__ARM_FEATURE_ATOMICS", "__ARM_FEATURE_RCPC", "__riscv_atomic", "__riscv_zawrs", "__riscv_zicbom", "__riscv_zacas"],
    # The helpers that replace `std::min` and `std::max`, which spell no name `<windows.h>` takes as a macro.
    minmax_helpers = "fu::min_of or fu::max_of from types.hpp",
    # The one header whose helpers may call the device bit intrinsics, empty where the project has no device code.
    device_bit_helpers_path = "",
    # The libraries this one builds on, as an alternation of their macro prefixes, whose `_ARCH_` flags and GPU
    # generation targets belong to their own builds.
    library_macro_prefixes = [],
    # What a rejected owning container or string gives way to here.
    owning_replacements = "the caller's buffer or allocator",
    # The short namespace alias a harness may declare, beside the full namespace and the include prefix.
    project_namespace_alias = "fu",
    # The test files that are harness and own stdout, as shell patterns.
    stdout_harness_paths = ["test/main.*"],
    # The directories whose C and C++ sources the three gates and the nesting limit judge.
    gated_source_directories = ["include", "src"],
    # Test and bench units waived to include a private header or source, each explained under CONTRIBUTING's
    # "Private Surface Waivers"; adding one is a decision for review, so it lands with the include it waives.
    private_surface_tests = [],
    # The Python test files that are scaffolding, the only ones that may skip from inside a function.
    python_test_scaffolding_paths = ["test/conftest.py", "test/base.py"],
    # The GPU vendors whose `<PREFIX>_ARCH_<VENDOR>_` switches one unit may carry together, empty without GPU code.
    gpu_vendor_switches = [],
    # The files a `Release: vX.Y.Z` commit must carry the version in, checked site by site by commit-msg.
    release_sites = [
        {"kind": "equals", "path": "VERSION", "text": "{version}"},
        {"kind": "line", "path": "Cargo.toml", "text": "version = \"{version}\""},
        {"kind": "after", "path": "Cargo.lock", "anchor": "name = \"forkunion\"", "text": "version = \"{version}\""},
        {"kind": "line", "path": "build.zig.zon", "text": "    .version = \"{version}\","},
        {"kind": "only", "path": "pixi.toml", "patterns": [["^version = \"([^\"]+)\"$", 1]]},
        {"kind": "only", "path": "c/README.md", "patterns": [["^\\s*GIT_TAG v([^\\s]+)$", 1]]},
        {"kind": "only", "path": "cpp/README.md", "patterns": [["^\\s*GIT_TAG v([^\\s]+)$", 1]]},
        {"kind": "only", "path": "rust/README.md", "patterns": [["^forkunion = (\\{ version = )?\"([^\"]+)\".*", 2]]},
        {"kind": "only", "path": "zig/README.md", "patterns": [[".*ForkUnion/archive/refs/tags/v(.+)\\.tar\\.gz.*", 1]]},
        {"kind": "only", "path": "mojo/README.md", "patterns": [["^forkunion = \\{git = \"[^\"]+\", tag = \"v([^\"]+)\"\\}.*", 1]]},
        {"kind": "matches", "path": "CMakeLists.txt", "pattern": "^\\s+VERSION {core_pattern}$"},
        {"kind": "line", "path": "include/forkunion.hpp", "text": "#define FORKUNION_VERSION_MAJOR {major}", "label": "include/forkunion.hpp:MAJOR"},
        {"kind": "line", "path": "include/forkunion.hpp", "text": "#define FORKUNION_VERSION_MINOR {minor}", "label": "include/forkunion.hpp:MINOR"},
        {"kind": "line", "path": "include/forkunion.hpp", "text": "#define FORKUNION_VERSION_PATCH {patch}", "label": "include/forkunion.hpp:PATCH"},
        {"kind": "line", "path": "include/forkunion/types.hpp", "text": "#define FORKUNION_VERSION_MAJOR {major}", "label": "include/forkunion/types.hpp:MAJOR"},
        {"kind": "line", "path": "include/forkunion/types.hpp", "text": "#define FORKUNION_VERSION_MINOR {minor}", "label": "include/forkunion/types.hpp:MINOR"},
        {"kind": "line", "path": "include/forkunion/types.hpp", "text": "#define FORKUNION_VERSION_PATCH {patch}", "label": "include/forkunion/types.hpp:PATCH"},
        {"kind": "line", "path": "mojo/forkunion/library.mojo", "text": "comptime BINDING_MAJOR = {major}"},
    ],
    # The functions that recover the record behind an opaque handle, which alone may cast it.
    pointer_view_helpers = ["upcast_[a-z_]+"],
    # Paths no check judges: the selftest carries one violation per check by design.
    judging_exempt = [".githooks/selftest", ".githooks/*.star"],
)

# region ForkUnion Rules

def _speaks_c_comments(path):
    return any([path.endswith(glob[1:]) for glob in C_COMMENTED])

check("ceiling_division_uses_helper", view = "raw", patterns = {"ceiling": r"(^|\+)\s*[A-Za-z0-9_.]+\s*-\s*1\)\s*/"},
      paths = ["*.c", "*.h", "*.hpp", "*.cpp", "*.cc", "*.cxx", "*.inl", "*.rs", "*.zig", "*.mojo"],
      message = "{path} hand-rolls ceiling division; use fu::div_ceil in C++, .div_ceil() in Rust,\n" +
                "            std.math.divCeil in Zig, or std.math.ceildiv in Mojo, and re-read the change against types.hpp:")
example(rejects = "ceiling_division_uses_helper", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""static inline int probe(int count, int size) { return (count + size - 1) / size; }
"""))
example(accepts = "ceiling_division_uses_helper", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""static inline int probe(int count, int size) { return fu::div_ceil(count, size); }
"""))

def _capability_gates_flat(c):
    if not c.added():
        return []
    nested = []
    stack = {}
    depth = 0
    opened = 0
    for number, line in {hit.line: hit.text for hit in c.hits(["if", "branch", "else", "endif"], scope = "file")}.items():
        if c.has("if", number):
            depth += 1
            stack[depth] = 0
        if c.has("branch", number):
            outer = 1 if re.search("FORKUNION_TARGET_|FORKUNION_ARCH_", line) else 0
            opened -= stack.get(depth, 0)
            if "FORKUNION_TARGET_" in line and opened:
                nested.append("%d: %s" % (number, line))
            stack[depth] = outer
            opened += outer
            continue
        if c.has("else", number):
            opened -= stack.get(depth, 0)
            stack[depth] = 0
            continue
        if c.has("endif", number):
            opened -= stack.get(depth, 0)
            stack.pop(depth, None)
            depth -= 1
    if not nested:
        return []
    return [c.deny(nested, "%s nests a capability gate inside another; one flat #if FORKUNION_TARGET_<CAPABILITY> region per bit:" % c.path())]

check("capability_gates_flat", _capability_gates_flat, view = "raw", when = "always",
      paths = ["*.c", "*.h", "*.hpp", "*.cpp", "*.cc", "*.cxx", "*.inl"],
      patterns = {"if": r"^\s*#\s*if", "branch": r"^\s*#\s*(if|elif)", "else": r"^\s*#\s*else", "endif": r"^\s*#\s*endif"})
example(rejects = "capability_gates_flat", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""#if FORKUNION_TARGET_X86_PAUSE
#if FORKUNION_TARGET_X86_TPAUSE
int probe();
#endif
#endif
"""))

check("macro_names_current", view = "raw", patterns = {"shortened": r"(^|[^A-Za-z0-9_]|-D)FU_[A-Z0-9]"},
      paths = ["*.c", "*.h", "*.hpp", "*.cpp", "*.cc", "*.cxx", "*.inl", "*.rs", "*.zig", "*.mojo"],
      message = "{path} spells an all-caps name with FU_; write FORKUNION_ in full:")
example(rejects = "macro_names_current", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""#if FU_WITH_TOPOLOGY
int probe();
#endif
"""))
example(accepts = "macro_names_current", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""#if FORKUNION_WITH_TOPOLOGY
int fu_probe();
#endif
"""))

check("verification_cites_symbols", paths = ["verification/*"], view = "raw", patterns = {"pinned": r"[A-Za-z0-9_]\.[A-Za-z]+:[0-9]"},
      message = "{path} pins a citation to a line number, which drifts with every edit above it;\n" +
                "            cite the symbol and its file instead, as `drain_claim` in `types.hpp`:")
example(rejects = "verification_cites_symbols", path = "verification/README.md", text = r"""The cursors are published in `types.hpp:2281-2292`, before the dispatch.
""")
example(accepts = "verification_cites_symbols", path = "verification/README.md", text = r"""The cursors are published in `invoke_for_n_dynamic::reset_slices_` in `types.hpp`, before the dispatch.
""")

CALL_SOURCES = ["*.hpp", "*.cpp", "*.cc", "*.cu", "*.cuh", "*.hip"]

check("call_chained_subscript", paths = CALL_SOURCES, unless = ["dereferenced"],
      patterns = {"chained": r"[A-Za-z0-9_>]\([^()]*\)\[", "dereferenced": r"\([*&][A-Za-z0-9_]*\)\["},
      message = "{path} subscripts a call result; write matrix(row, column) or results[index],\n" +
                "            never results.data()[index]:")
example(rejects = "call_chained_subscript", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""inline int probe(matrix_t matrix) { return matrix.row(0)[1]; }
"""))
example(accepts = "call_chained_subscript", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""inline int probe(matrix_t matrix, int *owner, int const(*rows)[4]) { return matrix(0, 1) + (*owner)[1] + rows[0][1]; }
"""))

check("call_value_unwrap", paths = CALL_SOURCES, patterns = {"unwrap": r"\)\.value\b([^(]|$)"},
      message = "{path} unwraps a call result with .value; bind it as auto [value, status] = call(...),\n" +
                "            and check the status:")
example(rejects = "call_value_unwrap", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""inline int probe(text_t text) { return parse(text).value; }
"""))
example(accepts = "call_value_unwrap", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""inline int probe(text_t text) { auto [value, status] = parse(text); static_assert(std::is_same_v<int, int> && std::is_integral<int>::value, "The parsed value stays an int, so callers read it as one"); return value; }
"""))

check("expected_local_binding", paths = CALL_SOURCES, unless = ["statement"],
      patterns = {"binding": r"^\s*([A-Za-z_]+::)?expected<[^()]*>(\s+const)?\s+[A-Za-z_][A-Za-z0-9_]*\s*(=|\{)\s*[A-Za-z_]",
                  "statement": r"^\s*(return|using|typedef|template)\b"},
      message = "{path} declares an expected<…> local; bind it as auto [value, status] = call(...):")
example(rejects = "expected_local_binding", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""    util::expected<matrix_t> made = matrix_t::make(2, 3);
"""))
example(rejects = "expected_local_binding", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""    expected<refine_report_t> const healed = heal_(shard_plans_);
"""))
example(rejects = "expected_local_binding", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""    sz::expected<text_t> joined {text_t::make("a")};
"""))
example(accepts = "expected_local_binding", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""    auto [matrix, status] = matrix_t::make(2, 3);
"""))
example(accepts = "expected_local_binding", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""expected<index_t> make(config_t const &config) noexcept;
"""))
example(accepts = "expected_local_binding", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""    expected<cursor_t> cursor_init(std::span<key_t const> starts = {}) const noexcept;
"""))
example(accepts = "expected_local_binding", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""    expected<index_t> built {};
    expected<index_t> assigned = {};
"""))
example(accepts = "expected_local_binding", path = "include/forkunion/probe.hpp", text = source_file("include/forkunion/probe.hpp", r"""    expected<response_t> response {{}, status_t {status_code_t::would_block_k}};
"""))

LOCKS = (r"\bstd::(recursive_|timed_|recursive_timed_|shared_|shared_timed_)?mutex\b|#\s*include\s*<shared_mutex>|" +
         r"\bfu::spin_mutex_t\b|\bspin_shared_mutex|\bos_unfair_lock|\bpthread_mutex|\bPyMutex")

def _new_mutexes(c):
    keys = ["lock"]
    if c.hits("include") and not [line for line in c.lines() if re.search(r"\bfair_mutex(_t\b|<)", line)]:
        keys.append("include")
    commented = _speaks_c_comments(c.path())
    locks = [number for number in c.hit_lines(keys) if c.is_added(number) and (commented or not c.has("comment", number))]
    if not locks:
        return []
    return [c.deny(locks, "%s adds a lock other than fu::fair_mutex_t from <forkunion/locks.hpp>; ask first, or protect\n" % c.path() +
                          "            the state by ownership, an atomic protocol or fu::fair_mutex_t:")]

check("new_mutexes", _new_mutexes, unless = ["comment"],
      patterns = {"lock": LOCKS, "include": r"#\s*include\s*<mutex>", "comment": r"^\s*(\*|/\*|//)"},
      paths = within(["include", "src", "cpp", "c", "python"],
                     [".h", ".hpp", ".c", ".cpp", ".cc", ".cxx", ".cu", ".cuh", ".hip", ".m", ".mm"]))
example(rejects = "new_mutexes", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe() noexcept {
    std::mutex guard;
}
"""))
example(rejects = "new_mutexes", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""inline void probe() noexcept {
    fu::spin_mutex_t guard;
}
"""))
example(rejects = "new_mutexes", path = "src/probe.c", text = source_file("src/probe.c", r"""void probe(void) {
    os_unfair_lock guard = OS_UNFAIR_LOCK_INIT;
}
"""))
example(accepts = "new_mutexes", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""#include <mutex>

inline void probe(fu::fair_mutex_t &guard, fu::fair_mutex<fu::standard_yield_t> &other) noexcept {
    guard.unlock();
    other.unlock();
}
"""))
example(accepts = "new_mutexes", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int &count) noexcept {
    // One owner, not a std::mutex, keeps this count consistent.
    return ++count;
}
"""))

example(accepts = "platform_identity_once", path = "probes/probe.cpp", text = source_file("probes/probe.cpp", r"""#if defined(__linux__)
int main() { return 0; }
#endif
"""))
example(rejects = "test_bodies_quiet", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""static void test_probe() noexcept { std::printf("- testing the probe...\n"); }
"""))
example(accepts = "test_bodies_quiet", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""/** Reports a mismatch on stderr, since the harness owns stdout and its printf lines. */
static void test_probe() noexcept { std::fprintf(stderr, "probe mismatch\n"); }
"""))

def _release_files(version, zig_version, cmake_version):
    """Every version site a release commit must agree on, as the selftest staged them."""
    major, minor, patch = version.split("-")[0].split(".")
    defines = "#define FORKUNION_VERSION_MAJOR %s\n#define FORKUNION_VERSION_MINOR %s\n#define FORKUNION_VERSION_PATCH %s\n" % (major, minor, patch)
    return {
        "VERSION": version + "\n",
        "Cargo.toml": "[package]\nname = \"forkunion\"\nversion = \"%s\"\n" % version,
        "Cargo.lock": "[[package]]\nname = \"forkunion\"\nversion = \"%s\"\n" % version,
        "build.zig.zon": ".{\n    .version = \"%s\",\n}\n" % zig_version,
        "pixi.toml": "[workspace]\nversion = \"%s\"\n\n[package]\nversion = \"%s\"\n" % (version, version),
        "c/README.md": "    GIT_TAG v%s\n" % version,
        "cpp/README.md": "    GIT_TAG v%s\n" % version,
        "rust/README.md": "forkunion = \"%s\"\nforkunion = { version = \"%s\", features = [\"portable\"] }\n" % (version, version),
        "zig/README.md": "zig fetch https://github.com/ashvardanian/ForkUnion/archive/refs/tags/v%s.tar.gz\n" % version,
        "mojo/README.md": "forkunion = {git = \"https://github.com/ashvardanian/ForkUnion\", tag = \"v%s\"}\n" % version,
        "CMakeLists.txt": "project(\n    forkunion\n    VERSION %s\n)\n" % cmake_version,
        "include/forkunion.hpp": defines,
        "include/forkunion/types.hpp": defines,
        "mojo/forkunion/library.mojo": "comptime BINDING_MAJOR = %s\n" % major,
    }

example(accepts = "message_release", files = _release_files("4.0.0", "4.0.0", "4.0.0"), message = "Release: v4.0.0\n")
example(accepts = "message_release", files = _release_files("4.1.0-rc.2", "4.1.0-rc.2", "4.1.0"), message = "Release: v4.1.0-rc.2\n")
example(rejects = "message_release", files = _release_files("4.0.0", "4.0.0-rc.1", "4.0.0"), message = "Release: v4.0.0\n")
example(rejects = "message_subject", files = _release_files("4.0.0", "4.0.0", "4.0.0"), message = "Fix: Bump the version\n")

# endregion ForkUnion Rules
