"""CLI frontend argument parser and driver delegation for `bin/mo-check`.

Preserves `bin/mo-check` flags, exit codes (`0`/`1`/`2`), and exact JSON Schema v1
output, plus v4 flags `--cache-dir <dir>` and `-j/--jobs <N>`.
"""

from std.collections import List, Optional, Set
from std.os import listdir
from std.os.path import exists, isdir, isfile, join, normpath, realpath
from std.sys import argv, stderr

from mo_v4.engine import (
    CheckSummary,
    CheckerConfig,
    CheckerEngine,
    DEFAULT_LOOP_UNROLL_WARN_THRESHOLD,
    DEFAULT_MAX_EXPR_NESTING_DEPTH,
    is_supported_target_triple,
    render_human_summary,
    supported_triples_summary,
)


struct CliConfig(Copyable, Movable):
    """Parsed CLI options and target paths for `mo-check`."""

    var include_roots: List[String]
    var defines: List[String]
    var strict_origins: Bool
    var strict_generic_exclusivity: Bool
    var ignore_incompatible_precompiled_file_errors: Bool
    var expected_mlir_checksum: Optional[String]
    var disable_prebuilt_packages: Bool
    var disable_builtins: Bool
    var loop_unrolling_warn_threshold: UInt64
    var max_expr_nesting_depth: Int
    var allow_comptime_ffi: Bool
    var interpreter_libs: List[String]
    var output_format: String
    var target_triple: String
    var strict_target_asserts: Bool
    var warnings_as_errors: Bool
    var disable_warnings: Bool
    var enable_lints: Bool
    var warn_on_unstable_apis: Bool
    var diagnose_missing_doc_strings: Bool
    var ignored_deprecations: List[String]
    var max_notes_per_diagnostic: Int
    var diagnostic_format: String
    var use_mlir_diagnostics: Bool
    var cache_dir: String
    var jobs: Int
    var show_help: Bool
    var target_paths: List[String]

    def __init__(out self):
        self.include_roots = List[String]()
        self.defines = List[String]()
        self.strict_origins = False
        self.strict_generic_exclusivity = False
        self.ignore_incompatible_precompiled_file_errors = False
        self.expected_mlir_checksum = None
        self.disable_prebuilt_packages = False
        self.disable_builtins = False
        self.loop_unrolling_warn_threshold = DEFAULT_LOOP_UNROLL_WARN_THRESHOLD
        self.max_expr_nesting_depth = DEFAULT_MAX_EXPR_NESTING_DEPTH
        self.allow_comptime_ffi = False
        self.interpreter_libs = List[String]()
        self.output_format = String("human")
        self.target_triple = String("")
        self.strict_target_asserts = False
        self.warnings_as_errors = False
        self.disable_warnings = False
        self.enable_lints = False
        self.warn_on_unstable_apis = False
        self.diagnose_missing_doc_strings = False
        self.ignored_deprecations = List[String]()
        self.max_notes_per_diagnostic = 10
        self.diagnostic_format = String("")
        self.use_mlir_diagnostics = False
        self.cache_dir = String("")
        self.jobs = 0
        self.show_help = False
        self.target_paths = List[String]()

    def to_checker_config(self) -> CheckerConfig:
        var cfg = CheckerConfig()
        cfg.include_roots = self.include_roots.copy()
        cfg.defines = self.defines.copy()
        cfg.strict_origins = self.strict_origins
        cfg.strict_generic_exclusivity = self.strict_generic_exclusivity
        cfg.ignore_incompatible_precompiled_file_errors = (
            self.ignore_incompatible_precompiled_file_errors
        )
        cfg.expected_mlir_checksum = self.expected_mlir_checksum.copy()
        cfg.disable_prebuilt_packages = self.disable_prebuilt_packages
        cfg.disable_builtins = self.disable_builtins
        cfg.loop_unrolling_warn_threshold = self.loop_unrolling_warn_threshold
        cfg.max_expr_nesting_depth = self.max_expr_nesting_depth
        cfg.allow_comptime_ffi = self.allow_comptime_ffi
        cfg.interpreter_libs = self.interpreter_libs.copy()
        cfg.output_format = self.output_format.copy()
        cfg.target_triple = self.target_triple.copy()
        cfg.strict_target_asserts = self.strict_target_asserts
        cfg.warnings_as_errors = self.warnings_as_errors
        cfg.disable_warnings = self.disable_warnings
        cfg.enable_lints = self.enable_lints
        cfg.warn_on_unstable_apis = self.warn_on_unstable_apis
        cfg.diagnose_missing_doc_strings = self.diagnose_missing_doc_strings
        cfg.ignored_deprecations = self.ignored_deprecations.copy()
        cfg.max_notes_per_diagnostic = self.max_notes_per_diagnostic
        cfg.diagnostic_format = self.diagnostic_format.copy()
        cfg.use_mlir_diagnostics = self.use_mlir_diagnostics
        cfg.cache_dir = self.cache_dir.copy()
        cfg.jobs = self.jobs
        return cfg^


@fieldwise_init
struct CliParseResult(Copyable, Movable):
    """Result of parsing CLI arguments."""

    var ok: Bool
    var exit_code: Int
    var error_message: String
    var config: CliConfig


@fieldwise_init
struct CliRunOutput(Copyable, Movable):
    """Captured CLI execution output for in-process testing and `main()`."""

    var exit_code: Int
    var stdout_text: String
    var stderr_text: String


def usage_text() -> String:
    """Return help/usage text preserving `bin/mo-check` flags plus v4 options."""
    return String(
        "Usage: mo-check [options] <paths...>\n\nOptions:\n"
        "  -I <root>                                      Add module search"
        " root (repeatable)\n"
        "  -D KEY[=VAL]                                   Define comptime symbol"
        " for std.sys.defines (repeatable)\n"
        "  --strict-origins                               Treat unsafe origin"
        " erasure / static coercion warnings as errors\n"
        "  --strict-generic-exclusivity                   Enforce strict generic"
        " exclusivity (opaque nested origins & assoc origin coverage)\n"
        "  --ignore-incompatible-precompiled-file-errors  Bypass MPKG"
        " version/checksum compatibility checks\n"
        "  --expected-mlir-checksum <hex>                 Override expected MLIR"
        " checksum for precompiled files\n"
        "  --disable-prebuilt-packages                    Disable precompiled"
        " .mojoc/.mojopkg package lookup\n"
        "  --disable-builtins                             Disable implicit"
        " prelude/builtin imports\n"
        "  --loop-unrolling-warn-threshold <N>            Comptime loop"
        " unrolling warning threshold (default: 65536)\n"
        "  --max-expr-nesting-depth <N>                   Maximum expression"
        " nesting depth in parser (default: 1000)\n"
        "  --allow-comptime-ffi                           Allow C FFI calls"
        " inside the comptime interpreter\n"
        "  --interpreter-libs <path>                      Additional shared"
        " library path for comptime FFI (repeatable)\n"
        "  --output-format <human|json>                   Diagnostic output"
        " format (default: human)\n"
        "  --target <triple>                              Compilation target"
        " triple (e.g. x86_64-unknown-linux-gnu, arm64-apple-darwin,"
        " nvptx64-nvidia-cuda, amdgcn-amd-amdhsa)\n"
        "  --strict-target-asserts                        Emit errors for failed"
        " platform-guard comptime asserts in uncalled bodies\n"
        "  --warnings-as-errors, -Werror                    Promote warnings to"
        " errors (exit code 1)\n"
        "  -Wno-error                                     Do not promote"
        " warnings to errors (last flag wins)\n"
        "  --disable-warnings                             Suppress all warning"
        " diagnostics\n"
        "  --enable-lints                                 Enable opt-in lint"
        " checks\n"
        "  --warn-on-unstable-apis                        Warn on cross-package"
        " use of unstable APIs\n"
        "  --diagnose-missing-doc-strings                 Warn on missing or"
        " malformed doc strings\n"
        "  --ignore-deprecated=<name>                     Suppress deprecation"
        " warning for symbol or Owner.member (repeatable)\n"
        "  --max-notes-per-diagnostic=<N>                 Maximum notes shown"
        " per diagnostic (default: 10)\n"
        "  --diagnostic-format <text|json>                Diagnostic format"
        " (modular JSON when set to json)\n"
        "  --use-mlir-diagnostics=<true|false>            Toggle MLIR-style"
        " diagnostics compatibility flag\n"
        "  --cache-dir <dir>                              BaseImage mmap cache"
        " directory (default: $XDG_CACHE_HOME/mo-lsp or ~/.cache/mo-lsp)\n"
        "  -j, --jobs <N>                                 Parallel worker count"
        " (default: 0 = auto)\n"
        "  -h, --help                                     Show this help message"
        " and exit\n"
        "  --                                             End of options\n"
    )


def _is_hex_string(s: String) -> Bool:
    var n = s.byte_length()
    if n == 0:
        return False
    var bytes = s.as_bytes()
    for i in range(n):
        var b = bytes[i]
        var is_digit = b >= UInt8(48) and b <= UInt8(57)
        var is_upper = b >= UInt8(65) and b <= UInt8(70)
        var is_lower = b >= UInt8(97) and b <= UInt8(102)
        if not (is_digit or is_upper or is_lower):
            return False
    return True


def _parse_uint64_strict(s: String) -> Optional[UInt64]:
    var n = s.byte_length()
    if n == 0:
        return None
    var bytes = s.as_bytes()
    var max_u64: UInt64 = ~UInt64(0)
    var acc: UInt64 = 0
    for i in range(n):
        var b = bytes[i]
        if b < UInt8(48) or b > UInt8(57):
            return None
        var digit = UInt64(b - UInt8(48))
        if acc > (max_u64 - digit) // UInt64(10):
            return None
        acc = acc * UInt64(10) + digit
    return acc


def _is_valid_define(s: String) -> Bool:
    if s.byte_length() == 0:
        return False
    if s.startswith("="):
        return False
    return True


def _make_parse_error(var msg: String) -> CliParseResult:
    var cfg = CliConfig()
    return CliParseResult(
        ok=False,
        exit_code=2,
        error_message=msg^,
        config=cfg^,
    )


def _take_flag_value(
    args: List[String],
    mut idx: Int,
    flag_name: String,
    attached: Optional[String],
) -> Tuple[Bool, String, String]:
    if case .some(val) = attached:
        if val.byte_length() == 0:
            return (
                False,
                String(""),
                String("mo-check: empty value for option ", flag_name),
            )
        idx += 1
        return (True, val, String(""))
    if idx + 1 >= len(args):
        return (
            False,
            String(""),
            String("mo-check: missing value for option ", flag_name),
        )
    var next_val = args[idx + 1]
    if next_val.byte_length() == 0:
        return (
            False,
            String(""),
            String("mo-check: empty value for option ", flag_name),
        )
    idx += 2
    return (True, next_val, String(""))


def parse_cli_args(args: List[String]) -> CliParseResult:
    """Parse CLI arguments (excluding `argv[0]`) into `CliParseResult`."""
    var config = CliConfig()
    var after_double_dash = False
    var i = 0
    var n = len(args)

    while i < n:
        var arg = args[i]

        if after_double_dash:
            config.target_paths.append(arg)
            i += 1
            continue

        if arg == "--":
            after_double_dash = True
            i += 1
            continue

        if arg == "-h" or arg == "--help":
            config.show_help = True
            i += 1
            continue

        if arg == "--strict-origins":
            config.strict_origins = True
            i += 1
            continue

        if arg == "--strict-generic-exclusivity":
            config.strict_generic_exclusivity = True
            i += 1
            continue

        if arg == "--ignore-incompatible-precompiled-file-errors":
            config.ignore_incompatible_precompiled_file_errors = True
            i += 1
            continue

        if arg == "--disable-prebuilt-packages":
            config.disable_prebuilt_packages = True
            i += 1
            continue

        if arg == "--disable-builtins" or arg == "-disable-builtins":
            config.disable_builtins = True
            i += 1
            continue

        if arg == "--allow-comptime-ffi":
            config.allow_comptime_ffi = True
            i += 1
            continue

        if arg == "--warnings-as-errors" or arg == "-Werror":
            config.warnings_as_errors = True
            i += 1
            continue

        if arg == "-Wno-error":
            config.warnings_as_errors = False
            i += 1
            continue

        if arg == "--disable-warnings" or arg == "-disable-warnings":
            config.disable_warnings = True
            i += 1
            continue

        if arg == "--enable-lints":
            config.enable_lints = True
            i += 1
            continue

        if (
            arg == "--warn-on-unstable-apis"
            or arg == "-warn-on-unstable-apis"
        ):
            config.warn_on_unstable_apis = True
            i += 1
            continue

        if (
            arg == "--diagnose-missing-doc-strings"
            or arg == "-diagnose-missing-doc-strings"
        ):
            config.diagnose_missing_doc_strings = True
            i += 1
            continue

        if (
            arg == "--ignore-deprecated"
            or arg == "-ignore-deprecated"
            or arg.startswith("--ignore-deprecated=")
            or arg.startswith("-ignore-deprecated=")
        ):
            var attached: Optional[String] = None
            var is_long = arg.startswith("--")
            var prefix_len = 20 if is_long else 19
            if arg.startswith("--ignore-deprecated=") or arg.startswith(
                "-ignore-deprecated="
            ):
                attached = String(arg[byte=prefix_len:])
            var taken = _take_flag_value(
                args, i, String("--ignore-deprecated"), attached
            )
            if not taken[0]:
                return _make_parse_error(taken[2].copy())
            config.ignored_deprecations.append(taken[1].copy())
            continue

        if (
            arg == "--max-notes-per-diagnostic"
            or arg == "-max-notes-per-diagnostic"
            or arg.startswith("--max-notes-per-diagnostic=")
            or arg.startswith("-max-notes-per-diagnostic=")
        ):
            var attached: Optional[String] = None
            var is_long = arg.startswith("--")
            var prefix_len = 27 if is_long else 26
            if arg.startswith("--max-notes-per-diagnostic=") or arg.startswith(
                "-max-notes-per-diagnostic="
            ):
                attached = String(arg[byte=prefix_len:])
            var taken = _take_flag_value(
                args, i, String("--max-notes-per-diagnostic"), attached
            )
            if not taken[0]:
                return _make_parse_error(taken[2].copy())
            if case .some(notes_u) = _parse_uint64_strict(taken[1]):
                if notes_u > UInt64(Int.max):
                    return _make_parse_error(
                        String(
                            "mo-check: invalid --max-notes-per-diagnostic"
                            " (overflow): ",
                            taken[1],
                        )
                    )
                config.max_notes_per_diagnostic = Int(notes_u)
            else:
                return _make_parse_error(
                    String(
                        "mo-check: invalid --max-notes-per-diagnostic (expected"
                        " non-negative integer): ",
                        taken[1],
                    )
                )
            continue

        if arg == "--diagnostic-format" or arg.startswith(
            "--diagnostic-format="
        ):
            var attached: Optional[String] = None
            if arg.startswith("--diagnostic-format="):
                attached = String(arg[byte=20:])
            var taken = _take_flag_value(
                args, i, String("--diagnostic-format"), attached
            )
            if not taken[0]:
                return _make_parse_error(taken[2].copy())
            if taken[1] != "text" and taken[1] != "json":
                return _make_parse_error(
                    String(
                        "mo-check: invalid --diagnostic-format (expected 'text'"
                        " or 'json'): ",
                        taken[1],
                    )
                )
            config.diagnostic_format = taken[1].copy()
            continue

        if (
            arg == "--use-mlir-diagnostics"
            or arg == "-use-mlir-diagnostics"
            or arg.startswith("--use-mlir-diagnostics=")
            or arg.startswith("-use-mlir-diagnostics=")
        ):
            if arg == "--use-mlir-diagnostics" or arg == "-use-mlir-diagnostics":
                config.use_mlir_diagnostics = True
                i += 1
                continue
            var is_long = arg.startswith("--")
            var prefix_len = 23 if is_long else 22
            var val = String(arg[byte=prefix_len:])
            if val == "true" or val == "1":
                config.use_mlir_diagnostics = True
            elif val == "false" or val == "0":
                config.use_mlir_diagnostics = False
            else:
                return _make_parse_error(
                    String(
                        "mo-check: invalid --use-mlir-diagnostics (expected"
                        " 'true' or 'false'): ",
                        val,
                    )
                )
            i += 1
            continue

        if arg == "--strict-target-asserts":
            config.strict_target_asserts = True
            i += 1
            continue

        if arg == "--target" or arg.startswith("--target="):
            var attached: Optional[String] = None
            if arg.startswith("--target="):
                attached = String(arg[byte=9:])
            var taken = _take_flag_value(args, i, String("--target"), attached)
            if not taken[0]:
                return _make_parse_error(taken[2].copy())
            if not is_supported_target_triple(taken[1]):
                return _make_parse_error(
                    String(
                        "mo-check: invalid --target triple '",
                        taken[1],
                        "' (supported: ",
                        supported_triples_summary(),
                        ")",
                    )
                )
            config.target_triple = taken[1].copy()
            continue

        if arg == "-I" or arg.startswith("-I"):
            var attached: Optional[String] = None
            if arg.byte_length() > 2:
                attached = String(arg[byte=2:])
            var taken = _take_flag_value(args, i, String("-I"), attached)
            if not taken[0]:
                return _make_parse_error(taken[2].copy())
            config.include_roots.append(taken[1].copy())
            continue

        if arg == "-D" or arg.startswith("-D"):
            var attached: Optional[String] = None
            if arg.byte_length() > 2:
                attached = String(arg[byte=2:])
            var taken = _take_flag_value(args, i, String("-D"), attached)
            if not taken[0]:
                return _make_parse_error(taken[2].copy())
            if not _is_valid_define(taken[1]):
                return _make_parse_error(
                    String(
                        "mo-check: invalid -D define (expected KEY[=VAL]): ",
                        taken[1],
                    )
                )
            config.defines.append(taken[1].copy())
            continue

        if arg == "--expected-mlir-checksum" or arg.startswith(
            "--expected-mlir-checksum="
        ):
            var attached: Optional[String] = None
            if arg.startswith("--expected-mlir-checksum="):
                attached = String(arg[byte=25:])
            var taken = _take_flag_value(
                args, i, String("--expected-mlir-checksum"), attached
            )
            if not taken[0]:
                return _make_parse_error(taken[2].copy())
            if not _is_hex_string(taken[1]):
                return _make_parse_error(
                    String(
                        "mo-check: invalid --expected-mlir-checksum (expected"
                        " hex string): ",
                        taken[1],
                    )
                )
            config.expected_mlir_checksum = taken[1].copy()
            continue

        if arg == "--loop-unrolling-warn-threshold" or arg.startswith(
            "--loop-unrolling-warn-threshold="
        ):
            var attached: Optional[String] = None
            if arg.startswith("--loop-unrolling-warn-threshold="):
                attached = String(arg[byte=32:])
            var taken = _take_flag_value(
                args, i, String("--loop-unrolling-warn-threshold"), attached
            )
            if not taken[0]:
                return _make_parse_error(taken[2].copy())
            if case .some(threshold) = _parse_uint64_strict(taken[1]):
                config.loop_unrolling_warn_threshold = threshold
            else:
                return _make_parse_error(
                    String(
                        "mo-check: invalid --loop-unrolling-warn-threshold"
                        " (expected non-negative integer): ",
                        taken[1],
                    )
                )
            continue

        if arg == "--max-expr-nesting-depth" or arg.startswith(
            "--max-expr-nesting-depth="
        ):
            var attached: Optional[String] = None
            if arg.startswith("--max-expr-nesting-depth="):
                attached = String(arg[byte=25:])
            var taken = _take_flag_value(
                args, i, String("--max-expr-nesting-depth"), attached
            )
            if not taken[0]:
                return _make_parse_error(taken[2].copy())
            if case .some(depth_u) = _parse_uint64_strict(taken[1]):
                if depth_u == UInt64(0) or depth_u > UInt64(100000):
                    return _make_parse_error(
                        String(
                            "mo-check: invalid --max-expr-nesting-depth"
                            " (expected positive integer): ",
                            taken[1],
                        )
                    )
                config.max_expr_nesting_depth = Int(depth_u)
            else:
                return _make_parse_error(
                    String(
                        "mo-check: invalid --max-expr-nesting-depth (expected"
                        " positive integer): ",
                        taken[1],
                    )
                )
            continue

        if arg == "--interpreter-libs" or arg.startswith("--interpreter-libs="):
            var attached: Optional[String] = None
            if arg.startswith("--interpreter-libs="):
                attached = String(arg[byte=19:])
            var taken = _take_flag_value(
                args, i, String("--interpreter-libs"), attached
            )
            if not taken[0]:
                return _make_parse_error(taken[2].copy())
            config.interpreter_libs.append(taken[1].copy())
            continue

        if arg == "--output-format" or arg.startswith("--output-format="):
            var attached: Optional[String] = None
            if arg.startswith("--output-format="):
                attached = String(arg[byte=16:])
            var taken = _take_flag_value(
                args, i, String("--output-format"), attached
            )
            if not taken[0]:
                return _make_parse_error(taken[2].copy())
            if taken[1] != "human" and taken[1] != "json":
                return _make_parse_error(
                    String(
                        "mo-check: invalid --output-format (expected 'human' or"
                        " 'json'): ",
                        taken[1],
                    )
                )
            config.output_format = taken[1].copy()
            continue

        if arg == "--cache-dir" or arg.startswith("--cache-dir="):
            var attached: Optional[String] = None
            if arg.startswith("--cache-dir="):
                attached = String(arg[byte=12:])
            var taken = _take_flag_value(
                args, i, String("--cache-dir"), attached
            )
            if not taken[0]:
                return _make_parse_error(taken[2].copy())
            config.cache_dir = taken[1].copy()
            continue

        if arg == "--jobs" or arg.startswith("--jobs="):
            var attached: Optional[String] = None
            if arg.startswith("--jobs="):
                attached = String(arg[byte=7:])
            var taken = _take_flag_value(args, i, String("--jobs"), attached)
            if not taken[0]:
                return _make_parse_error(taken[2].copy())
            if case .some(jobs_u) = _parse_uint64_strict(taken[1]):
                if jobs_u > UInt64(1024):
                    return _make_parse_error(
                        String(
                            "mo-check: invalid --jobs (expected 0..1024): ",
                            taken[1],
                        )
                    )
                config.jobs = Int(jobs_u)
            else:
                return _make_parse_error(
                    String(
                        "mo-check: invalid --jobs (expected non-negative"
                        " integer): ",
                        taken[1],
                    )
                )
            continue

        if arg == "-j" or arg.startswith("-j"):
            var attached: Optional[String] = None
            if arg.byte_length() > 2:
                attached = String(arg[byte=2:])
            var taken = _take_flag_value(args, i, String("-j"), attached)
            if not taken[0]:
                return _make_parse_error(taken[2].copy())
            if case .some(jobs_u) = _parse_uint64_strict(taken[1]):
                if jobs_u > UInt64(1024):
                    return _make_parse_error(
                        String(
                            "mo-check: invalid -j (expected 0..1024): ",
                            taken[1],
                        )
                    )
                config.jobs = Int(jobs_u)
            else:
                return _make_parse_error(
                    String(
                        "mo-check: invalid -j (expected non-negative integer): ",
                        taken[1],
                    )
                )
            continue

        if arg.startswith("-"):
            return _make_parse_error(
                String("mo-check: unknown option: ", arg)
            )

        config.target_paths.append(arg)
        i += 1

    if config.show_help:
        return CliParseResult(
            ok=True,
            exit_code=0,
            error_message=String(""),
            config=config^,
        )

    if len(config.target_paths) == 0:
        return _make_parse_error(
            String("mo-check: no input paths specified (use --help for usage)")
        )

    return CliParseResult(
        ok=True,
        exit_code=0,
        error_message=String(""),
        config=config^,
    )


def _canonicalize_or_norm(path: String) -> String:
    if path.byte_length() == 0:
        return String("")
    if exists(path):
        try:
            return realpath(path)
        except:
            return normpath(path)
    return normpath(path)


def _is_mojo_filename(name: String) -> Bool:
    return name.endswith(".mojo") or name.endswith(".🔥")


def _is_skipped_dir_name(name: String) -> Bool:
    return (
        name == ".pixi"
        or name == ".git"
        or name == "build"
        or name == "__pycache__"
        or name == ".mojo_cache"
    )


def _collect_mojo_files_in_dir(
    dir_path: String,
    mut out_files: List[String],
    mut visited_dirs: Set[String],
    mut seen_files: Set[String],
) raises:
    var canon_dir = _canonicalize_or_norm(dir_path)
    if canon_dir.byte_length() > 0:
        if canon_dir in visited_dirs:
            return
        visited_dirs.add(canon_dir^)
    var entries = listdir(dir_path)
    sort(entries)
    for i in range(len(entries)):
        var name = entries[i]
        var full = join(dir_path, name)
        if isdir(full):
            if _is_skipped_dir_name(name):
                continue
            _collect_mojo_files_in_dir(
                full, out_files, visited_dirs, seen_files
            )
        elif isfile(full) and _is_mojo_filename(name):
            var canon_file = _canonicalize_or_norm(full)
            var dedup_key = canon_file if canon_file.byte_length() > 0 else full
            if dedup_key not in seen_files:
                seen_files.add(dedup_key^)
                out_files.append(full)


def _format_summary_output(
    summary: CheckSummary,
    output_format: String,
    diagnostic_format: String = "",
    max_notes_per_diagnostic: Int = 10,
) -> String:
    if output_format == "json":
        return summary.diags.render_json_v1(
            summary.exit_code,
            "mo-check",
            max_notes_per_diagnostic,
            files_checked=summary.files_checked,
        )
    if diagnostic_format == "json":
        return summary.diags.render_modular_json(
            summary.file_sources, max_notes_per_diagnostic
        )
    return render_human_summary(summary, max_notes_per_diagnostic)


def run_cli_with_args(args: List[String]) -> CliRunOutput:
    """Execute CLI logic on explicit argument list without exiting the process."""
    var parsed = parse_cli_args(args)
    if not parsed.ok:
        return CliRunOutput(
            exit_code=parsed.exit_code,
            stdout_text=String(""),
            stderr_text=parsed.error_message,
        )

    if parsed.config.show_help:
        return CliRunOutput(
            exit_code=0,
            stdout_text=usage_text(),
            stderr_text=String(""),
        )

    var check_files = List[String]()
    var visited_dirs = Set[String]()
    var seen_files = Set[String]()
    for i in range(len(parsed.config.target_paths)):
        var target = parsed.config.target_paths[i]
        if target.byte_length() == 0 or not exists(target):
            return CliRunOutput(
                exit_code=2,
                stdout_text=String(""),
                stderr_text=String("mo-check: path does not exist: ", target),
            )
        if isfile(target):
            var canon_file = _canonicalize_or_norm(target)
            var dedup_key = (
                canon_file if canon_file.byte_length() > 0 else target
            )
            if dedup_key not in seen_files:
                seen_files.add(dedup_key^)
                check_files.append(target)
        elif isdir(target):
            try:
                _collect_mojo_files_in_dir(
                    target, check_files, visited_dirs, seen_files
                )
            except e:
                return CliRunOutput(
                    exit_code=2,
                    stdout_text=String(""),
                    stderr_text=String(
                        "mo-check: failed to scan directory '",
                        target,
                        "': ",
                        String(e),
                    ),
                )
        else:
            return CliRunOutput(
                exit_code=2,
                stdout_text=String(""),
                stderr_text=String(
                    "mo-check: path is not a file or directory: ", target
                ),
            )

    if (
        parsed.config.diagnostic_format == "json"
        and parsed.config.use_mlir_diagnostics
    ):
        return CliRunOutput(
            exit_code=1,
            stdout_text=String(
                '{"kind":"error","message":"--diagnostic-format=json is incompatible with --use-mlir-diagnostics=true"}'
            ),
            stderr_text=String(""),
        )

    var checker_cfg = parsed.config.to_checker_config()
    var engine = CheckerEngine(checker_cfg.copy())
    var summary = engine.check_paths(check_files, checker_cfg)
    var rendered = _format_summary_output(
        summary,
        parsed.config.output_format,
        parsed.config.diagnostic_format,
        parsed.config.max_notes_per_diagnostic,
    )
    return CliRunOutput(
        exit_code=summary.exit_code,
        stdout_text=rendered^,
        stderr_text=String(""),
    )


def run_cli() -> Int:
    """Parse process argv, print outputs, and return process exit code."""
    var raw_args = argv()
    var args = List[String]()
    for i in range(1, len(raw_args)):
        args.append(String(raw_args[i]))

    var out = run_cli_with_args(args)
    if out.stdout_text.byte_length() > 0:
        print(out.stdout_text, flush=True)
    if out.stderr_text.byte_length() > 0:
        print(out.stderr_text, file=stderr, flush=True)
    return out.exit_code
