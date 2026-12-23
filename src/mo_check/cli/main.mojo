"""CLI frontend argument parser and Phase 6 driver delegation for bin/mo-check."""

from std.collections import Dict, List, Optional, Set
from std.os import listdir
from std.os.path import exists, isdir, isfile, join
from std.sys import argv, stderr
from mo_check.diag.engine import DiagnosticEngine
from mo_check.diag.render import (
    count_deduplicated_errors_warnings,
    render_human_diagnostics,
    render_json_diagnostics,
)
from mo_check.driver.checker import CheckerConfig, CheckerDriver
from mo_check.eval.comptime_ffi import ComptimeFFIPolicy
from mo_check.eval.target_env import TargetDescriptor
from mo_check.ir.ids import FileId, FileSpan
from mo_check.loader.module_loader import canonicalize_or_norm
from mo_check.syntax.parser import MAX_PARSE_EXPR_DEPTH

comptime DEFAULT_LOOP_UNROLL_WARN_THRESHOLD: UInt64 = 65536
comptime _CLI_BATCH_TRIGGER: Int = 320
comptime _CLI_BATCH_SIZE: Int = 4
comptime _CLI_BATCH_MAX_BYTES: Int = 160_000


@fieldwise_init
struct CliConfig(Copyable, Movable):
    """Parsed CLI options and target paths for mo-check."""

    var include_roots: List[String]
    var defines: List[String]
    var strict_origins: Bool
    var strict_generic_exclusivity: Bool
    var ignore_incompatible_precompiled_file_errors: Bool
    var expected_mlir_checksum: Optional[String]
    var disable_prebuilt_packages: Bool
    var loop_unrolling_warn_threshold: UInt64
    var allow_comptime_ffi: Bool
    var ffi_policy: ComptimeFFIPolicy
    var interpreter_libs: List[String]
    var output_format: String
    var warnings_as_errors: Bool
    var target_triple: String
    var strict_target_asserts: Bool
    var max_expr_nesting_depth: Int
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
        self.loop_unrolling_warn_threshold = DEFAULT_LOOP_UNROLL_WARN_THRESHOLD
        self.allow_comptime_ffi = False
        self.ffi_policy = ComptimeFFIPolicy.cli_opt_in_typed
        self.interpreter_libs = List[String]()
        self.output_format = "human"
        self.warnings_as_errors = False
        self.target_triple = ""
        self.strict_target_asserts = False
        self.max_expr_nesting_depth = MAX_PARSE_EXPR_DEPTH
        self.show_help = False
        self.target_paths = List[String]()


@fieldwise_init
struct CliParseResult(Copyable, Movable):
    """Result of parsing CLI arguments."""

    var ok: Bool
    var exit_code: Int
    var error_message: String
    var config: CliConfig


@fieldwise_init
struct CliRunOutput(Copyable, Movable):
    """Captured CLI execution output for in-process testing and main()."""

    var exit_code: Int
    var stdout_text: String
    var stderr_text: String


def usage_text() -> String:
    """Return help/usage text for bin/mo-check."""
    return (
        "Usage: mo-check [options] <paths...>\n\nOptions:\n  -I <root>         "
        "                             Add module search root (repeatable)\n  -D"
        " KEY[=VAL]                                   Define comptime symbol"
        " for std.sys.defines (repeatable)\n  --strict-origins                 "
        "              Treat unsafe origin erasure / static coercion warnings"
        " as errors\n  --strict-generic-exclusivity                     "
        "Enforce strict generic exclusivity (opaque nested origins & assoc"
        " origin coverage)\n  --ignore-incompatible-precompiled-file-errors"
        "  Bypass"
        " MPKG version/checksum compatibility checks\n "
        " --expected-mlir-checksum <hex>                 Override expected MLIR"
        " checksum for precompiled files\n  --disable-prebuilt-packages        "
        "            Disable precompiled .mojoc/.mojopkg package lookup\n "
        " --loop-unrolling-warn-threshold <N>            Comptime loop"
        " unrolling warning threshold (default: 65536)\n "
        " --max-expr-nesting-depth <N>                   Maximum expression"
        " nesting depth in parser (default: 1000)\n  --allow-comptime-ffi "
        "                          Allow C FFI calls inside the comptime"
        " interpreter\n  --interpreter-libs <path>                     "
        " Additional shared library path for comptime FFI (repeatable)\n "
        " --output-format <human|json>                   Diagnostic output"
        " format (default: human)\n  --target <triple>                         "
        "     Compilation target triple (e.g. x86_64-unknown-linux-gnu,"
        " arm64-apple-darwin, nvptx64-nvidia-cuda, amdgcn-amd-amdhsa)\n "
        " --strict-target-asserts                        Emit errors for failed"
        " platform-guard comptime asserts in uncalled bodies\n "
        " --warnings-as-errors                           Treat warnings as"
        " errors (exit code 1)\n  -h, --help                                   "
        "  Show this help message and exit\n  --                               "
        "              End of options\n"
    )


def _is_hex_string(s: String) -> Bool:
    var n = s.byte_length()
    if n == 0:
        return False
    var bytes = s.as_bytes()
    for i in range(n):
        var b = bytes[i]
        var is_digit = b >= 48 and b <= 57
        var is_upper = b >= 65 and b <= 70
        var is_lower = b >= 97 and b <= 102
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
        if b < 48 or b > 57:
            return None
        var digit = UInt64(b - 48)
        if acc > (max_u64 - digit) // 10:
            return None
        acc = acc * 10 + digit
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
                "",
                "mo-check: empty value for option " + flag_name,
            )
        idx += 1
        return (True, val, "")
    if idx + 1 >= len(args):
        return (
            False,
            "",
            "mo-check: missing value for option " + flag_name,
        )
    var next_val = args[idx + 1]
    if next_val.byte_length() == 0:
        return (
            False,
            "",
            "mo-check: empty value for option " + flag_name,
        )
    idx += 2
    return (True, next_val, "")


def parse_cli_args(args: List[String]) -> CliParseResult:
    """Parse CLI arguments (excluding argv[0]) into CliParseResult."""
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

        if arg == "--allow-comptime-ffi":
            config.allow_comptime_ffi = True
            i += 1
            continue

        if arg == "--warnings-as-errors":
            config.warnings_as_errors = True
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
            var taken = _take_flag_value(args, i, "--target", attached)
            if not taken[0]:
                return _make_parse_error(taken[2])
            if TargetDescriptor.from_triple(taken[1]) is None:
                return _make_parse_error(
                    "mo-check: invalid --target triple '"
                    + taken[1]
                    + "' (supported: "
                    + TargetDescriptor.supported_triples_summary()
                    + ")"
                )
            config.target_triple = taken[1]
            continue

        if arg == "-I" or arg.startswith("-I"):
            var attached: Optional[String] = None
            if arg.byte_length() > 2:
                attached = String(arg[byte=2:])
            var taken = _take_flag_value(args, i, "-I", attached)
            if not taken[0]:
                return _make_parse_error(taken[2])
            config.include_roots.append(taken[1])
            continue

        if arg == "-D" or arg.startswith("-D"):
            var attached: Optional[String] = None
            if arg.byte_length() > 2:
                attached = String(arg[byte=2:])
            var taken = _take_flag_value(args, i, "-D", attached)
            if not taken[0]:
                return _make_parse_error(taken[2])
            if not _is_valid_define(taken[1]):
                return _make_parse_error(
                    "mo-check: invalid -D define (expected KEY[=VAL]): "
                    + taken[1]
                )
            config.defines.append(taken[1])
            continue

        if arg == "--expected-mlir-checksum" or arg.startswith(
            "--expected-mlir-checksum="
        ):
            var attached: Optional[String] = None
            if arg.startswith("--expected-mlir-checksum="):
                attached = String(arg[byte=25:])
            var taken = _take_flag_value(
                args, i, "--expected-mlir-checksum", attached
            )
            if not taken[0]:
                return _make_parse_error(taken[2])
            if not _is_hex_string(taken[1]):
                return _make_parse_error(
                    "mo-check: invalid --expected-mlir-checksum (expected hex"
                    " string): "
                    + taken[1]
                )
            config.expected_mlir_checksum = taken[1]
            continue

        if arg == "--loop-unrolling-warn-threshold" or arg.startswith(
            "--loop-unrolling-warn-threshold="
        ):
            var attached: Optional[String] = None
            if arg.startswith("--loop-unrolling-warn-threshold="):
                attached = String(arg[byte=32:])
            var taken = _take_flag_value(
                args, i, "--loop-unrolling-warn-threshold", attached
            )
            if not taken[0]:
                return _make_parse_error(taken[2])
            var parsed_num = _parse_uint64_strict(taken[1])
            if case .some(threshold) = parsed_num:
                config.loop_unrolling_warn_threshold = threshold
            else:
                return _make_parse_error(
                    "mo-check: invalid --loop-unrolling-warn-threshold"
                    " (expected non-negative integer): "
                    + taken[1]
                )
            continue

        if arg == "--max-expr-nesting-depth" or arg.startswith(
            "--max-expr-nesting-depth="
        ):
            var attached: Optional[String] = None
            if arg.startswith("--max-expr-nesting-depth="):
                attached = String(arg[byte=25:])
            var taken = _take_flag_value(
                args, i, "--max-expr-nesting-depth", attached
            )
            if not taken[0]:
                return _make_parse_error(taken[2])
            var parsed_num = _parse_uint64_strict(taken[1])
            if case .some(depth_u) = parsed_num:
                if depth_u == 0 or depth_u > 100000:
                    return _make_parse_error(
                        "mo-check: invalid --max-expr-nesting-depth (expected"
                        " positive integer): "
                        + taken[1]
                    )
                config.max_expr_nesting_depth = Int(depth_u)
            else:
                return _make_parse_error(
                    "mo-check: invalid --max-expr-nesting-depth (expected"
                    " positive integer): "
                    + taken[1]
                )
            continue

        if arg == "--interpreter-libs" or arg.startswith("--interpreter-libs="):
            var attached: Optional[String] = None
            if arg.startswith("--interpreter-libs="):
                attached = String(arg[byte=19:])
            var taken = _take_flag_value(
                args, i, "--interpreter-libs", attached
            )
            if not taken[0]:
                return _make_parse_error(taken[2])
            config.interpreter_libs.append(taken[1])
            continue

        if arg == "--output-format" or arg.startswith("--output-format="):
            var attached: Optional[String] = None
            if arg.startswith("--output-format="):
                attached = String(arg[byte=16:])
            var taken = _take_flag_value(args, i, "--output-format", attached)
            if not taken[0]:
                return _make_parse_error(taken[2])
            if taken[1] != "human" and taken[1] != "json":
                return _make_parse_error(
                    "mo-check: invalid --output-format (expected 'human' or"
                    " 'json'): "
                    + taken[1]
                )
            config.output_format = taken[1]
            continue

        if arg.startswith("-"):
            return _make_parse_error("mo-check: unknown option: " + arg)

        config.target_paths.append(arg)
        i += 1

    if config.show_help:
        return CliParseResult(
            ok=True,
            exit_code=0,
            error_message="",
            config=config^,
        )

    if len(config.target_paths) == 0:
        return _make_parse_error(
            "mo-check: no input paths specified (use --help for usage)"
        )

    return CliParseResult(
        ok=True,
        exit_code=0,
        error_message="",
        config=config^,
    )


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
    var canon_dir = canonicalize_or_norm(dir_path)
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
            var canon_file = canonicalize_or_norm(full)
            var dedup_key = canon_file if canon_file.byte_length() > 0 else full
            if dedup_key not in seen_files:
                seen_files.add(dedup_key^)
                out_files.append(full)


def _remap_diag_span(
    span: FileSpan,
    batch_paths: List[String],
    batch_sources: List[String],
    mut path_to_fid: Dict[String, FileId],
    mut merged_paths: List[String],
    mut merged_sources: List[String],
) -> FileSpan:
    if not span.file.is_valid() or Int(span.file.raw) >= len(batch_paths):
        return span
    var raw_path = batch_paths[Int(span.file.raw)]
    var canon = canonicalize_or_norm(raw_path)
    var key = canon if canon.byte_length() > 0 else raw_path
    if case .some(existing_fid) = path_to_fid.find(key):
        return FileSpan(existing_fid, span.start_byte, span.end_byte)
    var new_fid = FileId(UInt32(len(merged_paths)))
    merged_paths.append(raw_path.copy())
    if Int(span.file.raw) < len(batch_sources):
        merged_sources.append(batch_sources[Int(span.file.raw)].copy())
    else:
        merged_sources.append(String(""))
    path_to_fid[key] = new_fid
    return FileSpan(new_fid, span.start_byte, span.end_byte)


def _run_one_cli_batch(
    checker_cfg: CheckerConfig,
    var file_paths: List[String],
    var file_sources: List[String],
    mut merged_diag: DiagnosticEngine,
    mut path_to_fid: Dict[String, FileId],
    mut merged_paths: List[String],
    mut merged_sources: List[String],
):
    """Run one bounded CLI batch in its own scope so batch arenas reclaim before the next batch.
    """
    var result = CheckerDriver.check_files(
        checker_cfg, file_paths^, file_sources^
    )
    var dedup = result.diag.deduplicated_committed_indices()
    for di in range(len(dedup)):
        ref rec = result.diag.records[Int(dedup[di])]
        var new_span = _remap_diag_span(
            rec.span,
            result.file_paths,
            result.file_sources,
            path_to_fid,
            merged_paths,
            merged_sources,
        )
        var new_did = merged_diag.emit_committed(
            rec.code,
            new_span,
            rec.message,
            rec.severity,
            rec.custom_else_msg.copy(),
        )
        for ni in range(len(rec.notes)):
            var nsp = _remap_diag_span(
                rec.notes[ni].span,
                result.file_paths,
                result.file_sources,
                path_to_fid,
                merged_paths,
                merged_sources,
            )
            merged_diag.add_note(new_did, nsp, rec.notes[ni].message)


def _run_cli_batched(
    checker_cfg: CheckerConfig,
    check_files: List[String],
    output_format: String,
    warnings_as_errors: Bool,
) -> CliRunOutput:
    """Runs large multi-file CLI checks in file-count and byte-budgeted batches
    to keep peak RSS well under 250 MiB while merging and deduplicating all
    diagnostics."""
    var merged_diag = DiagnosticEngine()
    var path_to_fid = Dict[String, FileId]()
    var merged_paths = List[String]()
    var merged_sources = List[String]()

    var next_idx = 0
    var has_pending = False
    var pending_path = String("")
    var pending_src = String("")
    while has_pending or next_idx < len(check_files):
        var file_paths = List[String](capacity=_CLI_BATCH_SIZE)
        var file_sources = List[String](capacity=_CLI_BATCH_SIZE)
        var batch_bytes = 0
        if has_pending:
            var p = String("")
            var s = String("")
            swap(p, pending_path)
            swap(s, pending_src)
            batch_bytes += s.byte_length()
            file_paths.append(p^)
            file_sources.append(s^)
            has_pending = False

        while len(file_paths) < _CLI_BATCH_SIZE and next_idx < len(check_files):
            var fpath = check_files[next_idx]
            var src: String
            try:
                with open(fpath, "r") as fh:
                    src = fh.read()
            except e:
                return CliRunOutput(
                    exit_code=2,
                    stdout_text="",
                    stderr_text="mo-check: unable to read file '"
                    + fpath
                    + "': "
                    + String(e),
                )
            next_idx += 1
            var src_len = src.byte_length()
            if (
                len(file_paths) > 0
                and batch_bytes + src_len > _CLI_BATCH_MAX_BYTES
            ):
                pending_path = fpath^
                pending_src = src^
                has_pending = True
                break
            batch_bytes += src_len
            file_paths.append(fpath^)
            file_sources.append(src^)

        _run_one_cli_batch(
            checker_cfg,
            file_paths^,
            file_sources^,
            merged_diag,
            path_to_fid,
            merged_paths,
            merged_sources,
        )

    var counts = count_deduplicated_errors_warnings(merged_diag)
    var errors = counts[0]
    var warnings = counts[1]
    var exit_code = 0
    if errors > 0 or (warnings_as_errors and warnings > 0):
        exit_code = 1
    if output_format == "json":
        return CliRunOutput(
            exit_code=exit_code,
            stdout_text=render_json_diagnostics(
                exit_code,
                errors,
                warnings,
                merged_diag,
                merged_paths,
                merged_sources,
            ),
            stderr_text="",
        )
    return CliRunOutput(
        exit_code=exit_code,
        stdout_text=render_human_diagnostics(
            len(check_files),
            errors,
            warnings,
            merged_diag,
            merged_paths,
            merged_sources,
        ),
        stderr_text="",
    )


def run_cli_with_args(args: List[String]) -> CliRunOutput:
    """Execute CLI logic on explicit argument list without process exit."""
    var parsed = parse_cli_args(args)
    if not parsed.ok:
        return CliRunOutput(
            exit_code=parsed.exit_code,
            stdout_text="",
            stderr_text=parsed.error_message,
        )

    if parsed.config.show_help:
        return CliRunOutput(
            exit_code=0,
            stdout_text=usage_text(),
            stderr_text="",
        )

    var check_files = List[String]()
    var visited_dirs = Set[String]()
    var seen_files = Set[String]()
    for i in range(len(parsed.config.target_paths)):
        var target = parsed.config.target_paths[i]
        if target.byte_length() == 0 or not exists(target):
            return CliRunOutput(
                exit_code=2,
                stdout_text="",
                stderr_text="mo-check: path does not exist: " + target,
            )
        if isfile(target):
            var canon_file = canonicalize_or_norm(target)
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
                    stdout_text="",
                    stderr_text="mo-check: failed to scan directory '"
                    + target
                    + "': "
                    + String(e),
                )
        else:
            return CliRunOutput(
                exit_code=2,
                stdout_text="",
                stderr_text="mo-check: path is not a file or directory: "
                + target,
            )

    var checker_cfg = CheckerConfig(
        include_roots=parsed.config.include_roots.copy(),
        defines=parsed.config.defines.copy(),
        strict_origins=parsed.config.strict_origins,
        strict_generic_exclusivity=parsed.config.strict_generic_exclusivity,
        ignore_incompatible_precompiled_file_errors=parsed.config.ignore_incompatible_precompiled_file_errors,
        expected_mlir_checksum=parsed.config.expected_mlir_checksum.copy(),
        expected_mojo_version=None,
        disable_prebuilt_packages=parsed.config.disable_prebuilt_packages,
        loop_unrolling_warn_threshold=parsed.config.loop_unrolling_warn_threshold,
        allow_comptime_ffi=parsed.config.allow_comptime_ffi,
        ffi_policy=parsed.config.ffi_policy,
        interpreter_libs=parsed.config.interpreter_libs.copy(),
        warnings_as_errors=parsed.config.warnings_as_errors,
        target_triple=parsed.config.target_triple.copy(),
        strict_target_asserts=parsed.config.strict_target_asserts,
        max_expr_nesting_depth=parsed.config.max_expr_nesting_depth,
        target_paths=parsed.config.target_paths.copy(),
    )
    if (
        not checker_cfg.disable_prebuilt_packages
        and len(check_files) > _CLI_BATCH_TRIGGER
    ):
        return _run_cli_batched(
            checker_cfg,
            check_files,
            parsed.config.output_format,
            parsed.config.warnings_as_errors,
        )

    var file_paths = List[String]()
    var file_sources = List[String]()

    for idx in range(len(check_files)):
        var fpath = check_files[idx]
        var src: String
        try:
            with open(fpath, "r") as fh:
                src = fh.read()
        except e:
            return CliRunOutput(
                exit_code=2,
                stdout_text="",
                stderr_text="mo-check: unable to read file '"
                + fpath
                + "': "
                + String(e),
            )
        file_paths.append(fpath)
        file_sources.append(src^)

    var result = CheckerDriver.check_files(
        checker_cfg, file_paths^, file_sources^
    )
    var errors = result.error_count
    var warnings = result.warning_count
    var exit_code = result.exit_code

    if parsed.config.output_format == "json":
        return CliRunOutput(
            exit_code=exit_code,
            stdout_text=render_json_diagnostics(
                exit_code,
                errors,
                warnings,
                result.diag,
                result.file_paths,
                result.file_sources,
            ),
            stderr_text="",
        )

    return CliRunOutput(
        exit_code=exit_code,
        stdout_text=render_human_diagnostics(
            len(check_files),
            errors,
            warnings,
            result.diag,
            result.file_paths,
            result.file_sources,
        ),
        stderr_text="",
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
