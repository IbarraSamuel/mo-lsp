"""Unit tests for mo-check CLI argument parsing, validation, and JSON v1 output."""

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.cli.main import (
    DEFAULT_LOOP_UNROLL_WARN_THRESHOLD,
    parse_cli_args,
    run_cli_with_args,
    usage_text,
)
from mo_check.syntax.parser import MAX_PARSE_EXPR_DEPTH
from mo_check.diag.render import (
    count_deduplicated_errors_warnings,
    escape_json_string,
    render_json,
    render_json_diagnostics,
)
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.ir.ids import FileId, FileSpan


def _assert_parse_error(args: List[String]) raises:
    var res = parse_cli_args(args)
    assert_false(res.ok)
    assert_equal(res.exit_code, 2)
    assert_true(res.error_message.byte_length() > 0)


def test_parse_defaults() raises:
    var res = parse_cli_args(["cmd/mo_check_cli.mojo", "src/mo_check"])
    assert_true(res.ok)
    assert_equal(res.exit_code, 0)
    assert_equal(len(res.config.include_roots), 0)
    assert_equal(len(res.config.defines), 0)
    assert_false(res.config.strict_origins)
    assert_false(res.config.ignore_incompatible_precompiled_file_errors)
    assert_true(res.config.expected_mlir_checksum is None)
    assert_false(res.config.disable_prebuilt_packages)
    assert_equal(
        res.config.loop_unrolling_warn_threshold,
        DEFAULT_LOOP_UNROLL_WARN_THRESHOLD,
    )
    assert_false(res.config.allow_comptime_ffi)
    assert_equal(len(res.config.interpreter_libs), 0)
    assert_equal(res.config.output_format, "human")
    assert_false(res.config.warnings_as_errors)
    assert_equal(res.config.target_triple, "")
    assert_false(res.config.strict_target_asserts)
    assert_false(res.config.show_help)
    assert_equal(len(res.config.target_paths), 2)
    assert_equal(res.config.target_paths[0], "cmd/mo_check_cli.mojo")
    assert_equal(res.config.target_paths[1], "src/mo_check")


def test_parse_all_flags() raises:
    var args: List[String] = [
        "-I",
        "src",
        "-Ivendor/lib",
        "-D",
        "DEBUG",
        "-DMODE=fast",
        "--strict-origins",
        "--ignore-incompatible-precompiled-file-errors",
        "--expected-mlir-checksum",
        "deadBEEF09",
        "--disable-prebuilt-packages",
        "--loop-unrolling-warn-threshold",
        "1024",
        "--allow-comptime-ffi",
        "--interpreter-libs",
        "/tmp/liba.dylib",
        "--interpreter-libs=/tmp/libb.dylib",
        "--output-format",
        "json",
        "--target",
        "x86_64-unknown-linux-gnu",
        "--strict-target-asserts",
        "--warnings-as-errors",
        "cmd/mo_check_cli.mojo",
    ]
    var res = parse_cli_args(args)
    assert_true(res.ok)
    assert_equal(res.exit_code, 0)
    assert_equal(len(res.config.include_roots), 2)
    assert_equal(res.config.include_roots[0], "src")
    assert_equal(res.config.include_roots[1], "vendor/lib")
    assert_equal(len(res.config.defines), 2)
    assert_equal(res.config.defines[0], "DEBUG")
    assert_equal(res.config.defines[1], "MODE=fast")
    assert_true(res.config.strict_origins)
    assert_true(res.config.ignore_incompatible_precompiled_file_errors)
    if case .some(ck) = res.config.expected_mlir_checksum:
        assert_equal(ck, "deadBEEF09")
    else:
        assert_true(False)
    assert_true(res.config.disable_prebuilt_packages)
    assert_equal(res.config.loop_unrolling_warn_threshold, UInt64(1024))
    assert_true(res.config.allow_comptime_ffi)
    assert_equal(len(res.config.interpreter_libs), 2)
    assert_equal(res.config.interpreter_libs[0], "/tmp/liba.dylib")
    assert_equal(res.config.interpreter_libs[1], "/tmp/libb.dylib")
    assert_equal(res.config.output_format, "json")
    assert_equal(res.config.target_triple, "x86_64-unknown-linux-gnu")
    assert_true(res.config.strict_target_asserts)
    assert_true(res.config.warnings_as_errors)
    assert_equal(len(res.config.target_paths), 1)
    assert_equal(res.config.target_paths[0], "cmd/mo_check_cli.mojo")


def test_parse_equals_forms_and_double_dash() raises:
    var args: List[String] = [
        "--expected-mlir-checksum=cafe1234",
        "--loop-unrolling-warn-threshold=0",
        "--output-format=json",
        "--",
        "-dash-file.mojo",
        "--help",
    ]
    var res = parse_cli_args(args)
    assert_true(res.ok)
    assert_false(res.config.show_help)
    assert_equal(res.config.loop_unrolling_warn_threshold, UInt64(0))
    assert_equal(res.config.output_format, "json")
    if case .some(ck) = res.config.expected_mlir_checksum:
        assert_equal(ck, "cafe1234")
    else:
        assert_true(False)
    assert_equal(len(res.config.target_paths), 2)
    assert_equal(res.config.target_paths[0], "-dash-file.mojo")
    assert_equal(res.config.target_paths[1], "--help")


def test_parse_help_flags() raises:
    var r1 = parse_cli_args(["--help"])
    assert_true(r1.ok)
    assert_equal(r1.exit_code, 0)
    assert_true(r1.config.show_help)

    var r2 = parse_cli_args(["-h"])
    assert_true(r2.ok)
    assert_equal(r2.exit_code, 0)
    assert_true(r2.config.show_help)

    var out = run_cli_with_args(["--help"])
    assert_equal(out.exit_code, 0)
    assert_true(out.stdout_text.startswith("Usage: mo-check"))
    assert_true("--target <triple>" in out.stdout_text)
    assert_true("--strict-target-asserts" in out.stdout_text)
    assert_equal(out.stderr_text, "")


def test_parse_validation_errors_exit_2() raises:
    _assert_parse_error(List[String]())
    _assert_parse_error(["--unknown-flag", "cmd/mo_check_cli.mojo"])
    _assert_parse_error(["-I"])
    _assert_parse_error(["-D"])
    _assert_parse_error(["-D", "=1", "cmd/mo_check_cli.mojo"])
    _assert_parse_error(["-D=1", "cmd/mo_check_cli.mojo"])
    _assert_parse_error(["--expected-mlir-checksum"])
    _assert_parse_error(
        ["--expected-mlir-checksum", "not_hex", "cmd/mo_check_cli.mojo"]
    )
    _assert_parse_error(["--expected-mlir-checksum=", "cmd/mo_check_cli.mojo"])
    _assert_parse_error(["--loop-unrolling-warn-threshold"])
    _assert_parse_error(
        ["--loop-unrolling-warn-threshold", "abc", "cmd/mo_check_cli.mojo"]
    )
    _assert_parse_error(
        ["--loop-unrolling-warn-threshold", "-1", "cmd/mo_check_cli.mojo"]
    )
    _assert_parse_error(["--interpreter-libs"])
    _assert_parse_error(["--output-format"])
    _assert_parse_error(["--output-format", "xml", "cmd/mo_check_cli.mojo"])
    _assert_parse_error(["--target"])
    _assert_parse_error(["--target=", "cmd/mo_check_cli.mojo"])
    _assert_parse_error(
        ["--target", "bogus-triple-xyz", "cmd/mo_check_cli.mojo"]
    )
    _assert_parse_error(["--target=mips-unknown-elf", "cmd/mo_check_cli.mojo"])


def test_run_cli_nonexistent_path_exit_2() raises:
    var out = run_cli_with_args(
        ["--output-format", "json", "/nonexistent/mo_check_missing_path.mojo"]
    )
    assert_equal(out.exit_code, 2)
    assert_equal(out.stdout_text, "")
    assert_true(out.stderr_text.startswith("mo-check: path does not exist:"))


def test_run_cli_valid_path_human_and_json() raises:
    var json_out = run_cli_with_args(
        ["--output-format", "json", "-I", "src", "cmd/mo_check_cli.mojo"]
    )
    assert_equal(json_out.exit_code, 0)
    assert_equal(
        json_out.stdout_text,
        '{"schema_version":1,"tool":"mo-check","exit_code":0,"summary":{"errors":0,"warnings":0},"diagnostics":[]}',
    )
    assert_equal(json_out.stderr_text, "")

    var human_out = run_cli_with_args(["-I", "src", "cmd/mo_check_cli.mojo"])
    assert_equal(human_out.exit_code, 0)
    assert_equal(
        human_out.stdout_text,
        "Checked 1 target(s): 0 error(s), 0 warning(s)",
    )
    assert_equal(human_out.stderr_text, "")


def test_render_json_and_rfc8259_escaping() raises:
    assert_equal(
        render_json(0, 0, 0),
        '{"schema_version":1,"tool":"mo-check","exit_code":0,"summary":{"errors":0,"warnings":0},"diagnostics":[]}',
    )
    assert_equal(
        render_json(1, 2, 3),
        '{"schema_version":1,"tool":"mo-check","exit_code":1,"summary":{"errors":2,"warnings":3},"diagnostics":[]}',
    )
    assert_equal(
        escape_json_string('a"b\\c\nd\re\tf\x08\x0c\x01'),
        'a\\"b\\\\c\\nd\\re\\tf\\b\\f\\u0001',
    )


def test_cli_summary_counts_match_deduplicated_diagnostics() raises:
    var diag = DiagnosticEngine()
    var sp = FileSpan(FileId(0), 0, 5)
    _ = diag.emit("E-DUP", sp, "duplicate err", DiagnosticSeverity.error)
    _ = diag.emit("E-DUP", sp, "duplicate err", DiagnosticSeverity.error)
    _ = diag.emit("W-DUP", sp, "duplicate warn", DiagnosticSeverity.warning)
    _ = diag.emit("W-DUP", sp, "duplicate warn", DiagnosticSeverity.warning)

    assert_equal(diag.committed_error_count(), 2)
    assert_equal(diag.committed_warning_count(), 2)
    var counts = count_deduplicated_errors_warnings(diag)
    assert_equal(counts[0], 1)
    assert_equal(counts[1], 1)

    var paths: List[String] = ["a.mojo"]
    var srcs: List[String] = ["var x = 1\n"]
    var rendered = render_json_diagnostics(
        1, counts[0], counts[1], diag, paths, srcs
    )
    assert_true('"summary":{"errors":1,"warnings":1}' in rendered)


def _rm_tmp_dir(p: String) raises:
    from std.os import listdir, remove, rmdir
    from std.os.path import exists, isdir, join

    if not exists(p):
        return
    if isdir(p):
        var items = listdir(p)
        for i in range(len(items)):
            _rm_tmp_dir(join(p, items[i]))
        rmdir(p)
    else:
        remove(p)


def test_run_cli_phase2_import_error_and_cycle_json() raises:
    var tmp_dir = "build/test_tmp_cli_p2"
    from std.os import makedirs
    from std.os.path import join

    _rm_tmp_dir(tmp_dir)
    makedirs(tmp_dir, exist_ok=True)
    try:
        var fpath = join(tmp_dir, "cycle_and_missing.mojo")
        with open(fpath, "w") as fh:
            fh.write("import missing_mod_xyz\ncomptime A = B\ncomptime B = A\n")
        var out = run_cli_with_args(["--output-format", "json", fpath])
        assert_equal(out.exit_code, 1)
        assert_true('"code":"import-not-found"' in out.stdout_text)
        assert_true('"code":"recursive-decl-cycle"' in out.stdout_text)
        assert_equal(out.stderr_text, "")
    finally:
        _rm_tmp_dir(tmp_dir)


def test_run_cli_target_triple_and_strict_target_asserts() raises:
    # 1. All supported triples parse cleanly in both --target <v> and --target=<v> forms
    var valid_triples: List[String] = [
        "arm64-apple-darwin",
        "aarch64-apple-darwin",
        "x86_64-apple-darwin",
        "x86_64-unknown-linux-gnu",
        "x86_64-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "arm64-linux-gnu",
        "nvptx64-nvidia-cuda",
        "amdgcn-amd-amdhsa",
    ]
    for i in range(len(valid_triples)):
        var tr = valid_triples[i]
        var r1 = parse_cli_args(["--target", tr, "cmd/mo_check_cli.mojo"])
        assert_true(r1.ok)
        assert_equal(r1.config.target_triple, tr)
        var r2 = parse_cli_args(["--target=" + tr, "cmd/mo_check_cli.mojo"])
        assert_true(r2.ok)
        assert_equal(r2.config.target_triple, tr)

    # 2. Invalid --target exits with code 2 and clear stderr message
    var bad_out = run_cli_with_args(
        ["--target", "unknown-arch-os", "cmd/mo_check_cli.mojo"]
    )
    assert_equal(bad_out.exit_code, 2)
    assert_equal(bad_out.stdout_text, "")
    assert_true("invalid --target triple" in bad_out.stderr_text)

    # 3. End-to-end --target & --strict-target-asserts behavior
    var tmp_dir = "build/test_tmp_cli_target"
    from std.os import makedirs
    from std.os.path import join

    _rm_tmp_dir(tmp_dir)
    makedirs(tmp_dir, exist_ok=True)
    try:
        var linux_guard_path = join(tmp_dir, "linux_guard.mojo")
        with open(linux_guard_path, "w") as fh:
            fh.write(
                "from std.sys import CompilationTarget\n\n"
                "def epoll_stub() -> Int:\n"
                '    comptime assert CompilationTarget.is_linux(), "epoll is'
                ' Linux-only"\n'
                "    return 0\n"
            )
        # macOS default (non-strict): uncalled Linux-only guard quietly prunes -> exit 0
        var mac_relaxed = run_cli_with_args(
            ["--target", "arm64-apple-darwin", linux_guard_path]
        )
        assert_equal(mac_relaxed.exit_code, 0)

        # macOS with --strict-target-asserts: emits comptime-assert-failed -> exit 1
        var mac_strict = run_cli_with_args(
            [
                "--target",
                "arm64-apple-darwin",
                "--strict-target-asserts",
                "--output-format",
                "json",
                linux_guard_path,
            ]
        )
        assert_equal(mac_strict.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in mac_strict.stdout_text)

        # Linux with --strict-target-asserts: is_linux() is True -> exit 0
        var lin_strict = run_cli_with_args(
            [
                "--target",
                "x86_64-unknown-linux-gnu",
                "--strict-target-asserts",
                linux_guard_path,
            ]
        )
        assert_equal(lin_strict.exit_code, 0)

        # Non-platform comptime assert still fails even without --strict-target-asserts
        var non_plat_path = join(tmp_dir, "non_platform_assert.mojo")
        with open(non_plat_path, "w") as fh:
            fh.write(
                "def bad() -> Int:\n"
                '    comptime assert False, "always fails"\n'
                "    return 0\n"
            )
        var non_plat_out = run_cli_with_args(
            [
                "--target",
                "arm64-apple-darwin",
                "--output-format",
                "json",
                non_plat_path,
            ]
        )
        assert_equal(non_plat_out.exit_code, 1)
        assert_true(
            '"code":"comptime-assert-failed"' in non_plat_out.stdout_text
        )
    finally:
        _rm_tmp_dir(tmp_dir)


def test_parse_and_run_max_expr_nesting_depth_flag() raises:
    var def_res = parse_cli_args(["foo.mojo"])
    assert_true(def_res.ok)
    assert_equal(def_res.config.max_expr_nesting_depth, MAX_PARSE_EXPR_DEPTH)
    assert_equal(def_res.config.max_expr_nesting_depth, 1000)
    assert_true("--max-expr-nesting-depth" in usage_text())

    var sp_res = parse_cli_args(["--max-expr-nesting-depth", "64", "foo.mojo"])
    assert_true(sp_res.ok)
    assert_equal(sp_res.config.max_expr_nesting_depth, 64)

    var eq_res = parse_cli_args(["--max-expr-nesting-depth=128", "foo.mojo"])
    assert_true(eq_res.ok)
    assert_equal(eq_res.config.max_expr_nesting_depth, 128)

    _assert_parse_error(["--max-expr-nesting-depth", "0", "foo.mojo"])
    _assert_parse_error(["--max-expr-nesting-depth", "-5", "foo.mojo"])
    _assert_parse_error(["--max-expr-nesting-depth", "abc", "foo.mojo"])
    _assert_parse_error(["--max-expr-nesting-depth"])

    var tmp_dir = "build/test_tmp_cli_nesting_depth"
    from std.os import makedirs
    from std.os.path import join

    _rm_tmp_dir(tmp_dir)
    makedirs(tmp_dir, exist_ok=True)
    try:
        var p_ok = join(tmp_dir, "nest_ok.mojo")
        var p_bad = join(tmp_dir, "nest_bad.mojo")
        with open(p_ok, "w") as fh:
            fh.write("def f():\n    var x = ((((1))))\n    _ = x\n")
        with open(p_bad, "w") as fh:
            fh.write(
                "def f():\n    var x = ((((((((((((1))))))))))))\n    _ = x\n"
            )

        var out_ok = run_cli_with_args(["--max-expr-nesting-depth", "8", p_ok])
        assert_equal(out_ok.exit_code, 0)

        var out_bad = run_cli_with_args(
            ["--max-expr-nesting-depth", "8", "--output-format", "json", p_bad]
        )
        assert_equal(out_bad.exit_code, 1)
        assert_true('"code":"E-PARSE-NESTING-LIMIT"' in out_bad.stdout_text)
    finally:
        _rm_tmp_dir(tmp_dir)


def test_parse_strict_generic_exclusivity_flag() raises:
    var def_res = parse_cli_args(["foo.mojo"])
    assert_true(def_res.ok)
    assert_false(def_res.config.strict_generic_exclusivity)
    assert_true("--strict-generic-exclusivity" in usage_text())

    var strict_res = parse_cli_args(
        ["--strict-generic-exclusivity", "foo.mojo"]
    )
    assert_true(strict_res.ok)
    assert_true(strict_res.config.strict_generic_exclusivity)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_cli", filter)
    runner.run("test_parse_defaults", test_parse_defaults)
    runner.run("test_parse_all_flags", test_parse_all_flags)
    runner.run(
        "test_parse_equals_forms_and_double_dash",
        test_parse_equals_forms_and_double_dash,
    )
    runner.run("test_parse_help_flags", test_parse_help_flags)
    runner.run(
        "test_parse_validation_errors_exit_2",
        test_parse_validation_errors_exit_2,
    )
    runner.run(
        "test_run_cli_nonexistent_path_exit_2",
        test_run_cli_nonexistent_path_exit_2,
    )
    runner.run(
        "test_run_cli_valid_path_human_and_json",
        test_run_cli_valid_path_human_and_json,
    )
    runner.run(
        "test_render_json_and_rfc8259_escaping",
        test_render_json_and_rfc8259_escaping,
    )
    runner.run(
        "test_cli_summary_counts_match_deduplicated_diagnostics",
        test_cli_summary_counts_match_deduplicated_diagnostics,
    )
    runner.run(
        "test_run_cli_phase2_import_error_and_cycle_json",
        test_run_cli_phase2_import_error_and_cycle_json,
    )
    runner.run(
        "test_run_cli_target_triple_and_strict_target_asserts",
        test_run_cli_target_triple_and_strict_target_asserts,
    )
    runner.run(
        "test_parse_and_run_max_expr_nesting_depth_flag",
        test_parse_and_run_max_expr_nesting_depth_flag,
    )
    runner.run(
        "test_parse_strict_generic_exclusivity_flag",
        test_parse_strict_generic_exclusivity_flag,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
