"""Unit tests for `mo_v4.engine` and `mo_v4.cli` (flags, exit codes, JSON v1, parallel batching, BaseImage cache, hello-world timing)."""

from std.collections import List
from std.os import listdir, mkdir, remove
from std.os.path import exists, isdir, join
from std.time import perf_counter_ns

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
)
from mo_v4.base import CancelToken, TextSpan
from mo_v4.cli import (
    CliConfig,
    parse_cli_args,
    run_cli_with_args,
    usage_text,
)
from mo_v4.engine import (
    CheckerConfig,
    CheckerEngine,
    CheckSummary,
    DEFAULT_LOOP_UNROLL_WARN_THRESHOLD,
    DEFAULT_MAX_EXPR_NESTING_DEPTH,
    load_or_build_base_image,
)
from mo_v4.mojoc_base import posix_getpid


def _tmp_root(tag: String) -> String:
    return String("/tmp/mo_v4_test_cli_", tag, "_", posix_getpid())


def _mkdir_p(path: String):
    if not exists(path):
        try:
            mkdir(path)
        except:
            pass


def _write_text(path: String, text: String) raises:
    with open(path, "w") as fh:
        fh.write(text)


def _rm_tree_shallow(dir_path: String):
    if not exists(dir_path):
        return
    if not isdir(dir_path):
        try:
            remove(dir_path)
        except:
            pass
        return
    try:
        var entries = listdir(dir_path)
        for i in range(len(entries)):
            var p = join(dir_path, entries[i])
            if isdir(p):
                _rm_tree_shallow(p)
            else:
                try:
                    remove(p)
                except:
                    pass
        remove(dir_path)
    except:
        pass


def test_cli_flag_parsing() raises:
    var args = List[String]()
    args.append("-I")
    args.append("src")
    args.append("-Ilib")
    args.append("-D")
    args.append("FOO=1")
    args.append("-DBAR")
    args.append("--strict-origins")
    args.append("--strict-generic-exclusivity")
    args.append("--ignore-incompatible-precompiled-file-errors")
    args.append("--expected-mlir-checksum=deadBEEF0123")
    args.append("--disable-prebuilt-packages")
    args.append("--loop-unrolling-warn-threshold")
    args.append("1024")
    args.append("--max-expr-nesting-depth=256")
    args.append("--allow-comptime-ffi")
    args.append("--interpreter-libs")
    args.append("/usr/lib/libfoo.so")
    args.append("--output-format=json")
    args.append("--target")
    args.append("x86_64-unknown-linux-gnu")
    args.append("--strict-target-asserts")
    args.append("--warnings-as-errors")
    args.append("--cache-dir")
    args.append("/tmp/custom-cache")
    args.append("-j4")
    args.append("--")
    args.append("-weird-name.mojo")

    var parsed = parse_cli_args(args)
    assert_true(parsed.ok, parsed.error_message)
    assert_equal(parsed.exit_code, 0)
    assert_equal(len(parsed.config.include_roots), 2)
    assert_equal(parsed.config.include_roots[0], "src")
    assert_equal(parsed.config.include_roots[1], "lib")
    assert_equal(len(parsed.config.defines), 2)
    assert_equal(parsed.config.defines[0], "FOO=1")
    assert_equal(parsed.config.defines[1], "BAR")
    assert_true(parsed.config.strict_origins)
    assert_true(parsed.config.strict_generic_exclusivity)
    assert_true(parsed.config.ignore_incompatible_precompiled_file_errors)
    assert_true(Bool(parsed.config.expected_mlir_checksum))
    assert_equal(parsed.config.expected_mlir_checksum.value(), "deadBEEF0123")
    assert_true(parsed.config.disable_prebuilt_packages)
    assert_equal(parsed.config.loop_unrolling_warn_threshold, UInt64(1024))
    assert_equal(parsed.config.max_expr_nesting_depth, 256)
    assert_true(parsed.config.allow_comptime_ffi)
    assert_equal(len(parsed.config.interpreter_libs), 1)
    assert_equal(parsed.config.interpreter_libs[0], "/usr/lib/libfoo.so")
    assert_equal(parsed.config.output_format, "json")
    assert_equal(parsed.config.target_triple, "x86_64-unknown-linux-gnu")
    assert_true(parsed.config.strict_target_asserts)
    assert_true(parsed.config.warnings_as_errors)
    assert_equal(parsed.config.cache_dir, "/tmp/custom-cache")
    assert_equal(parsed.config.jobs, 4)
    assert_equal(len(parsed.config.target_paths), 1)
    assert_equal(parsed.config.target_paths[0], "-weird-name.mojo")

    # Defaults check.
    var dcfg = CliConfig()
    assert_equal(
        dcfg.loop_unrolling_warn_threshold, DEFAULT_LOOP_UNROLL_WARN_THRESHOLD
    )
    assert_equal(dcfg.max_expr_nesting_depth, DEFAULT_MAX_EXPR_NESTING_DEPTH)
    assert_equal(dcfg.output_format, "human")
    assert_equal(dcfg.jobs, 0)

    # `--jobs=8` and `-j 2`.
    var j_args = List[String]()
    j_args.append("--jobs=8")
    j_args.append("a.mojo")
    var jp = parse_cli_args(j_args)
    assert_true(jp.ok)
    assert_equal(jp.config.jobs, 8)

    var h_args = List[String]()
    h_args.append("--help")
    var hp = parse_cli_args(h_args)
    assert_true(hp.ok)
    assert_true(hp.config.show_help)
    assert_true("Usage: mo-check" in usage_text())
    assert_true("--cache-dir" in usage_text())
    assert_true("--jobs" in usage_text())


def test_cli_parse_errors_exit_2() raises:
    # No input paths.
    var empty = List[String]()
    var r0 = parse_cli_args(empty)
    assert_false(r0.ok)
    assert_equal(r0.exit_code, 2)

    # Unknown flag.
    var unk = List[String]()
    unk.append("--not-a-flag")
    var r1 = parse_cli_args(unk)
    assert_false(r1.ok)
    assert_equal(r1.exit_code, 2)

    # Invalid output format.
    var fmt = List[String]()
    fmt.append("--output-format=yaml")
    fmt.append("a.mojo")
    var r2 = parse_cli_args(fmt)
    assert_false(r2.ok)
    assert_equal(r2.exit_code, 2)

    # Invalid target triple.
    var tgt = List[String]()
    tgt.append("--target")
    tgt.append("invalid-triple-xyz")
    tgt.append("a.mojo")
    var r3 = parse_cli_args(tgt)
    assert_false(r3.ok)
    assert_equal(r3.exit_code, 2)

    # Invalid -D starting with '='.
    var darg = List[String]()
    darg.append("-D=bad")
    darg.append("a.mojo")
    var r4 = parse_cli_args(darg)
    assert_false(r4.ok)
    assert_equal(r4.exit_code, 2)

    # Invalid checksum.
    var ck = List[String]()
    ck.append("--expected-mlir-checksum")
    ck.append("not-hex!")
    ck.append("a.mojo")
    var r5 = parse_cli_args(ck)
    assert_false(r5.ok)
    assert_equal(r5.exit_code, 2)

    # Invalid jobs.
    var jb = List[String]()
    jb.append("-j")
    jb.append("abc")
    jb.append("a.mojo")
    var r6 = parse_cli_args(jb)
    assert_false(r6.ok)
    assert_equal(r6.exit_code, 2)

    # Nonexistent path -> exit code 2.
    var miss = List[String]()
    miss.append("--disable-prebuilt-packages")
    miss.append("/tmp/mo_v4_definitely_missing_file_987654.mojo")
    var rm = run_cli_with_args(miss)
    assert_equal(rm.exit_code, 2)
    assert_true("does not exist" in rm.stderr_text)


def test_cli_json_schema_v1_and_exit_codes() raises:
    var root = _tmp_root("json")
    _rm_tree_shallow(root)
    _mkdir_p(root)
    try:
        var clean_path = join(root, "clean.mojo")
        _write_text(
            clean_path,
            "def main():\n    print(\"hello world\")\n",
        )
        var clean_args = List[String]()
        clean_args.append("--disable-prebuilt-packages")
        clean_args.append("--output-format")
        clean_args.append("json")
        clean_args.append(clean_path)
        var clean_out = run_cli_with_args(clean_args)
        assert_equal(clean_out.exit_code, 0, clean_out.stdout_text)
        assert_true(
            clean_out.stdout_text.startswith(
                '{"schema_version":1,"tool":"mo-check","exit_code":0,"summary":{"errors":0,"warnings":0},"diagnostics":[]}'
            ),
            clean_out.stdout_text,
        )

        # Syntax error -> exit 1 and JSON schema v1 diagnostic entry.
        var bad_path = join(root, "bad.mojo")
        _write_text(
            bad_path,
            "def broken(x: Int\n    print(x)\n",
        )
        var bad_args = List[String]()
        bad_args.append("--disable-prebuilt-packages")
        bad_args.append("--output-format=json")
        bad_args.append(bad_path)
        var bad_out = run_cli_with_args(bad_args)
        assert_equal(bad_out.exit_code, 1, bad_out.stdout_text)
        assert_true('"schema_version":1' in bad_out.stdout_text)
        assert_true('"tool":"mo-check"' in bad_out.stdout_text)
        assert_true('"exit_code":1' in bad_out.stdout_text)
        assert_true('"severity":"error"' in bad_out.stdout_text)
        assert_true('"custom_else_message":null' in bad_out.stdout_text)
        assert_true('"span":{"file":"' in bad_out.stdout_text)
        assert_true('"notes":[]' in bad_out.stdout_text)

        # Human output includes caret snippet and summary line.
        var human_args = List[String]()
        human_args.append("--disable-prebuilt-packages")
        human_args.append(bad_path)
        var human_out = run_cli_with_args(human_args)
        assert_equal(human_out.exit_code, 1)
        assert_true("error [" in human_out.stdout_text)
        assert_true("Checked 1 target(s):" in human_out.stdout_text)

        # Warnings-as-errors contract via CheckSummary.refresh_counts.
        var warn_sum = CheckSummary()
        _ = warn_sum.diags.emit_warning(
            String("test-warn"),
            String("sample warning"),
            TextSpan(String("w.mojo"), UInt32(0), UInt32(1), UInt32(1), UInt32(1)),
        )
        warn_sum.refresh_counts(warnings_as_errors=False)
        assert_equal(warn_sum.warnings, 1)
        assert_equal(warn_sum.exit_code, 0)
        warn_sum.refresh_counts(warnings_as_errors=True)
        assert_equal(warn_sum.exit_code, 1)
    finally:
        _rm_tree_shallow(root)


def test_parallel_batch_checking_deterministic() raises:
    var root = _tmp_root("par")
    _rm_tree_shallow(root)
    _mkdir_p(root)
    try:
        var n_files = 16
        for i in range(n_files):
            var p = join(root, String("mod_", i, ".mojo"))
            if (i % 4) == 0:
                _write_text(
                    p,
                    String("def f_", i, "(x: Int\n    var y = x\n"),
                )
            else:
                _write_text(
                    p,
                    String("def f_", i, "(x: Int) -> Int:\n    return x + ", i, "\n"),
                )

        var seq_args = List[String]()
        seq_args.append("--disable-prebuilt-packages")
        seq_args.append("--output-format=json")
        seq_args.append("-j")
        seq_args.append("1")
        seq_args.append(root)
        var seq_out = run_cli_with_args(seq_args)

        var par_args = List[String]()
        par_args.append("--disable-prebuilt-packages")
        par_args.append("--output-format=json")
        par_args.append("-j")
        par_args.append("4")
        par_args.append(root)
        var par_out = run_cli_with_args(par_args)

        assert_equal(seq_out.exit_code, 1)
        assert_equal(par_out.exit_code, 1)
        assert_equal(
            par_out.stdout_text,
            seq_out.stdout_text,
            "parallel JSON output must match sequential byte-for-byte",
        )
    finally:
        _rm_tree_shallow(root)


def test_single_file_text_and_cancel() raises:
    var cfg = CheckerConfig()
    cfg.disable_prebuilt_packages = True
    var engine = CheckerEngine(cfg^)

    var fid = engine.file_id_for_path(String("/mem/snippet.mojo"))
    var ok_res = engine.check_single_file_text(
        fid,
        String("def add(a: Int, b: Int) -> Int:\n    return a + b\n"),
        UInt64(1),
        String("/mem/snippet.mojo"),
    )
    assert_false(ok_res.cancelled)
    assert_equal(ok_res.errors, 0)
    assert_true(ok_res.item_count >= 1)

    var err_res = engine.check_single_file_text(
        fid,
        String("def broken(a: Int\n"),
        UInt64(2),
        String("/mem/snippet.mojo"),
    )
    assert_false(err_res.cancelled)
    assert_true(err_res.errors >= 1)

    var tok = CancelToken.new(UInt64(1))
    tok.cancel()
    var can_res = engine.check_single_file_text(
        fid,
        String("def add(a: Int, b: Int) -> Int:\n    return a + b\n"),
        UInt64(3),
        String("/mem/snippet.mojo"),
        cancel=tok,
    )
    assert_true(can_res.cancelled)


def test_base_image_cache_and_hello_world_timing() raises:
    var root = _tmp_root("cache")
    var cache_dir = join(root, "moimg_cache")
    _rm_tree_shallow(root)
    _mkdir_p(root)
    try:
        var hello_path = join(root, "hello.mojo")
        _write_text(
            hello_path,
            "def main():\n    print(\"hello world\")\n",
        )

        # 1. Cold build into fresh cache directory.
        var cold = load_or_build_base_image(cache_dir=cache_dir)
        assert_equal(cold.error_message, "", cold.error_message)
        assert_true(Bool(cold.image), "expected std.mojoc BaseImage to load")
        assert_false(cold.cache_hit)
        assert_true(exists(cold.cache_path), "expected .moimg file written")

        # 2. Warm mmap reuse (< 1 ms typical).
        var warm = load_or_build_base_image(cache_dir=cache_dir)
        assert_equal(warm.error_message, "", warm.error_message)
        assert_true(Bool(warm.image))
        assert_true(warm.cache_hit)
        assert_equal(warm.cache_path, cold.cache_path)

        # 3. Full CLI warm hello-world timing (using warm BaseImage cache).
        var args = List[String]()
        args.append("--cache-dir")
        args.append(cache_dir)
        args.append(hello_path)
        var t0 = perf_counter_ns()
        var out = run_cli_with_args(args)
        var wall_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
        assert_equal(out.exit_code, 0, out.stderr_text + "\n" + out.stdout_text)
        assert_true("0 error(s)" in out.stdout_text, out.stdout_text)

        # Print timing telemetry for coordinator report.
        print(
            "cli_v4_bench:",
            "cold_build_ms=",
            cold.build_ms,
            "warm_mmap_us=",
            warm.open_us,
            "warm_hello_ms=",
            wall_ms,
            "cache_path=",
            warm.cache_path,
        )
    finally:
        _rm_tree_shallow(root)


def main() raises:
    var runner = TestRunner("cli_v4")
    runner.run("test_cli_flag_parsing", test_cli_flag_parsing)
    runner.run("test_cli_parse_errors_exit_2", test_cli_parse_errors_exit_2)
    runner.run(
        "test_cli_json_schema_v1_and_exit_codes",
        test_cli_json_schema_v1_and_exit_codes,
    )
    runner.run(
        "test_parallel_batch_checking_deterministic",
        test_parallel_batch_checking_deterministic,
    )
    runner.run(
        "test_single_file_text_and_cancel",
        test_single_file_text_and_cancel,
    )
    runner.run(
        "test_base_image_cache_and_hello_world_timing",
        test_base_image_cache_and_hello_world_timing,
    )
    runner.finish()
