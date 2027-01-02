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
from mo_v4.base import (
    CancelToken,
    Diagnostic,
    FNV1A_64_OFFSET_BASIS,
    FileLineIndex,
    INVALID_RAW_ID,
    StringInterner,
    TextSpan,
    fnv1a_64_extend,
    fnv1a_64_u32,
    fnv1a_64_u64,
)
from mo_v4.cli import (
    CliConfig,
    parse_cli_args,
    run_cli_with_args,
    usage_text,
)
from mo_v4.core_ir import (
    FLAT_FORMAT_VERSION,
    IMPORT_FLAG_MODULE,
    IMPORT_FLAG_RESOLVED,
    IMPORT_FLAG_WILDCARD,
)
from mo_v4.engine import (
    CheckerConfig,
    CheckerEngine,
    CheckSummary,
    DEFAULT_LOOP_UNROLL_WARN_THRESHOLD,
    DEFAULT_MAX_EXPR_NESTING_DEPTH,
    load_or_build_base_image,
)
from mo_v4.engine.driver import (
    _BASE_IMAGE_SCHEMA_SALT,
    _has_sibling_import_conflict,
    _resolve_file_working_dir,
    _resolve_include_roots,
)
from mo_v4.mojoc_base import (
    MODULAR_SOURCE_TAG,
    base_image_cache_path,
    detect_active_std_mojoc_header,
    find_default_std_mojoc_path,
    posix_getenv,
    posix_getpid,
)
from mo_v4.resolve import parse_imports_from_cst
from mo_v4.syntax import (
    PARSE_FULL,
    SyntaxKind,
    extract_item_tree_from_tree,
    parse_source,
)
from mo_v4.vfs import InMemoryFileSystem, VfsStore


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
            'def main():\n    print("hello world")\n',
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
                '{"schema_version":1,"tool":"mo-check","exit_code":0,"summary":{"errors":0,"warnings":0,"files":1},"diagnostics":[]}'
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
            TextSpan(
                String("w.mojo"), UInt32(0), UInt32(1), UInt32(1), UInt32(1)
            ),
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
                    String(
                        "def f_",
                        i,
                        "(x: Int) -> Int:\n    return x + ",
                        i,
                        "\n",
                    ),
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
            'def main():\n    print("hello world")\n',
        )

        # 1. Cold build into fresh cache directory (schema mov4-base-v10), ignoring stale v8.
        assert_equal(String(_BASE_IMAGE_SCHEMA_SALT), "mov4-base-v10")
        var std_p_opt = find_default_std_mojoc_path()
        var hdr_opt = detect_active_std_mojoc_header()
        assert_true(Bool(std_p_opt) and Bool(hdr_opt))
        var hdr = hdr_opt.value().copy()
        var ver_s = hdr.mojo_version.display()
        if ver_s.byte_length() == 0 or ver_s == "0.0.0":
            ver_s = String(MODULAR_SOURCE_TAG)
        var v8_h = FNV1A_64_OFFSET_BASIS
        v8_h = fnv1a_64_extend(v8_h, String("mov4-base-v8").as_bytes())
        v8_h = fnv1a_64_u32(v8_h, FLAT_FORMAT_VERSION)
        v8_h = fnv1a_64_extend(v8_h, MODULAR_SOURCE_TAG.as_bytes())
        v8_h = fnv1a_64_u32(v8_h, UInt32(hdr.format_version))
        v8_h = fnv1a_64_u64(v8_h, hdr.uncompressed_size)
        v8_h = fnv1a_64_extend(v8_h, hdr.mlir_checksum.as_bytes())
        v8_h = fnv1a_64_extend(v8_h, hdr.mojo_version.display().as_bytes())
        v8_h = fnv1a_64_extend(v8_h, std_p_opt.value().as_bytes())
        var stale_v8 = base_image_cache_path(ver_s, v8_h, cache_dir)
        _mkdir_p(cache_dir)
        _write_text(stale_v8, "STALE_V8")
        var cold = load_or_build_base_image(cache_dir=cache_dir)
        assert_equal(cold.error_message, "", cold.error_message)
        assert_true(Bool(cold.image), "expected std.mojoc BaseImage to load")
        assert_false(cold.cache_hit)
        assert_true(exists(cold.cache_path), "expected .moimg file written")
        assert_true(cold.cache_path.endswith(".moimg"), cold.cache_path)
        assert_true(
            cold.cache_path != stale_v8, "must not reuse stale v8 cache salt"
        )

        # Verify v2 cache image carries populated body operands/callee_decl/param_expr/sub-regions.
        ref cold_img = cold.image.value()
        assert_true(
            len(cold_img.operands()) > 0, "expected populated SEC_OPERANDS"
        )
        assert_true(cold_img.op_count() > 0, "expected populated SEC_OPS")
        assert_true(
            cold_img.param_expr_count() > 0,
            "expected populated SEC_PARAM_EXPRS",
        )
        assert_true(
            cold_img.region_count() > 0, "expected populated SEC_REGIONS"
        )
        var saw_callee = False
        var saw_param_expr = False
        var saw_subregion = False
        var ops_span = cold_img.ops()
        for oi in range(len(ops_span)):
            var op = ops_span[oi]
            if op.callee_decl != INVALID_RAW_ID:
                saw_callee = True
            if op.param_expr != INVALID_RAW_ID:
                saw_param_expr = True
            if op.region_count > UInt32(0):
                saw_subregion = True
            if saw_callee and saw_param_expr and saw_subregion:
                break
        assert_true(saw_callee, "expected BaseImage op with callee_decl")
        assert_true(saw_param_expr, "expected BaseImage op with param_expr")
        assert_true(saw_subregion, "expected BaseImage op with sub-region")
        assert_true(
            cold_img.import_count() > 0, "expected populated SEC_IMPORTS"
        )
        var mods_span = cold_img.modules()
        var prelude_init_id = INVALID_RAW_ID
        var os_init_id = INVALID_RAW_ID
        var strategy_init_id = INVALID_RAW_ID
        for mi in range(len(mods_span)):
            var mq = cold_img.get_str(mods_span[mi].qualified_name_sym)
            if mq == "std.prelude.__init__":
                prelude_init_id = mods_span[mi].module_id
            elif mq == "std.os.__init__":
                os_init_id = mods_span[mi].module_id
            elif mq == "std.testing.prop.strategy.__init__":
                strategy_init_id = mods_span[mi].module_id
        assert_true(
            prelude_init_id != INVALID_RAW_ID, "expected std.prelude.__init__"
        )
        assert_true(os_init_id != INVALID_RAW_ID, "expected std.os.__init__")
        assert_true(
            strategy_init_id != INVALID_RAW_ID,
            "expected std.testing.prop.strategy.__init__",
        )
        var prel_imps = cold_img.imports_for_module(prelude_init_id)
        assert_true(
            len(prel_imps) >= 160,
            String(
                "expected >=160 std.prelude.__init__ imports, got ",
                len(prel_imps),
            ),
        )
        var os_imps = cold_img.imports_for_module(os_init_id)
        var saw_os_path = False
        var saw_os_listdir = False
        for ii in range(len(os_imps)):
            var rec = os_imps[ii]
            var exp_nm = cold_img.get_str(rec.export_name_sym)
            var src_mod = cold_img.get_str(rec.source_module_sym)
            if exp_nm == "path" and (
                rec.flags & (IMPORT_FLAG_MODULE | IMPORT_FLAG_RESOLVED)
            ) == (IMPORT_FLAG_MODULE | IMPORT_FLAG_RESOLVED):
                saw_os_path = True
            if (
                exp_nm == "listdir"
                and rec.relative_level == UInt16(1)
                and src_mod == "os"
            ):
                saw_os_listdir = True
        assert_true(
            saw_os_path, "expected std.os.__init__ module import `path`"
        )
        assert_true(
            saw_os_listdir,
            "expected std.os.__init__ relative import `listdir` from `os`",
        )
        var strat_imps = cold_img.imports_for_module(strategy_init_id)
        var strat_wc = 0
        for ii in range(len(strat_imps)):
            if (strat_imps[ii].flags & IMPORT_FLAG_WILDCARD) != UInt16(0):
                strat_wc += 1
        assert_equal(
            strat_wc,
            3,
            "expected 3 wildcard imports in std.testing.prop.strategy.__init__",
        )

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


def _has_diag_code(records: List[Diagnostic], code: StaticString) -> Bool:
    for i in range(len(records)):
        if records[i].code == code:
            return True
    return False


def _count_diag_code(records: List[Diagnostic], code: StaticString) -> Int:
    var n = 0
    for i in range(len(records)):
        if records[i].code == code:
            n += 1
    return n


def _has_diag_msg(records: List[Diagnostic], substr: StaticString) -> Bool:
    for i in range(len(records)):
        if substr in records[i].message:
            return True
    return False


def _dump_diags(records: List[Diagnostic]) -> String:
    var out = String("")
    for i in range(len(records)):
        if i > 0:
            out += " | "
        out += String(
            records[i].span.line,
            ":",
            records[i].span.col,
            " [",
            records[i].code,
            "] ",
            records[i].message,
        )
    return out^


def test_lifetimes_and_match_end_to_end() raises:
    var cfg = CheckerConfig()
    cfg.disable_prebuilt_packages = True
    var engine = CheckerEngine(cfg^)

    # 1. Exclusivity conflict: mut+mut on same var.
    var f1 = engine.file_id_for_path(String("/mem/excl_bad.mojo"))
    var r1 = engine.check_single_file_text(
        f1,
        String(
            "def take_two(mut x: Int, mut y: Int):\n"
            "    x += 1\n"
            "    y += 1\n"
            "def main():\n"
            "    var v = 5\n"
            "    take_two(v, v)\n"
        ),
        UInt64(1),
        String("/mem/excl_bad.mojo"),
    )
    assert_true(
        _has_diag_code(r1.diags.records, "E_EXCLUSIVITY_CONFLICT"),
        String(
            "expected E_EXCLUSIVITY_CONFLICT, got: ",
            _dump_diags(r1.diags.records),
        ),
    )

    # 2. Disjoint field mut+mut and dual read -> 0 errors.
    var f2 = engine.file_id_for_path(String("/mem/excl_ok.mojo"))
    var r2 = engine.check_single_file_text(
        f2,
        String(
            "struct TwoFields:\n"
            "    var a: Int\n"
            "    var b: Int\n"
            "    def __init__(out self, a: Int, b: Int):\n"
            "        self.a = a\n"
            "        self.b = b\n"
            "def swap_two(mut x: Int, mut y: Int):\n"
            "    var t = x\n"
            "    x = y\n"
            "    y = t\n"
            "def read_two(x: Int, y: Int):\n"
            "    _ = x + y\n"
            "def main():\n"
            "    var a = 1\n"
            "    var b = 2\n"
            "    swap_two(a, b)\n"
            "    read_two(a, a)\n"
            "    var tf = TwoFields(3, 4)\n"
            "    swap_two(tf.a, tf.b)\n"
        ),
        UInt64(1),
        String("/mem/excl_ok.mojo"),
    )
    assert_equal(r2.errors, 0, _dump_diags(r2.diags.records))

    # 3. Use-before-init -> E_USE_UNINIT.
    var f3 = engine.file_id_for_path(String("/mem/uninit.mojo"))
    var r3 = engine.check_single_file_text(
        f3,
        String("def main():\n    var x: Int\n    print(x)\n"),
        UInt64(1),
        String("/mem/uninit.mojo"),
    )
    assert_true(
        _has_diag_code(r3.diags.records, "E_USE_UNINIT"),
        String("expected E_USE_UNINIT, got: ", _dump_diags(r3.diags.records)),
    )

    # 4. Diamond if/else initializing x on both arms -> 0 errors.
    var f4 = engine.file_id_for_path(String("/mem/diamond_ok.mojo"))
    var r4 = engine.check_single_file_text(
        f4,
        String(
            "def f(c: Bool) -> Int:\n"
            "    var x: Int\n"
            "    if c:\n"
            "        x = 1\n"
            "    else:\n"
            "        x = 2\n"
            "    return x\n"
        ),
        UInt64(1),
        String("/mem/diamond_ok.mojo"),
    )
    assert_equal(r4.errors, 0, _dump_diags(r4.diags.records))

    # 5. Use-after-move -> E_USE_AFTER_MOVE.
    var f5 = engine.file_id_for_path(String("/mem/uam.mojo"))
    var r5 = engine.check_single_file_text(
        f5,
        String(
            "def main():\n"
            '    var s = String("hi")\n'
            "    var t = s^\n"
            "    _ = len(s.bytes()) + len(t.bytes())\n"
        ),
        UInt64(1),
        String("/mem/uam.mojo"),
    )
    assert_true(
        _has_diag_code(r5.diags.records, "E_USE_AFTER_MOVE"),
        String(
            "expected E_USE_AFTER_MOVE, got: ", _dump_diags(r5.diags.records)
        ),
    )

    # 6. Linear type abandoned vs consumed.
    var f6a = engine.file_id_for_path(String("/mem/linear_bad.mojo"))
    var r6a = engine.check_single_file_text(
        f6a,
        String(
            'struct Handle(not Deinitable else "must close", Movable):\n'
            "    var fd: Int\n"
            "    def __init__(out self, fd: Int):\n"
            "        self.fd = fd\n"
            "    def close(deinit self):\n"
            "        pass\n"
            "def main():\n"
            "    var h = Handle(1)\n"
        ),
        UInt64(1),
        String("/mem/linear_bad.mojo"),
    )
    assert_true(
        _has_diag_code(r6a.diags.records, "E_LINEAR_ABANDONED"),
        String(
            "expected E_LINEAR_ABANDONED, got: ", _dump_diags(r6a.diags.records)
        ),
    )
    assert_true(
        _has_diag_msg(r6a.diags.records, "must close"),
        String(
            "expected custom else message, got: ",
            _dump_diags(r6a.diags.records),
        ),
    )

    var f6b = engine.file_id_for_path(String("/mem/linear_ok.mojo"))
    var r6b = engine.check_single_file_text(
        f6b,
        String(
            'struct Handle(not Deinitable else "must close", Movable):\n'
            "    var fd: Int\n"
            "    def __init__(out self, fd: Int):\n"
            "        self.fd = fd\n"
            "    def close(deinit self):\n"
            "        pass\n"
            "def main():\n"
            "    var h = Handle(1)\n"
            "    h.close()\n"
        ),
        UInt64(1),
        String("/mem/linear_ok.mojo"),
    )
    assert_equal(r6b.errors, 0, _dump_diags(r6b.diags.records))

    # 7. Non-exhaustive match warning vs exhaustive match.
    var f7a = engine.file_id_for_path(String("/mem/match_warn.mojo"))
    var r7a = engine.check_single_file_text(
        f7a,
        String(
            "enum Tri:\n"
            "    case A\n"
            "    case B\n"
            "    case C\n"
            "def f(t: Tri) -> Int:\n"
            "    match t:\n"
            "        case .A:\n"
            "            return 1\n"
            "        case .B:\n"
            "            return 2\n"
            "    return 0\n"
        ),
        UInt64(1),
        String("/mem/match_warn.mojo"),
    )
    assert_true(
        _has_diag_code(r7a.diags.records, "W_NON_EXHAUSTIVE_MATCH"),
        String(
            "expected W_NON_EXHAUSTIVE_MATCH, got: ",
            _dump_diags(r7a.diags.records),
        ),
    )

    var f7b = engine.file_id_for_path(String("/mem/match_ok.mojo"))
    var r7b = engine.check_single_file_text(
        f7b,
        String(
            "enum Tri:\n"
            "    case A\n"
            "    case B\n"
            "    case C\n"
            "def f(t: Tri) -> Int:\n"
            "    match t:\n"
            "        case .A:\n"
            "            return 1\n"
            "        case .B:\n"
            "            return 2\n"
            "        case .C:\n"
            "            return 3\n"
        ),
        UInt64(1),
        String("/mem/match_ok.mojo"),
    )
    assert_equal(r7b.warnings, 0, _dump_diags(r7b.diags.records))
    assert_equal(r7b.errors, 0, _dump_diags(r7b.diags.records))

    # 8. Missing return at end of non-None function (diagnostics.test parity).
    var f8 = engine.file_id_for_path(String("/mem/missing_ret.mojo"))
    var r8 = engine.check_single_file_text(
        f8,
        String("def foo() -> Int:\n  var _i = 10\n"),
        UInt64(1),
        String("/mem/missing_ret.mojo"),
    )
    assert_true(
        _has_diag_msg(
            r8.diags.records, "return expected at end of function with results"
        ),
        String(
            "expected missing return diag, got: ", _dump_diags(r8.diags.records)
        ),
    )

    # 9. Empty match emits single verbatim E_EMPTY_MATCH.
    var f9 = engine.file_id_for_path(String("/mem/empty_match.mojo"))
    var r9 = engine.check_single_file_text(
        f9,
        String("def f(x: Bool):\n    match x:\n        pass\n"),
        UInt64(1),
        String("/mem/empty_match.mojo"),
    )
    assert_equal(
        _count_diag_code(r9.diags.records, "E_EMPTY_MATCH"),
        1,
        _dump_diags(r9.diags.records),
    )
    assert_true(
        _has_diag_msg(
            r9.diags.records,
            "'match' statement must have at least one 'case' block",
        ),
        _dump_diags(r9.diags.records),
    )


def test_relative_and_sibling_include_resolution() raises:
    var cfg = CheckerConfig()
    assert_false(cfg.strict_origins)
    assert_false(cfg.strict_generic_exclusivity)
    cfg.disable_prebuilt_packages = True
    cfg.include_roots.append(String("./libs"))
    cfg.include_roots.append(String("../shared"))

    var mem = InMemoryFileSystem(working_dir="/proj", fallback_to_os=False)
    mem.write_file(
        String("/proj/app/helper.mojo"),
        String("def helper_val() -> Int:\n    return 42\n"),
    )
    mem.write_file(
        String("/proj/libs/ext_mod.mojo"),
        String("def ext_val() -> Int:\n    return 7\n"),
    )
    mem.write_file(
        String("/shared/common_mod.mojo"),
        String("def common_val() -> Int:\n    return 9\n"),
    )
    var main_src = String(
        "import helper\nimport ext_mod\nimport"
        ' common_mod\n@deprecated("old")\ndef old_fn():\n    pass\ndef'
        " main():\n    old_fn()\n    _ = helper.helper_val() +"
        " ext_mod.ext_val() + common_mod.common_val()\n"
    )
    mem.write_file(String("/proj/app/main.mojo"), main_src)

    var vfs = VfsStore.in_memory(mem^)
    var engine = CheckerEngine(cfg^, vfs^, None)
    var fid = engine.file_id_for_path(String("/proj/app/main.mojo"))
    var res = engine.check_single_file_text(
        fid, main_src, UInt64(1), String("/proj/app/main.mojo")
    )
    assert_false(res.cancelled)
    assert_equal(res.imports_checked, 3)
    assert_equal(res.errors, 0, _dump_diags(res.diags.records))
    assert_equal(res.warnings, 0, _dump_diags(res.diags.records))

    # On-disk sibling import without -I flag via CLI.
    var root = _tmp_root("sibling")
    _rm_tree_shallow(root)
    _mkdir_p(root)
    try:
        _write_text(
            join(root, "sib.mojo"),
            "def answer() -> Int:\n    return 42\n",
        )
        var entry = join(root, "entry.mojo")
        _write_text(
            entry,
            "import sib\ndef main():\n    _ = sib.answer()\n",
        )
        var args = List[String]()
        args.append("--disable-prebuilt-packages")
        args.append("--output-format=json")
        args.append(entry)
        var out = run_cli_with_args(args)
        assert_equal(out.exit_code, 0, out.stdout_text + "\n" + out.stderr_text)
        assert_true('"errors":0' in out.stdout_text, out.stdout_text)
        assert_true('"warnings":0' in out.stdout_text, out.stdout_text)
    finally:
        _rm_tree_shallow(root)


def test_sequential_no_diagnostic_or_fuel_leak() raises:
    var root = _tmp_root("seq_leak")
    _rm_tree_shallow(root)
    _mkdir_p(root)
    try:
        var dir_a = join(root, "dir_a")
        var dir_b = join(root, "dir_b")
        _mkdir_p(dir_a)
        _mkdir_p(dir_b)

        # Two distinct sibling modules sharing the bare name `helper`.
        _write_text(
            join(dir_a, "helper.mojo"),
            "def only_a() -> Int:\n    return 1\n",
        )
        _write_text(
            join(dir_b, "helper.mojo"),
            "def only_b() -> Int:\n    return 2\n",
        )
        var file_a = join(dir_a, "a.mojo")
        var file_b = join(dir_b, "b.mojo")
        _write_text(
            file_a,
            "import helper\ndef fa() -> Int:\n    return helper.only_a()\n",
        )
        _write_text(
            file_b,
            "import helper\ndef fb() -> Int:\n    return helper.only_b()\n",
        )

        # File with an invalid/unresolved import followed by clean files.
        var bad_imp = join(root, "bad_imp.mojo")
        var clean1 = join(root, "clean1.mojo")
        var clean2 = join(root, "clean2.mojo")
        _write_text(
            bad_imp, "import nonexistent_mod_xyz_123\ndef f():\n    pass\n"
        )
        _write_text(clean1, "def g(x: Int) -> Int:\n    return x + 1\n")
        _write_text(clean2, "from . import nope\ndef h():\n    pass\n")

        var cfg = CheckerConfig()
        cfg.disable_prebuilt_packages = True
        cfg.include_roots.append(root)
        var engine = CheckerEngine(cfg^)

        # 1. Repeated `check_single_file_text`: zero leaked diagnostics & fuel reset.
        var fid_bad = engine.file_id_for_path(bad_imp)
        var r_bad = engine.check_single_file_text(
            fid_bad,
            "import nonexistent_mod_xyz_123\ndef f():\n    pass\n",
            UInt64(1),
            bad_imp,
        )
        assert_true(r_bad.errors >= 1, "expected error on unresolved import")
        assert_equal(len(engine.resolver.db.diagnostics.records), 0)

        # Simulate a stale resolve diagnostic & nearly-exhausted fuel counter.
        engine.resolver.db.fuel.steps = UInt64(99_999)
        var fid_c1 = engine.file_id_for_path(clean1)
        var r_c1 = engine.check_single_file_text(
            fid_c1,
            "def g(x: Int) -> Int:\n    return x + 1\n",
            UInt64(1),
            clean1,
        )
        assert_equal(r_c1.errors, 0, _dump_diags(r_c1.diags.records))
        assert_equal(len(engine.resolver.db.diagnostics.records), 0)
        assert_false(engine.resolver.db.fuel.exhausted)

        # Relative import error in clean2 must not leak into subsequent clean1 check.
        var fid_c2 = engine.file_id_for_path(clean2)
        _ = engine.check_single_file_text(
            fid_c2,
            "from . import nope\ndef h():\n    pass\n",
            UInt64(1),
            clean2,
        )
        assert_equal(len(engine.resolver.db.diagnostics.records), 0)
        var r_c1_after = engine.check_single_file_text(
            fid_c1,
            "def g(x: Int) -> Int:\n    return x + 1\n",
            UInt64(2),
            clean1,
        )
        assert_equal(
            r_c1_after.errors, 0, _dump_diags(r_c1_after.diags.records)
        )
        assert_equal(len(engine.resolver.db.diagnostics.records), 0)

        # 2. Sequential `-j 1` vs parallel `-j 4` with sibling-name isolation.
        var seq_args = List[String]()
        seq_args.append("--disable-prebuilt-packages")
        seq_args.append("--output-format=json")
        seq_args.append("-I")
        seq_args.append(root)
        seq_args.append("-j")
        seq_args.append("1")
        seq_args.append(dir_a)
        seq_args.append(dir_b)
        seq_args.append(clean1)
        var seq_ok = run_cli_with_args(seq_args)
        assert_equal(seq_ok.exit_code, 0, seq_ok.stdout_text)
        assert_true('"errors":0' in seq_ok.stdout_text, seq_ok.stdout_text)

        var par_args = List[String]()
        par_args.append("--disable-prebuilt-packages")
        par_args.append("--output-format=json")
        par_args.append("-I")
        par_args.append(root)
        par_args.append("-j")
        par_args.append("4")
        par_args.append(dir_a)
        par_args.append(dir_b)
        par_args.append(clean1)
        var par_ok = run_cli_with_args(par_args)
        assert_equal(par_ok.exit_code, 0, par_ok.stdout_text)
        assert_equal(
            par_ok.stdout_text,
            seq_ok.stdout_text,
            "seq and parallel sibling-import JSON must match byte-for-byte",
        )

        # 3. `bad_imp` + `clean1` in `-j 1` must emit errors ONLY for `bad_imp`.
        var mix_seq = List[String]()
        mix_seq.append("--disable-prebuilt-packages")
        mix_seq.append("--output-format=json")
        mix_seq.append("-I")
        mix_seq.append(root)
        mix_seq.append("-j")
        mix_seq.append("1")
        mix_seq.append(bad_imp)
        mix_seq.append(clean1)
        var mix_seq_out = run_cli_with_args(mix_seq)

        var mix_par = List[String]()
        mix_par.append("--disable-prebuilt-packages")
        mix_par.append("--output-format=json")
        mix_par.append("-I")
        mix_par.append(root)
        mix_par.append("-j")
        mix_par.append("4")
        mix_par.append(bad_imp)
        mix_par.append(clean1)
        var mix_par_out = run_cli_with_args(mix_par)

        assert_equal(mix_seq_out.exit_code, 1)
        assert_equal(mix_par_out.exit_code, 1)
        assert_equal(mix_par_out.stdout_text, mix_seq_out.stdout_text)
        assert_false(clean1 in mix_seq_out.stdout_text, mix_seq_out.stdout_text)
    finally:
        _rm_tree_shallow(root)


def test_check_parsed_file_and_fresh_context() raises:
    var cfg = CheckerConfig()
    cfg.disable_prebuilt_packages = True
    var engine = CheckerEngine(cfg^)

    var ok_path = String("/mem/parsed_ok.mojo")
    var ok_src = String("def add(a: Int, b: Int) -> Int:\n    return a + b\n")
    var ok_fid = engine.file_id_for_path(ok_path)
    var ok_lidx = FileLineIndex(ok_src)
    var ok_tree = parse_source(
        ok_src, PARSE_FULL, DEFAULT_MAX_EXPR_NESTING_DEPTH
    )
    var ok_intern = StringInterner()
    var ok_it = extract_item_tree_from_tree(ok_fid, ok_tree, ok_intern)

    var p_ok = engine.check_parsed_file(
        ok_fid, ok_path, ok_src, ok_tree, ok_lidx, ok_it, ok_intern, UInt64(1)
    )
    assert_false(p_ok.cancelled)
    assert_equal(p_ok.errors, 0, _dump_diags(p_ok.diags.records))
    assert_true(p_ok.item_count >= 1)

    var f_ok = engine.check_file_with_fresh_context(ok_path, ok_src, UInt64(1))
    assert_false(f_ok.cancelled)
    assert_equal(f_ok.errors, 0, _dump_diags(f_ok.diags.records))

    var pf_ok = engine.check_parsed_file_with_fresh_context(
        ok_path, ok_src, ok_tree, ok_lidx, ok_it, ok_intern, UInt64(1)
    )
    assert_false(pf_ok.cancelled)
    assert_equal(pf_ok.errors, 0, _dump_diags(pf_ok.diags.records))

    # Error case produces errors on all helpers without leaking into ok check.
    var bad_path = String("/mem/parsed_bad.mojo")
    var bad_src = String("def broken(a: Int\n")
    var bad_fid = engine.file_id_for_path(bad_path)
    var bad_lidx = FileLineIndex(bad_src)
    var bad_tree = parse_source(
        bad_src, PARSE_FULL, DEFAULT_MAX_EXPR_NESTING_DEPTH
    )
    var bad_intern = StringInterner()
    var bad_it = extract_item_tree_from_tree(bad_fid, bad_tree, bad_intern)

    var p_bad = engine.check_parsed_file(
        bad_fid,
        bad_path,
        bad_src,
        bad_tree,
        bad_lidx,
        bad_it,
        bad_intern,
        UInt64(2),
    )
    assert_true(p_bad.errors >= 1)
    var f_bad = engine.check_file_with_fresh_context(
        bad_path, bad_src, UInt64(2)
    )
    assert_true(f_bad.errors >= 1)
    var pf_bad = engine.check_parsed_file_with_fresh_context(
        bad_path, bad_src, bad_tree, bad_lidx, bad_it, bad_intern, UInt64(2)
    )
    assert_true(pf_bad.errors >= 1)

    var tok = CancelToken.new(UInt64(7))
    tok.cancel()
    var p_can = engine.check_parsed_file(
        ok_fid,
        ok_path,
        ok_src,
        ok_tree,
        ok_lidx,
        ok_it,
        ok_intern,
        UInt64(3),
        cancel=tok,
    )
    assert_true(p_can.cancelled)
    var f_can = engine.check_file_with_fresh_context(
        ok_path, ok_src, UInt64(3), cancel=tok
    )
    assert_true(f_can.cancelled)
    var pf_can = engine.check_parsed_file_with_fresh_context(
        ok_path,
        ok_src,
        ok_tree,
        ok_lidx,
        ok_it,
        ok_intern,
        UInt64(3),
        cancel=tok,
    )
    assert_true(pf_can.cancelled)


def test_prepare_and_check_file_with_tables() raises:
    var cfg = CheckerConfig()
    cfg.disable_prebuilt_packages = True
    var engine = CheckerEngine(cfg^)

    var path = String("/mem/tables_multi.mojo")
    var src = String(
        "def f_bad1() -> Int:\n"
        '    return "nope"\n'
        "\n"
        "def f_ok(x: Int) -> Int:\n"
        "    return x + 1\n"
        "\n"
        "def f_bad2() -> Bool:\n"
        "    return 123\n"
    )
    var fid = engine.file_id_for_path(path)
    var lidx = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL, DEFAULT_MAX_EXPR_NESTING_DEPTH)
    var intern = StringInterner()
    var it = extract_item_tree_from_tree(fid, tree, intern)

    var baseline = engine.check_parsed_file(
        fid, path, src, tree, lidx, it, intern, UInt64(1)
    )
    var tables = engine.prepare_file_tables(fid, path, src, tree, lidx)
    var full = engine.check_file_with_tables(
        fid, path, src, tree, lidx, it, intern, tables, UInt64(1)
    )

    assert_equal(full.errors, baseline.errors, _dump_diags(full.diags.records))
    assert_equal(
        full.warnings, baseline.warnings, _dump_diags(full.diags.records)
    )
    assert_equal(full.notes, baseline.notes)
    assert_equal(full.item_count, baseline.item_count)
    assert_equal(full.imports_checked, baseline.imports_checked)
    assert_equal(full.sigs_validated, baseline.sigs_validated)
    assert_equal(len(full.diags.records), len(baseline.diags.records))
    for i in range(len(baseline.diags.records)):
        assert_equal(full.diags.records[i].code, baseline.diags.records[i].code)
        assert_equal(
            full.diags.records[i].message, baseline.diags.records[i].message
        )
        assert_equal(
            full.diags.records[i].span.line, baseline.diags.records[i].span.line
        )
        assert_equal(
            full.diags.records[i].span.col, baseline.diags.records[i].span.col
        )

    # Locate top-level child indices for f_bad1, f_ok, f_bad2.
    var off = UInt32(0)
    var child_count = tree.arena[].node_child_count(tree.root)
    var idx_bad1 = -1
    var idx_ok = -1
    var idx_bad2 = -1
    var ok_start = UInt32(0)
    var ok_end = UInt32(0)
    var bad2_start = UInt32(0)
    var bad2_end = UInt32(0)
    var pos_bad1 = UInt32(src.find("def f_bad1").value())
    var pos_ok = UInt32(src.find("def f_ok").value())
    var pos_bad2 = UInt32(src.find("def f_bad2").value())
    for ci in range(child_count):
        var ch = tree.arena[].node_child_at(tree.root, ci)
        var tlen = tree.arena[].child_text_len(ch)
        if off == pos_bad1:
            idx_bad1 = ci
        elif off == pos_ok:
            idx_ok = ci
            ok_start = off
            ok_end = off + tlen
        elif off == pos_bad2:
            idx_bad2 = ci
            bad2_start = off
            bad2_end = off + tlen
        off += tlen
    assert_true(idx_bad1 >= 0 and idx_ok >= 0 and idx_bad2 >= 0)

    # Filtered by `only_child_indices`: clean function emits 0 errors and skips imports/sigs.
    var only_ok = List[Int]()
    only_ok.append(idx_ok)
    var res_ok = engine.check_file_with_tables(
        fid,
        path,
        src,
        tree,
        lidx,
        it,
        intern,
        tables,
        UInt64(2),
        only_child_indices=Optional(only_ok^),
    )
    assert_equal(res_ok.errors, 0, _dump_diags(res_ok.diags.records))
    assert_equal(res_ok.imports_checked, 0)
    assert_equal(res_ok.sigs_validated, 0)

    # Filtered by `only_child_indices`: f_bad1 emits only f_bad1's error.
    var only_b1 = List[Int]()
    only_b1.append(idx_bad1)
    var res_b1 = engine.check_file_with_tables(
        fid,
        path,
        src,
        tree,
        lidx,
        it,
        intern,
        tables,
        UInt64(3),
        only_child_indices=Optional(only_b1^),
    )
    assert_true(res_b1.errors >= 1)
    assert_equal(res_b1.imports_checked, 0)
    assert_equal(res_b1.sigs_validated, 0)
    for di in range(len(res_b1.diags.records)):
        assert_true(res_b1.diags.records[di].span.start_byte < pos_ok)

    # Filtered by byte range covering f_ok only vs f_bad2 only.
    var res_ok_rng = engine.check_file_with_tables(
        fid,
        path,
        src,
        tree,
        lidx,
        it,
        intern,
        tables,
        UInt64(4),
        min_byte=ok_start,
        max_byte=ok_end - UInt32(1),
    )
    assert_equal(res_ok_rng.errors, 0, _dump_diags(res_ok_rng.diags.records))

    var res_b2_rng = engine.check_file_with_tables(
        fid,
        path,
        src,
        tree,
        lidx,
        it,
        intern,
        tables,
        UInt64(5),
        min_byte=bad2_start,
        max_byte=bad2_end - UInt32(1),
    )
    assert_true(res_b2_rng.errors >= 1)
    for di in range(len(res_b2_rng.diags.records)):
        assert_true(res_b2_rng.diags.records[di].span.start_byte >= pos_bad2)

    # Subsequent full pass still matches baseline identically (Pass-1 tables intact).
    var full_after = engine.check_file_with_tables(
        fid, path, src, tree, lidx, it, intern, tables, UInt64(6)
    )
    assert_equal(full_after.errors, baseline.errors)
    assert_equal(len(full_after.diags.records), len(baseline.diags.records))

    # Cancellation honored.
    var tok = CancelToken.new(UInt64(11))
    tok.cancel()
    var can = engine.check_file_with_tables(
        fid, path, src, tree, lidx, it, intern, tables, UInt64(7), cancel=tok
    )
    assert_true(can.cancelled)

    # Filtered check_file_with_tables with edited src_v2 growing past old length
    # and enable_lints=True must refresh VFS overlay and avoid OOB on blank-line check.
    var lcfg = CheckerConfig()
    lcfg.enable_lints = True
    var leng = CheckerEngine(lcfg^)
    var d_path = String("/mem/dec_grow.mojo")
    var d_v1 = String(
        "struct DecS:\n"
        "    @always_inline\n"
        "    def m0(self):\n"
        "        pass\n"
        "    @always_inline\n"
        "    def m1(self):\n"
        "        pass\n"
    )
    var d_fid = leng.resolver.open_overlay(d_path, d_v1)
    var d_tree1 = parse_source(d_v1, PARSE_FULL)
    var d_li1 = FileLineIndex(d_v1)
    var d_int1 = StringInterner()
    var d_it1 = extract_item_tree_from_tree(d_fid, d_tree1, d_int1)
    var d_tables = leng.prepare_file_tables(d_fid, d_path, d_v1, d_tree1, d_li1)
    var d_full1 = leng.check_file_with_tables(
        d_fid, d_path, d_v1, d_tree1, d_li1, d_it1, d_int1, d_tables, UInt64(1)
    )
    assert_equal(d_full1.errors, 0, _dump_diags(d_full1.diags.records))

    var d_v2 = String(
        "struct DecS:\n"
        "    @always_inline\n"
        "    def m0(self):\n"
        "        var pad = 123456789\n"
        "        _ = pad\n"
        "        var more_pad = 987654321\n"
        "        _ = more_pad\n"
        "        var even_more = 111222333\n"
        "        _ = even_more\n"
        "    @always_inline\n"
        "\n"
        "    def m1(self):\n"
        "        pass\n"
    )
    var d_tree2 = parse_source(d_v2, PARSE_FULL)
    var d_li2 = FileLineIndex(d_v2)
    var d_int2 = StringInterner()
    var d_it2 = extract_item_tree_from_tree(d_fid, d_tree2, d_int2)
    var dec_idx = -1
    for ci in range(d_tree2.arena[].node_child_count(d_tree2.root)):
        var ch = d_tree2.arena[].node_child_at(d_tree2.root, ci)
        if d_tree2.arena[].child_kind(ch) == SyntaxKind.DECL_STRUCT:
            dec_idx = ci
    assert_true(dec_idx >= 0)
    var only_dec = List[Int]()
    only_dec.append(dec_idx)
    var d_res2 = leng.check_file_with_tables(
        d_fid,
        d_path,
        d_v2,
        d_tree2,
        d_li2,
        d_it2,
        d_int2,
        d_tables,
        UInt64(2),
        only_child_indices=Optional(only_dec^),
    )
    assert_equal(
        leng.resolver.state.vfs.read(d_fid).value().get().text(),
        d_v2,
        (
            "filtered check_file_with_tables must update VFS overlay to edited"
            " source"
        ),
    )
    var saw_dec_blank = False
    for di in range(len(d_res2.diags.records)):
        if d_res2.diags.records[di].code == "E_DECORATOR":
            saw_dec_blank = True
    assert_true(saw_dec_blank, _dump_diags(d_res2.diags.records))

    # Pass-1 resolve diagnostics (e.g. invalid relative import) are preserved
    # for full passes of `check_file_with_tables` without leaking to other files.
    var rel_path = String("/mem/rel_err.mojo")
    var rel_src = String("from . import missing_sib\ndef f():\n    pass\n")
    var rel_fid = engine.file_id_for_path(rel_path)
    var rel_lidx = FileLineIndex(rel_src)
    var rel_tree = parse_source(
        rel_src, PARSE_FULL, DEFAULT_MAX_EXPR_NESTING_DEPTH
    )
    var rel_intern = StringInterner()
    var rel_it = extract_item_tree_from_tree(rel_fid, rel_tree, rel_intern)
    var rel_base = engine.check_parsed_file(
        rel_fid,
        rel_path,
        rel_src,
        rel_tree,
        rel_lidx,
        rel_it,
        rel_intern,
        UInt64(1),
    )
    assert_true(rel_base.errors >= 1, "expected relative-import error")
    var rel_tables = engine.prepare_file_tables(
        rel_fid, rel_path, rel_src, rel_tree, rel_lidx
    )
    assert_equal(len(engine.resolver.db.diagnostics.records), 0)
    var rel_full = engine.check_file_with_tables(
        rel_fid,
        rel_path,
        rel_src,
        rel_tree,
        rel_lidx,
        rel_it,
        rel_intern,
        rel_tables,
        UInt64(1),
    )
    assert_equal(
        rel_full.errors, rel_base.errors, _dump_diags(rel_full.diags.records)
    )
    assert_equal(len(rel_full.diags.records), len(rel_base.diags.records))
    var rel_full_2 = engine.check_file_with_tables(
        rel_fid,
        rel_path,
        rel_src,
        rel_tree,
        rel_lidx,
        rel_it,
        rel_intern,
        rel_tables,
        UInt64(2),
    )
    assert_equal(rel_full_2.errors, rel_base.errors)
    # Other file must not inherit `rel_err`'s Pass-1 diagnostic.
    var other_full = engine.check_file_with_tables(
        fid, path, src, tree, lidx, it, intern, tables, UInt64(8)
    )
    assert_equal(other_full.errors, baseline.errors)


def test_work_stealing_batch_determinism() raises:
    var root = _tmp_root("ws_batch")
    _rm_tree_shallow(root)
    _mkdir_p(root)
    try:
        # 20 files with skewed sizes (triggers both LPT single-file tasks and
        # path-contiguous chunk-4 tasks under `-j 4`, where heavy_count = 12).
        for i in range(20):
            var body = String("")
            var repeat_n = 25 if (i % 5 == 0) else 2
            for f in range(repeat_n):
                body.write(
                    "def fn_",
                    i,
                    "_",
                    f,
                    "(x: Int) -> Int:\n    return x + ",
                    f,
                    "\n",
                )
            if i == 7 or i == 18:
                body.write("def bad_", i, '() -> Int:\n    return "oops"\n')
            _write_text(join(root, String("m_", i, ".mojo")), body)

        var seq_args = List[String]()
        seq_args.append("--disable-prebuilt-packages")
        seq_args.append("--output-format=json")
        seq_args.append("-I")
        seq_args.append(root)
        seq_args.append("-j")
        seq_args.append("1")
        seq_args.append(root)
        var seq_out = run_cli_with_args(seq_args)

        var par_args = List[String]()
        par_args.append("--disable-prebuilt-packages")
        par_args.append("--output-format=json")
        par_args.append("-I")
        par_args.append(root)
        par_args.append("-j")
        par_args.append("4")
        par_args.append(root)
        var par_out = run_cli_with_args(par_args)

        assert_equal(seq_out.exit_code, 1, seq_out.stdout_text)
        assert_equal(par_out.exit_code, 1, par_out.stdout_text)
        assert_equal(
            par_out.stdout_text,
            seq_out.stdout_text,
            "work-stealing -j 4 JSON must match -j 1 byte-for-byte",
        )
    finally:
        _rm_tree_shallow(root)


def test_sibling_isolation_relative_paths() raises:
    var mem = InMemoryFileSystem(working_dir="/ws", fallback_to_os=False)
    mem.write_file(
        String("/ws/pkg/top.mojo"),
        String("import other_mod\ndef top_fn() -> Int:\n    return 1\n"),
    )
    mem.write_file(
        String("/ws/pkg/sub/clean.mojo"),
        String("import other_mod\ndef ok() -> Int:\n    return 2\n"),
    )
    mem.write_file(
        String("/ws/pkg/sub/conflict.mojo"),
        String("import helper\ndef bad() -> Int:\n    return helper.val()\n"),
    )
    mem.write_file(
        String("/ws/pkg/sub/rel.mojo"),
        String("from .helper import val\ndef ok() -> Int:\n    return val()\n"),
    )
    mem.write_file(
        String("/ws/pkg/sub/helper.mojo"),
        String("def val() -> Int:\n    return 3\n"),
    )
    mem.write_file(
        String("/ws/outside/alone.mojo"),
        String("def alone() -> Int:\n    return 4\n"),
    )
    var vfs = VfsStore.in_memory(mem^)
    var raw_roots = List[String]()
    raw_roots.append(String("./pkg"))
    var resolved_roots = _resolve_include_roots(vfs, raw_roots)
    assert_equal(resolved_roots[0], String("/ws/pkg"))

    # 1. Relative path directly in canonicalized `-I` root must NOT isolate.
    var p_top = String("pkg/top.mojo")
    var t_top = parse_source(
        String("import other_mod\ndef top_fn() -> Int:\n    return 1\n"),
        PARSE_FULL,
    )
    var i_top = parse_imports_from_cst(t_top.arena[], t_top.root)
    assert_false(
        _has_sibling_import_conflict(
            vfs,
            p_top,
            _resolve_file_working_dir(vfs, p_top),
            resolved_roots,
            i_top,
        ),
        "relative file at -I root must not trigger sibling isolation",
    )

    # 2. Relative nested path with non-sibling import must NOT isolate.
    var p_clean = String("pkg/sub/clean.mojo")
    var t_clean = parse_source(
        String("import other_mod\ndef ok() -> Int:\n    return 2\n"),
        PARSE_FULL,
    )
    var i_clean = parse_imports_from_cst(t_clean.arena[], t_clean.root)
    assert_false(
        _has_sibling_import_conflict(
            vfs,
            p_clean,
            _resolve_file_working_dir(vfs, p_clean),
            resolved_roots,
            i_clean,
        ),
        "relative nested file without sibling conflict must not isolate",
    )

    # 3. Relative nested path with genuine sibling import MUST still isolate.
    var p_conf = String("pkg/sub/conflict.mojo")
    var t_conf = parse_source(
        String("import helper\ndef bad() -> Int:\n    return helper.val()\n"),
        PARSE_FULL,
    )
    var i_conf = parse_imports_from_cst(t_conf.arena[], t_conf.root)
    assert_true(
        _has_sibling_import_conflict(
            vfs,
            p_conf,
            _resolve_file_working_dir(vfs, p_conf),
            resolved_roots,
            i_conf,
        ),
        "genuine sibling import conflict must still isolate",
    )

    # 4. Relative import (`relative_level > 0`) must NOT trigger sibling isolation.
    var p_rel = String("pkg/sub/rel.mojo")
    var t_rel = parse_source(
        String("from .helper import val\ndef ok() -> Int:\n    return val()\n"),
        PARSE_FULL,
    )
    var i_rel = parse_imports_from_cst(t_rel.arena[], t_rel.root)
    assert_false(
        _has_sibling_import_conflict(
            vfs,
            p_rel,
            _resolve_file_working_dir(vfs, p_rel),
            resolved_roots,
            i_rel,
        ),
        "relative import under -I root must not trigger sibling isolation",
    )

    # 5. File outside all `-I` roots (even with zero imports) MUST isolate.
    var p_out = String("outside/alone.mojo")
    var t_out = parse_source(
        String("def alone() -> Int:\n    return 4\n"),
        PARSE_FULL,
    )
    var i_out = parse_imports_from_cst(t_out.arena[], t_out.root)
    assert_true(
        _has_sibling_import_conflict(
            vfs,
            p_out,
            _resolve_file_working_dir(vfs, p_out),
            resolved_roots,
            i_out,
        ),
        "file outside all -I roots must still isolate",
    )
    var p_abs_out = String("/ws/outside/alone.mojo")
    assert_true(
        _has_sibling_import_conflict(
            vfs,
            p_abs_out,
            _resolve_file_working_dir(vfs, p_abs_out),
            resolved_roots,
            i_out,
        ),
        "absolute file outside all -I roots must still isolate",
    )


def test_stdlib_unicode_cpython_no_declid_collision() raises:
    var modular_dir = posix_getenv("MO_V4_MODULAR_DIR")
    if modular_dir.byte_length() == 0:
        modular_dir = String("/home/antigravity/deps/modular")
    var stdlib_root = join(modular_dir, "Mojo/stdlib")
    var uni_path = join(
        stdlib_root, "std/collections/string/_unicode_lookups.mojo"
    )
    var cp_path = join(stdlib_root, "std/python/_cpython.mojo")
    if not exists(uni_path) or not exists(cp_path):
        return
    var args = List[String]()
    args.append("-j")
    args.append("1")
    args.append("--output-format=json")
    args.append("-I")
    args.append(stdlib_root)
    args.append(uni_path)
    args.append(cp_path)
    var out = run_cli_with_args(args)
    assert_equal(out.exit_code, 0, out.stdout_text)


def test_perno_mojoc_enum_and_closure_alias_check() raises:
    var root = _tmp_root("perno_mojoc_check")
    _rm_tree_shallow(root)
    _mkdir_p(root)
    try:
        var ok_path = join(root, "ok.mojo")
        var ok_src = String(
            "from perno import FiberIo, RuntimeConfig, TaskPriority, run as perno_run\n"
            "from perno.proactor import DefaultProactor\n\n"
            "def pick(flag: Bool) -> TaskPriority:\n"
            "    if flag:\n"
            "        return TaskPriority.LATENCY\n"
            "    return TaskPriority.BACKGROUND\n\n"
            "def launch(cfg: RuntimeConfig) raises -> Int:\n"
            "    def _entry(mut io: FiberIo[DefaultProactor]) raises -> Int:\n"
            "        return 0\n"
            "    return perno_run(_entry, config=cfg)\n"
        )
        _write_text(ok_path, ok_src)

        var ok_args = List[String]()
        ok_args.append(ok_path)
        var ok_out = run_cli_with_args(ok_args)
        assert_equal(
            ok_out.exit_code,
            0,
            ok_out.stderr_text + "\n" + ok_out.stdout_text,
        )
        assert_true("0 error(s)" in ok_out.stdout_text, ok_out.stdout_text)

        var bad_path = join(root, "bad.mojo")
        var bad_src = String(
            "from perno import TaskPriority\n\n"
            "def bad_int() -> Int:\n"
            "    return TaskPriority.LATENCY\n\n"
            "def bad_str() -> String:\n"
            "    return TaskPriority.LATENCY\n"
        )
        _write_text(bad_path, bad_src)

        var bad_args = List[String]()
        bad_args.append(bad_path)
        var bad_out = run_cli_with_args(bad_args)
        assert_true(
            bad_out.exit_code != 0,
            "expected non-zero exit for returning TaskPriority.LATENCY as Int/String",
        )
        var combined = bad_out.stdout_text + "\n" + bad_out.stderr_text
        assert_true(
            "cannot implicitly convert 'TaskPriority' value to 'Int'" in combined,
            combined,
        )
        assert_true(
            "cannot implicitly convert 'TaskPriority' value to 'String'" in combined,
            combined,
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
    runner.run(
        "test_lifetimes_and_match_end_to_end",
        test_lifetimes_and_match_end_to_end,
    )
    runner.run(
        "test_relative_and_sibling_include_resolution",
        test_relative_and_sibling_include_resolution,
    )
    runner.run(
        "test_sequential_no_diagnostic_or_fuel_leak",
        test_sequential_no_diagnostic_or_fuel_leak,
    )
    runner.run(
        "test_check_parsed_file_and_fresh_context",
        test_check_parsed_file_and_fresh_context,
    )
    runner.run(
        "test_prepare_and_check_file_with_tables",
        test_prepare_and_check_file_with_tables,
    )
    runner.run(
        "test_work_stealing_batch_determinism",
        test_work_stealing_batch_determinism,
    )
    runner.run(
        "test_sibling_isolation_relative_paths",
        test_sibling_isolation_relative_paths,
    )
    runner.run(
        "test_stdlib_unicode_cpython_no_declid_collision",
        test_stdlib_unicode_cpython_no_declid_collision,
    )
    runner.run(
        "test_perno_mojoc_enum_and_closure_alias_check",
        test_perno_mojoc_enum_and_closure_alias_check,
    )
    runner.finish()
