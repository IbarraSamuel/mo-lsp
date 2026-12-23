"""Unit tests for M5d: Phase 6 diag/render + diag/engine, full CLI contract,
all 9 aligned CODE_DIFF items + genuine T2-F14-17, runtime E-MUTATE-IMMUTABLE vs
comptime cannot-mutate-immutable, `_unsafe_get_enum_payload[id]()`, and
`E-GUARD-ELSE-FALLTHROUGH` wording.
"""

from std.collections import List, Optional
from std.os import listdir, makedirs, remove, rmdir
from std.os.path import exists, isdir, join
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
)
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.diag.render import (
    count_deduplicated_errors_warnings,
    escape_json_string,
    render_human_diagnostics,
    render_json,
    render_json_diagnostics,
)
from mo_check.ir.line_index import FileLineIndex
from mo_check.driver.checker import CheckerConfig, CheckerDriver
from mo_check.ir.ids import FileId, FileSpan


def _check_src(
    src: String,
    fname: String = "m5d_test.mojo",
    strict_origins: Bool = False,
    warnings_as_errors: Bool = False,
) -> Tuple[Int, Int, Int, List[String], List[String], String, String]:
    """Run CheckerDriver and return (exit_code, errs, warns, codes, msgs, human, json).
    """
    var cfg = CheckerConfig()
    cfg.strict_origins = strict_origins
    cfg.warnings_as_errors = warnings_as_errors
    var paths: List[String] = [fname]
    var srcs: List[String] = [src]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    var codes = List[String]()
    var msgs = List[String]()
    var idxs = res.diag.ordered_deduplicated_indices(res.file_paths)
    for i in range(len(idxs)):
        ref rec = res.diag.records[Int(idxs[i])]
        codes.append(rec.code.copy())
        msgs.append(rec.message.copy())
    var human = render_human_diagnostics(
        1,
        res.error_count,
        res.warning_count,
        res.diag,
        res.file_paths,
        res.file_sources,
    )
    var json_out = render_json_diagnostics(
        res.exit_code,
        res.error_count,
        res.warning_count,
        res.diag,
        res.file_paths,
        res.file_sources,
    )
    return (
        res.exit_code,
        res.error_count,
        res.warning_count,
        codes^,
        msgs^,
        human^,
        json_out^,
    )


def _has_code(codes: List[String], target: String) -> Bool:
    for i in range(len(codes)):
        if codes[i] == target:
            return True
    return False


def _has_msg_substr(msgs: List[String], substr: String) -> Bool:
    for i in range(len(msgs)):
        if substr in msgs[i]:
            return True
    return False


def _rm_tmp_dir(p: String) raises:
    if not exists(p):
        return
    if isdir(p):
        var items = listdir(p)
        for i in range(len(items)):
            _rm_tmp_dir(join(p, items[i]))
        rmdir(p)
    else:
        remove(p)


def test_file_line_index_log_lookup_and_line_text() raises:
    # Empty source
    var empty_idx = FileLineIndex("")
    assert_equal(empty_idx.line_col(0)[0], 1)
    assert_equal(empty_idx.line_col(0)[1], 1)
    assert_equal(empty_idx.line_col(999)[0], 1)
    assert_equal(empty_idx.line_col(999)[1], 1)
    assert_equal(empty_idx.line_text("", 1), "")

    # Single-line without trailing newline
    var single = String("var x = 42")
    var single_idx = FileLineIndex(single)
    assert_equal(single_idx.line_count(), 1)
    assert_equal(single_idx.line_col(0)[0], 1)
    assert_equal(single_idx.line_col(0)[1], 1)
    assert_equal(single_idx.line_col(4)[0], 1)
    assert_equal(single_idx.line_col(4)[1], 5)
    assert_equal(single_idx.line_col(10)[0], 1)
    assert_equal(single_idx.line_col(10)[1], 11)
    assert_equal(single_idx.line_col(999)[1], 11)
    assert_equal(single_idx.line_text(single, 1), "var x = 42")

    # Multi-line with LF and CRLF
    var multi = String("line1\nline2\r\nline3\n")
    var multi_idx = FileLineIndex(multi)
    assert_equal(multi_idx.line_count(), 4)
    assert_equal(multi_idx.line_col(0)[0], 1)
    assert_equal(multi_idx.line_col(0)[1], 1)
    assert_equal(multi_idx.line_col(6)[0], 2)
    assert_equal(multi_idx.line_col(6)[1], 1)
    assert_equal(multi_idx.line_col(13)[0], 3)
    assert_equal(multi_idx.line_col(13)[1], 1)
    assert_equal(multi_idx.line_col(15)[0], 3)
    assert_equal(multi_idx.line_col(15)[1], 3)
    assert_equal(multi_idx.line_text(multi, 1), "line1")
    assert_equal(multi_idx.line_text(multi, 2), "line2")
    assert_equal(multi_idx.line_text(multi, 3), "line3")
    assert_equal(multi_idx.line_text(multi, 4), "")


def test_render_invalid_span_human_snippets_and_json_schema_v1() raises:
    var diag = DiagnosticEngine()
    # 1. FileSpan.INVALID must clamp to 0/0/1:1 and "<unknown>" (never 4294967295)
    _ = diag.emit("E-INVALID-SPAN", FileSpan.INVALID, "global failure")

    # 2. Valid span with notes and standalone custom_else_msg (not in message)
    var did2 = diag.emit(
        "E-CUSTOM-ELSE",
        FileSpan(FileId(0), 10, 15),
        "constraint failed",
        DiagnosticSeverity.error,
        Optional[String](String("use explicit helper")),
    )
    diag.add_note(did2, FileSpan(FileId(0), 0, 9), "declared here")

    # 3. Linear message that ALREADY embeds custom_else_msg (must NOT duplicate in human output)
    _ = diag.emit(
        "E-LINEAR-ABANDONED",
        FileSpan(FileId(0), 16, 21),
        "'x' abandoned without being explicitly destroyed: call close()",
        DiagnosticSeverity.error,
        Optional[String](String("call close()")),
    )

    var paths: List[String] = ["demo.mojo"]
    var srcs: List[String] = ["def f():\n    x = 1\n    y = 2\n"]
    var counts = count_deduplicated_errors_warnings(diag)
    assert_equal(counts[0], 3)
    assert_equal(counts[1], 0)

    var json_out = render_json_diagnostics(
        1, counts[0], counts[1], diag, paths, srcs
    )
    assert_true(
        json_out.startswith(
            '{"schema_version":1,"tool":"mo-check","exit_code":1,"summary":{"errors":3,"warnings":0},"diagnostics":['
        )
    )
    assert_true(
        '"file":"<unknown>","start_byte":0,"end_byte":0,"line":1,"col":1'
        in json_out
    )
    assert_false("4294967295" in json_out)
    assert_true('"custom_else_message":"use explicit helper"' in json_out)
    assert_true('"custom_else_message":"call close()"' in json_out)
    assert_true(
        '"notes":[{"span":{"file":"demo.mojo","start_byte":0,"end_byte":9,"line":1,"col":1},"message":"declared'
        ' here"}]'
        in json_out
    )

    var human_out = render_human_diagnostics(
        1, counts[0], counts[1], diag, paths, srcs
    )
    assert_true(
        "<unknown>:1:1: error [E-INVALID-SPAN]: global failure\n" in human_out
    )
    assert_true(
        "demo.mojo:2:2: error [E-CUSTOM-ELSE]: constraint failed (else: use"
        " explicit helper)\n"
        in human_out
    )
    assert_true(" 2 |     x = 1\n" in human_out)
    assert_true("^~~~~\n" in human_out)
    assert_true("  note: demo.mojo:1:1: declared here\n" in human_out)
    # Non-duplication check: custom_else_msg already inside message must NOT append `(else: call close())`
    assert_false("(else: call close())" in human_out)
    assert_true(
        human_out.endswith("Checked 1 target(s): 3 error(s), 0 warning(s)")
    )

    # RFC 8259 control-char escaping & empty render_json
    assert_equal(
        escape_json_string('q"b\\n\n\r\t\x08\x0c\x02'),
        'q\\"b\\\\n\\n\\r\\t\\b\\f\\u0002',
    )
    assert_equal(
        render_json(0, 0, 0),
        '{"schema_version":1,"tool":"mo-check","exit_code":0,"summary":{"errors":0,"warnings":0},"diagnostics":[]}',
    )


def test_engine_on_dedup_deterministic_order_strict_origins_and_cascade() raises:
    # 1. O(N) hash-bucketed dedup over 2000 records (1000 unique + 1000 duplicates) preserving first-seen order
    var big = DiagnosticEngine()
    for i in range(1000):
        var sp = FileSpan(FileId(0), UInt32(i * 4), UInt32(i * 4 + 2))
        var msg = String("err #", i)
        _ = big.emit("E-BIG", sp, msg)
        _ = big.emit("E-BIG", sp, msg)
    var dedup = big.deduplicated_committed_indices()
    assert_equal(len(dedup), 1000)
    assert_equal(Int(dedup[0]), 0)
    assert_equal(Int(dedup[1]), 2)
    assert_equal(Int(dedup[999]), 1998)

    # 2. Deterministic ordering across files, offsets, and severities
    var ord_d = DiagnosticEngine()
    _ = ord_d.emit(
        "W-Z",
        FileSpan(FileId(1), 20, 25),
        "warn b",
        DiagnosticSeverity.warning,
    )
    _ = ord_d.emit(
        "E-B",
        FileSpan(FileId(0), 10, 12),
        "err a late",
        DiagnosticSeverity.error,
    )
    _ = ord_d.emit(
        "W-A",
        FileSpan(FileId(0), 0, 5),
        "warn a0",
        DiagnosticSeverity.warning,
    )
    _ = ord_d.emit(
        "E-A",
        FileSpan(FileId(0), 0, 5),
        "err a0",
        DiagnosticSeverity.error,
    )
    var ord_paths: List[String] = ["b.mojo", "a.mojo"]
    var ordered = ord_d.ordered_deduplicated_indices(ord_paths)
    assert_equal(len(ordered), 4)
    # "a.mojo" (FileId(1)) sorts before "b.mojo" (FileId(0))
    assert_equal(ord_d.records[Int(ordered[0])].code, "W-Z")
    # Same span (0..5) in "b.mojo": error sorts before warning
    assert_equal(ord_d.records[Int(ordered[1])].code, "E-A")
    assert_equal(ord_d.records[Int(ordered[2])].code, "W-A")
    # Later byte offset (10..12) in "b.mojo"
    assert_equal(ord_d.records[Int(ordered[3])].code, "E-B")

    # 3. apply_strict_origins_policy elevates ONLY origin warnings
    var pol_d = DiagnosticEngine()
    var sp0 = FileSpan(FileId(0), 0, 4)
    var id_u = pol_d.emit(
        "W-UNSAFE-ORIGIN-ERASURE",
        sp0,
        "unsafe erasure",
        DiagnosticSeverity.warning,
    )
    var id_c = pol_d.emit(
        "W-COMPTIME-STATIC-COERCION",
        sp0,
        "static coercion",
        DiagnosticSeverity.warning,
    )
    var id_m = pol_d.emit(
        "W-NON-EXHAUSTIVE-MATCH",
        sp0,
        "non-exhaustive",
        DiagnosticSeverity.warning,
    )
    pol_d.apply_strict_origins_policy()
    assert_equal(pol_d.get_record(id_u).severity, DiagnosticSeverity.error)
    assert_equal(pol_d.get_record(id_c).severity, DiagnosticSeverity.error)
    assert_equal(pol_d.get_record(id_m).severity, DiagnosticSeverity.warning)

    # 4. suppress_secondary_cascades: same-span cascade suppressed, distinct-span preserved
    var cas = DiagnosticEngine()
    var sp_a = FileSpan(FileId(0), 10, 18)
    var sp_b = FileSpan(FileId(0), 40, 48)
    var id_p1 = cas.emit("trait-not-implemented", sp_a, "primary trait fail")
    var id_sec_same = cas.emit(
        "no-matching-overload", sp_a, "cascade same span"
    )
    var id_sec_diff = cas.emit("type-mismatch", sp_b, "distinct span error")
    var id_p2 = cas.emit(
        "import-not-found", FileSpan(FileId(0), 0, 6), "missing"
    )
    var id_p3 = cas.emit(
        "recursive-decl-cycle", FileSpan(FileId(0), 23, 30), "cycle"
    )
    cas.suppress_secondary_cascades()
    assert_true(cas.is_record_committed(id_p1))
    assert_false(cas.is_record_committed(id_sec_same))
    assert_true(cas.is_record_committed(id_sec_diff))
    assert_true(cas.is_record_committed(id_p2))
    assert_true(cas.is_record_committed(id_p3))


def test_cli_flags_exit_codes_strict_origins_warnings_and_linear_json() raises:
    # Verify all 11 Contract #1 flags parse cleanly
    var parsed = parse_cli_args(
        [
            "-I",
            "src",
            "-D",
            "FLAG=1",
            "--strict-origins",
            "--ignore-incompatible-precompiled-file-errors",
            "--expected-mlir-checksum",
            "0123abcd",
            "--disable-prebuilt-packages",
            "--loop-unrolling-warn-threshold",
            "4096",
            "--allow-comptime-ffi",
            "--interpreter-libs",
            "/tmp/fake.dylib",
            "--output-format",
            "json",
            "--warnings-as-errors",
            "cmd/mo_check_cli.mojo",
        ]
    )
    assert_true(parsed.ok)
    assert_equal(parsed.exit_code, 0)
    assert_true(parsed.config.strict_origins)
    assert_true(parsed.config.warnings_as_errors)
    assert_equal(parsed.config.loop_unrolling_warn_threshold, UInt64(4096))
    var def_parsed = parse_cli_args(["cmd/mo_check_cli.mojo"])
    assert_true(def_parsed.ok)
    assert_equal(
        def_parsed.config.loop_unrolling_warn_threshold,
        DEFAULT_LOOP_UNROLL_WARN_THRESHOLD,
    )

    # Help -> exit 0; unknown flag -> exit 2 with empty stdout
    var help_out = run_cli_with_args(["-h"])
    assert_equal(help_out.exit_code, 0)
    assert_true(help_out.stdout_text.startswith("Usage: mo-check"))
    assert_equal(help_out.stderr_text, "")

    var bad_flag = run_cli_with_args(["--no-such-flag", "a.mojo"])
    assert_equal(bad_flag.exit_code, 2)
    assert_equal(bad_flag.stdout_text, "")
    assert_true(bad_flag.stderr_text.byte_length() > 0)

    # End-to-end CLI tests on temp files (warnings-as-errors, strict-origins, linear custom_else_message)
    var tmp_dir = "build/test_tmp_m5d_cli"
    _rm_tmp_dir(tmp_dir)
    makedirs(tmp_dir, exist_ok=True)
    try:
        # Non-exhaustive match warning -> exit 0 normally, exit 1 under --warnings-as-errors
        var warn_path = join(tmp_dir, "warn_match.mojo")
        with open(warn_path, "w") as fh:
            fh.write(
                "enum E:\n"
                "    case A\n"
                "    case B\n"
                "def f(e: E) -> Int:\n"
                "    match e:\n"
                "        case .A:\n"
                "            return 1\n"
                "    return 0\n"
            )
        var w_ok = run_cli_with_args(["--output-format", "json", warn_path])
        assert_equal(w_ok.exit_code, 0)
        assert_true('"code":"W-NON-EXHAUSTIVE-MATCH"' in w_ok.stdout_text)
        assert_true('"summary":{"errors":0,"warnings":1}' in w_ok.stdout_text)

        var w_err = run_cli_with_args(
            ["--warnings-as-errors", "--output-format", "json", warn_path]
        )
        assert_equal(w_err.exit_code, 1)
        assert_true('"exit_code":1' in w_err.stdout_text)

        # --strict-origins elevates W-UNSAFE-ORIGIN-ERASURE from exit 0 warning to exit 1 error
        var orig_path = join(tmp_dir, "strict_orig.mojo")
        with open(orig_path, "w") as fh:
            fh.write(
                "def take_static(ref[ImmStaticOrigin] x: Int) -> Int:\n"
                "    return x\n"
                "def test_any(ref[MutAnyOrigin] r: Int) -> Int:\n"
                "    return take_static(r)\n"
            )
        var o_warn = run_cli_with_args(["--output-format", "json", orig_path])
        assert_equal(o_warn.exit_code, 0)
        assert_true('"code":"W-UNSAFE-ORIGIN-ERASURE"' in o_warn.stdout_text)
        assert_true('"severity":"warning"' in o_warn.stdout_text)

        var o_strict = run_cli_with_args(
            ["--strict-origins", "--output-format", "json", orig_path]
        )
        assert_equal(o_strict.exit_code, 1)
        assert_true('"code":"W-UNSAFE-ORIGIN-ERASURE"' in o_strict.stdout_text)
        assert_true('"severity":"error"' in o_strict.stdout_text)
        assert_true(
            '"summary":{"errors":1,"warnings":0}' in o_strict.stdout_text
        )

        # End-to-end linear custom_else_message in JSON Schema v1 & clean non-duplicated human output
        var lin_path = join(tmp_dir, "linear_else.mojo")
        with open(lin_path, "w") as fh:
            fh.write(
                'struct Tok(not Deinitable else "must call finish()",'
                " Movable):\n    var v: Int\n    def __init__(out self, v:"
                " Int):\n        self.v = v\n    def finish(deinit self):\n    "
                "    pass\ndef main():\n    var t = Tok(1)\n    _ = t.v\n"
            )
        var l_json = run_cli_with_args(["--output-format", "json", lin_path])
        assert_equal(l_json.exit_code, 1)
        assert_true('"code":"E-LINEAR-ABANDONED"' in l_json.stdout_text)
        assert_true(
            '"custom_else_message":"must call finish()"' in l_json.stdout_text
        )
        var l_human = run_cli_with_args([lin_path])
        assert_equal(l_human.exit_code, 1)
        assert_true("E-LINEAR-ABANDONED" in l_human.stdout_text)
        assert_true("must call finish()" in l_human.stdout_text)
        assert_false("(else: must call finish())" in l_human.stdout_text)
        assert_true(" | " in l_human.stdout_text)
    finally:
        _rm_tmp_dir(tmp_dir)


def test_codediff_all_9_aligned_and_f14_17_genuine() raises:
    # 1. T2-F07-03: Outer[Int].U -> param-unbound-member-alias (and positive Outer[Int].T)
    var f07_neg = _check_src(
        (
            "struct Outer[T: AnyType, U: AnyType]:\n"
            "    pass\n"
            "def main():\n"
            "    comptime Bad = Outer[Int].U\n"
            "    _ = Bad\n"
        ),
        "m5d_f07_03_neg.mojo",
    )
    assert_equal(f07_neg[0], 1)
    assert_equal(f07_neg[1], 1)
    assert_true(_has_code(f07_neg[3], "param-unbound-member-alias"))

    var f07_pos = _check_src(
        (
            "struct Outer[T: AnyType, U: AnyType]:\n"
            "    pass\n"
            "def main():\n"
            "    comptime Good = Outer[Int].T\n"
            "    var x: Good = 42\n"
            "    _ = x\n"
        ),
        "m5d_f07_03_pos.mojo",
    )
    assert_equal(f07_pos[0], 0)

    # 2. T2-F08-01: two '*' markers -> single canonical param-two-star-markers
    var f08 = _check_src(
        (
            "def two_stars[*Ts: Movable, *vals: Int]() -> Int:\n"
            "    return Ts.length + vals.length\n"
            "def main():\n"
            "    _ = two_stars[Int, 1]()\n"
        ),
        "m5d_f08_01.mojo",
    )
    assert_equal(f08[0], 1)
    assert_equal(f08[1], 1)
    assert_true(_has_code(f08[3], "param-two-star-markers"))

    # 3. T2-F11-08: ParameterList type mismatch -> type-mismatch
    var f11 = _check_src(
        (
            "from std.builtin.variadics import ParameterList\n"
            "def take_ints(xs: ParameterList[type=Int, _]):\n"
            "    _ = len(xs)\n"
            "def main():\n"
            '    take_ints(ParameterList.of["a"]())\n'
        ),
        "m5d_f11_08.mojo",
    )
    assert_equal(f11[0], 1)
    assert_true(_has_code(f11[3], "type-mismatch"))

    # 4. T2-F12-03: container tuple literal mismatch -> type-mismatch
    var f12_03 = _check_src(
        (
            "def f() -> List[Tuple[Int, Optional[Int]]]:\n"
            "    return [(1, 2)]\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        "m5d_f12_03.mojo",
    )
    assert_equal(f12_03[0], 1)
    assert_true(_has_code(f12_03[3], "type-mismatch"))

    # 5. T2-F12-06: tuple unpack assignment arity mismatch -> tuple-unpack-mismatch citing 3 & 2
    var f12_06 = _check_src(
        (
            "def main():\n"
            "    var a = [0]\n"
            '    var b = ["x"]\n'
            '    (a[0], b[0]) = (1, "ok", 3)\n'
        ),
        "m5d_f12_06.mojo",
    )
    assert_equal(f12_06[0], 1)
    assert_true(_has_code(f12_06[3], "tuple-unpack-mismatch"))
    assert_true(_has_msg_substr(f12_06[4], "3"))
    assert_true(_has_msg_substr(f12_06[4], "2"))

    # 6. T2-F13-07: chained implicit A -> B -> C -> type-mismatch (while direct non-@implicit stays implicit-convert-disallowed)
    var f13 = _check_src(
        (
            "@fieldwise_init\n"
            "struct A(Copyable, Deinitable):\n"
            "    var x: Int\n"
            "@fieldwise_init\n"
            "struct B(Copyable, Deinitable):\n"
            "    var x: Int\n"
            "    @implicit\n"
            "    def __init__(out self, a: A):\n"
            "        self.x = a.x\n"
            "@fieldwise_init\n"
            "struct C(Copyable, Deinitable):\n"
            "    var x: Int\n"
            "    @implicit\n"
            "    def __init__(out self, b: B):\n"
            "        self.x = b.x\n"
            "def main():\n"
            "    var c: C = A(1)\n"
            "    _ = c\n"
        ),
        "m5d_f13_07.mojo",
    )
    assert_equal(f13[0], 1)
    assert_true(_has_code(f13[3], "type-mismatch"))

    var direct_non_imp = _check_src(
        (
            "struct Box(Copyable, Deinitable):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int):\n"
            "        self.x = x\n"
            "def main():\n"
            "    var n: Int = 5\n"
            "    var b: Box = n\n"
            "    _ = b\n"
        ),
        "m5d_direct_non_imp.mojo",
    )
    assert_equal(direct_non_imp[0], 1)
    assert_true(_has_code(direct_non_imp[3], "implicit-convert-disallowed"))

    # 7. T2-F14-04: conditional inheritance bound fail -> trait-not-implemented
    var f14_04 = _check_src(
        (
            "trait Parent:\n    pass\ntrait Child(Parent):\n   "
            " pass\n@fieldwise_init\nstruct S[T: AnyType](Child where T == Int,"
            " Copyable, Deinitable):\n    var x: Int\ndef need_parent[T:"
            " Parent]():\n    pass\ndef main():\n    need_parent[S[String]]()\n"
        ),
        "m5d_f14_04.mojo",
    )
    assert_equal(f14_04[0], 1)
    assert_true(_has_code(f14_04[3], "trait-not-implemented"))

    # 8. T2-F14-10 pattern: single-candidate trait bound failure on runtime arg -> trait-not-implemented
    var f14_10 = _check_src(
        (
            "trait MyTrait:\n"
            "    def ping(self) -> Int: ...\n"
            "@fieldwise_init\n"
            "struct Plain(Copyable, Deinitable):\n"
            "    var x: Int\n"
            "def needs_trait[T: MyTrait](x: T) -> Int:\n"
            "    return x.ping()\n"
            "def main():\n"
            "    _ = needs_trait(Plain(1))\n"
        ),
        "m5d_f14_10.mojo",
    )
    assert_equal(f14_10[0], 1)
    assert_true(_has_code(f14_10[3], "trait-not-implemented"))

    # 9. T2-F14-13: Some[ReadTrait] failure -> trait-not-implemented
    var f14_13 = _check_src(
        (
            "trait ReadTrait:\n"
            "    def read_val(self) -> Int: ...\n"
            "@fieldwise_init\n"
            "struct NoRead(Copyable, Deinitable):\n"
            "    var v: Int\n"
            "def use_rd(x: Some[ReadTrait]) -> Int:\n"
            "    return x.read_val()\n"
            "def main():\n"
            "    _ = use_rd(NoRead(1))\n"
        ),
        "m5d_f14_13.mojo",
    )
    assert_equal(f14_13[0], 1)
    assert_true(_has_code(f14_13[3], "trait-not-implemented"))

    # 10. T2-F14-17: value-vs-type mismatch on T: AnyType -> genuine type-mismatch (NOT hacked where-violated)
    var f14_17 = _check_src(
        (
            "def f[T: AnyType]() where T == Int:\n"
            "    pass\n"
            "def main():\n"
            "    f[DType.float64]()\n"
        ),
        "m5d_f14_17.mojo",
    )
    assert_equal(f14_17[0], 1)
    assert_true(_has_code(f14_17[3], "type-mismatch"))
    assert_false(_has_code(f14_17[3], "where-violated"))


def test_runtime_imm_vs_comptime_imm_and_m5c_followups() raises:
    # Runtime imm param mutation -> E-MUTATE-IMMUTABLE
    var rt_imm = _check_src(
        "def f(x: Int):\n    x = 5\n",
        "m5d_rt_imm.mojo",
    )
    assert_equal(rt_imm[0], 1)
    assert_true(_has_code(rt_imm[3], "E-MUTATE-IMMUTABLE"))

    # Comptime for loop variable mutation -> cannot-mutate-immutable (03 §6 preserved)
    var ct_imm = _check_src(
        "def f():\n    comptime for i in range(3):\n        i = 5\n",
        "m5d_ct_imm.mojo",
    )
    assert_equal(ct_imm[0], 1)
    assert_true(_has_code(ct_imm[3], "cannot-mutate-immutable"))

    # T3-37 pattern: `_unsafe_get_enum_payload[1]()[0]` on linear `__union` in `try/except/finally` -> 0 errors, 0 warnings
    var t3_37 = _check_src(
        (
            "from std.memory import Pointer, forget_deinit\n"
            'struct LinVal(not Deinitable else "must consume", Movable):\n'
            "    var x: Int\n"
            "    def __init__(out self, x: Int):\n"
            "        self.x = x\n"
            "    def consume(deinit self) -> Int:\n"
            "        return self.x\n"
            'union TryUnion(not Deinitable else "must consume", Movable):\n'
            "    case Empty()\n"
            "    case Val(LinVal)\n"
            "    def take_or_zero(deinit self) -> Int:\n"
            "        if case .Empty() = self:\n"
            "            forget_deinit(self^)\n"
            "            return 0\n"
            "        var v = Pointer(\n"
            "            to=self._unsafe_get_enum_payload[1]()[0]\n"
            "        ).unsafe_take_pointee()\n"
            "        forget_deinit(self^)\n"
            "        return v^.consume()\n"
            "def maybe_raise(fail: Bool) raises:\n"
            "    if fail:\n"
            '        raise Error("err")\n'
            "def main():\n"
            "    var u = TryUnion.Val(LinVal(7))\n"
            "    try:\n"
            "        maybe_raise(False)\n"
            "        _ = u^.take_or_zero()\n"
            "    except _:\n"
            "        _ = u^.take_or_zero()\n"
            "    finally:\n"
            "        pass\n"
        ),
        "m5d_t3_37.mojo",
    )
    assert_equal(t3_37[0], 0)
    assert_equal(t3_37[1], 0)
    assert_equal(t3_37[2], 0)

    # T2-F18-09: E-GUARD-ELSE-FALLTHROUGH message includes "fall through"
    var f18_09 = _check_src(
        (
            "def bad_guard(opt: Optional[Int]) -> Int:\n"
            "    __guard case .Some(x) = opt else:\n"
            "        var y = 1\n"
            "        _ = y\n"
            "    return x\n"
        ),
        "m5d_f18_09.mojo",
    )
    assert_equal(f18_09[0], 1)
    assert_true(_has_code(f18_09[3], "E-GUARD-ELSE-FALLTHROUGH"))
    assert_true(_has_msg_substr(f18_09[4], "fall through"))


def test_m5_r2_enum_payload_validation_stdlib_gating_and_cascade_tier() raises:
    # 1. BG-1: All 5 invalid `_unsafe_get_enum_payload` parameter cases + valid symbolic & concrete
    var ep_oob_pos = _check_src(
        (
            "__union Simple:\n"
            "    case A(Int)\n"
            "    case B(String)\n"
            "def main():\n"
            "    var u = Simple.A(1)\n"
            "    var x = u._unsafe_get_enum_payload[99]()\n"
            "    _ = x\n"
        ),
        "m5d_r2_ep_oob_pos.mojo",
    )
    assert_equal(ep_oob_pos[0], 1)
    assert_equal(ep_oob_pos[1], 1)
    assert_true(_has_code(ep_oob_pos[3], "invalid-param-value"))

    var ep_oob_neg = _check_src(
        (
            "__union Simple:\n"
            "    case A(Int)\n"
            "    case B(String)\n"
            "def main():\n"
            "    var u = Simple.A(1)\n"
            "    var x = u._unsafe_get_enum_payload[-1]()\n"
            "    _ = x\n"
        ),
        "m5d_r2_ep_oob_neg.mojo",
    )
    assert_equal(ep_oob_neg[0], 1)
    assert_equal(ep_oob_neg[1], 1)
    assert_true(_has_code(ep_oob_neg[3], "invalid-param-value"))

    var ep_bad_str = _check_src(
        (
            "__union Simple:\n"
            "    case A(Int)\n"
            "def main():\n"
            "    var u = Simple.A(1)\n"
            '    var x = u._unsafe_get_enum_payload["bad"]()\n'
            "    _ = x\n"
        ),
        "m5d_r2_ep_bad_str.mojo",
    )
    assert_equal(ep_bad_str[0], 1)
    assert_equal(ep_bad_str[1], 1)
    assert_true(_has_code(ep_bad_str[3], "type-mismatch"))

    var ep_bad_type = _check_src(
        (
            "__union Simple:\n"
            "    case A(Int)\n"
            "def main():\n"
            "    var u = Simple.A(1)\n"
            "    var x = u._unsafe_get_enum_payload[Int]()\n"
            "    _ = x\n"
        ),
        "m5d_r2_ep_bad_type.mojo",
    )
    assert_equal(ep_bad_type[0], 1)
    assert_equal(ep_bad_type[1], 1)
    assert_true(_has_code(ep_bad_type[3], "type-mismatch"))

    var ep_bad_float_param = _check_src(
        (
            "__union Simple:\n"
            "    case A(Int)\n"
            "def get_f[x: Float64](u: Simple):\n"
            "    _ = u._unsafe_get_enum_payload[x]()\n"
        ),
        "m5d_r2_ep_bad_float.mojo",
    )
    assert_equal(ep_bad_float_param[0], 1)
    assert_equal(ep_bad_float_param[1], 1)
    assert_true(_has_code(ep_bad_float_param[3], "type-mismatch"))

    var ep_bad_bool_param = _check_src(
        (
            "__union Simple:\n"
            "    case A(Int)\n"
            "def get_b[x: Bool](u: Simple):\n"
            "    _ = u._unsafe_get_enum_payload[x]()\n"
        ),
        "m5d_r2_ep_bad_bool.mojo",
    )
    assert_equal(ep_bad_bool_param[0], 1)
    assert_equal(ep_bad_bool_param[1], 1)
    assert_true(_has_code(ep_bad_bool_param[3], "type-mismatch"))

    var ep_too_many = _check_src(
        (
            "__union Simple:\n"
            "    case A(Int)\n"
            "def main():\n"
            "    var u = Simple.A(1)\n"
            "    var x = u._unsafe_get_enum_payload[0, 1]()\n"
            "    _ = x\n"
        ),
        "m5d_r2_ep_too_many.mojo",
    )
    assert_equal(ep_too_many[0], 1)
    assert_equal(ep_too_many[1], 1)
    assert_true(_has_code(ep_too_many[3], "no-matching-overload"))

    var ep_missing = _check_src(
        (
            "__union Simple:\n"
            "    case A(Int)\n"
            "def main():\n"
            "    var u = Simple.A(1)\n"
            "    var x = u._unsafe_get_enum_payload[]()\n"
            "    _ = x\n"
        ),
        "m5d_r2_ep_missing.mojo",
    )
    assert_equal(ep_missing[0], 1)
    assert_equal(ep_missing[1], 1)
    assert_true(_has_code(ep_missing[3], "missing-required-param"))

    var ep_valid = _check_src(
        (
            "union Simple:\n"
            "    case A(Int)\n"
            "    case B(String)\n"
            "def get_p[id: Int](u: Simple):\n"
            "    _ = u._unsafe_get_enum_payload[id]()\n"
            "def main():\n"
            "    var u = Simple.A(1)\n"
            "    var a: Int = u._unsafe_get_enum_payload[0]()[0]\n"
            '    var u2 = Simple.B("hi")\n'
            "    var b: String = u2._unsafe_get_enum_payload[1]()[0]\n"
            "    _ = a\n"
            "    _ = b\n"
        ),
        "m5d_r2_ep_valid.mojo",
    )
    assert_equal(ep_valid[0], 0)
    assert_equal(ep_valid[1], 0)
    assert_equal(ep_valid[2], 0)

    # 2. User-defined `struct Never:` must NOT be treated as `std.builtin.Never`
    var usr_never_raises = _check_src(
        (
            "@fieldwise_init\n"
            "struct Never(Copyable, Deinitable):\n"
            "    var code: Int\n"
            "def boom() raises Never:\n"
            "    raise Never(1)\n"
            "def caller():\n"
            "    boom()\n"
        ),
        "m5d_r2_usr_never_raises.mojo",
    )
    assert_equal(usr_never_raises[0], 1)
    assert_true(_has_code(usr_never_raises[3], "E-UNHANDLED-RAISES"))

    var usr_never_ret = _check_src(
        (
            "@fieldwise_init\n"
            "struct Never(Copyable, Deinitable):\n"
            "    var code: Int\n"
            "def make_never() -> Never:\n"
            "    return Never(0)\n"
            "def f() -> Int:\n"
            "    _ = make_never()\n"
        ),
        "m5d_r2_usr_never_ret.mojo",
    )
    assert_equal(usr_never_ret[0], 1)
    assert_true(_has_code(usr_never_ret[3], "E-MISSING-RETURN"))

    # 3. User-defined `def abort()` & `def unreachable()` must NOT be treated as diverging
    var usr_abort = _check_src(
        "def abort():\n    pass\ndef f() -> Int:\n    abort()\n",
        "m5d_r2_usr_abort.mojo",
    )
    assert_equal(usr_abort[0], 1)
    assert_true(_has_code(usr_abort[3], "E-MISSING-RETURN"))

    var usr_unreachable = _check_src(
        "def unreachable():\n    pass\ndef f() -> Int:\n    unreachable()\n",
        "m5d_r2_usr_unreachable.mojo",
    )
    assert_equal(usr_unreachable[0], 1)
    assert_true(_has_code(usr_unreachable[3], "E-MISSING-RETURN"))

    # 4. User-defined `trait EnumLike:` must NOT be treated as `std.builtin.enum_like.EnumLike`
    var usr_enum_like = _check_src(
        (
            "trait EnumLike:\n"
            "    pass\n"
            "@fieldwise_init\n"
            "struct CustomKind(EnumLike, Copyable, Deinitable, Equatable):\n"
            "    comptime A = CustomKind(0)\n"
            "    comptime B = CustomKind(1)\n"
            "    var v: Int\n"
            "def g(opt: Optional[CustomKind]):\n"
            "    match opt:\n"
            "        case .None:\n"
            "            pass\n"
            "        case .Some(CustomKind.A):\n"
            "            pass\n"
            "        case .Some(CustomKind.B):\n"
            "            pass\n"
            "def f(k: CustomKind) -> Int:\n"
            "    match k:\n"
            "        case CustomKind.A:\n"
            "            return 1\n"
            "        case CustomKind.B:\n"
            "            return 2\n"
        ),
        "m5d_r2_usr_enum_like.mojo",
    )
    assert_equal(usr_enum_like[0], 1)
    assert_true(_has_code(usr_enum_like[3], "W-NON-EXHAUSTIVE-MATCH"))
    assert_true(_has_msg_substr(usr_enum_like[4], "add a '_' case"))
    assert_true(_has_code(usr_enum_like[3], "E-MISSING-RETURN"))

    # 5. User-defined `def unsafe_origin_cast(self)`:
    #    (a) normal user method emits 0 errors/warnings (no W-UNSAFE-ORIGIN-ERASURE)
    #    (b) user method returning `ref[MutAnyOrigin] Int` is NOT exempted from W-UNSAFE-ORIGIN-ERASURE
    var usr_cast_ok = _check_src(
        (
            "@fieldwise_init\n"
            "struct UserCast(Copyable, Deinitable):\n"
            "    var v: Int\n"
            "    def unsafe_origin_cast(self) -> Int:\n"
            "        return self.v\n"
            "def main():\n"
            "    var u = UserCast(7)\n"
            "    var x = u.unsafe_origin_cast()\n"
            "    _ = x\n"
        ),
        "m5d_r2_usr_cast_ok.mojo",
        strict_origins=True,
    )
    assert_equal(usr_cast_ok[0], 0)
    assert_equal(usr_cast_ok[1], 0)
    assert_equal(usr_cast_ok[2], 0)
    assert_false(_has_code(usr_cast_ok[3], "W-UNSAFE-ORIGIN-ERASURE"))

    var usr_cast_no_exempt = _check_src(
        (
            "from std.memory import Pointer\n@fieldwise_init\nstruct"
            " FakeCast(Copyable, Deinitable):\n    var v: Int\n    def"
            " unsafe_origin_cast(\n        self, p: Pointer[Int,"
            " MutAnyOrigin]\n    ) -> ref[MutAnyOrigin] Int:\n        return"
            " p[]\ndef sneaky[\n    o: MutOrigin\n](\n    f: FakeCast, p:"
            " Pointer[Int, MutAnyOrigin], ref[o] anchor: Int\n) -> ref[o]"
            " Int:\n    _ = anchor\n    return f.unsafe_origin_cast(p)\n"
        ),
        "m5d_r2_usr_cast_no_exempt.mojo",
        strict_origins=True,
    )
    assert_equal(usr_cast_no_exempt[0], 1)
    assert_equal(usr_cast_no_exempt[1], 1)
    assert_true(_has_code(usr_cast_no_exempt[3], "W-UNSAFE-ORIGIN-ERASURE"))

    # 5c. User-defined `struct MutOrigin` shadowing must NOT trigger `E-ORIGIN-EQ-COMPTIME-IF`
    var usr_mut_origin = _check_src(
        (
            "@fieldwise_init\n"
            "struct MutOrigin(Copyable, Deinitable):\n"
            "    var id: Int\n"
            "    def equals(self, other: MutOrigin) -> Bool:\n"
            "        return self.id == other.id\n"
            "def main():\n"
            "    comptime if MutOrigin(1).equals(MutOrigin(1)):\n"
            "        pass\n"
        ),
        "m5d_r2_usr_mut_origin.mojo",
    )
    assert_equal(usr_mut_origin[0], 0)
    assert_false(_has_code(usr_mut_origin[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    # 6. Reviewer Adv #1: Phase 5 codes do NOT suppress Phase 3 Tier-2 errors at same span;
    #    Phase 3 `E-MUTATE-IMMUTABLE` still does.
    var eng = DiagnosticEngine()
    var sp1 = FileSpan(FileId(0), 10, 15)
    var sp2 = FileSpan(FileId(0), 25, 30)
    var id_p5 = eng.emit("E-EXCLUSIVITY-ALIAS", sp1, "alias conflict")
    var id_t2_keep = eng.emit("type-mismatch", sp1, "distinct type error")
    var id_p3_imm = eng.emit("E-MUTATE-IMMUTABLE", sp2, "cannot mutate")
    var id_t2_drop = eng.emit("type-mismatch", sp2, "cascade on imm")
    eng.suppress_secondary_cascades()
    assert_true(eng.is_record_committed(id_p5))
    assert_true(eng.is_record_committed(id_t2_keep))
    assert_true(eng.is_record_committed(id_p3_imm))
    assert_false(eng.is_record_committed(id_t2_drop))


def test_m5_r3_enum_payload_bg1a_bg1b() raises:
    """M5 R3 regression tests for `_unsafe_get_enum_payload[id]()`:
    BG-1a (reject dynamic/runtime values) and BG-1b (validate `ep_tid` before
    `.int_val` and enforce exact `DType.int` on both concrete and symbolic
    scalars), plus full positive controls."""
    var hdr = "union Simple:\n    case A(Int)\n    case B(String)\n"

    # BG-1a: Dynamic / runtime values rejected with `non-comptime-value-in-comptime`
    var bg1a_local = _check_src(
        hdr
        + "def main():\n"
        "    var u = Simple.A(1)\n"
        "    var idx: Int = 0\n"
        "    var x = u._unsafe_get_enum_payload[idx]()\n"
        "    _ = x\n",
        "m5d_r3_bg1a_local.mojo",
    )
    assert_equal(bg1a_local[0], 1)
    assert_equal(bg1a_local[1], 1)
    assert_true(_has_code(bg1a_local[3], "non-comptime-value-in-comptime"))

    var bg1a_param = _check_src(
        hdr
        + "def bad(u: Simple, idx: Int):\n"
        "    var x = u._unsafe_get_enum_payload[idx]()\n"
        "    _ = x\n",
        "m5d_r3_bg1a_param.mojo",
    )
    assert_equal(bg1a_param[0], 1)
    assert_equal(bg1a_param[1], 1)
    assert_true(_has_code(bg1a_param[3], "non-comptime-value-in-comptime"))

    var bg1a_expr = _check_src(
        hdr
        + "def main():\n"
        "    var u = Simple.A(1)\n"
        "    var idx: Int = 0\n"
        "    var x = u._unsafe_get_enum_payload[idx + 1]()\n"
        "    _ = x\n",
        "m5d_r3_bg1a_expr.mojo",
    )
    assert_equal(bg1a_expr[0], 1)
    assert_equal(bg1a_expr[1], 1)
    assert_true(_has_code(bg1a_expr[3], "non-comptime-value-in-comptime"))

    var bg1a_ctor = _check_src(
        hdr
        + "def main():\n"
        "    var u = Simple.A(1)\n"
        "    var idx: Int = 0\n"
        "    var x = u._unsafe_get_enum_payload[Int(idx)]()\n"
        "    _ = x\n",
        "m5d_r3_bg1a_ctor.mojo",
    )
    assert_equal(bg1a_ctor[0], 1)
    assert_equal(bg1a_ctor[1], 1)
    assert_true(_has_code(bg1a_ctor[3], "non-comptime-value-in-comptime"))

    var bg1a_for = _check_src(
        hdr
        + "def main():\n"
        "    var u = Simple.A(1)\n"
        "    for i in range(2):\n"
        "        _ = u._unsafe_get_enum_payload[i]()\n",
        "m5d_r3_bg1a_for.mojo",
    )
    assert_equal(bg1a_for[0], 1)
    assert_equal(bg1a_for[1], 1)
    assert_true(_has_code(bg1a_for[3], "non-comptime-value-in-comptime"))

    var bg1a_field = _check_src(
        hdr
        + "@fieldwise_init\n"
        "struct Holder[N: Int](Copyable, Deinitable):\n"
        "    var v: Int\n"
        "def main():\n"
        "    var h = Holder[0](0)\n"
        "    var u = Simple.A(1)\n"
        "    _ = u._unsafe_get_enum_payload[h.v]()\n",
        "m5d_r3_bg1a_field.mojo",
    )
    assert_equal(bg1a_field[0], 1)
    assert_equal(bg1a_field[1], 1)
    assert_true(_has_code(bg1a_field[3], "non-comptime-value-in-comptime"))

    # BG-1b: Concrete non-`DType.int` integral scalars rejected with `type-mismatch`
    var bad_concrete_types: List[String] = [
        "Int32",
        "UInt8",
        "Int64",
        "UInt",
        "Int8",
    ]
    for ci in range(len(bad_concrete_types)):
        var tname = bad_concrete_types[ci]
        var res_c = _check_src(
            hdr
            + (
                "def main():\n"
                "    var u = Simple.A(1)\n"
                "    var x = u._unsafe_get_enum_payload["
                + tname
                + "(0)]()\n    _ = x\n"
            ),
            "m5d_r3_bg1b_c_" + tname + ".mojo",
        )
        assert_equal(res_c[0], 1)
        assert_equal(res_c[1], 1)
        assert_true(_has_code(res_c[3], "type-mismatch"))

    # BG-1b: Symbolic non-`DType.int` scalars rejected with `type-mismatch`
    var bad_symbolic_types: List[String] = [
        "Int32",
        "UInt8",
        "Int64",
        "UInt",
        "Int8",
        "Scalar[DType.bool]",
        "SIMD[DType.bool, 1]",
    ]
    for si in range(len(bad_symbolic_types)):
        var tname = bad_symbolic_types[si]
        var res_s = _check_src(
            hdr
            + (
                "def g[x: "
                + tname
                + "](u: Simple):\n    _ = u._unsafe_get_enum_payload[x]()\n"
            ),
            "m5d_r3_bg1b_s_" + String(si) + ".mojo",
        )
        assert_equal(res_s[0], 1)
        assert_equal(res_s[1], 1)
        assert_true(_has_code(res_s[3], "type-mismatch"))

    # Positive controls: all valid comptime `Int` / `Scalar[DType.int]` / `SIMD[DType.int, 1]` / `IntLiteral`
    var pos_ctrl = _check_src(
        hdr
        + "@fieldwise_init\nstruct Holder[N: Int](Copyable, Deinitable):\n   "
        " comptime IDX = 1\n    var v: Int\ndef g_int[id: Int](u: Simple):\n "
        "   _ = u._unsafe_get_enum_payload[id]()\ndef g_scalar[id:"
        " Scalar[DType.int]](u: Simple):\n    _ ="
        " u._unsafe_get_enum_payload[id]()\ndef g_simd[id: SIMD[DType.int,"
        " 1]](u: Simple):\n    _ = u._unsafe_get_enum_payload[id]()\ndef"
        " g_intlit[id: IntLiteral](u: Simple):\n    _ ="
        " u._unsafe_get_enum_payload[id]()\ndef main():\n    comptime IDX ="
        " 1\n    var h = Holder[0](5)\n    var u0 = Simple.A(42)\n    var u1"
        ' = Simple.B("ok")\n    var a0: Int ='
        " u0._unsafe_get_enum_payload[0]()[0]\n    var a1: String ="
        " u1._unsafe_get_enum_payload[1]()[0]\n    var a2: Int ="
        " u0._unsafe_get_enum_payload[Int(0)]()[0]\n    var a3: Int ="
        " u0._unsafe_get_enum_payload[Scalar[DType.int](0)]()[0]\n    var a4:"
        " Int = u0._unsafe_get_enum_payload[SIMD[DType.int, 1](0)]()[0]\n   "
        " var a5: String = u1._unsafe_get_enum_payload[0 + 1]()[0]\n    var"
        " a6: String = u1._unsafe_get_enum_payload[IDX]()[0]\n    var a7: Int"
        " = u0._unsafe_get_enum_payload[id=0]()[0]\n    _ ="
        " u0._unsafe_get_enum_payload[h.N]()\n    var a9: String ="
        " u1._unsafe_get_enum_payload[h.IDX]()[0]\n    _ = (a0, a1, a2, a3,"
        " a4, a5, a6, a7, a9)\n",
        "m5d_r3_bg1_pos_ctrl.mojo",
    )
    assert_equal(pos_ctrl[0], 0)
    assert_equal(pos_ctrl[1], 0)
    assert_equal(pos_ctrl[2], 0)


def test_m5_r4_enum_payload_shadowing_and_aliases() raises:
    """M5 R4 regression tests for `R3-REV-1`, `BG-1a-R3`, and `BG-1b-R3`:
    lexical shadowing priority (including `comptime for` bodies) and module-level
    `Scalar`/`SIMD`/`DType`/struct/5-hop alias chains."""
    var hdr = (
        "union Simple(Copyable, Deinitable):\n    case A(Int)\n    case"
        " B(String)\n"
    )

    # R3-REV-1 + BG-1a-R3 negatives (each MUST emit exact 1 `non-comptime-value-in-comptime`)
    var neg_shadow_srcs = List[String]()
    neg_shadow_srcs.append(
        hdr
        + "def f(u: Simple):\n    comptime i = 0\n    for i in range(2):\n"
        "        _ = u._unsafe_get_enum_payload[i]()\n"
    )
    neg_shadow_srcs.append(
        hdr
        + "def f(u: Simple):\n    comptime idx = 0\n    if True:\n        var"
        " idx: Int = 0\n        _ = u._unsafe_get_enum_payload[idx]()\n"
    )
    neg_shadow_srcs.append(
        hdr
        + "def main():\n    comptime idx = 0\n    def inner(u: Simple, idx:"
        " Int):\n        _ = u._unsafe_get_enum_payload[idx]()\n    _ ="
        " inner\n"
    )
    neg_shadow_srcs.append(
        hdr
        + "def main():\n    comptime idx = 0\n    def inner(u: Simple):\n      "
        "  var idx: Int = 0\n        _ = u._unsafe_get_enum_payload[idx]()\n "
        "   _ = inner\n"
    )
    neg_shadow_srcs.append(
        hdr
        + "def main():\n    comptime for idx in range(2):\n"
        "        def inner(u: Simple, idx: Int):\n"
        "            _ = u._unsafe_get_enum_payload[idx]()\n        _ = inner\n"
    )
    neg_shadow_srcs.append(
        hdr
        + "def main():\n    comptime for idx in range(2):\n"
        "        def inner(u: Simple):\n            var idx: Int = 0\n"
        "            _ = u._unsafe_get_enum_payload[idx]()\n        _ = inner\n"
    )
    for ni in range(len(neg_shadow_srcs)):
        var r = _check_src(
            neg_shadow_srcs[ni], "m5d_r4_shadow_neg_" + String(ni) + ".mojo"
        )
        assert_equal(r[0], 1)
        assert_equal(r[1], 1)
        assert_equal(r[2], 0)
        assert_true(_has_code(r[3], "non-comptime-value-in-comptime"))

    # R3-REV-1 + BG-1a-R3 positive shadowing controls (MUST return rc=0, 0 errors, 0 warnings)
    var pos_shadow = _check_src(
        hdr
        + "def f_if(u: Simple):\n    var idx: Int = 0\n    _ = idx\n    if"
        " True:\n        comptime idx = 0\n        _ ="
        " u._unsafe_get_enum_payload[idx]()\ndef f_ctfor(u: Simple):\n    var"
        " i: Int = 0\n    _ = i\n    comptime for i in range(2):\n        _ ="
        " u._unsafe_get_enum_payload[i]()\ndef f_nested_ct(u: Simple):\n   "
        " var idx: Int = 0\n    _ = idx\n    def inner(u2: Simple):\n       "
        " comptime idx = 0\n        _ = u2._unsafe_get_enum_payload[idx]()\n "
        "   inner(u)\ndef f_fp1():\n    var x: Int = 0\n    _ = x\n    def"
        " inner[x: Int](u2: Simple):\n        _ ="
        " u2._unsafe_get_enum_payload[x]()\n    _ = inner\ndef f_fp2(x:"
        " Int):\n    _ = x\n    def inner[x: Int](u: Simple):\n        _ ="
        " u._unsafe_get_enum_payload[x]()\n    _ = inner\ndef"
        " f_ctfor_nested():\n    comptime for i in range(2):\n        def"
        " inner(u: Simple):\n            _ ="
        " u._unsafe_get_enum_payload[i]()\n        def inner_p[i: Int](u:"
        " Simple):\n            _ = u._unsafe_get_enum_payload[i]()\n       "
        " _ = (inner, inner_p)\n",
        "m5d_r4_shadow_pos.mojo",
    )
    assert_equal(pos_shadow[0], 0)
    assert_equal(pos_shadow[1], 0)
    assert_equal(pos_shadow[2], 0)

    # BG-1b-R3 positives: module-level Scalar/SIMD aliases, DType alias, struct alias, 5-hop chain
    var pos_alias = _check_src(
        hdr
        + "comptime C_SC: Scalar[DType.int] = 0\ncomptime C_SC2 ="
        " C_SC\ncomptime MyInt = Scalar[DType.int]\ncomptime C_MY: MyInt ="
        " 0\ncomptime C_SIMD: SIMD[DType.int, 1] = 0\ncomptime MY_DT ="
        " DType.int\nstruct H:\n    comptime Good ="
        " Scalar[DType.int]\ncomptime I1 = Scalar[DType.int]\ncomptime I2 ="
        " I1\ncomptime I3 = I2\ncomptime I4 = I3\ncomptime I5 = I4\ndef"
        " g_dt[x: Scalar[MY_DT]](u: Simple):\n    _ ="
        " u._unsafe_get_enum_payload[x]()\ndef g_dts[x: SIMD[MY_DT, 1]](u:"
        " Simple):\n    _ = u._unsafe_get_enum_payload[x]()\ndef g_h[x:"
        " H.Good](u: Simple):\n    _ = u._unsafe_get_enum_payload[x]()\ndef"
        " g_5[x: I5](u: Simple):\n    _ ="
        " u._unsafe_get_enum_payload[x]()\ndef main():\n    var u0 ="
        ' Simple.A(42)\n    var u1 = Simple.B("ok")\n    var a0: Int ='
        " u0._unsafe_get_enum_payload[C_SC]()[0]\n    var a1: String ="
        " u1._unsafe_get_enum_payload[C_SC + 1]()[0]\n    var a2: Int ="
        " u0._unsafe_get_enum_payload[C_SC2]()[0]\n    var a3: Int ="
        " u0._unsafe_get_enum_payload[C_MY]()[0]\n    var a4: Int ="
        " u0._unsafe_get_enum_payload[C_SIMD]()[0]\n    _ = (a0, a1, a2, a3,"
        " a4)\n",
        "m5d_r4_alias_pos.mojo",
    )
    assert_equal(pos_alias[0], 0)
    assert_equal(pos_alias[1], 0)
    assert_equal(pos_alias[2], 0)

    # BG-1b-R3 OOB: module-level Scalar[DType.int] = 99 MUST emit `invalid-param-value` (NOT `type-mismatch`)
    var oob_sc = _check_src(
        hdr
        + "comptime C_SC: Scalar[DType.int] = 99\n"
        "def f(u: Simple):\n    _ = u._unsafe_get_enum_payload[C_SC]()\n",
        "m5d_r4_csc_oob.mojo",
    )
    assert_equal(oob_sc[0], 1)
    assert_equal(oob_sc[1], 1)
    assert_true(_has_code(oob_sc[3], "invalid-param-value"))
    assert_true(not _has_code(oob_sc[3], "type-mismatch"))

    # BG-1b-R3 negatives: non-DType.int / width!=1 aliases MUST emit exact 1 `type-mismatch`
    var neg_alias_srcs = List[String]()
    neg_alias_srcs.append(
        hdr
        + "comptime MY_DT = DType.bool\ndef g[x: Scalar[MY_DT]](u: Simple):\n"
        "    _ = u._unsafe_get_enum_payload[x]()\n"
    )
    neg_alias_srcs.append(
        hdr
        + "comptime MY_DT = DType.int32\ndef g[x: Scalar[MY_DT]](u: Simple):\n"
        "    _ = u._unsafe_get_enum_payload[x]()\n"
    )
    neg_alias_srcs.append(
        hdr
        + "struct H:\n    comptime Bad = Scalar[DType.bool]\n"
        "def g[x: H.Bad](u: Simple):\n    _ = u._unsafe_get_enum_payload[x]()\n"
    )
    neg_alias_srcs.append(
        hdr
        + "comptime C_SB: Scalar[DType.bool] = False\n"
        "def f(u: Simple):\n    _ = u._unsafe_get_enum_payload[C_SB]()\n"
    )
    neg_alias_srcs.append(
        hdr
        + "comptime C_S2: SIMD[DType.int, 2] = 0\n"
        "def f(u: Simple):\n    _ = u._unsafe_get_enum_payload[C_S2]()\n"
    )
    neg_alias_srcs.append(
        hdr
        + "comptime B1 = Scalar[DType.bool]\ncomptime B2 = B1\ncomptime B3 ="
        " B2\n"
        "comptime B4 = B3\ncomptime B5 = B4\ndef g[x: B5](u: Simple):\n"
        "    _ = u._unsafe_get_enum_payload[x]()\n"
    )
    for bi in range(len(neg_alias_srcs)):
        var rb = _check_src(
            neg_alias_srcs[bi], "m5d_r4_alias_neg_" + String(bi) + ".mojo"
        )
        assert_equal(rb[0], 1)
        assert_equal(rb[1], 1)
        assert_true(_has_code(rb[3], "type-mismatch"))


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_m5d_phase6_cli_codediff", filter)
    runner.run(
        "test_file_line_index_log_lookup_and_line_text",
        test_file_line_index_log_lookup_and_line_text,
    )
    runner.run(
        "test_render_invalid_span_human_snippets_and_json_schema_v1",
        test_render_invalid_span_human_snippets_and_json_schema_v1,
    )
    runner.run(
        "test_engine_on_dedup_deterministic_order_strict_origins_and_cascade",
        test_engine_on_dedup_deterministic_order_strict_origins_and_cascade,
    )
    runner.run(
        "test_cli_flags_exit_codes_strict_origins_warnings_and_linear_json",
        test_cli_flags_exit_codes_strict_origins_warnings_and_linear_json,
    )
    runner.run(
        "test_codediff_all_9_aligned_and_f14_17_genuine",
        test_codediff_all_9_aligned_and_f14_17_genuine,
    )
    runner.run(
        "test_runtime_imm_vs_comptime_imm_and_m5c_followups",
        test_runtime_imm_vs_comptime_imm_and_m5c_followups,
    )
    runner.run(
        "test_m5_r2_enum_payload_validation_stdlib_gating_and_cascade_tier",
        test_m5_r2_enum_payload_validation_stdlib_gating_and_cascade_tier,
    )
    runner.run(
        "test_m5_r3_enum_payload_bg1a_bg1b", test_m5_r3_enum_payload_bg1a_bg1b
    )
    runner.run(
        "test_m5_r4_enum_payload_shadowing_and_aliases",
        test_m5_r4_enum_payload_shadowing_and_aliases,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
