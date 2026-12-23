"""Unit tests for M11 Wave 1: LocalSpan sub-spans, CallDelimMeta, completion-safe parser/lexer recovery, sema partial dot synthesis, and AST-scoped cascade suppression."""

from std.collections import List
from std.sys.info import size_of
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import (
    DiagnosticEngine,
    DiagnosticSeverity,
    StmtErrorRange,
)
from mo_check.driver.checker import CheckerConfig, CheckerDriver
from mo_check.ir.ids import DeclId, ExprId, FileId, FileSpan
from mo_check.ir.interner import StringInterner
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.infer import run_phase3_sema
from mo_check.sema.infer_core import p3_expr_key
from mo_check.syntax.ast import (
    AstArgUnpackStyle,
    AttrSpanMeta,
    CallDelimMeta,
    ExprKind,
    FileAstArena,
    LocalSpan,
    StmtKind,
    collect_stmt_error_ranges,
)
from mo_check.syntax.lexer import lex_source
from mo_check.syntax.parser import parse_source


def _slice(src: String, sp: LocalSpan) -> String:
    if not sp.is_valid():
        return String("")
    return String(src[byte = Int(sp.start) : Int(sp.end)])


def _has_code(diag: DiagnosticEngine, target: String) -> Bool:
    var recs = diag.committed_records()
    for i in range(len(recs)):
        if recs[i].code == target:
            return True
    return False


def _count_code(diag: DiagnosticEngine, target: String) -> Int:
    var recs = diag.committed_records()
    var n = 0
    for i in range(len(recs)):
        if recs[i].code == target:
            n += 1
    return n


def test_local_span_and_call_delim_meta_types() raises:
    assert_equal(size_of[LocalSpan](), 8)
    assert_equal(size_of[CallDelimMeta](), 8)

    assert_false(LocalSpan.EMPTY.is_valid())
    assert_true(LocalSpan(0, 3).is_valid())
    assert_false(LocalSpan(5, 5).is_valid())
    assert_equal(
        LocalSpan(4, 9).to_file_span(FileId(2)), FileSpan(FileId(2), 4, 9)
    )
    assert_equal(
        LocalSpan.from_file_span(FileSpan(FileId(2), 4, 9)), LocalSpan(4, 9)
    )
    assert_equal(LocalSpan.from_file_span(FileSpan.INVALID), LocalSpan.EMPTY)

    assert_false(CallDelimMeta.INVALID.is_valid())
    assert_false(CallDelimMeta.INVALID.is_closed())
    var closed = CallDelimMeta(10, 20)
    assert_true(closed.is_valid())
    assert_true(closed.is_closed())
    var unclosed = CallDelimMeta(10, CallDelimMeta.UNCLOSED)
    assert_true(unclosed.is_valid())
    assert_false(unclosed.is_closed())


def test_ast_decl_param_capture_enum_call_import_attr_sub_spans() raises:
    var src = String(
        "from pkg.sub.mod import sym as aliased\n"
        "import alpha.beta as ab\n"
        "comptime MY_CONST: Int = 7\n"
        "trait Greeter:\n"
        "    def greet(self) -> Int: ...\n"
        "enum Color:\n"
        "    case Red\n"
        "    case Green\n"
        "union Shape:\n"
        "    case Circle(Int)\n"
        "struct Box[T: Copyable]:\n"
        "    var val: T\n"
        "__extension Box:\n"
        "    pass\n"
        "def make[N: Int](mut x: Int, var y: Int) {mut a, var b^, c} -> Int:\n"
        "    var r = foo(1, bar=x.field, *xs, **kw)\n"
        "    var s = arr[0]\n"
        "    var e: Color = .Red\n"
        "    return r\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(1), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)

    var top = arena.view_stmt_ids(arena.module_stmts)
    assert_equal(len(top), 9)

    # 0: from pkg.sub.mod import sym as aliased
    if case .import_stmt(_, items_sp, is_from) = arena.get_stmt(top[0]).kind:
        assert_true(is_from)
        var items = arena.view_import_items(items_sp)
        assert_equal(len(items), 1)
        var segs = arena.view_local_spans(items[0].segment_spans)
        assert_equal(len(segs), 3)
        assert_equal(_slice(src, segs[0]), "pkg")
        assert_equal(_slice(src, segs[1]), "sub")
        assert_equal(_slice(src, segs[2]), "mod")
        assert_equal(_slice(src, items[0].name_span), "sym")
        assert_equal(_slice(src, items[0].as_span), "aliased")
    else:
        assert_true(False)

    # 1: import alpha.beta as ab
    if case .import_stmt(_, items_sp, is_from) = arena.get_stmt(top[1]).kind:
        assert_false(is_from)
        var items = arena.view_import_items(items_sp)
        assert_equal(len(items), 1)
        var segs = arena.view_local_spans(items[0].segment_spans)
        assert_equal(len(segs), 2)
        assert_equal(_slice(src, segs[0]), "alpha")
        assert_equal(_slice(src, segs[1]), "beta")
        assert_false(items[0].name_span.is_valid())
        assert_equal(_slice(src, items[0].as_span), "ab")
    else:
        assert_true(False)

    # 2: comptime MY_CONST
    assert_equal(_slice(src, arena.stmt_kw_span(top[2])), "comptime")
    assert_equal(_slice(src, arena.stmt_name_span(top[2])), "MY_CONST")

    # 3: trait Greeter
    assert_equal(_slice(src, arena.stmt_kw_span(top[3])), "trait")
    assert_equal(_slice(src, arena.stmt_name_span(top[3])), "Greeter")

    # 4: enum Color + case Red / Green
    assert_equal(_slice(src, arena.stmt_kw_span(top[4])), "enum")
    assert_equal(_slice(src, arena.stmt_name_span(top[4])), "Color")
    if case .type_decl(ti) = arena.get_stmt(top[4]).kind:
        var body = arena.view_stmt_ids(arena.get_type_decl(ti).body)
        assert_equal(len(body), 2)
        assert_equal(_slice(src, arena.stmt_kw_span(body[0])), "case")
        assert_equal(_slice(src, arena.stmt_name_span(body[0])), "Red")
        assert_equal(_slice(src, arena.stmt_kw_span(body[1])), "case")
        assert_equal(_slice(src, arena.stmt_name_span(body[1])), "Green")
    else:
        assert_true(False)

    # 5: union Shape + case Circle(Int)
    assert_equal(_slice(src, arena.stmt_kw_span(top[5])), "union")
    assert_equal(_slice(src, arena.stmt_name_span(top[5])), "Shape")
    if case .type_decl(ti) = arena.get_stmt(top[5]).kind:
        var body = arena.view_stmt_ids(arena.get_type_decl(ti).body)
        assert_equal(len(body), 1)
        assert_equal(_slice(src, arena.stmt_kw_span(body[0])), "case")
        assert_equal(_slice(src, arena.stmt_name_span(body[0])), "Circle")
    else:
        assert_true(False)

    # 6: struct Box[T: Copyable]
    assert_equal(_slice(src, arena.stmt_kw_span(top[6])), "struct")
    assert_equal(_slice(src, arena.stmt_name_span(top[6])), "Box")
    if case .type_decl(ti) = arena.get_stmt(top[6]).kind:
        var ps = arena.view_params(arena.get_type_decl(ti).params)
        assert_equal(len(ps), 1)
        assert_false(ps[0].kw_span.is_valid())
        assert_equal(_slice(src, ps[0].name_span), "T")
    else:
        assert_true(False)

    # 7: __extension Box
    assert_equal(_slice(src, arena.stmt_kw_span(top[7])), "__extension")
    assert_equal(_slice(src, arena.stmt_name_span(top[7])), "Box")

    # 8: def make[N: Int](mut x: Int, var y: Int) {mut a, var b^, c} -> Int:
    assert_equal(_slice(src, arena.stmt_kw_span(top[8])), "def")
    assert_equal(_slice(src, arena.stmt_name_span(top[8])), "make")
    if case .def_decl(di) = arena.get_stmt(top[8]).kind:
        ref dd = arena.get_def_decl(di)
        var params = arena.view_params(dd.sig.params)
        assert_equal(len(params), 1)
        assert_equal(_slice(src, params[0].name_span), "N")

        var args = arena.view_params(dd.sig.args)
        assert_equal(len(args), 2)
        assert_equal(_slice(src, args[0].kw_span), "mut")
        assert_equal(_slice(src, args[0].name_span), "x")
        assert_equal(_slice(src, args[1].kw_span), "var")
        assert_equal(_slice(src, args[1].name_span), "y")

        var caps = arena.view_captures(dd.sig.captures)
        assert_equal(len(caps), 3)
        assert_equal(_slice(src, caps[0].kw_span), "mut")
        assert_equal(_slice(src, caps[0].name_span), "a")
        assert_equal(_slice(src, caps[1].kw_span), "var")
        assert_equal(_slice(src, caps[1].name_span), "b")
        assert_false(caps[2].kw_span.is_valid())
        assert_equal(_slice(src, caps[2].name_span), "c")

        var bstmts = arena.view_stmt_ids(dd.body)
        # Body stmt 0: var r = foo(1, bar=x.field, *xs, **kw)
        if case .var_decl(_, _, _, call_e, _) = arena.get_stmt(bstmts[0]).kind:
            var delim = arena.get_call_delim_meta(call_e)
            assert_true(delim.is_closed())
            assert_equal(
                String(
                    src[byte = Int(delim.open_byte) : Int(delim.open_byte) + 1]
                ),
                "(",
            )
            assert_equal(
                String(
                    src[
                        byte = Int(delim.close_byte) : Int(delim.close_byte) + 1
                    ]
                ),
                ")",
            )
            if case .call(_, cargs_sp) = arena.get_expr(call_e).kind:
                var cargs = arena.view_call_args(cargs_sp)
                assert_equal(len(cargs), 4)
                assert_false(cargs[0].keyword_span.is_valid())
                assert_true(cargs[1].unpack_style == AstArgUnpackStyle.keyword)
                assert_equal(_slice(src, cargs[1].keyword_span), "bar")
                assert_false(cargs[2].keyword_span.is_valid())
                assert_false(cargs[3].keyword_span.is_valid())

                # x.field attr_ref dot_byte & member_span
                var attr_e = cargs[1].value
                var am = arena.get_attr_span_meta(attr_e)
                assert_true(am.is_valid())
                assert_equal(
                    String(src[byte = Int(am.dot_byte) : Int(am.dot_byte) + 1]),
                    ".",
                )
                assert_equal(_slice(src, am.member_span), "field")
            else:
                assert_true(False)
        else:
            assert_true(False)

        # Body stmt 1: var s = arr[0]
        if case .var_decl(_, _, _, sub_e, _) = arena.get_stmt(bstmts[1]).kind:
            var delim = arena.get_call_delim_meta(sub_e)
            assert_true(delim.is_closed())
            assert_equal(
                String(
                    src[byte = Int(delim.open_byte) : Int(delim.open_byte) + 1]
                ),
                "[",
            )
            assert_equal(
                String(
                    src[
                        byte = Int(delim.close_byte) : Int(delim.close_byte) + 1
                    ]
                ),
                "]",
            )
        else:
            assert_true(False)

        # Body stmt 2: var e: Color = .Red
        if case .var_decl(_, _, _, inf_e, _) = arena.get_stmt(bstmts[2]).kind:
            var am = arena.get_attr_span_meta(inf_e)
            assert_true(am.is_valid())
            assert_equal(
                String(src[byte = Int(am.dot_byte) : Int(am.dot_byte) + 1]), "."
            )
            assert_equal(_slice(src, am.member_span), "Red")
        else:
            assert_true(False)
    else:
        assert_true(False)


def test_partial_dot_and_unclosed_call_preservation() raises:
    # 1. Partial `foo.` before EOF, newline, `)`, `,`
    var src1 = String(
        "def f(foo: Int):\n"
        "    var a = foo.\n"
        "    var b = bar(foo., 1)\n"
        "    var c: Int = .\n"
    )
    var interner1 = StringInterner()
    var diag1 = DiagnosticEngine()
    var ast1 = parse_source(FileId(1), src1, interner1, diag1)
    assert_true(ast1.has_errors)
    assert_equal(_count_code(diag1, "E-PARSE-EXPECTED-MEMBER"), 3)

    var top1 = ast1.view_stmt_ids(ast1.module_stmts)
    assert_equal(len(top1), 1)
    if case .def_decl(di) = ast1.get_stmt(top1[0]).kind:
        var b = ast1.view_stmt_ids(ast1.get_def_decl(di).body)
        assert_equal(len(b), 3)

        # var a = foo.
        if case .var_decl(_, _, _, init0, _) = ast1.get_stmt(b[0]).kind:
            if case .attr_ref(base0, msym0, _) = ast1.get_expr(init0).kind:
                assert_equal(msym0, StringInterner.SYM_EMPTY)
                assert_true(base0.is_valid())
                var am0 = ast1.get_attr_span_meta(init0)
                assert_true(am0.is_valid())
                assert_equal(
                    String(
                        src1[byte = Int(am0.dot_byte) : Int(am0.dot_byte) + 1]
                    ),
                    ".",
                )
                assert_false(am0.member_span.is_valid())
                assert_true(ast1.is_partial_expr(init0))
            else:
                assert_true(False)
        else:
            assert_true(False)

        # var b = bar(foo., 1) -> call still parsed cleanly with 2 args!
        if case .var_decl(_, _, _, init1, _) = ast1.get_stmt(b[1]).kind:
            if case .call(_, cargs_sp) = ast1.get_expr(init1).kind:
                var cargs = ast1.view_call_args(cargs_sp)
                assert_equal(len(cargs), 2)
                if case .attr_ref(_, msym_arg, _) = ast1.get_expr(
                    cargs[0].value
                ).kind:
                    assert_equal(msym_arg, StringInterner.SYM_EMPTY)
                else:
                    assert_true(False)
            else:
                assert_true(False)
        else:
            assert_true(False)

        # var c: Int = .
        if case .var_decl(_, _, _, init2, _) = ast1.get_stmt(b[2]).kind:
            if case .inferred_attr_ref(msym2, _) = ast1.get_expr(init2).kind:
                assert_equal(msym2, StringInterner.SYM_EMPTY)
                var am2 = ast1.get_attr_span_meta(init2)
                assert_true(am2.is_valid())
                assert_equal(
                    String(
                        src1[byte = Int(am2.dot_byte) : Int(am2.dot_byte) + 1]
                    ),
                    ".",
                )
                assert_false(am2.member_span.is_valid())
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)

    # 2. Unclosed `foo(1, 2` at EOF preserves call + args + unclosed CallDelimMeta
    var src2 = String("foo(1, 2")
    var interner2 = StringInterner()
    var diag2 = DiagnosticEngine()
    var ast2 = parse_source(FileId(2), src2, interner2, diag2)
    assert_true(ast2.has_errors)
    assert_true(_has_code(diag2, "E-PARSE-UNCLOSED-CALL"))
    var top2 = ast2.view_stmt_ids(ast2.module_stmts)
    assert_equal(len(top2), 1)
    if case .expr_stmt(ce) = ast2.get_stmt(top2[0]).kind:
        if case .call(_, args_sp) = ast2.get_expr(ce).kind:
            assert_equal(Int(args_sp.count), 2)
            var delim = ast2.get_call_delim_meta(ce)
            assert_true(delim.is_valid())
            assert_false(delim.is_closed())
            assert_equal(delim.open_byte, UInt32(3))
            assert_equal(delim.close_byte, CallDelimMeta.UNCLOSED)
        else:
            assert_true(False)
    else:
        assert_true(False)

    # 3. Unclosed `arr[0, 1` at EOF preserves subscript + args + unclosed CallDelimMeta
    var src3 = String("arr[0, 1")
    var interner3 = StringInterner()
    var diag3 = DiagnosticEngine()
    var ast3 = parse_source(FileId(3), src3, interner3, diag3)
    assert_true(ast3.has_errors)
    assert_true(_has_code(diag3, "E-PARSE-UNCLOSED-SUBSCRIPT"))
    var top3 = ast3.view_stmt_ids(ast3.module_stmts)
    assert_equal(len(top3), 1)
    if case .expr_stmt(se) = ast3.get_stmt(top3[0]).kind:
        if case .subscript(_, args_sp) = ast3.get_expr(se).kind:
            assert_equal(Int(args_sp.count), 2)
            var delim = ast3.get_call_delim_meta(se)
            assert_true(delim.is_valid())
            assert_false(delim.is_closed())
            assert_equal(delim.open_byte, UInt32(3))
            assert_equal(delim.close_byte, CallDelimMeta.UNCLOSED)
        else:
            assert_true(False)
    else:
        assert_true(False)


def test_col0_unclosed_delim_lexer_and_parser_recovery() raises:
    # 1. Unclosed call inside `def broken()` followed by col-0 `def good()`
    var src = String(
        "def broken():\n"
        "    foo(1, 2\n"
        "\n"
        "def good() -> Int:\n"
        "    return 42\n"
        "\n"
        "struct AfterStruct:\n"
        "    var x: Int\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var ast = parse_source(FileId(10), src, interner, diag)
    assert_true(ast.has_errors)
    assert_true(_has_code(diag, "E-LEX-UNCLOSED-DELIM"))
    assert_true(_has_code(diag, "E-PARSE-UNCLOSED-CALL"))

    var top = ast.view_stmt_ids(ast.module_stmts)
    assert_equal(len(top), 3)

    # First decl: `def broken()` preserved with partial `foo(1, 2` call inside
    assert_equal(_slice(src, ast.stmt_name_span(top[0])), "broken")
    if case .def_decl(d0) = ast.get_stmt(top[0]).kind:
        var body0 = ast.view_stmt_ids(ast.get_def_decl(d0).body)
        assert_equal(len(body0), 1)
        if case .expr_stmt(ce) = ast.get_stmt(body0[0]).kind:
            if case .call(_, args_sp) = ast.get_expr(ce).kind:
                assert_equal(Int(args_sp.count), 2)
                assert_false(ast.get_call_delim_meta(ce).is_closed())
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)

    # Second decl: `def good()` parsed cleanly!
    assert_equal(_slice(src, ast.stmt_name_span(top[1])), "good")
    if case .def_decl(d1) = ast.get_stmt(top[1]).kind:
        var body1 = ast.view_stmt_ids(ast.get_def_decl(d1).body)
        assert_equal(len(body1), 1)
    else:
        assert_true(False)

    # Third decl: `struct AfterStruct:` parsed cleanly!
    assert_equal(_slice(src, ast.stmt_name_span(top[2])), "AfterStruct")

    # 2. Unclosed `[` before `@fieldwise_init` decorator at col 0
    var src2 = String(
        "comptime X = arr[1, 2\n\n@fieldwise_init\nstruct Dec:\n    var k:"
        " Int\n"
    )
    var interner2 = StringInterner()
    var diag2 = DiagnosticEngine()
    var ast2 = parse_source(FileId(11), src2, interner2, diag2)
    assert_true(_has_code(diag2, "E-LEX-UNCLOSED-DELIM"))
    var top2 = ast2.view_stmt_ids(ast2.module_stmts)
    assert_equal(len(top2), 2)
    assert_equal(_slice(src2, ast2.stmt_name_span(top2[1])), "Dec")

    # 3. Malformed function signature does not swallow subsequent top-level `def ok()`
    var src3 = String("def bad(x: Int\ndef ok() -> Int:\n    return 1\n")
    var interner3 = StringInterner()
    var diag3 = DiagnosticEngine()
    var ast3 = parse_source(FileId(12), src3, interner3, diag3)
    assert_true(ast3.has_errors)
    var found_ok = False
    var top3 = ast3.view_stmt_ids(ast3.module_stmts)
    for i in range(len(top3)):
        if _slice(src3, ast3.stmt_name_span(top3[i])) == "ok":
            found_ok = True
    assert_true(found_ok)

    # 4. Negative check: valid indented multiline call does NOT trigger col-0 recovery
    var src4 = String("def clean():\n    foo(\n        1,\n        2,\n    )\n")
    var interner4 = StringInterner()
    var diag4 = DiagnosticEngine()
    var _ = lex_source(FileId(13), src4, interner4, diag4)
    assert_equal(diag4.committed_error_count(), 0)


def test_sema_partial_dot_synthesizes_base_without_undefined_member() raises:
    var src = String(
        "@fieldwise_init\n"
        "struct Point(Copyable, ImplicitlyCopyable, Movable):\n"
        "    var x: Int\n"
        "    var y: Int\n\n"
        "enum Color(Copyable, ImplicitlyCopyable, Movable):\n"
        "    case red\n"
        "    case green\n\n"
        "def inspect(p: Point):\n"
        "    var a = p.\n"
        "    var c: Color = .\n"
        '    var bad_sibling: Int = "wrong"\n'
        "    _ = bad_sibling\n"
    )
    # 1. Full driver check: E-PARSE-EXPECTED-MEMBER present, NO undefined-member,
    #    NO inferred-member-no-context, and sibling type-mismatch preserved!
    var cfg = CheckerConfig()
    var paths: List[String] = [String("build/m11_partial_dot.mojo")]
    var srcs: List[String] = [src.copy()]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    assert_equal(res.exit_code, 1)
    assert_true(
        _has_code(res.diag, "E-PARSE-EXPECTED-MEMBER"),
        "expected E-PARSE-EXPECTED-MEMBER in driver diag",
    )
    assert_false(
        _has_code(res.diag, "undefined-member"),
        "unexpected undefined-member cascade in driver diag",
    )
    assert_false(
        _has_code(res.diag, "inferred-member-no-context"),
        "unexpected inferred-member-no-context cascade in driver diag",
    )
    assert_true(
        _has_code(res.diag, "type-mismatch"),
        "expected sibling type-mismatch to be preserved",
    )

    # 2. Direct Phase 3 inspection: verify `Phase3TypedInfo.expr_cvalues` records
    #    both `p`'s `Point` type (for `p.`) and `Color` (for `var c: Color = .`)!
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    CheckerDriver._configure_materializer(cfg, dm)
    var reg = CheckerDriver._register_target_file(
        dm, diag, String("build/m11_partial_dot_p3.mojo"), src.copy()
    )
    var roots = List[DeclId]()
    roots.append(reg[1])
    var body_files = List[DeclId]()
    CheckerDriver._run_phase1_and_2(dm, diag, roots, List[String](), body_files)
    CheckerDriver._run_phase2b_sig_finalize(cfg, dm, diag)
    var p3 = run_phase3_sema(
        dm,
        diag,
        body_files,
        cfg.defines,
        cfg.loop_unrolling_warn_threshold,
        cfg.allow_comptime_ffi,
        cfg.interpreter_libs,
        cfg.ffi_policy,
    )
    assert_false(
        _has_code(diag, "undefined-member"),
        "unexpected undefined-member in Phase 3 diag",
    )
    assert_false(
        _has_code(diag, "inferred-member-no-context"),
        "unexpected inferred-member-no-context in Phase 3 diag",
    )

    var fid = dm.pg.main_file_id
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    ref ast = dm.files.asts[Int(ast_idx)]
    var found_attr_base_point = False
    var found_inferred_color = False
    for ei in range(len(ast.exprs)):
        var eid = ExprId(UInt32(ei))
        match ast.get_expr(eid).kind:
            case .attr_ref(base_e, msym, _):
                if msym == StringInterner.SYM_EMPTY:
                    if case .some(bcv) = p3.typed_info.expr_cvalues.find(
                        p3_expr_key(fid, base_e)
                    ):
                        if case .struct_type(sd, _) = dm.arenas.types.get(
                            bcv.type_id
                        ).kind:
                            var sname = dm.arenas.interner.resolve(
                                dm.arenas.decls.get_entry(sd).name_sym
                            )
                            if sname == "Point":
                                found_attr_base_point = True
            case .inferred_attr_ref(msym, _):
                if msym == StringInterner.SYM_EMPTY:
                    if case .some(icv) = p3.typed_info.expr_cvalues.find(
                        p3_expr_key(fid, eid)
                    ):
                        if case .struct_type(sd, _) = dm.arenas.types.get(
                            icv.type_id
                        ).kind:
                            var sname = dm.arenas.interner.resolve(
                                dm.arenas.decls.get_entry(sd).name_sym
                            )
                            if sname == "Color":
                                found_inferred_color = True
            case _:
                pass
    assert_true(
        found_attr_base_point,
        "expected Point CValue recorded on base of `p.` in Phase3TypedInfo",
    )
    assert_true(
        found_inferred_color,
        "expected Color CValue recorded on partial `.` in Phase3TypedInfo",
    )


def test_ast_scoped_cascade_suppression() raises:
    var fid = FileId(0)
    # Enclosing `def` (0..100) with 3 sibling statements:
    # - Stmt 0 (10..35, has_error_child=False): has tier-0 error at 15..20
    # - Stmt 1 (40..65, has_error_child=True):  has error_expr child
    # - Stmt 2 (70..95, has_error_child=False): clean sibling with tier-2 + tier-1
    var ranges = List[StmtErrorRange]()
    ranges.append(StmtErrorRange(fid, 10, 35, False))
    ranges.append(StmtErrorRange(fid, 40, 65, True))
    ranges.append(StmtErrorRange(fid, 70, 95, False))
    ranges.append(StmtErrorRange(fid, 0, 100, False))  # enclosing def

    var diag = DiagnosticEngine()
    # Stmt 0: tier-0 primary at 15..20 suppresses tier-2 at 25..30 (different byte, same stmt!),
    #         but preserves tier-1 (`E-EXCLUSIVITY-ALIAS`) and warning in Stmt 0.
    var d0_primary = diag.emit(
        "trait-not-implemented", FileSpan(fid, 15, 20), "primary"
    )
    var d0_tier2 = diag.emit(
        "no-matching-overload", FileSpan(fid, 25, 30), "same stmt cascade"
    )
    var d0_tier1 = diag.emit(
        "E-EXCLUSIVITY-ALIAS", FileSpan(fid, 25, 30), "tier 1 preserved"
    )
    var d0_warn = diag.emit(
        "W-UNUSED",
        FileSpan(fid, 25, 30),
        "warning preserved",
        DiagnosticSeverity.warning,
    )

    # Stmt 1: has_error_child=True suppresses tier-2 at 45..50, preserves tier-1 at 52..55
    var d1_tier2 = diag.emit(
        "type-mismatch", FileSpan(fid, 45, 50), "error child cascade"
    )
    var d1_tier1 = diag.emit(
        "E-USE-AFTER-MOVE", FileSpan(fid, 52, 55), "tier 1 preserved"
    )

    # Stmt 2: sibling statement with tier-1 + tier-2 -> NEITHER suppressed!
    var d2_tier1 = diag.emit(
        "E-EXCLUSIVITY-ALIAS", FileSpan(fid, 75, 80), "tier 1 in sibling"
    )
    var d2_tier2 = diag.emit(
        "type-mismatch", FileSpan(fid, 75, 80), "sibling tier 2 preserved"
    )

    diag.suppress_secondary_cascades(ranges)

    assert_true(diag.is_record_committed(d0_primary))
    assert_false(diag.is_record_committed(d0_tier2))
    assert_true(diag.is_record_committed(d0_tier1))
    assert_true(diag.is_record_committed(d0_warn))

    assert_false(diag.is_record_committed(d1_tier2))
    assert_true(diag.is_record_committed(d1_tier1))

    assert_true(diag.is_record_committed(d2_tier1))
    assert_true(diag.is_record_committed(d2_tier2))

    # Verify `collect_stmt_error_ranges` from real FileAstArena does not leak
    # `has_error_child` from an `if` header into its body statement!
    var ast_src = String("def f(a: Int):\n    if a.:\n        var y: Int = 1\n")
    var interner = StringInterner()
    var pdiag = DiagnosticEngine()
    var ast = parse_source(FileId(5), ast_src, interner, pdiag)
    var collected = List[StmtErrorRange]()
    collect_stmt_error_ranges(ast, collected)
    var found_err_if = False
    var found_clean_var = False
    for i in range(len(collected)):
        var r = collected[i]
        var text = _slice(ast_src, LocalSpan(r.stmt_start, r.stmt_end))
        if text.startswith("if a."):
            assert_true(r.has_error_child)
            found_err_if = True
        elif text.startswith("var y"):
            assert_false(r.has_error_child)
            found_clean_var = True
    assert_true(found_err_if)
    assert_true(found_clean_var)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_m11_parser_recovery", filter)
    runner.run(
        "test_local_span_and_call_delim_meta_types",
        test_local_span_and_call_delim_meta_types,
    )
    runner.run(
        "test_ast_decl_param_capture_enum_call_import_attr_sub_spans",
        test_ast_decl_param_capture_enum_call_import_attr_sub_spans,
    )
    runner.run(
        "test_partial_dot_and_unclosed_call_preservation",
        test_partial_dot_and_unclosed_call_preservation,
    )
    runner.run(
        "test_col0_unclosed_delim_lexer_and_parser_recovery",
        test_col0_unclosed_delim_lexer_and_parser_recovery,
    )
    runner.run(
        "test_sema_partial_dot_synthesizes_base_without_undefined_member",
        test_sema_partial_dot_synthesizes_base_without_undefined_member,
    )
    runner.run(
        "test_ast_scoped_cascade_suppression",
        test_ast_scoped_cascade_suppression,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
