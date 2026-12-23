"""Unit tests for mo_check.syntax.parser and mo_check.syntax.ast."""

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.ids import FileId, FileSpan
from mo_check.ir.interner import StringInterner
from mo_check.syntax.ast import (
    AstArgConvention,
    AstBinaryOp,
    AstCaptureConv,
    AstPassingKind,
    AstTypeDeclKind,
    AstUnaryOp,
    ExceptClauseKind,
    ExprKind,
    StmtKind,
)
from mo_check.syntax.parser import parse_source


def test_paren_expr_spans_and_trait_compositions() raises:
    var src = String(
        "comptime C = (TrA & (TrB & TrC))\n"
        "comptime D = (.red)\n"
        "comptime E = ((x))\n"
        "comptime F = ()\n"
        "comptime G = (x,)\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(1), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_false(arena.has_errors)

    var top = arena.view_stmt_ids(arena.module_stmts)
    assert_equal(len(top), 5)

    # First comptime: (TrA & (TrB & TrC)) -> outer paren span is 13..32
    var s0 = arena.get_stmt(top[0]).kind
    if case .comptime_decl(d0_idx) = s0:
        var init0 = arena.get_comptime_decl(d0_idx).init_expr
        var node0 = arena.get_expr(init0)
        assert_equal(node0.span, FileSpan(FileId(1), 13, 32))
        if case .paren(inner0) = node0.kind:
            if case .binary_op(op, _, rhs) = arena.get_expr(inner0).kind:
                assert_true(op == AstBinaryOp.bit_and)
                var rhs_sp = arena.expr_span(rhs)
                if case .paren(inner_rhs) = arena.get_expr(rhs).kind:
                    assert_equal(rhs_sp, FileSpan(FileId(1), 20, 31))
                    assert_true(inner_rhs.is_valid())
                else:
                    assert_true(False)
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)

    # Second: (.red) -> paren wrapping inferred_attr_ref
    if case .comptime_decl(d1_idx) = arena.get_stmt(top[1]).kind:
        var init1 = arena.get_comptime_decl(d1_idx).init_expr
        if case .paren(inner1) = arena.get_expr(init1).kind:
            if case .inferred_attr_ref(sym, _) = arena.get_expr(inner1).kind:
                assert_equal(interner.resolve(sym), "red")
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)

    # Fourth: () -> paren wrapping empty tuple_lit
    if case .comptime_decl(d3_idx) = arena.get_stmt(top[3]).kind:
        var init3 = arena.get_comptime_decl(d3_idx).init_expr
        if case .paren(inner3) = arena.get_expr(init3).kind:
            if case .tuple_lit(items3) = arena.get_expr(inner3).kind:
                assert_equal(Int(items3.count), 0)
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)

    # Fifth: (x,) -> paren wrapping 1-elem tuple_lit
    if case .comptime_decl(d4_idx) = arena.get_stmt(top[4]).kind:
        var init4 = arena.get_comptime_decl(d4_idx).init_expr
        if case .paren(inner4) = arena.get_expr(init4).kind:
            if case .tuple_lit(items4) = arena.get_expr(inner4).kind:
                assert_equal(Int(items4.count), 1)
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)


def test_semicolon_multi_clause_conditionals() raises:
    var src = String(
        "def f(a: Bool, opt: Optional[Int], b: Optional[Int]) -> Int:\n"
        "    if a; case .Some(x) = opt; x > 0:\n"
        "        return x\n"
        "    elif case .Some(y) = b; y > 0:\n"
        "        return y\n"
        "    __guard case .Some(z) = opt; z > 0 else:\n"
        "        return -1\n"
        "    comptime __guard case .Some(k) = opt else:\n"
        "        return 0\n"
        "    while case .Some(w) = opt; w > 0:\n"
        "        break\n"
        "    else:\n"
        "        pass\n"
        "    return z\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(2), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_false(arena.has_errors)

    var top = arena.view_stmt_ids(arena.module_stmts)
    assert_equal(len(top), 1)
    if case .def_decl(def_idx) = arena.get_stmt(top[0]).kind:
        var body = arena.view_stmt_ids(arena.get_def_decl(def_idx).body)
        assert_equal(len(body), 5)
        if case .if_stmt(arms, _, is_ct) = arena.get_stmt(body[0]).kind:
            assert_false(is_ct)
            var arm_list = arena.view_if_arms(arms)
            assert_equal(len(arm_list), 2)
            assert_equal(Int(arm_list[0].clauses.count), 3)
            var c0 = arena.view_cond_clauses(arm_list[0].clauses)
            assert_false(c0[0].is_pattern)
            assert_true(c0[1].is_pattern)
            assert_false(c0[2].is_pattern)
            assert_equal(Int(arm_list[1].clauses.count), 2)
        else:
            assert_true(False)
        if case .guard_stmt(gclauses, _, is_gct) = arena.get_stmt(body[1]).kind:
            assert_false(is_gct)
            assert_equal(Int(gclauses.count), 2)
        else:
            assert_true(False)
        if case .guard_stmt(_, _, is_gct2) = arena.get_stmt(body[2]).kind:
            assert_true(is_gct2)
        else:
            assert_true(False)
        if case .while_stmt(wclauses, _, w_else) = arena.get_stmt(body[3]).kind:
            assert_equal(Int(wclauses.count), 2)
            assert_false(w_else.is_empty())
        else:
            assert_true(False)
    else:
        assert_true(False)


def test_enum_union_extension_and_conformance_clauses() raises:
    var src = String(
        "__enum Color(Equatable):\n"
        "    case red\n"
        "    case blue\n"
        "    def is_red(self) -> Bool:\n"
        "        return True\n"
        "__union Result[T: Movable, E: Movable & Deinitable = Error](\n"
        '    not Deinitable else ("line1 " "line2"),\n'
        '    Copyable where conforms_to(Self.T, Copyable) else "no copy",\n'
        ') where (True, "ok"):\n'
        "    case ok(Self.T)\n"
        "    case empty(Tuple[])\n"
        "__extension Color(Writable):\n"
        "    pass\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(3), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_false(arena.has_errors)

    var top = arena.view_stmt_ids(arena.module_stmts)
    assert_equal(len(top), 3)
    if case .type_decl(u_idx) = arena.get_stmt(top[1]).kind:
        var ud = arena.get_type_decl(u_idx)
        assert_true(ud.kind == AstTypeDeclKind.union_decl)
        var confs = arena.view_conformances(ud.conformances)
        assert_equal(len(confs), 2)
        assert_true(confs[0].is_negated)
        assert_true(confs[0].else_msg_expr.is_valid())
        assert_false(confs[1].is_negated)
        assert_true(confs[1].where_cond.is_valid())
        assert_true(confs[1].else_msg_expr.is_valid())
        var wheres = arena.view_constraints(ud.where_clauses)
        assert_equal(len(wheres), 1)
        assert_true(wheres[0].else_msg_expr.is_valid())
    else:
        assert_true(False)

    if case .type_decl(e_idx) = arena.get_stmt(top[2]).kind:
        assert_true(
            arena.get_type_decl(e_idx).kind == AstTypeDeclKind.extension_decl
        )
    else:
        assert_true(False)


def test_comptime_decls_decorators_and_control_flow() raises:
    var src = String(
        "struct CBox:\n"
        '    @__annotation(CField(c_type=.array("__u64", 2)))\n'
        "    var raw: Int\n"
        "    @doc_hidden\n"
        "    comptime Niche[\n"
        "        T: Copyable,\n"
        "    ]: NicheTraits where (Self.T == Int and True) = Int\n"
        "def run() raises:\n"
        "    comptime (a, b) = (1, 2)\n"
        "    comptime if a == 1:\n"
        "        comptime assert a < b, 'bad'\n"
        "    comptime for i in range(3):\n"
        "        _ = comptime(i + 1)\n"
        "    comptime match a:\n"
        "        case 1:\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(4), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_false(arena.has_errors)


def test_signatures_closures_and_lambda() raises:
    var src = String(
        "def complex[\n    mut_p: Bool,\n    //,\n    T: Copyable & Movable,\n "
        "   *Ts: AnyType,\n](pos_only: Int, /, mut a: Self.T, var *args: *Ts,"
        " var **kwargs: Int, out res: Self.T) where a.x == 1:\n   "
        " pass\ncomptime F1 = def(mut x: Int) thin raises -> None\ncomptime F2"
        " = def(Int, *args: *Ts) raises thin -> Int\ncomptime F3 = def()"
        ' thin\ncomptime F4 = def() abi("C") -> None\n__async def coro(ref[o]'
        " x: Int) -> ref[o] Int:\n    return x\ndef closures() -> None:\n   "
        " def c1() {}:\n        pass\n    def c2() {mut}:\n        pass\n   "
        " def c3(i: Int) {mut count, var data^, imm ptr,}:\n        pass\n   "
        " var l1 = lambda () -> None: pass_val()\n    var l2 = lambda (x: Int)"
        " {x0, x1} -> Int: x + x0 + x1\ncomptime Img ="
        " TrainData[type=DType.uint8, ...]\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(5), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_false(arena.has_errors)

    var top = arena.view_stmt_ids(arena.module_stmts)
    if case .def_decl(d_idx) = arena.get_stmt(top[0]).kind:
        var sig = arena.get_def_decl(d_idx).sig
        var params = arena.view_params(sig.params)
        assert_equal(len(params), 3)
        assert_true(params[0].passing == AstPassingKind.infer_only)
        assert_true(params[1].passing == AstPassingKind.pos_or_kw)
        assert_true(params[2].passing == AstPassingKind.variadic_pos)
        var args = arena.view_params(sig.args)
        assert_equal(len(args), 5)
        assert_true(args[0].passing == AstPassingKind.pos_only)
        assert_true(args[1].convention == AstArgConvention.mut)
        assert_true(args[2].convention == AstArgConvention.owned_var)
        assert_true(args[2].passing == AstPassingKind.variadic_pack)
        assert_true(args[3].passing == AstPassingKind.variadic_kw)
        assert_true(args[4].convention == AstArgConvention.out)
    else:
        assert_true(False)


def test_tstrings_mlir_braces_match_and_operators() raises:
    var src = String(
        "struct ML:\n"
        "    comptime _mlir_type = __mlir_type[\n"
        "        `!kgen.pointer<`,\n"
        "        Self.T,\n"
        "        `>`,\n"
        "    ]\n"
        "    def __mlir_attr(self) -> __mlir_type.`!kgen.deferred`:\n"
        "        return __mlir_attr.`0:index`\n"
        "    def run(mut self, var x: Int, y: Int):\n"
        "        var p = __mlir_op.`pop.cast`[_type=Self._mlir_type](x)\n"
        '        var s = rt"a={{ {x} }}" t\'b={"c"}\'\n'
        "        var d0 = {}\n"
        "        var s1 = {length = 10, fill = {1, 2}}\n"
        "        var d1 = {'k': 1, **d0}\n"
        "        var sc = {v * 2 for v in range(4) if v & 1}\n"
        "        var dc = {k: k + 1 for k in range(3)}\n"
        "        var m = .red.opacity(0.5)\n"
        "        var tr = x^.val ^ y\n"
        "        match y:\n"
        "        case == 1 | == 2:\n"
        "            pass\n"
        "        case .Var(var v) if v > 0:\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
        "        match x:\n"
        "            case 0 as z:\n"
        "                pass\n"
        "            case _:\n"
        "                pass\n"
        "        try:\n"
        "            with open('a') as f, open('b') as g:\n"
        "                pass\n"
        "        except Err as e:\n"
        "            pass\n"
        "        else:\n"
        "            pass\n"
        "        finally:\n"
        "            pass\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(6), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_false(arena.has_errors)


def _assert_parse_fails_with_valid_diags(src: String) raises:
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(100), src, interner, diag)
    assert_true(diag.committed_error_count() > 0)
    assert_true(arena.has_errors)
    for i in range(len(arena.exprs)):
        if case .error_expr(did) = arena.exprs.get(UInt32(i)).kind:
            assert_true(did.is_valid())
    for i in range(len(arena.stmts)):
        if case .error_stmt(did) = arena.stmts.get(UInt32(i)).kind:
            assert_true(did.is_valid())


def test_parser_errors_and_rule_e1() raises:
    _assert_parse_fails_with_valid_diags("def foo(x: Int:\n    pass\n")
    _assert_parse_fails_with_valid_diags("fn legacy():\n    pass\n")
    _assert_parse_fails_with_valid_diags(
        "if True:\n    var a = 1\n  var b = 2\n"
    )
    _assert_parse_fails_with_valid_diags("def f(*a: Int, *b: Int):\n    pass\n")
    _assert_parse_fails_with_valid_diags("def f[**kw: Int]():\n    pass\n")
    _assert_parse_fails_with_valid_diags(
        "__extension Foo() where True:\n    pass\n"
    )
    _assert_parse_fails_with_valid_diags("var f = lambda (x: Int):\n")
    _assert_parse_fails_with_valid_diags("case 1:\n    pass\n")


def test_parser_semicolon_decls_and_multiline_tstring_comment() raises:
    var src = String(
        "import std.sys; import std.os\n"
        "comptime A = 1; comptime B = 2\n"
        "def f() -> Int:\n"
        "    var a = 1; var b = 2\n"
        "    var x = 1; x += 2\n"
        '    var s = t"""{\n'
        "        x # }\n"
        '    }"""\n'
        "    var v = comptime(1 + 2)\n"
        '    var raw_p = rt"C:\\Users\\{a}"\n'
        "    var c = 1; return a + b + x + c\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(7), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_false(arena.has_errors)
    var top = arena.view_stmt_ids(arena.module_stmts)
    assert_equal(len(top), 5)


def test_parser_trailing_tokens_comptime_stmt_and_where_else_rejections() raises:
    _assert_parse_fails_with_valid_diags("var x = 1 2\n")
    _assert_parse_fails_with_valid_diags("var x = 1 42\n")
    _assert_parse_fails_with_valid_diags("comptime Z = 1 2\n")
    _assert_parse_fails_with_valid_diags("import std.sys foo\n")
    _assert_parse_fails_with_valid_diags("def f(): return 1 2\n")
    _assert_parse_fails_with_valid_diags("for i in range(1): pass 42\n")
    _assert_parse_fails_with_valid_diags("__enum E:\n    case a 42\n")
    _assert_parse_fails_with_valid_diags("comptime(1 + 2)\n")
    _assert_parse_fails_with_valid_diags("var a = 1; @doc_hidden var b = 2\n")
    _assert_parse_fails_with_valid_diags('var s = t"hello }"\n')
    _assert_parse_fails_with_valid_diags('var s = f"hello }"\n')
    _assert_parse_fails_with_valid_diags('var s = t"a {t"b }"}"\n')
    _assert_parse_fails_with_valid_diags("var x = 007\n")
    _assert_parse_fails_with_valid_diags(
        'def f[T: AnyType]() where (True, "a") else "b":\n    pass\n'
    )
    _assert_parse_fails_with_valid_diags(
        'struct S2(Copyable where (True, "a") else "b"):\n    pass\n'
    )
    _assert_parse_fails_with_valid_diags(
        'struct S1(Copyable else "msg"):\n    pass\n'
    )


def test_parser_r3_compound_comptime_after_semi_and_single_line_suites() raises:
    var ok_src = String(
        "var m = 1; comptime if True:\n"
        "    pass\n"
        "var n = 2\n"
        "def main():\n"
        "    var x = 1; comptime if True: print('YES')\n"
        "    var y = 2\n"
        "    if True: comptime if True: print('NESTED')\n"
        "    if True: comptime if True:\n"
        "        print('A')\n"
        "    var z = 3\n"
        "    var k = 1; comptime for i in range(1): pass\n"
        "    if True: comptime for i in range(1): pass\n"
        "    comptime X = 1; comptime match X:\n"
        "        case _: print('OK')\n"
        "    var w = 4\n"
        "    var g = 1; comptime __guard True else:\n"
        "        return\n"
        "    var a = 1; comptime assert True, 'ok'; var b = 2\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(8), ok_src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_false(arena.has_errors)
    var top = arena.view_stmt_ids(arena.module_stmts)
    assert_equal(len(top), 4)

    _assert_parse_fails_with_valid_diags(
        "def f():\n    var x = 1; if True: pass\n"
    )
    _assert_parse_fails_with_valid_diags(
        "def f():\n    if True: if True: pass\n"
    )
    _assert_parse_fails_with_valid_diags(
        "def f():\n    var x = 1; for i in range(1): pass\n"
    )


def test_parser_r3_string_concat_where_tuple_and_comptime_decorators() raises:
    var ok_src = String(
        "@stable(recursive=True)\n"
        "from std.sys import argv\n"
        "@__doc_inline\n"
        "from std.os import abort\n"
        "@doc_hidden\n"
        "comptime M1 = 1\n"
        '@deprecated("use M1")\n'
        "comptime M2 = 2\n"
        '@stable(since="1.0")\n'
        "comptime M3 = 3\n"
        "trait Tr:\n"
        "    comptime Assoc: Int\n"
        'struct S(Copyable where (True, "ok")):\n'
        "    @__annotation(1)\n"
        "    @doc_hidden\n"
        "    @__allow_legacy_any_origin_fields\n"
        "    var a: Int\n"
        "    @doc_hidden\n"
        "    comptime C = 1\n"
        "def f():\n"
        "    @__address_space(AddressSpace.GENERIC)\n"
        "    var local_v = 1\n"
        "    var x = 1\n"
        '    var s1 = t"a{x}" rt"b{x}"\n'
        '    var s2 = "a" r"b"\n'
        '    var s3 = t"{x # abc\n}"\n'
        '    var s4 = t"{x\n}"\n'
        '    var s5 = t"""{\n x # }\n }"""\n'
        "    var f1 = 00.5 + 0_0.5 + 00e0 + 0_0e0\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(9), ok_src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_false(arena.has_errors)

    # Bug 2 negatives
    _assert_parse_fails_with_valid_diags(
        'def f():\n    var x = 1\n    var s = t"a{x}" "b"\n'
    )
    _assert_parse_fails_with_valid_diags(
        'def f():\n    var x = 1\n    var s = "a" t"b{x}"\n'
    )
    _assert_parse_fails_with_valid_diags(
        'def f():\n    var x = 1\n    var s = t"a{x}" r"b"\n'
    )
    _assert_parse_fails_with_valid_diags(
        'def f():\n    var x = 1\n    var s = (\n        "a"\n        t"b{x}"\n'
        "    )\n"
    )
    _assert_parse_fails_with_valid_diags(
        'def f():\n    var x = 1\n    var s = t"{x # }\n}"\n'
    )

    # Bug 3 negatives
    _assert_parse_fails_with_valid_diags(
        'struct S(Copyable where (True, "a", "b")):\n    pass\n'
    )
    _assert_parse_fails_with_valid_diags(
        "struct S(Copyable where (True,)):\n    pass\n"
    )
    _assert_parse_fails_with_valid_diags(
        "struct S(Copyable where ()):\n    pass\n"
    )

    # Bug 4a negatives
    _assert_parse_fails_with_valid_diags("def f():\n    var x = 007.5\n")
    _assert_parse_fails_with_valid_diags("def f():\n    var x = 0_07.5\n")
    _assert_parse_fails_with_valid_diags("def f():\n    var x = 007e1\n")

    # Bug 4b negatives
    _assert_parse_fails_with_valid_diags("comptime X: Int\n")
    _assert_parse_fails_with_valid_diags("struct S:\n    comptime X: Int\n")
    _assert_parse_fails_with_valid_diags("def f():\n    comptime X: Int\n")
    _assert_parse_fails_with_valid_diags(
        "__extension Int:\n    comptime X: Int\n"
    )
    _assert_parse_fails_with_valid_diags("trait T:\n    comptime X\n")

    # Bug 4c negatives
    _assert_parse_fails_with_valid_diags("@inline\nimport std.sys\n")
    _assert_parse_fails_with_valid_diags("@inline\nfrom std.sys import argv\n")
    _assert_parse_fails_with_valid_diags(
        "@stable(recursive=True)\nfrom std.sys import argv as a\n"
    )
    _assert_parse_fails_with_valid_diags(
        "@stable(recursive=True)\nfrom std.sys import *\n"
    )
    _assert_parse_fails_with_valid_diags("@inline\ncomptime X = 1\n")
    _assert_parse_fails_with_valid_diags(
        "@stable(recursive=True)\ncomptime X = 1\n"
    )
    _assert_parse_fails_with_valid_diags(
        "def f():\n    @doc_hidden\n    comptime X = 1\n"
    )
    _assert_parse_fails_with_valid_diags(
        "@doc_hidden\ncomptime if True:\n    pass\n"
    )
    _assert_parse_fails_with_valid_diags(
        "def f():\n    @inline\n    var x = 1\n"
    )
    _assert_parse_fails_with_valid_diags(
        "def f(y: Int):\n    @doc_hidden\n    ref r = y\n"
    )
    _assert_parse_fails_with_valid_diags(
        'struct S:\n    @deprecated("x")\n    var a: Int\n'
    )


def _assert_parse_fails_with_code(src: String, expected_code: String) raises:
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(101), src, interner, diag)
    assert_true(diag.committed_error_count() > 0)
    assert_true(arena.has_errors)
    var found = False
    for i in range(len(diag.records)):
        if diag.records[i].code == expected_code:
            found = True
            break
    assert_true(found)


def test_parser_r4_where_msg_empty_import_and_decorators() raises:
    var ok_src = String(
        "@stable(recursive=True)\n"
        "from std.sys import (argv,)\n"
        "@stable\n"
        "comptime S0 = 1\n"
        '@stable(since="1.0")\n'
        "comptime S1 = 2\n"
        '@deprecated("use S0")\n'
        "comptime D0 = 3\n"
        "@deprecated(use=S0)\n"
        "comptime D1 = 4\n"
        "@stable\n"
        '@deprecated(reason="a" "b")\n'
        'def f_pos[T: AnyType]() where (True, "a" "b"):\n'
        "    pass\n"
        '@stable(since="1.2")\n'
        'def g_pos[T: AnyType]() where (True, r"msg"):\n'
        "    pass\n"
        "@deprecated(use=f_pos)\n"
        "def h_pos():\n"
        "    pass\n"
        "@stable\n"
        '@deprecated("use Other")\n'
        'struct S_pos(Copyable where (True, "ok")):\n'
        "    pass\n"
        '@stable(since="1.0")\n'
        '@deprecated("trait dep")\n'
        "trait Tr_pos:\n"
        "    pass\n"
        '@stable(since="1.0")\n'
        '@deprecated("enum dep")\n'
        "__enum E_pos:\n"
        "    case a\n"
        '@stable(since="1.0")\n'
        '@deprecated("union dep")\n'
        "__union U_pos:\n"
        "    case x(Int)\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(10), ok_src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_false(arena.has_errors)

    # Bug 1: Non-string / parenthesized messages in where (cond, msg)
    _assert_parse_fails_with_code(
        "def f[T: AnyType]() where (True, 123):\n    pass\n",
        "E-PARSE-WHERE-MSG",
    )
    _assert_parse_fails_with_code(
        "def f[T: AnyType]() where (True, T):\n    pass\n",
        "E-PARSE-WHERE-MSG",
    )
    _assert_parse_fails_with_code(
        'def f[T: AnyType]() where (True, ("msg")):\n    pass\n',
        "E-PARSE-WHERE-MSG",
    )
    _assert_parse_fails_with_code(
        'def f[T: AnyType]() where (True, t"msg"):\n    pass\n',
        "E-PARSE-WHERE-MSG",
    )
    _assert_parse_fails_with_code(
        "struct S(Copyable where (True, 123)):\n    pass\n",
        "E-PARSE-WHERE-MSG",
    )
    _assert_parse_fails_with_code(
        'struct S(Copyable where (True, ("msg"))):\n    pass\n',
        "E-PARSE-WHERE-MSG",
    )

    # Bug 2: Empty parenthesized import
    _assert_parse_fails_with_code(
        "from std.sys import ()\n",
        "E-PARSE-IMPORT-NAME",
    )

    # Bug 3: @deprecated argument validation across comptime / def / type decls
    _assert_parse_fails_with_valid_diags("@deprecated\ncomptime X = 1\n")
    _assert_parse_fails_with_valid_diags("@deprecated()\ncomptime X = 1\n")
    _assert_parse_fails_with_valid_diags("@deprecated(123)\ncomptime X = 1\n")
    _assert_parse_fails_with_valid_diags(
        '@deprecated(use="Y")\ncomptime X = 1\n'
    )
    _assert_parse_fails_with_valid_diags("@deprecated\ndef f():\n    pass\n")
    _assert_parse_fails_with_valid_diags("@deprecated()\ndef f():\n    pass\n")
    _assert_parse_fails_with_valid_diags(
        "@deprecated(123)\ndef f():\n    pass\n"
    )
    _assert_parse_fails_with_valid_diags(
        '@deprecated(("msg"))\ndef f():\n    pass\n'
    )
    _assert_parse_fails_with_valid_diags(
        '@deprecated(t"msg")\ndef f():\n    pass\n'
    )
    _assert_parse_fails_with_valid_diags(
        "@deprecated(reason=123)\ndef f():\n    pass\n"
    )
    _assert_parse_fails_with_valid_diags(
        '@deprecated(use="Y")\ndef f():\n    pass\n'
    )
    _assert_parse_fails_with_valid_diags(
        "@deprecated(use=S.g)\ndef f():\n    pass\n"
    )
    _assert_parse_fails_with_valid_diags(
        "@deprecated(use=S[Int])\ncomptime X = 1\n"
    )
    _assert_parse_fails_with_valid_diags(
        '@deprecated("msg", use=Y)\ndef f():\n    pass\n'
    )
    _assert_parse_fails_with_valid_diags(
        '@deprecated(foo="x")\ndef f():\n    pass\n'
    )
    _assert_parse_fails_with_valid_diags("@deprecated\nstruct S:\n    pass\n")
    _assert_parse_fails_with_valid_diags("@deprecated\ntrait Tr:\n    pass\n")
    _assert_parse_fails_with_valid_diags("@deprecated\n__enum E:\n    case a\n")
    _assert_parse_fails_with_valid_diags(
        "@deprecated\n__union U:\n    case a(Int)\n"
    )
    _assert_parse_fails_with_valid_diags(
        "@deprecated\n__extension Int:\n    pass\n"
    )

    # Bug 3: @stable argument validation across comptime / def / type decls
    _assert_parse_fails_with_valid_diags("@stable()\ncomptime X = 1\n")
    _assert_parse_fails_with_valid_diags('@stable("x")\ncomptime X = 1\n')
    _assert_parse_fails_with_valid_diags('@stable(foo="1.0")\ncomptime X = 1\n')
    _assert_parse_fails_with_valid_diags("@stable()\ndef f():\n    pass\n")
    _assert_parse_fails_with_valid_diags('@stable("1.0")\ndef f():\n    pass\n')
    _assert_parse_fails_with_valid_diags(
        '@stable(foo="1.0")\ndef f():\n    pass\n'
    )
    _assert_parse_fails_with_valid_diags(
        "@stable(since=123)\ndef f():\n    pass\n"
    )
    _assert_parse_fails_with_valid_diags(
        '@stable(since=("1.0"))\ndef f():\n    pass\n'
    )
    _assert_parse_fails_with_valid_diags(
        '@stable(since=t"1.0")\ndef f():\n    pass\n'
    )
    _assert_parse_fails_with_valid_diags(
        "@stable(recursive=True)\ndef f():\n    pass\n"
    )
    _assert_parse_fails_with_valid_diags(
        "@stable(recursive=True)\nstruct S:\n    pass\n"
    )
    _assert_parse_fails_with_valid_diags(
        '@stable(since="1.0", recursive=True)\ndef f():\n    pass\n'
    )
    _assert_parse_fails_with_valid_diags(
        "@stable()\n__extension Int:\n    pass\n"
    )


def test_parser_r5_invalid_decorators_and_incomplete_imports() raises:
    # Positive relative and aliased imports must continue to succeed
    var ok_src = String(
        "from . import argv\n"
        "from .. import argv\n"
        "from .sub import argv\n"
        "from . import (argv,)\n"
        "import std.sys as s\n"
        "from std.sys import argv as a\n"
        "from std.sys import (argv as b)\n"
        "@inline\n"
        "def ok_fn():\n"
        "    pass\n"
        '@deprecated("use ok_fn")\n'
        "def old_fn():\n"
        "    pass\n"
        '@a.b("op")\n'
        "def dotted_call_dec():\n"
        "    pass\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(11), ok_src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_false(arena.has_errors)

    # Bug 1: Invalid decorator expressions rejected with E-PARSE-INVALID-DECORATOR
    _assert_parse_fails_with_code(
        '@(deprecated("msg"))\ndef f():\n    pass\n',
        "E-PARSE-INVALID-DECORATOR",
    )
    _assert_parse_fails_with_code(
        "@(deprecated)\ndef f():\n    pass\n",
        "E-PARSE-INVALID-DECORATOR",
    )
    _assert_parse_fails_with_code(
        "@(inline)\ndef f():\n    pass\n",
        "E-PARSE-INVALID-DECORATOR",
    )
    _assert_parse_fails_with_code(
        "@123\ndef f():\n    pass\n",
        "E-PARSE-INVALID-DECORATOR",
    )
    _assert_parse_fails_with_code(
        "@inline + 1\ndef f():\n    pass\n",
        "E-PARSE-INVALID-DECORATOR",
    )
    _assert_parse_fails_with_code(
        "@a.b\ndef f():\n    pass\n",
        "E-PARSE-INVALID-DECORATOR",
    )
    _assert_parse_fails_with_code(
        "@foo[Int]\ndef f():\n    pass\n",
        "E-PARSE-INVALID-DECORATOR",
    )
    _assert_parse_fails_with_code(
        "@(inline)()\ndef f():\n    pass\n",
        "E-PARSE-INVALID-DECORATOR",
    )
    _assert_parse_fails_with_code(
        "@foo()()\ndef f():\n    pass\n",
        "E-PARSE-INVALID-DECORATOR",
    )
    _assert_parse_fails_with_code(
        "@True\ndef f():\n    pass\n",
        "E-PARSE-INVALID-DECORATOR",
    )

    # Bug 2: Incomplete import / from statements
    _assert_parse_fails_with_code(
        "from std.sys import argv as\ndef main():\n    pass\n",
        "E-PARSE-IMPORT-ALIAS",
    )
    _assert_parse_fails_with_code(
        "from std.sys import (argv as)\ndef main():\n    pass\n",
        "E-PARSE-IMPORT-ALIAS",
    )
    _assert_parse_fails_with_code(
        "from std.sys import (argv as a, exit as)\ndef main():\n    pass\n",
        "E-PARSE-IMPORT-ALIAS",
    )
    _assert_parse_fails_with_code(
        "import std.sys as\ndef main():\n    pass\n",
        "E-PARSE-IMPORT-ALIAS",
    )
    _assert_parse_fails_with_code(
        "import std.\ndef main():\n    pass\n",
        "E-PARSE-IMPORT-MODULE",
    )
    _assert_parse_fails_with_code(
        "import std. as s\ndef main():\n    pass\n",
        "E-PARSE-IMPORT-MODULE",
    )
    _assert_parse_fails_with_code(
        "from std. import argv\ndef main():\n    pass\n",
        "E-PARSE-IMPORT-MODULE",
    )
    _assert_parse_fails_with_code(
        "from .sub. import argv\ndef main():\n    pass\n",
        "E-PARSE-IMPORT-MODULE",
    )


def test_parser_r6_from_import_missing_module() raises:
    # Relative imports with dots and no identifier path must still pass
    var ok_src = String(
        "from . import *\n"
        "from . import argv\n"
        "from .. import argv\n"
        "from .sub import argv\n"
        "from . import (argv,)\n"
        "from . . import argv\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(12), ok_src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_false(arena.has_errors)

    # `from import ...` with rel_dots == 0 and empty mod_path must fail
    _assert_parse_fails_with_code(
        "from import argv\ndef main():\n    pass\n",
        "E-PARSE-IMPORT-MODULE",
    )
    _assert_parse_fails_with_code(
        "from import (argv)\ndef main():\n    pass\n",
        "E-PARSE-IMPORT-MODULE",
    )
    _assert_parse_fails_with_code(
        "from import *\ndef main():\n    pass\n",
        "E-PARSE-IMPORT-MODULE",
    )


def test_parser_2026121017_syntax_features() raises:
    """Mojo 1.3.0.dev2026121017 syntax: guard, __accesses, typed except, abi(.c), untyped lambda.
    """
    var src = String(
        "struct Pair:\n    var x: Int\n    def update(self, mut y: Int) -> Int"
        " __accesses(imm self.x, mut y):\n        guard y > 0 else:\n          "
        "  return 0\n        return self.x + y\ndef read_none_fn(x: Int) -> Int"
        ' __accesses("__unsafe_nested_origins_read_none"):\n    return x\ndef'
        " c_entry(x: Int) abi(.c) -> Int:\n    return x\ndef"
        " handle_and_lambdas() raises -> Int:\n    var add = lambda x, y: x +"
        " y\n    var inc = lambda (x: Int, y): x + y\n    try:\n        return"
        " add(1, 2) + inc(3, 4)\n    except IOError as e:\n        _ = e\n     "
        "   return -1\n    except as e:\n        _ = e\n        return -2\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(13), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_false(arena.has_errors)
    var top = arena.view_stmt_ids(arena.module_stmts)
    assert_equal(len(top), 4)


def test_parser_mojo130_hard_keywords_deprecations_decorators_and_nesting() raises:
    """Mojo 1.3.0 syntax parity: hard `enum`/`union` keywords, legacy deprecation
    warnings (`__enum`/`__union`/`__guard`/`;`), removed closure decorators,
    `@unavailable` placement/exclusivity, and `max_expr_nesting_depth`.
    """
    # 1. Hard `enum` / `union` keywords rejected in bare identifier positions
    var bad_kw_srcs: List[String] = [
        "def f():\n    var enum = 1\n",
        "def f():\n    var union = 2\n",
        "def f(union: Int):\n    pass\n",
        "struct S:\n    var enum: Int\n",
        "enum E:\n    case union\n",
        "def f():\n    g(union=1)\n",
        "def enum():\n    pass\n",
        "def union():\n    pass\n",
        "import union\n",
    ]
    for i in range(len(bad_kw_srcs)):
        _assert_parse_fails_with_valid_diags(bad_kw_srcs[i])

    # 2. Allowed positions: backticked identifiers, methods inside types, attribute access
    var ok_kw_src = String(
        "struct MySet:\n"
        "    def union(self) -> Int:\n"
        "        return 1\n"
        "    def enum(self) -> Int:\n"
        "        return 2\n"
        "trait HasUnion:\n"
        "    def union(self) -> Int:\n"
        "        ...\n"
        "def `enum`() -> Int:\n"
        "    var `union` = 1\n"
        "    return `union`\n"
        "def use_attrs(s: MySet, c: Bool) -> Int:\n"
        "    var a = s.union()\n"
        "    var b = s.enum() if c else a\n"
        "    return b\n"
    )
    var interner_ok = StringInterner()
    var diag_ok = DiagnosticEngine()
    var arena_ok = parse_source(FileId(20), ok_kw_src, interner_ok, diag_ok)
    assert_equal(diag_ok.committed_error_count(), 0)
    assert_equal(diag_ok.committed_warning_count(), 0)
    assert_false(arena_ok.has_errors)

    # 3. Modern `enum`/`union`/`guard` single-clause emit 0 warnings; legacy forms emit deprecation warnings
    var modern_src = String(
        "enum Color:\n"
        "    case R\n"
        "    case G\n"
        "union Val:\n"
        "    case I(Int)\n"
        "def f(a: Optional[Int]):\n"
        "    if case .Some(x) = a:\n"
        "        _ = x\n"
        "    guard case .Some(z) = a else:\n"
        "        return\n"
        "    _ = z\n"
    )
    var interner_mod = StringInterner()
    var diag_mod = DiagnosticEngine()
    _ = parse_source(FileId(21), modern_src, interner_mod, diag_mod)
    assert_equal(diag_mod.committed_error_count(), 0)
    assert_equal(diag_mod.committed_warning_count(), 0)

    var legacy_src = String(
        "__enum OldE:\n"
        "    case A\n"
        "__union OldU:\n"
        "    case X(Int)\n"
        "def f(a: Optional[Int], b: Optional[Int]):\n"
        "    if case .Some(x) = a; case .Some(y) = b:\n"
        "        _ = x + y\n"
        "    __guard case .Some(z) = a; z > 0 else:\n"
        "        return\n"
        "    _ = z\n"
    )
    var interner_leg = StringInterner()
    var diag_leg = DiagnosticEngine()
    _ = parse_source(FileId(22), legacy_src, interner_leg, diag_leg)
    assert_equal(diag_leg.committed_error_count(), 0)
    var saw_enum_w = False
    var saw_union_w = False
    var saw_guard_w = False
    var saw_semi_w = False
    for ri in range(len(diag_leg.records)):
        var c = diag_leg.records[ri].code
        if c == "W-PARSE-DEPRECATED-ENUM":
            saw_enum_w = True
        elif c == "W-PARSE-DEPRECATED-UNION":
            saw_union_w = True
        elif c == "W-PARSE-DEPRECATED-GUARD":
            saw_guard_w = True
        elif c == "W-PARSE-DEPRECATED-SEMI-CLAUSE":
            saw_semi_w = True
    assert_true(saw_enum_w)
    assert_true(saw_union_w)
    assert_true(saw_guard_w)
    assert_true(saw_semi_w)

    # 4. Removed closure decorators rejected with `E-PARSE-REMOVED-DECORATOR`
    var removed_decs: List[String] = [
        "@parameter\ndef f():\n    pass\n",
        "@__parameter\ndef f():\n    pass\n",
        "@__copy_capture\ndef f():\n    pass\n",
        "@__move_capture\ndef f():\n    pass\n",
    ]
    for i in range(len(removed_decs)):
        var in_r = StringInterner()
        var dg_r = DiagnosticEngine()
        _ = parse_source(FileId(23), removed_decs[i], in_r, dg_r)
        assert_true(dg_r.committed_error_count() >= 1)
        assert_equal(dg_r.records[0].code, "E-PARSE-REMOVED-DECORATOR")

    # 5. `@unavailable` valid on `def`, rejected on types/comptime and with @deprecated/@stable
    var unavail_ok_src = String(
        '@unavailable("gone")\n'
        "def u1():\n    pass\n"
        '@unavailable(reason="removed")\n'
        "def u2():\n    pass\n"
        "@unavailable(use=u1)\n"
        "def u3():\n    pass\n"
    )
    var in_uo = StringInterner()
    var dg_uo = DiagnosticEngine()
    _ = parse_source(FileId(24), unavail_ok_src, in_uo, dg_uo)
    assert_equal(dg_uo.committed_error_count(), 0)

    var unavail_bad_srcs: List[String] = [
        '@unavailable("no")\nstruct S:\n    pass\n',
        '@unavailable("no")\ntrait Tr:\n    pass\n',
        '@unavailable("no")\ncomptime C = 1\n',
        '@unavailable("no")\n@deprecated("old")\ndef f():\n    pass\n',
        '@unavailable("no")\n@stable\ndef f():\n    pass\n',
        "@unavailable\ndef f():\n    pass\n",
    ]
    for i in range(len(unavail_bad_srcs)):
        _assert_parse_fails_with_valid_diags(unavail_bad_srcs[i])

    # 6. Configurable `max_expr_nesting_depth`
    var nest_ok_src = String("def f():\n    var x = (((((1)))))\n")
    var nest_bad_src = String("def f():\n    var x = ((((((((((1))))))))))\n")
    var in_no = StringInterner()
    var dg_no = DiagnosticEngine()
    _ = parse_source(
        FileId(25), nest_ok_src, in_no, dg_no, max_expr_nesting_depth=8
    )
    assert_equal(dg_no.committed_error_count(), 0)

    var in_nb = StringInterner()
    var dg_nb = DiagnosticEngine()
    _ = parse_source(
        FileId(26), nest_bad_src, in_nb, dg_nb, max_expr_nesting_depth=8
    )
    assert_true(dg_nb.committed_error_count() >= 1)
    assert_equal(dg_nb.records[0].code, "E-PARSE-NESTING-LIMIT")
    assert_true(len(dg_nb.records[0].notes) >= 1)
    assert_true("--max-expr-nesting-depth" in dg_nb.records[0].notes[0].message)


def test_parser_m9_w3_except_clause_kinds_and_partial_lambdas() raises:
    """M9 Wave 3: Verify `AstExceptClause.kind` classification (`catch_all_bare`,
    `catch_all_bind`, `typed`, `legacy_ident`), `W-PARSE-DEPRECATED-EXCEPT-AS`
    on legacy `__as`, and partially untyped lambda forms."""
    var src = String(
        "def f():\n"
        "    try:\n"
        "        pass\n"
        "    except ErrA as a:\n"
        "        pass\n"
        "    except pkg.ErrB:\n"
        "        pass\n"
        "    except ErrC[Int]:\n"
        "        pass\n"
        "    except LegacyIdent:\n"
        "        pass\n"
        "    except as e:\n"
        "        pass\n"
        "    except:\n"
        "        pass\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var arena = parse_source(FileId(30), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_equal(diag.committed_warning_count(), 0)
    var top = arena.view_stmt_ids(arena.module_stmts)
    assert_equal(len(top), 1)
    if case .def_decl(dd_idx) = arena.get_stmt(top[0]).kind:
        var bstmts = arena.view_stmt_ids(arena.get_def_decl(dd_idx).body)
        assert_equal(len(bstmts), 1)
        if case .try_stmt(_, exc_sp, _, _) = arena.get_stmt(bstmts[0]).kind:
            var exs = arena.view_excepts(exc_sp)
            assert_equal(len(exs), 6)
            assert_equal(exs[0].kind, ExceptClauseKind.typed)
            assert_true(exs[0].type_expr.is_valid())
            assert_true(exs[0].target_expr.is_valid())
            assert_equal(exs[1].kind, ExceptClauseKind.typed)
            assert_true(exs[1].type_expr.is_valid())
            assert_false(exs[1].target_expr.is_valid())
            assert_equal(exs[2].kind, ExceptClauseKind.typed)
            assert_true(exs[2].type_expr.is_valid())
            assert_false(exs[2].target_expr.is_valid())
            assert_equal(exs[3].kind, ExceptClauseKind.legacy_ident)
            assert_true(exs[3].target_expr.is_valid())
            assert_equal(exs[4].kind, ExceptClauseKind.catch_all_bind)
            assert_true(exs[4].target_expr.is_valid())
            assert_equal(exs[5].kind, ExceptClauseKind.catch_all_bare)
            assert_false(exs[5].target_expr.is_valid())
        else:
            assert_true(False)
    else:
        assert_true(False)

    # Deprecated `__as` emits W-PARSE-DEPRECATED-EXCEPT-AS warning
    var dep_src = String(
        "def g():\n"
        "    try:\n"
        "        pass\n"
        "    except ErrA __as e:\n"
        "        pass\n"
    )
    var in_dep = StringInterner()
    var dg_dep = DiagnosticEngine()
    _ = parse_source(FileId(31), dep_src, in_dep, dg_dep)
    assert_equal(dg_dep.committed_error_count(), 0)
    assert_true(dg_dep.committed_warning_count() >= 1)
    assert_equal(dg_dep.records[0].code, "W-PARSE-DEPRECATED-EXCEPT-AS")

    # Partially untyped lambda forms parse cleanly
    var lam_src = String(
        "def h():\n"
        "    var f1 = lambda x: x + 1\n"
        "    var f2 = lambda (x: Int, y): x + y\n"
        "    var f3 = lambda [i]() {ref}: i\n"
        "    var f4 = lambda (*args) -> Int: 0\n"
    )
    var in_l = StringInterner()
    var dg_l = DiagnosticEngine()
    _ = parse_source(FileId(32), lam_src, in_l, dg_l)
    assert_equal(dg_l.committed_error_count(), 0)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_syntax_parser", filter)
    runner.run(
        "test_paren_expr_spans_and_trait_compositions",
        test_paren_expr_spans_and_trait_compositions,
    )
    runner.run(
        "test_semicolon_multi_clause_conditionals",
        test_semicolon_multi_clause_conditionals,
    )
    runner.run(
        "test_enum_union_extension_and_conformance_clauses",
        test_enum_union_extension_and_conformance_clauses,
    )
    runner.run(
        "test_comptime_decls_decorators_and_control_flow",
        test_comptime_decls_decorators_and_control_flow,
    )
    runner.run(
        "test_signatures_closures_and_lambda",
        test_signatures_closures_and_lambda,
    )
    runner.run(
        "test_tstrings_mlir_braces_match_and_operators",
        test_tstrings_mlir_braces_match_and_operators,
    )
    runner.run("test_parser_errors_and_rule_e1", test_parser_errors_and_rule_e1)
    runner.run(
        "test_parser_semicolon_decls_and_multiline_tstring_comment",
        test_parser_semicolon_decls_and_multiline_tstring_comment,
    )
    runner.run(
        "test_parser_trailing_tokens_comptime_stmt_and_where_else_rejections",
        test_parser_trailing_tokens_comptime_stmt_and_where_else_rejections,
    )
    runner.run(
        "test_parser_r3_compound_comptime_after_semi_and_single_line_suites",
        test_parser_r3_compound_comptime_after_semi_and_single_line_suites,
    )
    runner.run(
        "test_parser_r3_string_concat_where_tuple_and_comptime_decorators",
        test_parser_r3_string_concat_where_tuple_and_comptime_decorators,
    )
    runner.run(
        "test_parser_r4_where_msg_empty_import_and_decorators",
        test_parser_r4_where_msg_empty_import_and_decorators,
    )
    runner.run(
        "test_parser_r5_invalid_decorators_and_incomplete_imports",
        test_parser_r5_invalid_decorators_and_incomplete_imports,
    )
    runner.run(
        "test_parser_r6_from_import_missing_module",
        test_parser_r6_from_import_missing_module,
    )
    runner.run(
        "test_parser_2026121017_syntax_features",
        test_parser_2026121017_syntax_features,
    )
    runner.run(
        "test_parser_mojo130_hard_keywords_deprecations_decorators_and_nesting",
        test_parser_mojo130_hard_keywords_deprecations_decorators_and_nesting,
    )
    runner.run(
        "test_parser_m9_w3_except_clause_kinds_and_partial_lambdas",
        test_parser_m9_w3_except_clause_kinds_and_partial_lambdas,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
