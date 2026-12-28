"""Unit tests for mo_v4.syntax: GreenArena, RedNode, Lexer, Parser recovery, lazy modes, incremental reparse, AST views."""

from std.collections import List
from std.sys import size_of

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
)
from mo_v4.syntax import (
    AliasDef,
    ArgList,
    ComptimeDef,
    EnumDef,
    ExtensionDef,
    FLAG_COL0_RECOVERY,
    FLAG_HAS_TAB,
    FLAG_IS_MISSING,
    FLAG_MIXED_INDENT,
    FLAG_UNCLOSED_DELIM,
    FnDef,
    GreenArena,
    GreenHandle,
    GreenNodeData,
    GreenTokenData,
    GreenTree,
    ImportStmt,
    PARSE_FULL,
    PARSE_LAZY_DECL,
    PARSE_TOP_SKIP,
    ParamList,
    RedNode,
    StructDef,
    SyntaxDiagnostic,
    SyntaxKind,
    TraitDef,
    TreeStats,
    UnionDef,
    VarDef,
    collect_stats,
    green_equals,
    lex_source,
    line_col_at,
    lookup_keyword,
    parse_into_arena,
    parse_source,
    reparse_edit,
    reparse_edit_in_place,
    scan_logical_line,
    tokenize_range,
    trees_equal,
)


def _find_sub(haystack: String, needle: String) raises -> Int:
    var h = haystack.as_bytes()
    var n = needle.as_bytes()
    if len(n) == 0:
        return 0
    for i in range(len(h) - len(n) + 1):
        var ok = True
        for j in range(len(n)):
            if h[i + j] != n[j]:
                ok = False
                break
        if ok:
            return i
    raise Error("needle not found: " + needle)


def _apply_edit(
    src: String, start: Int, end: Int, replacement: String
) -> String:
    var bs = src.as_bytes()
    var rep = replacement.as_bytes()
    var out = List[UInt8](capacity=len(bs) - (end - start) + len(rep))
    for i in range(start):
        out.append(bs[i])
    for i in range(len(rep)):
        out.append(rep[i])
    for i in range(end, len(bs)):
        out.append(bs[i])
    return String(unsafe_from_utf8=out)


def _has_node_kind(
    arena: GreenArena, h: GreenHandle, target: SyntaxKind
) -> Bool:
    if arena.child_kind(h) == target:
        return True
    if not h.is_node():
        return False
    for i in range(arena.node_child_count(h)):
        if _has_node_kind(arena, arena.node_child_at(h, i), target):
            return True
    return False


def _assert_roundtrip_all_modes(src: String, label: String) raises:
    var t_full = parse_source(src, PARSE_FULL)
    var t_lazy = parse_source(src, PARSE_LAZY_DECL)
    var t_top = parse_source(src, PARSE_TOP_SKIP)
    assert_true(t_full.render_bytes_eq(src), label + " FULL roundtrip")
    assert_true(t_lazy.render_bytes_eq(src), label + " LAZY_DECL roundtrip")
    assert_true(t_top.render_bytes_eq(src), label + " TOP_SKIP roundtrip")


def _assert_diags_equal(
    got: List[SyntaxDiagnostic],
    exp: List[SyntaxDiagnostic],
    label: String,
) raises:
    assert_equal(len(got), len(exp), label + " diag count")
    for i in range(len(got)):
        assert_equal(got[i].code, exp[i].code, label + " diag code")
        assert_equal(got[i].message, exp[i].message, label + " diag message")
        assert_equal(
            got[i].start_byte, exp[i].start_byte, label + " diag start_byte"
        )
        assert_equal(got[i].end_byte, exp[i].end_byte, label + " diag end_byte")
        assert_equal(got[i].line, exp[i].line, label + " diag line")
        assert_equal(got[i].col, exp[i].col, label + " diag col")


def _assert_inc_matches(
    src: String,
    edit_start: Int,
    edit_end: Int,
    replacement: String,
    expect_fallback: Bool,
    label: String,
    mode: UInt8 = PARSE_FULL,
    expect_escalated: Bool = False,
) raises:
    var old_t = parse_source(src, mode)
    var res = reparse_edit(old_t, src, edit_start, edit_end, replacement)
    var new_src = _apply_edit(src, edit_start, edit_end, replacement)
    var full_t = parse_source(new_src, mode)
    assert_true(old_t.render_bytes_eq(src), label + " old tree mutated")
    assert_true(
        res.tree.render_bytes_eq(new_src), label + " inc render mismatch"
    )
    assert_true(
        trees_equal(res.tree, full_t),
        label + " inc != full (reason=" + res.reason + ")",
    )
    _assert_diags_equal(res.tree.diagnostics[], full_t.diagnostics[], label)
    assert_equal(res.did_fallback, expect_fallback, label + " fallback flag")
    if not expect_fallback:
        assert_equal(res.escalated, expect_escalated, label + " escalated flag")


def _count_bytes_line_col(src: String, target: Int) -> Tuple[UInt32, UInt32]:
    var bs = src.as_bytes()
    var line: UInt32 = 0
    var col: UInt32 = 0
    var i = 0
    var limit = target if target <= len(bs) else len(bs)
    while i < limit:
        var b = bs[i]
        if b == UInt8(ord("\n")):
            line += 1
            col = 0
            i += 1
        elif b == UInt8(ord("\r")):
            line += 1
            col = 0
            if i + 1 < limit and bs[i + 1] == UInt8(ord("\n")):
                i += 2
            else:
                i += 1
        else:
            col += 1
            i += 1
    return (line, col)


def test_compact_sizes_and_hash_consing() raises:
    assert_equal(size_of[GreenHandle](), 4, "GreenHandle must be 4 B")
    assert_equal(size_of[GreenTokenData](), 16, "GreenTokenData must be 16 B")
    assert_equal(size_of[GreenNodeData](), 32, "GreenNodeData must be 32 B")
    assert_equal(size_of[FnDef](), 4, "FnDef zero-cost wrapper must be 4 B")
    assert_equal(
        size_of[StructDef](), 4, "StructDef zero-cost wrapper must be 4 B"
    )

    var src = (
        "def a():\n"
        "    return 1\n"
        "def b():\n"
        "    return 1\n"
        "def c():\n"
        "    return 1\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    assert_true(tree.render_bytes_eq(src))
    assert_true(
        tree.arena[].token_dedup_hits > 0, "expected token hash-consing hits"
    )
    assert_true(
        tree.arena[].node_dedup_hits > 0,
        "expected identical `block` node hash-consing hits",
    )


def test_keywords_coverage() raises:
    var kw_pairs = List[Tuple[String, SyntaxKind]]()
    kw_pairs.append(("def", SyntaxKind.KW_DEF))
    kw_pairs.append(("fn", SyntaxKind.KW_FN))
    kw_pairs.append(("comptime", SyntaxKind.KW_COMPTIME))
    kw_pairs.append(("var", SyntaxKind.KW_VAR))
    kw_pairs.append(("struct", SyntaxKind.KW_STRUCT))
    kw_pairs.append(("trait", SyntaxKind.KW_TRAIT))
    kw_pairs.append(("enum", SyntaxKind.KW_ENUM))
    kw_pairs.append(("__enum", SyntaxKind.KW_ENUM))
    kw_pairs.append(("union", SyntaxKind.KW_UNION))
    kw_pairs.append(("__union", SyntaxKind.KW_UNION))
    kw_pairs.append(("where", SyntaxKind.KW_WHERE))
    kw_pairs.append(("raises", SyntaxKind.KW_RAISES))
    kw_pairs.append(("ref", SyntaxKind.KW_REF))
    kw_pairs.append(("mut", SyntaxKind.KW_MUT))
    kw_pairs.append(("read", SyntaxKind.KW_READ))
    kw_pairs.append(("out", SyntaxKind.KW_OUT))
    kw_pairs.append(("deinit", SyntaxKind.KW_DEINIT))
    kw_pairs.append(("owned", SyntaxKind.KW_OWNED))
    kw_pairs.append(("borrowed", SyntaxKind.KW_BORROWED))
    kw_pairs.append(("inout", SyntaxKind.KW_INOUT))
    kw_pairs.append(("__extension", SyntaxKind.KW_EXTENSION))
    kw_pairs.append(("match", SyntaxKind.KW_MATCH))
    kw_pairs.append(("case", SyntaxKind.KW_CASE))
    kw_pairs.append(("async", SyntaxKind.KW_ASYNC))
    kw_pairs.append(("await", SyntaxKind.KW_AWAIT))
    kw_pairs.append(("try", SyntaxKind.KW_TRY))
    kw_pairs.append(("except", SyntaxKind.KW_EXCEPT))
    kw_pairs.append(("finally", SyntaxKind.KW_FINALLY))
    kw_pairs.append(("with", SyntaxKind.KW_WITH))
    kw_pairs.append(("for", SyntaxKind.KW_FOR))
    kw_pairs.append(("while", SyntaxKind.KW_WHILE))
    kw_pairs.append(("if", SyntaxKind.KW_IF))
    kw_pairs.append(("elif", SyntaxKind.KW_ELIF))
    kw_pairs.append(("else", SyntaxKind.KW_ELSE))
    kw_pairs.append(("return", SyntaxKind.KW_RETURN))
    kw_pairs.append(("yield", SyntaxKind.KW_YIELD))
    kw_pairs.append(("break", SyntaxKind.KW_BREAK))
    kw_pairs.append(("continue", SyntaxKind.KW_CONTINUE))
    kw_pairs.append(("pass", SyntaxKind.KW_PASS))
    kw_pairs.append(("import", SyntaxKind.KW_IMPORT))
    kw_pairs.append(("from", SyntaxKind.KW_FROM))
    kw_pairs.append(("as", SyntaxKind.KW_AS))
    kw_pairs.append(("alias", SyntaxKind.KW_ALIAS))
    kw_pairs.append(("and", SyntaxKind.KW_AND))
    kw_pairs.append(("or", SyntaxKind.KW_OR))
    kw_pairs.append(("not", SyntaxKind.KW_NOT))
    kw_pairs.append(("in", SyntaxKind.KW_IN))
    kw_pairs.append(("is", SyntaxKind.KW_IS))
    kw_pairs.append(("guard", SyntaxKind.KW_GUARD))
    kw_pairs.append(("__guard", SyntaxKind.KW_GUARD))

    for i in range(len(kw_pairs)):
        var w = kw_pairs[i][0]
        var bs = w.as_bytes()
        assert_equal(lookup_keyword(bs, 0, len(bs)), kw_pairs[i][1], w)


def test_roundtrip_mojo_edge_cases() raises:
    var s_raw = (
        "def f() -> String:\n"
        '    var a = r"\\\\"\n'
        '    var b = r"abc\\""\n'
        '    var bb = rb"\\x00"\n'
        "    var c = '''line1\n"
        "def fake():\n"
        "    pass\n"
        "'''\n"
        '    var d = """\\\n'
        "continued docstring\n"
        '"""\n'
        '    var e = rt"raw_t {a}"\n'
        '    var g = fr"raw_f {a}"\n'
        "    return a\n"
    )
    _assert_roundtrip_all_modes(s_raw, "raw_bytes_triple_combined")

    var s_interp = (
        "def fmt(x: Int) -> String:\n"
        "    var a = t\"val={x + 1} {{esc}} {String('hi')}\"\n"
        '    var b = f"""multi\n'
        "    {x:04d}\n"
        "    def not_a_func():\n"
        '    """\n'
        "    return a\n"
    )
    _assert_roundtrip_all_modes(s_interp, "interp_strings")

    var s_crlf = (
        "def `in`(x: Int) -> Int:\r\n"
        "    var y = x + 1\r\n"
        "    return y\r\n"
        "\r\n"
        "def `def`():\r\n"
        "    pass\r\n"
    )
    _assert_roundtrip_all_modes(s_crlf, "crlf_backticks")

    var s_dec = (
        "@decorator(\n"
        "    arg=1,\n"
        "    flag=True,\n"
        ")\n"
        "@always_inline\n"
        "def foo(\n"
        "    a: Int,\n"
        "    b: Int,\n"
        ") raises -> Int:\n"
        "    var s = a \\\n"
        "        + b\n"
        "    return s\n"
    )
    _assert_roundtrip_all_modes(s_dec, "decorators_continuations")

    # Deep nesting (> 16) exercises BracketStack heap spill.
    var s_deep = (
        "def deep():\n    var x = (((((((((((((((((((1)))))))))))))))))))\n"
    )
    _assert_roundtrip_all_modes(s_deep, "deep_bracket_spill")

    # Tabs, mixed indent, unclosed quote, EOF without trailing newline.
    var s_tabs = "def t():\n\tvar x = 1\n\treturn x\n"
    _assert_roundtrip_all_modes(s_tabs, "tabs")

    var s_broken = 'def bad():\n    var s = "unterminated\n    return 0'
    _assert_roundtrip_all_modes(s_broken, "unclosed_eof_no_nl")


def test_red_node_line_col() raises:
    var src = (
        "def f() -> String:\r\n"
        '    var doc = """line1\r\n'
        "line2\n"
        'line3"""\r\n'
        "    var x = 42\r\n"
        "    return doc\r\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var root = RedNode.root(tree.root)
    assert_equal(root.nl_count(tree.arena[]), UInt32(6))
    for off in range(src.byte_length() + 1):
        var got = line_col_at(tree.arena[], tree.root, UInt32(off))
        var exp = _count_bytes_line_col(src, off)
        assert_equal(got.line, exp[0], String(t"line mismatch at byte {off}"))
        assert_equal(got.col, exp[1], String(t"col mismatch at byte {off}"))


def test_lexer_indent_and_recovery() raises:
    var src = "def f():\n    var x = 1\n    if x:\n        pass\nvar y = 2\n"
    var lex = lex_source(src)
    var indents = 0
    var dedents = 0
    for i in range(len(lex.tokens)):
        if lex.tokens[i].kind == SyntaxKind.TOK_INDENT:
            indents += 1
        elif lex.tokens[i].kind == SyntaxKind.TOK_DEDENT:
            dedents += 1
    assert_equal(indents, 2, "expected 2 INDENT tokens")
    assert_equal(dedents, 2, "expected 2 DEDENT tokens")
    assert_equal(len(lex.diagnostics), 0, "expected 0 lex diagnostics")

    # Col-0 delimiter recovery
    var col0 = "var x = f(1\ndef bar():\n    return 2\n"
    var l2 = lex_source(col0)
    var saw_col0_diag = False
    for i in range(len(l2.diagnostics)):
        if l2.diagnostics[i].code == "E-LEX-UNCLOSED-DELIM":
            saw_col0_diag = True
    assert_true(saw_col0_diag, "expected E-LEX-UNCLOSED-DELIM")
    var saw_col0_tok = False
    for i in range(len(l2.tokens)):
        if (l2.tokens[i].flags & FLAG_COL0_RECOVERY) != 0:
            saw_col0_tok = True
    assert_true(saw_col0_tok, "expected FLAG_COL0_RECOVERY ERROR token")

    # Mixed indentation diagnostic
    var mixed = "def m():\n \tvar x = 1\n"
    var l3 = lex_source(mixed)
    var saw_mixed = False
    for i in range(len(l3.diagnostics)):
        if l3.diagnostics[i].code == "E-LEX-MIXED-INDENT":
            saw_mixed = True
    assert_true(saw_mixed, "expected E-LEX-MIXED-INDENT")


def test_parser_recovery_semantics() raises:
    # 1. Missing colon
    var s_col = "def foo()\n    pass\n"
    var t_col = parse_source(s_col, PARSE_FULL)
    assert_true(t_col.render_bytes_eq(s_col))
    assert_true(_has_node_kind(t_col.arena[], t_col.root, SyntaxKind.MISSING))
    var saw_colon = False
    for i in range(len(t_col.diagnostics[])):
        if t_col.diagnostics[][i].code == "E-PARSE-EXPECTED-COLON":
            saw_colon = True
    assert_true(saw_colon, "expected E-PARSE-EXPECTED-COLON")

    # 2. Col-0 recovery preserves subsequent top-level `def bar()`
    var s_c0 = "var x = foo(1\ndef bar():\n    return 2\n"
    var t_c0 = parse_source(s_c0, PARSE_FULL)
    assert_true(t_c0.render_bytes_eq(s_c0))
    var found_bar = False
    for i in range(t_c0.arena[].node_child_count(t_c0.root)):
        var ch = t_c0.arena[].node_child_at(t_c0.root, i)
        if case .some(fn_view) = FnDef.cast(t_c0.arena[], ch):
            if fn_view.name(t_c0.arena[]) == "bar":
                found_bar = True
    assert_true(found_bar, "bar() must be recovered as top-level DECL_FUNC")

    # 3. Partial `foo.` and bare `.`
    var s_dot = "def f():\n    var a = foo.\n    var b = .\n"
    var t_dot = parse_source(s_dot, PARSE_FULL)
    assert_true(t_dot.render_bytes_eq(s_dot))
    assert_true(_has_node_kind(t_dot.arena[], t_dot.root, SyntaxKind.ATTR_EXPR))
    assert_true(_has_node_kind(t_dot.arena[], t_dot.root, SyntaxKind.MISSING))
    var dot_diags = 0
    for i in range(len(t_dot.diagnostics[])):
        if t_dot.diagnostics[][i].code == "E-PARSE-EXPECTED-MEMBER":
            dot_diags += 1
    assert_equal(dot_diags, 2, "expected 2 E-PARSE-EXPECTED-MEMBER diags")

    # 4. Unclosed call `foo(a, b` and unclosed subscript `arr[0`
    var s_call = "def f():\n    var a = foo(1, 2\n    var b = arr[0\n"
    var t_call = parse_source(s_call, PARSE_FULL)
    assert_true(t_call.render_bytes_eq(s_call))
    assert_true(
        _has_node_kind(t_call.arena[], t_call.root, SyntaxKind.CALL_EXPR)
    )
    assert_true(
        _has_node_kind(t_call.arena[], t_call.root, SyntaxKind.ARG_LIST)
    )
    assert_true(
        _has_node_kind(t_call.arena[], t_call.root, SyntaxKind.SUBSCRIPT_LIST)
    )
    var saw_ucall = False
    var saw_usub = False
    for i in range(len(t_call.diagnostics[])):
        if t_call.diagnostics[][i].code == "E-PARSE-UNCLOSED-CALL":
            saw_ucall = True
        if t_call.diagnostics[][i].code == "E-PARSE-UNCLOSED-SUBSCRIPT":
            saw_usub = True
    assert_true(saw_ucall, "expected E-PARSE-UNCLOSED-CALL")
    assert_true(saw_usub, "expected E-PARSE-UNCLOSED-SUBSCRIPT")

    # 5. Valid relative import, `.5`, `1.`, and `...` produce zero errors
    var s_ok = "from . import foo\nvar x = .5\nvar y = 1.\nvar z = ...\n"
    var t_ok = parse_source(s_ok, PARSE_FULL)
    assert_true(t_ok.render_bytes_eq(s_ok))
    assert_equal(len(t_ok.diagnostics[]), 0, "valid dots must not emit diags")


def test_lazy_modes() raises:
    var src = (
        "struct S:\n"
        "    var field: Int\n"
        "    def method(self) -> Int:\n"
        "        var a = 1 + 2\n"
        "        return a\n"
        "\n"
        "def top(x: Int) -> Int:\n"
        "    return x * 2\n"
    )
    var t_full = parse_source(src, PARSE_FULL)
    var t_lazy = parse_source(src, PARSE_LAZY_DECL)
    var t_top = parse_source(src, PARSE_TOP_SKIP)

    var st_full = TreeStats()
    var st_lazy = TreeStats()
    var st_top = TreeStats()
    collect_stats(t_full.arena[], t_full.root, st_full)
    collect_stats(t_lazy.arena[], t_lazy.root, st_lazy)
    collect_stats(t_top.arena[], t_top.root, st_top)

    assert_equal(st_full.skipped_bodies, 0, "FULL must skip 0 bodies")
    assert_equal(st_lazy.skipped_bodies, 2, "LAZY_DECL must skip 2 fn bodies")
    assert_equal(
        st_top.skipped_bodies, 2, "TOP_SKIP must skip 2 top-level bodies"
    )
    assert_true(st_top.nodes < st_lazy.nodes, "TOP_SKIP must build fewer nodes")
    assert_true(
        st_lazy.nodes < st_full.nodes, "LAZY_DECL must build fewer nodes"
    )


def test_incremental_reparse_invariants() raises:
    var s_fb = (
        "def alpha():\n"
        "    var x = 1\n"
        "    if x > 0:\n"
        "        x += 1\n"
        "    return x\n"
        "\n"
        "def beta():\n"
        "    return 2\n"
    )
    var p_x1 = _find_sub(s_fb, "        x += 1\n")
    var p_ret = _find_sub(s_fb, "    return x\n")

    # Normal body edit (FULL & LAZY_DECL)
    _assert_inc_matches(
        s_fb, p_ret, p_ret, "    var z = 99\n", False, "body_insert_full"
    )
    _assert_inc_matches(
        s_fb,
        p_ret,
        p_ret,
        "    var z = 99\n",
        False,
        "body_insert_lazy",
        PARSE_LAZY_DECL,
    )
    # Block-start insertion at col 0 of first body line
    var p_start = _find_sub(s_fb, "    var x = 1\n")
    _assert_inc_matches(
        s_fb, p_start, p_start, "    var pre = 0\n", False, "block_start_insert"
    )
    # Escalation from inner `if` block to enclosing `def alpha`
    _assert_inc_matches(
        s_fb,
        p_x1,
        p_x1,
        "    var outer = 5\n",
        False,
        "nested_dedent_escalates",
        PARSE_FULL,
        True,
    )
    # Crossing-boundary fallbacks (all 6 invariants + trailing colon)
    _assert_inc_matches(
        s_fb, p_x1, p_x1, '        var s = """\n', True, "unclosed_triple"
    )
    _assert_inc_matches(
        s_fb,
        p_x1,
        p_x1,
        "        var s = (\n",
        False,
        "unclosed_paren",
        PARSE_FULL,
        True,
    )
    _assert_inc_matches(
        s_fb, p_x1, p_x1, "def injected():\n    pass\n", True, "dedent_col0"
    )
    var p_end = p_ret + "    return x\n".byte_length()
    _assert_inc_matches(
        s_fb, p_end - 1, p_end - 1, "\n", True, "trailing_blank"
    )
    _assert_inc_matches(
        s_fb, p_ret, p_end, "    if True:\n", True, "trailing_block_colon"
    )
    _assert_inc_matches(
        s_fb,
        p_start,
        p_start,
        "      var shifted = 1\n",
        True,
        "first_indent_chg",
    )
    _assert_inc_matches(
        s_fb, p_ret, p_ret, " \tvar mix = 1\n", True, "mixed_indent"
    )
    _assert_inc_matches(
        s_fb, p_ret, p_end, "    var c = a \\\n", True, "trailing_cont"
    )
    var p_hdr = _find_sub(s_fb, "alpha")
    _assert_inc_matches(
        s_fb, p_hdr, p_hdr + 5, "alpha2", True, "header_edit_fallback"
    )

    # Zero-copy in-place API check
    var arena = GreenArena()
    var d0 = List[SyntaxDiagnostic]()
    var root0 = parse_into_arena(s_fb, arena, PARSE_FULL, d0)
    var r_ip = reparse_edit_in_place(
        arena, root0, s_fb, p_ret, p_ret, "    var ip = 7\n", PARSE_FULL
    )
    assert_false(r_ip.did_fallback, "in-place reparse should splice")
    var expected = _apply_edit(s_fb, p_ret, p_ret, "    var ip = 7\n")
    assert_true(arena.render_bytes_eq(r_ip.root, expected.as_bytes()))


def test_ast_views() raises:
    var src = (
        "from std.collections import List\n"
        "alias MyInt = Int\n"
        "comptime N: Int = 8\n"
        "var global_x: Int = 1\n"
        "@always_inline\n"
        "async def compute[T: Copyable](x: T) raises -> T:\n"
        "    return x\n"
        "struct Box[T: Copyable]:\n"
        "    var value: T\n"
        "    def get(self) -> T:\n"
        "        return self.value\n"
        "trait Printable:\n"
        "    def show(self) -> String:\n"
        "        ...\n"
        "enum Color:\n"
        "    case red\n"
        "    case blue\n"
        "union Either:\n"
        "    case left(Int)\n"
        "    case right(String)\n"
        "__extension Box:\n"
        "    def reset(mut self):\n"
        "        pass\n"
    )
    var tree = parse_source(src, PARSE_LAZY_DECL)
    ref arena = tree.arena[]
    var saw_import = False
    var saw_alias = False
    var saw_comptime = False
    var saw_var = False
    var saw_fn = False
    var saw_struct = False
    var saw_trait = False
    var saw_enum = False
    var saw_union = False
    var saw_ext = False

    for i in range(arena.node_child_count(tree.root)):
        var ch = arena.node_child_at(tree.root, i)
        if case .some(imp) = ImportStmt.cast(arena, ch):
            assert_true(imp.is_from_import(arena))
            saw_import = True
        if case .some(al) = AliasDef.cast(arena, ch):
            assert_equal(al.name(arena), "MyInt")
            assert_true(al.has_initializer(arena))
            saw_alias = True
        if case .some(ct) = ComptimeDef.cast(arena, ch):
            assert_equal(ct.name(arena), "N")
            assert_true(ct.has_type_annotation(arena))
            saw_comptime = True
        if case .some(vd) = VarDef.cast(arena, ch):
            assert_equal(vd.name(arena), "global_x")
            saw_var = True
        if case .some(fnv) = FnDef.cast(arena, ch):
            assert_equal(fnv.name(arena), "compute")
            assert_true(fnv.is_async(arena))
            assert_true(fnv.has_raises(arena))
            assert_equal(len(fnv.decorators(arena)), 1)
            assert_true(Bool(fnv.type_params(arena)))
            assert_true(Bool(fnv.params(arena)))
            saw_fn = True
        if case .some(sv) = StructDef.cast(arena, ch):
            assert_equal(sv.name(arena), "Box")
            assert_equal(len(sv.fields(arena)), 1)
            assert_equal(len(sv.methods(arena)), 1)
            saw_struct = True
        if case .some(tv) = TraitDef.cast(arena, ch):
            assert_equal(tv.name(arena), "Printable")
            assert_equal(len(tv.methods(arena)), 1)
            saw_trait = True
        if case .some(ev) = EnumDef.cast(arena, ch):
            assert_equal(ev.name(arena), "Color")
            assert_equal(len(ev.variants(arena)), 2)
            saw_enum = True
        if case .some(uv) = UnionDef.cast(arena, ch):
            assert_equal(uv.name(arena), "Either")
            assert_equal(len(uv.variants(arena)), 2)
            saw_union = True
        if case .some(xv) = ExtensionDef.cast(arena, ch):
            assert_equal(xv.name(arena), "Box")
            assert_equal(len(xv.methods(arena)), 1)
            saw_ext = True

    assert_true(saw_import and saw_alias and saw_comptime and saw_var)
    assert_true(saw_fn and saw_struct and saw_trait)
    assert_true(saw_enum and saw_union and saw_ext)


def _count_diag_code(diags: List[SyntaxDiagnostic], code: String) -> Int:
    var n = 0
    for i in range(len(diags)):
        if diags[i].code == code:
            n += 1
    return n


def _repeat_str(s: String, count: Int) -> String:
    var out = String()
    for _ in range(count):
        out.write(s)
    return out^


def test_expr_nesting_limit() raises:
    # 1. Default limit (1000): 1000 operands (999 `+`) passes with 0 errors.
    var chain_1000 = String("def ok(x: Int) -> Int:\n    return x")
    chain_1000.write(_repeat_str(" + x", 999))
    chain_1000.write("\n")
    var t_ok = parse_source(chain_1000, PARSE_FULL)
    assert_true(t_ok.render_bytes_eq(chain_1000), "chain_1000 lossless")
    assert_equal(
        _count_diag_code(t_ok.diagnostics[], "E_EXPR_TOO_DEEP"),
        0,
        "chain of 1000 operands must pass default limit 1000",
    )

    # 2. Default limit (1000): 1010 operands (1009 `+`) emits exactly 1 error.
    var chain_1010 = String("def bad(x: Int) -> Int:\n    return x")
    chain_1010.write(_repeat_str(" + x", 1009))
    chain_1010.write("\n")
    var t_bad_chain = parse_source(chain_1010, PARSE_FULL)
    assert_true(t_bad_chain.render_bytes_eq(chain_1010), "chain_1010 lossless")
    assert_equal(
        _count_diag_code(t_bad_chain.diagnostics[], "E_EXPR_TOO_DEEP"),
        1,
        "chain of 1010 operands must emit 1 E_EXPR_TOO_DEEP",
    )
    assert_equal(
        t_bad_chain.diagnostics[][0].message,
        "expression is nested too deeply; split it into smaller expressions",
        "exact upstream message wording",
    )

    # 3. Default limit (1000): 1010 nested parens does not crash and stays lossless.
    var parens_1010 = String("def p(x: Int) -> Int:\n    return ")
    parens_1010.write(_repeat_str("(", 1010))
    parens_1010.write("x")
    parens_1010.write(_repeat_str(")", 1010))
    parens_1010.write("\n")
    var t_parens = parse_source(parens_1010, PARSE_FULL)
    assert_true(t_parens.render_bytes_eq(parens_1010), "parens_1010 lossless")
    assert_equal(
        _count_diag_code(t_parens.diagnostics[], "E_EXPR_TOO_DEEP"),
        1,
        "1010 nested parens must emit 1 E_EXPR_TOO_DEEP",
    )

    # 4. Default limit (1000): right-nested `x + (x + ...)` (510 levels).
    var right_510 = String("def r(x: Int) -> Int:\n    return ")
    right_510.write(_repeat_str("x + (", 510))
    right_510.write("x")
    right_510.write(_repeat_str(")", 510))
    right_510.write("\n")
    var t_right = parse_source(right_510, PARSE_FULL)
    assert_true(t_right.render_bytes_eq(right_510), "right_510 lossless")
    assert_equal(
        _count_diag_code(t_right.diagnostics[], "E_EXPR_TOO_DEEP"),
        1,
        "right-nested 510 levels must emit 1 E_EXPR_TOO_DEEP",
    )

    # 5. Custom limit (20): 20 operands passes, 21 operands and 22 parens fail.
    var c20 = String("def c20(x: Int) -> Int:\n    return x")
    c20.write(_repeat_str(" + x", 19))
    c20.write("\n")
    var t_c20 = parse_source(c20, PARSE_FULL, 20)
    assert_equal(
        _count_diag_code(t_c20.diagnostics[], "E_EXPR_TOO_DEEP"),
        0,
        "20 operands must pass limit 20",
    )
    var c21 = String("def c21(x: Int) -> Int:\n    return x")
    c21.write(_repeat_str(" + x", 20))
    c21.write("\n")
    var t_c21 = parse_source(c21, PARSE_FULL, 20)
    assert_equal(
        _count_diag_code(t_c21.diagnostics[], "E_EXPR_TOO_DEEP"),
        1,
        "21 operands must fail limit 20",
    )
    var p22 = String("def p22(x: Int) -> Int:\n    return ")
    p22.write(_repeat_str("(", 22))
    p22.write("x")
    p22.write(_repeat_str(")", 22))
    p22.write("\n")
    var t_p22 = parse_source(p22, PARSE_FULL, 20)
    assert_true(t_p22.render_bytes_eq(p22), "p22 lossless")
    assert_equal(
        _count_diag_code(t_p22.diagnostics[], "E_EXPR_TOO_DEEP"),
        1,
        "22 parens must fail limit 20",
    )

    # 6. Wide comma-separated list (1200 siblings) must NOT trigger nesting limit.
    var wide = String("def wide() -> List[Int]:\n    return [0")
    wide.write(_repeat_str(", 1", 1200))
    wide.write("]\n")
    var t_wide = parse_source(wide, PARSE_FULL)
    assert_true(t_wide.render_bytes_eq(wide), "wide list lossless")
    assert_equal(
        _count_diag_code(t_wide.diagnostics[], "E_EXPR_TOO_DEEP"),
        0,
        "wide sibling list must not trigger E_EXPR_TOO_DEEP",
    )


def test_trailing_where_headers() raises:
    var src = (
        "def foldable_requires_1[x: Int]()\n"
        "    where x:\n"
        "        pass\n"
        "\n"
        "def foldable_requires_2[x: Int, y: Int]()\n"
        "    where y > 10  # comment\n"
        "    where x < 1:\n"
        "        pass\n"
        "\n"
        "struct Cond[T: AnyType](Movable where False)\n"
        "    where conforms_to(T, Deinitable):\n"
        "    var value: Int\n"
        "\n"
        "comptime passthrough[T: AnyType]\n"
        "    where conforms_to(T, AnyType) = T\n"
        "\n"
        "def wrapped_params[T: AnyType]\n"
        "                  (x: T):\n"
        "    pass\n"
        "\n"
        "def missing_colon(x: Int)\n"
        "    var y = x\n"
    )
    var t_full = parse_source(src, PARSE_FULL)
    assert_true(t_full.render_bytes_eq(src), "trailing where lossless FULL")
    var t_lazy = parse_source(src, PARSE_LAZY_DECL)
    assert_true(t_lazy.render_bytes_eq(src), "trailing where lossless LAZY")
    var t_top = parse_source(src, PARSE_TOP_SKIP)
    assert_true(t_top.render_bytes_eq(src), "trailing where lossless TOP")
    # Only the genuinely missing-colon function at the end should emit E-PARSE-EXPECTED-COLON.
    assert_equal(
        _count_diag_code(t_full.diagnostics[], "E-PARSE-EXPECTED-COLON"),
        1,
        (
            "trailing where / wrapped params must not trigger"
            " E-PARSE-EXPECTED-COLON"
        ),
    )


def _assert_inc_in_place_matches(
    src: String,
    edit_start: Int,
    edit_end: Int,
    replacement: String,
    expect_fallback: Bool,
    label: String,
    mode: UInt8 = PARSE_FULL,
) raises:
    var arena = GreenArena()
    var d0 = List[SyntaxDiagnostic]()
    var root0 = parse_into_arena(src, arena, mode, d0)
    var r_ip = reparse_edit_in_place(
        arena, root0, src, edit_start, edit_end, replacement, mode
    )
    var new_src = _apply_edit(src, edit_start, edit_end, replacement)
    var full_t = parse_source(new_src, mode)
    assert_true(
        arena.render_bytes_eq(r_ip.root, new_src.as_bytes()),
        label + " in-place render mismatch",
    )
    assert_true(
        green_equals(arena, r_ip.root, full_t.arena[], full_t.root),
        label + " in-place != full (reason=" + r_ip.reason + ")",
    )
    assert_equal(
        r_ip.did_fallback, expect_fallback, label + " in-place fallback"
    )


def test_incremental_unbalanced_delim_reparse() raises:
    # 1. Clean -> `var _broken_0 = (` -> `# clean` inside multi-function file (blank line between fns).
    var src = (
        "def first():\n"
        "    return 0\n"
        "\n"
        "def alpha():\n"
        "    var x = 1\n"
        "    # clean\n"
        "    var y = 2\n"
        "    return y\n"
        "\n"
        "def beta():\n"
        "    return 2\n"
    )
    var p_clean = _find_sub(src, "# clean")
    var broken_tok = "var _broken_0 = ("
    var broken_src = _apply_edit(src, p_clean, p_clean + 7, broken_tok)
    var old_t = parse_source(src, PARSE_FULL)
    var r_break = reparse_edit(old_t, src, p_clean, p_clean + 7, broken_tok)
    var full_broken = parse_source(broken_src, PARSE_FULL)
    assert_false(
        r_break.did_fallback, "introduce broken paren must not fallback"
    )
    assert_true(r_break.tree.render_bytes_eq(broken_src), "broken roundtrip")
    assert_true(
        trees_equal(r_break.tree, full_broken),
        "broken inc != full (reason=" + r_break.reason + ")",
    )
    _assert_diags_equal(
        r_break.tree.diagnostics[], full_broken.diagnostics[], "broken diags"
    )
    assert_true(
        len(r_break.tree.diagnostics[]) > 0, "expected parse diagnostic"
    )

    # Fix `var _broken_0 = (` back to `# clean` -> did_fallback == False, 0 diags.
    var r_fix = reparse_edit(
        r_break.tree,
        broken_src,
        p_clean,
        p_clean + broken_tok.byte_length(),
        "# clean",
    )
    assert_false(r_fix.did_fallback, "fix broken paren must not fallback")
    assert_true(r_fix.tree.render_bytes_eq(src), "fixed roundtrip")
    assert_true(
        trees_equal(r_fix.tree, old_t),
        "fixed inc != full (reason=" + r_fix.reason + ")",
    )
    _assert_diags_equal(
        r_fix.tree.diagnostics[], old_t.diagnostics[], "fixed diags"
    )
    assert_equal(len(r_fix.tree.diagnostics[]), 0, "expected 0 diags after fix")

    # Verify in-place API in both PARSE_FULL and PARSE_LAZY_DECL modes.
    _assert_inc_in_place_matches(
        src,
        p_clean,
        p_clean + 7,
        broken_tok,
        False,
        "ip_break_full",
        PARSE_FULL,
    )
    _assert_inc_in_place_matches(
        broken_src,
        p_clean,
        p_clean + broken_tok.byte_length(),
        "# clean",
        False,
        "ip_fix_full",
        PARSE_FULL,
    )
    _assert_inc_in_place_matches(
        src,
        p_clean,
        p_clean + 7,
        broken_tok,
        False,
        "ip_break_lazy",
        PARSE_LAZY_DECL,
    )
    _assert_inc_in_place_matches(
        broken_src,
        p_clean,
        p_clean + broken_tok.byte_length(),
        "# clean",
        False,
        "ip_fix_lazy",
        PARSE_LAZY_DECL,
    )

    # 2. No blank line before next def, col-0 comment in trailing trivia, and EOF fn.
    var s_tight = (
        "def alpha():\n    var x = 1\n    # clean\ndef beta():\n    return 2\n"
    )
    var pt = _find_sub(s_tight, "# clean")
    _assert_inc_matches(s_tight, pt, pt + 7, broken_tok, False, "tight_break")
    var s_tight_b = _apply_edit(s_tight, pt, pt + 7, broken_tok)
    _assert_inc_matches(
        s_tight_b,
        pt,
        pt + broken_tok.byte_length(),
        "# clean",
        False,
        "tight_fix",
    )

    var s_cmt = (
        "def alpha():\n"
        "    var x = 1\n"
        "    # clean\n"
        "\n"
        "# col-0 doc for beta\n"
        "def beta():\n"
        "    return 2\n"
    )
    var pc = _find_sub(s_cmt, "# clean")
    _assert_inc_matches(s_cmt, pc, pc + 7, broken_tok, False, "cmt_break")
    var s_cmt_b = _apply_edit(s_cmt, pc, pc + 7, broken_tok)
    _assert_inc_matches(
        s_cmt_b, pc, pc + broken_tok.byte_length(), "# clean", False, "cmt_fix"
    )

    var s_eof = "def last():\n    var x = 1\n    # clean\n"
    var pe = _find_sub(s_eof, "# clean")
    _assert_inc_matches(s_eof, pe, pe + 7, broken_tok, False, "eof_break")
    var s_eof_b = _apply_edit(s_eof, pe, pe + 7, broken_tok)
    _assert_inc_matches(
        s_eof_b, pe, pe + broken_tok.byte_length(), "# clean", False, "eof_fix"
    )

    # 3. Multi-line edit changing line counts inside error block shifts trailing diags identically.
    var s_diags = (
        "def pre():\n"
        "    var p = a.\n"
        "\n"
        "def alpha():\n"
        "    var x = 1\n"
        "    # clean\n"
        "    return x\n"
        "\n"
        "def beta():\n"
        "    var q = b.\n"
        "    return 2\n"
    )
    var pd = _find_sub(s_diags, "# clean")
    var multi_broken = (
        "var _broken_0 = (\n    var extra1 = 10\n    var extra2 = 20"
    )
    var old_td = parse_source(s_diags, PARSE_FULL)
    var r_md = reparse_edit(old_td, s_diags, pd, pd + 7, multi_broken)
    var s_md = _apply_edit(s_diags, pd, pd + 7, multi_broken)
    var full_md = parse_source(s_md, PARSE_FULL)
    assert_false(r_md.did_fallback, "multiline broken must not fallback")
    assert_true(r_md.tree.render_bytes_eq(s_md), "multiline broken roundtrip")
    assert_true(trees_equal(r_md.tree, full_md), "multiline broken inc != full")
    _assert_diags_equal(
        r_md.tree.diagnostics[], full_md.diagnostics[], "multiline broken diags"
    )
    var delta = multi_broken.byte_length() - 7
    var old_beta_d = old_td.diagnostics[][len(old_td.diagnostics[]) - 1].copy()
    var new_beta_d = r_md.tree.diagnostics[][
        len(r_md.tree.diagnostics[]) - 1
    ].copy()
    assert_equal(
        new_beta_d.start_byte,
        old_beta_d.start_byte + UInt32(delta),
        "trailing diag byte shifted by delta",
    )
    var old_beta_lc = line_col_at(
        old_td.arena[], old_td.root, old_beta_d.start_byte
    )
    var new_beta_lc = line_col_at(
        r_md.tree.arena[], r_md.tree.root, new_beta_d.start_byte
    )
    assert_equal(
        new_beta_lc.line,
        old_beta_lc.line + UInt32(2),
        "trailing diag line shifted by +2",
    )

    # Fix multi-line error block back to single-line `# clean` -> shifts back by -delta.
    var r_md_fix = reparse_edit(
        r_md.tree, s_md, pd, pd + multi_broken.byte_length(), "# clean"
    )
    assert_false(r_md_fix.did_fallback, "multiline fix must not fallback")
    assert_true(
        r_md_fix.tree.render_bytes_eq(s_diags), "multiline fix roundtrip"
    )
    assert_true(trees_equal(r_md_fix.tree, old_td), "multiline fix inc != full")
    _assert_diags_equal(
        r_md_fix.tree.diagnostics[], old_td.diagnostics[], "multiline fix diags"
    )

    # 4. Unsafe edits must still fall back cleanly (`did_fallback == True`).
    _assert_inc_matches(
        src, p_clean, p_clean + 7, 'var s = """', True, "fb_unclosed_triple"
    )
    _assert_inc_matches(
        src, p_clean, p_clean + 7, 'var s = "unterm', True, "fb_unclosed_str"
    )
    _assert_inc_matches(
        src,
        p_clean,
        p_clean + 7,
        "var _broken_0 = (\ndef injected():\n    pass",
        True,
        "fb_col0_def_in_block",
    )
    _assert_inc_matches(
        src,
        p_clean,
        p_clean + 7,
        "var _broken_0 = (\nvar leaked = 1",
        True,
        "fb_col0_var_in_block",
    )
    var s_non_decl_next = (
        "def alpha():\n    var x = 1\n    # clean\n\nvar top_g = 2\n"
    )
    var pnd = _find_sub(s_non_decl_next, "# clean")
    _assert_inc_matches(
        s_non_decl_next,
        pnd,
        pnd + 7,
        broken_tok,
        True,
        "fb_non_decl_next_sibling",
    )
    var s_method = (
        "struct Box:\n"
        "    var v: Int\n"
        "    def m1(self):\n"
        "        # clean\n"
        "        var a = 1\n"
        "    def m2(self):\n"
        "        pass\n"
    )
    var pm = _find_sub(s_method, "# clean")
    # Wave 2 extended method-level unbalanced recovery and `can_unbalanced` to
    # struct-member `DECL_FUNC` blocks, so this now reparses incrementally.
    _assert_inc_matches(
        s_method, pm, pm + 7, broken_tok, False, "inc_struct_method"
    )


def _count_stmt_lines_in_first_fn(tree: GreenTree) -> Int:
    ref arena = tree.arena[]
    for i in range(arena.node_child_count(tree.root)):
        var ch = arena.node_child_at(tree.root, i)
        if arena.child_kind(ch) == SyntaxKind.DECL_FUNC:
            for j in range(arena.node_child_count(ch)):
                var bch = arena.node_child_at(ch, j)
                if arena.child_kind(bch) == SyntaxKind.BLOCK:
                    var cnt = 0
                    for k in range(arena.node_child_count(bch)):
                        if (
                            arena.child_kind(arena.node_child_at(bch, k))
                            == SyntaxKind.STMT_LINE
                        ):
                            cnt += 1
                    return cnt
    return -1


def _count_kind_in_first_fn(tree: GreenTree, kind: SyntaxKind) -> Int:
    ref arena = tree.arena[]
    for i in range(arena.node_child_count(tree.root)):
        var ch = arena.node_child_at(tree.root, i)
        if arena.child_kind(ch) == SyntaxKind.DECL_FUNC:
            for j in range(arena.node_child_count(ch)):
                var bch = arena.node_child_at(ch, j)
                if arena.child_kind(bch) == SyntaxKind.BLOCK:
                    var cnt = 0
                    for k in range(arena.node_child_count(bch)):
                        if (
                            arena.child_kind(arena.node_child_at(bch, k))
                            == kind
                        ):
                            cnt += 1
                    return cnt
    return -1


def _count_non_trivia_in_first_fn(tree: GreenTree) -> Int:
    ref arena = tree.arena[]
    for i in range(arena.node_child_count(tree.root)):
        var ch = arena.node_child_at(tree.root, i)
        if arena.child_kind(ch) == SyntaxKind.DECL_FUNC:
            for j in range(arena.node_child_count(ch)):
                var bch = arena.node_child_at(ch, j)
                if arena.child_kind(bch) == SyntaxKind.BLOCK:
                    var cnt = 0
                    for k in range(arena.node_child_count(bch)):
                        var ck = arena.child_kind(arena.node_child_at(bch, k))
                        if ck != SyntaxKind.TRIVIA_GROUP:
                            cnt += 1
                    return cnt
    return -1


def test_multiline_return_continuation() raises:
    # 1. Valid over-indented bare return operand (incl. comment line and `==`).
    var s_val = "def f() -> Int:\n    return\n        17  # weird indent\n"
    var t_val = parse_source(s_val, PARSE_FULL)
    assert_true(t_val.render_bytes_eq(s_val), "multiline return lossless")
    assert_equal(
        _count_stmt_lines_in_first_fn(t_val),
        1,
        "return + 17 must be 1 STMT_LINE",
    )

    var s_cmt_val = "def f() -> Int:\n    return\n    # note\n        17\n"
    var t_cmt_val = parse_source(s_cmt_val, PARSE_FULL)
    assert_true(t_cmt_val.render_bytes_eq(s_cmt_val), "comment+return lossless")
    assert_equal(
        _count_stmt_lines_in_first_fn(t_cmt_val),
        1,
        "return + comment + 17 must be 1 STMT_LINE",
    )

    var s_eq = "def f(a: Int, b: Int) -> Bool:\n    return\n        a == b\n"
    var t_eq = parse_source(s_eq, PARSE_FULL)
    assert_true(t_eq.render_bytes_eq(s_eq), "return == lossless")
    assert_equal(
        _count_stmt_lines_in_first_fn(t_eq),
        1,
        "return + a == b must be 1 STMT_LINE",
    )

    # 2. Negative guards: assignments, keywords, and non-over-indented lines stay separate.
    var s_assign = "def f():\n    return\n    x = 1\n"
    var t_assign = parse_source(s_assign, PARSE_FULL)
    assert_true(t_assign.render_bytes_eq(s_assign), "return + assign lossless")
    assert_equal(
        _count_stmt_lines_in_first_fn(t_assign),
        2,
        "return + x = 1 must be 2 STMT_LINEs",
    )

    var s_ind_assign = "def f():\n    return\n        x = 1\n"
    var t_ind_assign = parse_source(s_ind_assign, PARSE_FULL)
    assert_true(
        t_ind_assign.render_bytes_eq(s_ind_assign),
        "return + ind assign lossless",
    )
    assert_equal(
        _count_stmt_lines_in_first_fn(t_ind_assign),
        2,
        "return + overindented x = 1 must be 2 STMT_LINEs",
    )

    var s_kw = "def f():\n    return\n        return\n"
    var t_kw = parse_source(s_kw, PARSE_FULL)
    assert_true(t_kw.render_bytes_eq(s_kw), "return + return lossless")
    assert_equal(
        _count_stmt_lines_in_first_fn(t_kw),
        2,
        "return + return must be 2 STMT_LINEs",
    )

    var s_cmt_sib = "def f():\n    return\n# col0 comment\n    foo()\n"
    var t_cmt_sib = parse_source(s_cmt_sib, PARSE_FULL)
    assert_true(
        t_cmt_sib.render_bytes_eq(s_cmt_sib), "return + cmt + sib lossless"
    )
    # Per Mojo 1.3.0 indentation rules, comment-only lines do not terminate blocks.
    assert_equal(
        _count_stmt_lines_in_first_fn(t_cmt_sib),
        2,
        "col0 comment does not terminate block",
    )

    # 3. Incremental reparse parity on edit changing `17` -> `42`.
    var p17 = _find_sub(s_val, "17")
    var r_edit = reparse_edit(t_val, s_val, p17, p17 + 2, "42")
    var s_new = _apply_edit(s_val, p17, p17 + 2, "42")
    var t_full = parse_source(s_new, PARSE_FULL)
    assert_true(r_edit.tree.render_bytes_eq(s_new), "inc edit roundtrip")
    assert_true(trees_equal(r_edit.tree, t_full), "inc edit != full parse")

    # 4. Iteration 2 edge cases: reject := and x: Int, allow fn(Int) -> Int,
    # and absorb multi-line trailing binary operator continuations.
    var s_walrus = "def f():\n    return\n        x := 2\n"
    var t_walrus = parse_source(s_walrus, PARSE_FULL)
    assert_true(t_walrus.render_bytes_eq(s_walrus), "walrus lossless")
    assert_equal(
        _count_stmt_lines_in_first_fn(t_walrus),
        2,
        "return + x := 2 must be 2 STMT_LINEs",
    )

    var s_ann = "def f():\n    return\n        x: Int\n"
    var t_ann = parse_source(s_ann, PARSE_FULL)
    assert_true(t_ann.render_bytes_eq(s_ann), "type ann lossless")
    assert_equal(
        _count_stmt_lines_in_first_fn(t_ann),
        2,
        "return + x: Int must be 2 STMT_LINEs",
    )

    var s_fn_ty = "def f() -> type:\n    return\n        fn(Int) -> Int\n"
    var t_fn_ty = parse_source(s_fn_ty, PARSE_FULL)
    assert_true(t_fn_ty.render_bytes_eq(s_fn_ty), "fn type lossless")
    assert_equal(
        _count_stmt_lines_in_first_fn(t_fn_ty),
        1,
        "return + fn(Int) -> Int must be 1 STMT_LINE",
    )
    assert_equal(
        _count_kind_in_first_fn(t_fn_ty, SyntaxKind.DECL_FUNC),
        0,
        "fn(Int) -> Int must not emit DECL_FUNC",
    )
    assert_equal(
        _count_non_trivia_in_first_fn(t_fn_ty),
        1,
        "fn(Int) -> Int block must have 1 non-trivia child",
    )
    assert_equal(
        len(t_fn_ty.diagnostics[]),
        0,
        "fn(Int) -> Int must emit 0 parse diagnostics",
    )

    var s_fn_sp_ty = "def f() -> type:\n    return\n        fn (Int) -> Int\n"
    var t_fn_sp_ty = parse_source(s_fn_sp_ty, PARSE_FULL)
    assert_true(
        t_fn_sp_ty.render_bytes_eq(s_fn_sp_ty), "fn space type lossless"
    )
    assert_equal(
        _count_stmt_lines_in_first_fn(t_fn_sp_ty),
        1,
        "return + fn (Int) -> Int must be 1 STMT_LINE",
    )
    assert_equal(
        _count_kind_in_first_fn(t_fn_sp_ty, SyntaxKind.DECL_FUNC),
        0,
        "fn (Int) -> Int must not emit DECL_FUNC",
    )
    assert_equal(
        _count_non_trivia_in_first_fn(t_fn_sp_ty),
        1,
        "fn (Int) -> Int block must have 1 non-trivia child",
    )
    assert_equal(
        len(t_fn_sp_ty.diagnostics[]),
        0,
        "fn (Int) -> Int must emit 0 parse diagnostics",
    )

    var s_def_ty = "def f() -> type:\n    return\n        def(Int) -> Int\n"
    var t_def_ty = parse_source(s_def_ty, PARSE_FULL)
    assert_true(t_def_ty.render_bytes_eq(s_def_ty), "def type lossless")
    assert_equal(
        _count_stmt_lines_in_first_fn(t_def_ty),
        1,
        "return + def(Int) -> Int must be 1 STMT_LINE",
    )
    assert_equal(
        _count_kind_in_first_fn(t_def_ty, SyntaxKind.DECL_FUNC),
        0,
        "def(Int) -> Int must not emit DECL_FUNC",
    )
    assert_equal(
        _count_non_trivia_in_first_fn(t_def_ty),
        1,
        "def(Int) -> Int block must have 1 non-trivia child",
    )
    assert_equal(
        len(t_def_ty.diagnostics[]),
        0,
        "def(Int) -> Int must emit 0 parse diagnostics",
    )

    var s_gen_fn_ty = (
        "def f() -> type:\n    return\n        fn[T: AnyType](T) -> T\n"
    )
    var t_gen_fn_ty = parse_source(s_gen_fn_ty, PARSE_FULL)
    assert_true(
        t_gen_fn_ty.render_bytes_eq(s_gen_fn_ty), "generic fn type lossless"
    )
    assert_equal(
        _count_stmt_lines_in_first_fn(t_gen_fn_ty),
        1,
        "return + fn[T: AnyType](T) -> T must be 1 STMT_LINE",
    )
    assert_equal(
        _count_kind_in_first_fn(t_gen_fn_ty, SyntaxKind.DECL_FUNC),
        0,
        "fn[T: AnyType](T) -> T must not emit DECL_FUNC",
    )
    assert_equal(
        _count_non_trivia_in_first_fn(t_gen_fn_ty),
        1,
        "fn[T: AnyType](T) -> T block must have 1 non-trivia child",
    )
    assert_equal(
        len(t_gen_fn_ty.diagnostics[]),
        0,
        "fn[T: AnyType](T) -> T must emit 0 parse diagnostics",
    )

    var s_gen_def_ty = (
        "def f() -> type:\n    return\n        def[T: AnyType](T) -> T\n"
    )
    var t_gen_def_ty = parse_source(s_gen_def_ty, PARSE_FULL)
    assert_true(
        t_gen_def_ty.render_bytes_eq(s_gen_def_ty), "generic def type lossless"
    )
    assert_equal(
        _count_stmt_lines_in_first_fn(t_gen_def_ty),
        1,
        "return + def[T: AnyType](T) -> T must be 1 STMT_LINE",
    )
    assert_equal(
        _count_kind_in_first_fn(t_gen_def_ty, SyntaxKind.DECL_FUNC),
        0,
        "def[T: AnyType](T) -> T must not emit DECL_FUNC",
    )
    assert_equal(
        _count_non_trivia_in_first_fn(t_gen_def_ty),
        1,
        "def[T: AnyType](T) -> T block must have 1 non-trivia child",
    )
    assert_equal(
        len(t_gen_def_ty.diagnostics[]),
        0,
        "def[T: AnyType](T) -> T must emit 0 parse diagnostics",
    )

    var s_nested_fn = (
        "def f():\n    return\n        fn foo():\n            pass\n"
    )
    var t_nested_fn = parse_source(s_nested_fn, PARSE_FULL)
    assert_true(t_nested_fn.render_bytes_eq(s_nested_fn), "nested fn lossless")
    assert_equal(
        _count_stmt_lines_in_first_fn(t_nested_fn),
        1,
        "return + fn foo(): must have 1 STMT_LINE",
    )
    assert_equal(
        _count_kind_in_first_fn(t_nested_fn, SyntaxKind.DECL_FUNC),
        1,
        "fn foo(): must stay a DECL_FUNC",
    )
    assert_equal(
        _count_non_trivia_in_first_fn(t_nested_fn),
        2,
        "return + fn foo(): block must have 2 non-trivia children",
    )
    assert_equal(
        len(t_nested_fn.diagnostics[]),
        0,
        "nested fn must emit 0 parse diagnostics",
    )

    var s_nested_def = (
        "def f():\n    return\n        def foo():\n            pass\n"
    )
    var t_nested_def = parse_source(s_nested_def, PARSE_FULL)
    assert_true(
        t_nested_def.render_bytes_eq(s_nested_def), "nested def lossless"
    )
    assert_equal(
        _count_stmt_lines_in_first_fn(t_nested_def),
        1,
        "return + def foo(): must have 1 STMT_LINE",
    )
    assert_equal(
        _count_kind_in_first_fn(t_nested_def, SyntaxKind.DECL_FUNC),
        1,
        "def foo(): must stay a DECL_FUNC",
    )
    assert_equal(
        _count_non_trivia_in_first_fn(t_nested_def),
        2,
        "return + def foo(): block must have 2 non-trivia children",
    )
    assert_equal(
        len(t_nested_def.diagnostics[]),
        0,
        "nested def must emit 0 parse diagnostics",
    )

    var s_binop_ml = "def f() -> Int:\n    return\n        1 +\n            2\n"
    var t_binop_ml = parse_source(s_binop_ml, PARSE_FULL)
    assert_true(
        t_binop_ml.render_bytes_eq(s_binop_ml), "multiline binop lossless"
    )
    assert_equal(
        _count_stmt_lines_in_first_fn(t_binop_ml),
        1,
        "return + 1 +\\n 2 must be 1 STMT_LINE",
    )
    assert_equal(
        _count_non_trivia_in_first_fn(t_binop_ml),
        1,
        "multiline binop block has 1 non-trivia child",
    )
    assert_equal(
        len(t_binop_ml.diagnostics[]),
        0,
        "multiline binop must emit 0 parse diagnostics",
    )

    var s_binop_sib = (
        "def f() -> Int:\n    return\n        1 +\n            2\n    var sib"
        " = 3\n"
    )
    var t_binop_sib = parse_source(s_binop_sib, PARSE_FULL)
    assert_true(
        t_binop_sib.render_bytes_eq(s_binop_sib),
        "multiline binop + sib lossless",
    )
    assert_equal(
        _count_stmt_lines_in_first_fn(t_binop_sib),
        1,
        "sibling after multiline binop stays separate",
    )
    assert_equal(
        _count_kind_in_first_fn(t_binop_sib, SyntaxKind.DECL_VAR),
        1,
        "var sib = 3 must stay a DECL_VAR",
    )
    assert_equal(
        _count_non_trivia_in_first_fn(t_binop_sib),
        2,
        "multiline binop + sib block has 2 non-trivia children",
    )
    assert_equal(
        len(t_binop_sib.diagnostics[]),
        0,
        "multiline binop + sib must emit 0 parse diagnostics",
    )


def test_multiline_accesses_header_continuation() raises:
    var src = "def f(x: Int)\n    __accesses(imm x):\n    pass\n"
    var t_full = parse_source(src, PARSE_FULL)
    assert_true(t_full.render_bytes_eq(src), "multiline __accesses lossless")
    assert_equal(
        len(t_full.diagnostics[]), 0, "multiline __accesses emits 0 parse diags"
    )
    ref arena = t_full.arena[]
    var found_hdr = False
    for i in range(arena.node_child_count(t_full.root)):
        var ch = arena.node_child_at(t_full.root, i)
        if arena.child_kind(ch) == SyntaxKind.DECL_FUNC:
            for j in range(arena.node_child_count(ch)):
                var sub = arena.node_child_at(ch, j)
                if arena.child_kind(sub) == SyntaxKind.HEADER:
                    var htxt = arena.render(sub)
                    assert_true(
                        "__accesses(imm x)" in htxt,
                        "HEADER must include __accesses(imm x)",
                    )
                    found_hdr = True
    assert_true(found_hdr, "expected DECL_FUNC HEADER")
    assert_equal(
        _count_stmt_lines_in_first_fn(t_full),
        1,
        "body must contain 1 statement",
    )


def test_multiline_accesses_with_hash_comment() raises:
    var src = (
        "def f(x: Int, mut y: Int)\n"
        "    __accesses(\n"
        "        imm x  # comment with , and ) inside\n"
        "        , mut y\n"
        "    ):\n"
        "    pass\n"
    )
    var t_full = parse_source(src, PARSE_FULL)
    assert_true(
        t_full.render_bytes_eq(src), "multiline __accesses # comment lossless"
    )
    assert_equal(
        len(t_full.diagnostics[]),
        0,
        "multiline __accesses # comment emits 0 diags",
    )
    ref arena = t_full.arena[]
    var found_hdr = False
    for i in range(arena.node_child_count(t_full.root)):
        var ch = arena.node_child_at(t_full.root, i)
        if arena.child_kind(ch) == SyntaxKind.DECL_FUNC:
            for j in range(arena.node_child_count(ch)):
                var sub = arena.node_child_at(ch, j)
                if arena.child_kind(sub) == SyntaxKind.HEADER:
                    var htxt = arena.render(sub)
                    assert_true("imm x" in htxt, "HEADER must retain imm x")
                    assert_true("mut y" in htxt, "HEADER must retain mut y")
                    found_hdr = True
    assert_true(found_hdr, "expected DECL_FUNC HEADER")
    assert_equal(
        _count_stmt_lines_in_first_fn(t_full),
        1,
        "body must contain 1 statement",
    )


def test_method_level_unbalanced_recovery_and_reparse() raises:
    # 1. Lexer recovers unclosed delim inside indented method before sibling method.
    var broken_struct = (
        "struct S:\n"
        "    def foo(self):\n"
        "        var x = foo(\n"
        "            1,\n"
        "    def bar(self) -> Int:\n"
        "        return 2\n"
    )
    var lex = lex_source(broken_struct)
    var saw_recovery = False
    for i in range(len(lex.tokens)):
        if (lex.tokens[i].flags & FLAG_COL0_RECOVERY) != 0:
            saw_recovery = True
    assert_true(
        saw_recovery, "expected FLAG_COL0_RECOVERY before indented def bar"
    )
    var tb = parse_source(broken_struct, PARSE_FULL)
    assert_true(tb.render_bytes_eq(broken_struct), "broken struct lossless")

    # 2. Valid indented anonymous `def(...)` inside multiline call must NOT trigger recovery.
    var valid_anon = (
        "struct S:\n"
        "    def foo(self):\n"
        "        call(\n"
        "            def(x: Int) -> Int: return x\n"
        "        )\n"
    )
    var l_valid = lex_source(valid_anon)
    for i in range(len(l_valid.tokens)):
        assert_equal(
            l_valid.tokens[i].flags & FLAG_COL0_RECOVERY,
            UInt16(0),
            "indented anonymous def must not trigger recovery",
        )

    # 3. Incremental reparse breaking and fixing a struct-member DECL_FUNC matches full parse.
    var clean_struct = (
        "struct S:\n"
        "    def foo(self):\n"
        "        var x = 1\n"
        "        # clean\n"
        "    def bar(self) -> Int:\n"
        "        return 2\n"
    )
    var pos = _find_sub(clean_struct, "# clean")
    var broken_tok = "var _broken_0 = ("
    _assert_inc_matches(
        clean_struct, pos, pos + 7, broken_tok, False, "method_break"
    )
    var broken_after = _apply_edit(clean_struct, pos, pos + 7, broken_tok)
    _assert_inc_matches(
        broken_after,
        pos,
        pos + broken_tok.byte_length(),
        "# clean",
        False,
        "method_fix",
    )


def test_cow_delta_arena_reparse() raises:
    var src = (
        "def f0() -> Int:\n"
        "    var a = 1\n"
        "    return a\n"
        "\n"
        "def f1() -> Int:\n"
        "    var b = 2\n"
        "    return b\n"
        "\n"
        "def f2() -> Int:\n"
        "    var c = 3\n"
        "    return c\n"
    )
    var tree0 = parse_source(src, PARSE_FULL)
    assert_false(tree0.arena[].is_overlay(), "initial tree arena is flat")
    var base_nodes = tree0.arena[].node_count()

    var p0 = _find_sub(src, "var a = 1")
    var r1 = reparse_edit(tree0, src, p0, p0 + 9, "var a = 42")
    var s1 = _apply_edit(src, p0, p0 + 9, "var a = 42")
    assert_false(r1.did_fallback, "COW reparse 1 must succeed incrementally")
    assert_true(r1.tree.arena[].is_overlay(), "r1 arena must be COW overlay")
    assert_true(
        r1.tree.arena[].is_overlay_of(tree0.arena), "r1 shares tree0 base"
    )
    assert_true(
        r1.tree.arena[].delta_node_count() < r1.tree.arena[].node_count(),
        "r1 delta must be smaller than total nodes",
    )
    assert_equal(
        r1.tree.arena[].node_count(),
        base_nodes + r1.tree.arena[].delta_node_count(),
        "node_count == base + delta",
    )
    assert_true(tree0.render_bytes_eq(src), "tree0 snapshot remains immutable")
    assert_true(r1.tree.render_bytes_eq(s1), "r1 renders s1 losslessly")
    assert_true(
        trees_equal(r1.tree, parse_source(s1, PARSE_FULL)),
        "r1 matches full parse",
    )

    # Second sequential edit keeps single-hop overlay pointing at tree0.
    var p1 = _find_sub(s1, "var b = 2")
    var r2 = reparse_edit(r1.tree, s1, p1, p1 + 9, "var b = 99")
    var s2 = _apply_edit(s1, p1, p1 + 9, "var b = 99")
    assert_false(r2.did_fallback, "COW reparse 2 must succeed incrementally")
    assert_true(
        r2.tree.arena[].is_overlay_of(tree0.arena), "single-hop invariant"
    )
    assert_true(
        r2.tree.arena[].shares_base_with(r1.tree.arena[]),
        "r1 and r2 share immutable root base",
    )
    assert_true(tree0.render_bytes_eq(src), "tree0 still untouched")
    assert_true(r1.tree.render_bytes_eq(s1), "r1 still untouched")
    assert_true(r2.tree.render_bytes_eq(s2), "r2 renders s2 losslessly")
    assert_true(
        trees_equal(r2.tree, parse_source(s2, PARSE_FULL)),
        "r2 matches full parse",
    )


def _scan_any_col0_recovery(src: String) -> Bool:
    var bs = src.as_bytes()
    var pos = 0
    while pos < len(bs):
        var info = scan_logical_line(bs, pos, len(bs))
        if (info.flags & FLAG_COL0_RECOVERY) != 0:
            return True
        if info.end <= pos:
            break
        pos = info.end
    return False


def _tok_range_has_col0_recovery(src: String) -> Tuple[Bool, Int]:
    var arena = GreenArena()
    var toks = List[GreenHandle]()
    var diags = List[SyntaxDiagnostic]()
    tokenize_range(arena, src.as_bytes(), 0, src.byte_length(), toks, diags)
    var saw = False
    for i in range(len(toks)):
        if (arena.child_flags(toks[i]) & FLAG_COL0_RECOVERY) != 0:
            saw = True
            break
    return (saw, len(diags))


def _lex_has_col0_recovery(src: String) -> Tuple[Bool, Int]:
    var lx = lex_source(src)
    var saw = False
    for i in range(len(lx.tokens)):
        if (lx.tokens[i].flags & FLAG_COL0_RECOVERY) != 0:
            saw = True
            break
    return (saw, len(lx.diagnostics))


def _cst_has_col0_recovery(tree: GreenTree) -> Bool:
    ref arena = tree.arena[]
    var stack = List[GreenHandle]()
    stack.append(tree.root)
    while len(stack) > 0:
        var h = stack.pop()
        if (arena.child_flags(h) & FLAG_COL0_RECOVERY) != 0:
            return True
        if not h.is_token():
            for i in range(arena.node_child_count(h)):
                stack.append(arena.node_child_at(h, i))
    return False


def test_matmul_recovery_and_tokenize_range_indent_parity() raises:
    # 1. Valid multiline binary `@` (__matmul__) at same indent must NOT recover.
    var matmul_same = (
        "struct S:\n"
        "    def m(self, a: Int, b: Int):\n"
        "        var x = (\n"
        "        a\n"
        "        @b\n"
        "        )\n"
    )
    assert_false(
        _scan_any_col0_recovery(matmul_same), "matmul same scan recovery"
    )
    var tr1 = _tok_range_has_col0_recovery(matmul_same)
    assert_false(tr1[0], "matmul same tokenize_range recovery")
    assert_equal(tr1[1], 0, "matmul same tokenize_range diags")
    var lx1 = _lex_has_col0_recovery(matmul_same)
    assert_false(lx1[0], "matmul same lex_source recovery")
    assert_equal(lx1[1], 0, "matmul same lex_source diags")
    var cst1 = parse_source(matmul_same, PARSE_FULL)
    assert_false(_cst_has_col0_recovery(cst1), "matmul same CST recovery")
    assert_equal(len(cst1.diagnostics[]), 0, "matmul same CST diags")

    # 2. Valid multiline binary `@` (__matmul__) at outer indent must NOT recover.
    var matmul_outer = (
        "struct S:\n"
        "    def m(self, a: Int, b: Int):\n"
        "        var x = (\n"
        "        a\n"
        "    @b\n"
        "        )\n"
    )
    assert_false(
        _scan_any_col0_recovery(matmul_outer), "matmul outer scan recovery"
    )
    var tr2 = _tok_range_has_col0_recovery(matmul_outer)
    assert_false(tr2[0], "matmul outer tokenize_range recovery")
    assert_equal(tr2[1], 0, "matmul outer tokenize_range diags")
    var lx2 = _lex_has_col0_recovery(matmul_outer)
    assert_false(lx2[0], "matmul outer lex_source recovery")
    assert_equal(lx2[1], 0, "matmul outer lex_source diags")
    var cst2 = parse_source(matmul_outer, PARSE_FULL)
    assert_false(_cst_has_col0_recovery(cst2), "matmul outer CST recovery")
    assert_equal(len(cst2.diagnostics[]), 0, "matmul outer CST diags")

    # 3. Sibling-method `@decorator` (single, stacked, multiline) MUST still recover.
    var dec_single = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        "    @staticmethod\n"
        "    def g():\n"
        "        pass\n"
    )
    assert_true(_scan_any_col0_recovery(dec_single), "dec single scan")
    assert_true(_tok_range_has_col0_recovery(dec_single)[0], "dec single tok")
    assert_true(_lex_has_col0_recovery(dec_single)[0], "dec single lex")
    assert_true(
        _cst_has_col0_recovery(parse_source(dec_single, PARSE_FULL)),
        "dec single CST",
    )

    var dec_stacked = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        "    @always_inline(\n"
        '        "nodebug"\n'
        "    )\n"
        "    @staticmethod\n"
        "    def g():\n"
        "        pass\n"
    )
    assert_true(_scan_any_col0_recovery(dec_stacked), "dec stacked scan")
    assert_true(_tok_range_has_col0_recovery(dec_stacked)[0], "dec stacked tok")
    assert_true(_lex_has_col0_recovery(dec_stacked)[0], "dec stacked lex")
    assert_true(
        _cst_has_col0_recovery(parse_source(dec_stacked, PARSE_FULL)),
        "dec stacked CST",
    )

    # 4. Real <= 8 indent bracket reopen parity across scan/tokenize_range/lex_source/parse_source.
    def _recovery_lines_scan(src: String) -> List[Int]:
        var out = List[Int]()
        var bs = src.as_bytes()
        var pos = 0
        var ln = 0
        while pos < len(bs):
            var info = scan_logical_line(bs, pos, len(bs))
            if (info.flags & FLAG_COL0_RECOVERY) != 0:
                var rln = ln
                for bi in range(pos, info.end):
                    if bs[bi] == UInt8(ord("\n")):
                        rln += 1
                out.append(rln)
            for bi in range(pos, info.end):
                if bs[bi] == UInt8(ord("\n")):
                    ln += 1
            if info.end <= pos:
                break
            pos = info.end
        return out^

    def _recovery_lines_tok(src: String) -> List[Int]:
        var out = List[Int]()
        var arena = GreenArena()
        var toks = List[GreenHandle]()
        var diags = List[SyntaxDiagnostic]()
        tokenize_range(arena, src.as_bytes(), 0, src.byte_length(), toks, diags)
        for i in range(len(diags)):
            if diags[i].code == "E-LEX-UNCLOSED-DELIM":
                out.append(Int(diags[i].line))
        return out^

    def _recovery_lines_lex(src: String) -> List[Int]:
        var out = List[Int]()
        var lx = lex_source(src)
        for i in range(len(lx.diagnostics)):
            if lx.diagnostics[i].code == "E-LEX-UNCLOSED-DELIM":
                out.append(Int(lx.diagnostics[i].line))
        return out^

    def _assert_3way_eq(src: String, label: String, expected: List[Int]) raises:
        var rs = _recovery_lines_scan(src)
        var rt = _recovery_lines_tok(src)
        var rl = _recovery_lines_lex(src)
        assert_equal(len(rs), len(expected), label + " scan len")
        assert_equal(len(rt), len(expected), label + " tok len")
        assert_equal(len(rl), len(expected), label + " lex len")
        for i in range(len(expected)):
            assert_equal(rs[i], expected[i], label + " scan line")
            assert_equal(rt[i], expected[i], label + " tok line")
            assert_equal(rl[i], expected[i], label + " lex line")
        var cst = parse_source(src, PARSE_FULL)
        assert_equal(cst.arena[].render(cst.root), src, label + " roundtrip")
        if len(expected) > 0:
            assert_true(
                _cst_has_col0_recovery(cst), label + " CST recovery flag"
            )
        else:
            assert_false(
                _cst_has_col0_recovery(cst), label + " CST no recovery"
            )

    var reopen_8_12_sibling_4 = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        "            ) + (2\n"
        "    def g(self):\n"
        "        pass\n"
    )
    var exp_l4 = List[Int]()
    exp_l4.append(4)
    _assert_3way_eq(reopen_8_12_sibling_4, "reopen_8_12_sibling_4", exp_l4)

    var reopen_8_12_16_8_clean = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        "            ) + [\n"
        "                {\n"
        "                    1: 2\n"
        "                }\n"
        "            ] + (\n"
        "        def() -> Int:\n"
        "            return 1\n"
        "        )\n"
    )
    var exp_l8 = List[Int]()
    exp_l8.append(8)
    _assert_3way_eq(reopen_8_12_16_8_clean, "reopen_8_12_16_8_clean", exp_l8)

    var reopen_8_12_16_8_sibling = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        "            ) + [\n"
        "                2\n"
        "            ] + (\n"
        "            3\n"
        "    def g(self):\n"
        "        pass\n"
    )
    var exp_l7 = List[Int]()
    exp_l7.append(7)
    _assert_3way_eq(
        reopen_8_12_16_8_sibling, "reopen_8_12_16_8_sibling", exp_l7
    )

    # 5. Decorator recovery edge cases.
    # 5a. 15 and 20 comment lines and 17 blank lines after @staticmethod must still recover at L3.
    var exp_l3 = List[Int]()
    exp_l3.append(3)
    var dec_15_comments = (
        "struct S:\n    def m(self):\n        var x = (1\n    @staticmethod\n"
    )
    for _ in range(15):
        dec_15_comments += "    # comment\n"
    dec_15_comments += "    def g():\n        pass\n"
    _assert_3way_eq(dec_15_comments, "dec_15_comments_then_def", exp_l3)

    var dec_20_comments = (
        "struct S:\n    def m(self):\n        var x = (1\n    @staticmethod\n"
    )
    for _ in range(20):
        dec_20_comments += "    # comment\n"
    dec_20_comments += "    def g():\n        pass\n"
    _assert_3way_eq(dec_20_comments, "dec_20_comments_then_def", exp_l3)

    var dec_17_blanks = (
        "struct S:\n    def m(self):\n        var x = (1\n    @staticmethod\n"
    )
    for _ in range(17):
        dec_17_blanks += "\n"
    dec_17_blanks += "    def g():\n        pass\n"
    _assert_3way_eq(dec_17_blanks, "dec_17_blanks_then_def", exp_l3)

    # 5b. Unclosed `(` and `{` in decorator args before sibling named `def g(self):`.
    var dec_unclosed_paren = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        "    @dec(\n"
        "        arg=1\n"
        "    def g(self):\n"
        "        pass\n"
    )
    var exp_l3_l5 = List[Int]()
    exp_l3_l5.append(3)
    exp_l3_l5.append(5)
    _assert_3way_eq(
        dec_unclosed_paren, "dec_unclosed_paren_then_def", exp_l3_l5
    )

    var dec_unclosed_brace = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        "    @dec({\n"
        '        "k": 1\n'
        "    def g(self):\n"
        "        pass\n"
    )
    _assert_3way_eq(
        dec_unclosed_brace, "dec_unclosed_brace_then_def", exp_l3_l5
    )

    # 5c. `#` comment containing `)` and string containing `)` inside decorator args.
    var dec_cmt_rparen = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        "    @dec(a # )\n"
        "    )\n"
        "    def g():\n"
        "        pass\n"
    )
    _assert_3way_eq(dec_cmt_rparen, "dec_cmt_rparen", exp_l3)

    var dec_str_rparen = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        '    @dec(x=")")\n'
        "    def g():\n"
        "        pass\n"
    )
    _assert_3way_eq(dec_str_rparen, "dec_str_rparen", exp_l3)

    # 5d. f-string nested double-quote inside decorator args:
    # closed decorator recovers cleanly at L3; unclosed before indented `def inner()` does NOT falsely trigger at L4.
    var dec_fstr_closed = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        '    @dec(f"a{")"}b")\n'
        "    def g():\n"
        "        pass\n"
    )
    _assert_3way_eq(dec_fstr_closed, "dec_fstr_closed", exp_l3)

    var dec_fstr_indented_inner = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        '    @dec(f"a{")"}b"\n'
        "        def inner():\n"
        "            pass\n"
        "    )\n"
        "    def g():\n"
        "        pass\n"
    )
    _assert_3way_eq(dec_fstr_indented_inner, "dec_fstr_indented_inner", exp_l3)

    # 5e. Unclosed decorator containing f-string with nested `")` directly before sibling `def inner():`.
    var dec_fstr_sibling = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        '    @dec(f"a{")"}b"\n'
        "    def inner():\n"
        "        pass\n"
        "    )\n"
    )
    var exp_l3_l4 = List[Int]()
    exp_l3_l4.append(3)
    exp_l3_l4.append(4)
    _assert_3way_eq(
        dec_fstr_sibling, "dec_fstring_nested_dquote_fake_def", exp_l3_l4
    )

    # 5f. Stacked dedented `@dec2` (6 -> 4 under open_line_indent 8) updates `cur_dec_indent` cleanly.
    var dec_stacked_dedent = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (\n"
        "            1\n"
        "      @dec1\n"
        "    @dec2\n"
        "    def g():\n"
        "        pass\n"
    )
    var exp_l4_d = List[Int]()
    exp_l4_d.append(4)
    _assert_3way_eq(dec_stacked_dedent, "dec_stacked_dedented", exp_l4_d)

    var dec_stacked_dedent_deeper_def = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (\n"
        "            1\n"
        "      @dec1\n"
        "    @dec2\n"
        "      def g():\n"
        "          pass\n"
    )
    var exp_l6_d = List[Int]()
    exp_l6_d.append(6)
    _assert_3way_eq(
        dec_stacked_dedent_deeper_def,
        "dec_stacked_dedent_deeper_def",
        exp_l6_d,
    )

    # 5g. Anonymous closure `def() -> Int:` at dec_indent inside unclosed decorator paren does NOT trigger early at L3.
    # Variant with trailing `def g():` still recovers at L3 and L4 (both L3 decorator lookahead and L4 outer recovery).
    var dec_unclosed_anon_closure = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        "    @dec(\n"
        "    def() -> Int:\n"
        "        return 1\n"
        "    )\n"
        "    def g():\n"
        "        pass\n"
    )
    _assert_3way_eq(
        dec_unclosed_anon_closure, "dec_unclosed_anon_closure", exp_l3_l4
    )

    # Non-vacuous variant without trailing `def g():`: L3 decorator lookahead skips anonymous `def() -> Int:`,
    # so recovery only fires at L4 (outer recovery).
    var dec_unclosed_anon_closure_only = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        "    @dec(\n"
        "    def() -> Int:\n"
        "        return 1\n"
        "    )\n"
    )
    _assert_3way_eq(
        dec_unclosed_anon_closure_only,
        "dec_unclosed_anon_closure_only",
        exp_l4,
    )

    # 5h. Col-0 declaration immediately after recovering an indented unclosed delimiter must not inherit stale indent.
    var post_rec_col0 = (
        "struct S:\n"
        "    def m(self):\n"
        "        var x = (1\n"
        "def f(\n"
        "    def inner():\n"
        "        pass\n"
    )
    _assert_3way_eq(post_rec_col0, "post_rec_col0", exp_l3)


def main() raises:
    var runner = TestRunner("test_cst")
    runner.run(
        "compact_sizes_and_hash_consing", test_compact_sizes_and_hash_consing
    )
    runner.run("keywords_coverage", test_keywords_coverage)
    runner.run("roundtrip_mojo_edge_cases", test_roundtrip_mojo_edge_cases)
    runner.run("red_node_line_col", test_red_node_line_col)
    runner.run("lexer_indent_and_recovery", test_lexer_indent_and_recovery)
    runner.run("parser_recovery_semantics", test_parser_recovery_semantics)
    runner.run("lazy_modes", test_lazy_modes)
    runner.run(
        "incremental_reparse_invariants", test_incremental_reparse_invariants
    )
    runner.run(
        "incremental_unbalanced_delim_reparse",
        test_incremental_unbalanced_delim_reparse,
    )
    runner.run("ast_views", test_ast_views)
    runner.run("expr_nesting_limit", test_expr_nesting_limit)
    runner.run("trailing_where_headers", test_trailing_where_headers)
    runner.run(
        "multiline_return_continuation", test_multiline_return_continuation
    )
    runner.run(
        "multiline_accesses_header_continuation",
        test_multiline_accesses_header_continuation,
    )
    runner.run(
        "multiline_accesses_with_hash_comment",
        test_multiline_accesses_with_hash_comment,
    )
    runner.run(
        "method_level_unbalanced_recovery_and_reparse",
        test_method_level_unbalanced_recovery_and_reparse,
    )
    runner.run("cow_delta_arena_reparse", test_cow_delta_arena_reparse)
    runner.run(
        "matmul_recovery_and_tokenize_range_indent_parity",
        test_matmul_recovery_and_tokenize_range_indent_parity,
    )
    runner.finish()
