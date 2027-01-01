"""Unit tests for `mo_v4.fmt`: Wadler-Lindig Doc IR, comments, directives, safety, and range formatting."""

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
)

from mo_v4.base import CancelToken
from mo_v4.fmt import (
    FMT_ERR_CANCELLED,
    FMT_ERR_NONE,
    FMT_ERR_SAFETY,
    FMT_ERR_SYNTAX,
    FormatOptions,
    format_range,
    format_source,
    format_tree,
    verify_format_safety,
)
from mo_v4.fmt.doc import DocBuilder, decode_utf8_at, unicode_display_width
from mo_v4.fmt.printer import print_doc
from mo_v4.fmt.safety import ends_with_ambiguous_escape
from mo_v4.syntax import PARSE_FULL, PARSE_STRUCTURED, parse_source


def _assert_fmt_roundtrip(
    src: String,
    expected: String,
    opts: FormatOptions = FormatOptions(),
    label: String = "",
) raises:
    var r1 = format_source(src, opts)
    assert_true(
        r1.ok,
        String(t"{label}: format_source failed ({r1.error_kind}): {r1.error}"),
    )
    assert_equal(r1.text, expected, String(t"{label}: formatted mismatch"))
    assert_equal(
        r1.changed, r1.text != src, String(t"{label}: changed flag mismatch")
    )

    var sres = verify_format_safety(src, r1.text, opts)
    assert_true(sres[0], String(t"{label}: safety check failed: {sres[1]}"))

    # Strict idempotency
    var r2 = format_source(r1.text, opts)
    assert_true(
        r2.ok,
        String(t"{label}: second pass failed ({r2.error_kind}): {r2.error}"),
    )
    assert_equal(r2.text, r1.text, String(t"{label}: non-idempotent format"))
    assert_false(
        r2.changed, String(t"{label}: second pass reported changed=True")
    )


def _assert_idempotent_safe(
    src: String,
    opts: FormatOptions = FormatOptions(),
    label: String = "",
) raises:
    var r1 = format_source(src, opts)
    assert_true(
        r1.ok,
        String(t"{label}: format_source failed ({r1.error_kind}): {r1.error}"),
    )
    var sres = verify_format_safety(src, r1.text, opts)
    assert_true(sres[0], String(t"{label}: safety check failed: {sres[1]}"))
    var r2 = format_source(r1.text, opts)
    assert_true(r2.ok, String(t"{label}: second pass failed: {r2.error}"))
    assert_equal(r2.text, r1.text, String(t"{label}: non-idempotent"))
    assert_false(r2.changed, String(t"{label}: second pass changed=True"))


def _find_substr(haystack: String, needle: String) -> Int:
    var h = haystack.as_bytes()
    var n = needle.as_bytes()
    var hn = len(h)
    var nn = len(n)
    if nn == 0:
        return 0
    if nn > hn:
        return -1
    for i in range(hn - nn + 1):
        var ok = True
        for j in range(nn):
            if h[i + j] != n[j]:
                ok = False
                break
        if ok:
            return i
    return -1


def test_empty_and_whitespace() raises:
    var r0 = format_source("")
    assert_true(r0.ok)
    assert_false(r0.changed)
    assert_equal(r0.text, "")

    var r1 = format_source("   \n\n")
    assert_true(r1.ok)
    assert_equal(r1.text, "")


def test_decls_blank_lines_and_imports() raises:
    var src = (
        "from a import b\n"
        "import c\n"
        "comptime X=1\n"
        "comptime Y=2\n"
        "def f(x:Int)->Int:\n"
        "    return x+1\n"
        "struct S:\n"
        "    var a:Int\n"
        "    var b:Int\n"
        "    def m1(self):\n"
        "        var p=1\n"
        "\n"
        "\n"
        "        var q=2\n"
        "    def m2(self):\n"
        "        pass\n"
    )
    var expected = (
        "from a import b\n"
        "import c\n"
        "\n"
        "comptime X = 1\n"
        "comptime Y = 2\n"
        "\n"
        "\n"
        "def f(x: Int) -> Int:\n"
        "    return x + 1\n"
        "\n"
        "\n"
        "struct S:\n"
        "    var a: Int\n"
        "    var b: Int\n"
        "\n"
        "    def m1(self):\n"
        "        var p = 1\n"
        "\n"
        "        var q = 2\n"
        "\n"
        "    def m2(self):\n"
        "        pass\n"
    )
    _assert_fmt_roundtrip(src, expected, FormatOptions(), "decls_blank_lines")


def test_header_independent_groups_and_conventions() raises:
    var src = (
        "def very_long_function_name[T: Copyable & Movable, U: Copyable & Movable]"
        "(first_arg: T, second_arg: U) raises -> Int where True:\n"
        "    return 0\n"
    )
    var res = format_source(src)
    assert_true(res.ok, res.error)
    # Match `mojo format` (`mblack`): break `[...]` before `(...)` when the full header exceeds 80 cols
    # and hug entries onto one indented line without a trailing comma.
    assert_true(
        _find_substr(res.text, "def very_long_function_name[\n    T: Copyable & Movable, U: Copyable & Movable\n](first_arg: T, second_arg: U) raises -> Int where True:\n") >= 0,
        String(t"expected [...] to break and hug before (...) matching mojo format, got:\n{res.text}"),
    )
    _assert_idempotent_safe(src, FormatOptions(), "header_indep_groups")

    # Long [...] wraps independently while short (...) stays flat
    var long_tp = (
        "def foo[FirstLongTypeParam: Copyable & Movable, SecondLongTypeParam: Copyable & Movable]"
        "(x: Int) -> Int:\n"
        "    return x\n"
    )
    var rtp = format_source(long_tp)
    assert_true(rtp.ok, rtp.error)
    assert_true(
        _find_substr(rtp.text, "def foo[\n") >= 0,
        String(t"expected long [...] to wrap, got:\n{rtp.text}"),
    )
    assert_true(
        _find_substr(rtp.text, "](x: Int) -> Int:\n") >= 0,
        String(t"expected short (...) and -> to stay flat, got:\n{rtp.text}"),
    )
    _assert_idempotent_safe(long_tp, FormatOptions(), "header_long_tparams")

    var conv_src = (
        "def g[T: Copyable, //, N: Int = 4]"
        "(a: Int, /, mut b: String, out c: T, var d: Int, deinit e: Int,"
        " ref[origin] f: Int, *, g: Int = 0, h=1) raises Error -> ref[origin] Int"
        " where N > 0:\n"
        "    return f\n"
    )
    _assert_idempotent_safe(conv_src, FormatOptions(), "header_conventions")
    var cr = format_source(conv_src)
    assert_true(_find_substr(cr.text, "g: Int = 0") >= 0, "typed default spaces")
    assert_true(_find_substr(cr.text, "h=1") >= 0, "untyped default no spaces")
    assert_true(_find_substr(cr.text, "ref[origin] f: Int") >= 0, "ref origin param")
    assert_true(_find_substr(cr.text, "-> ref[origin] Int") >= 0, "ref origin return")


def test_mojo_constructs_expressions_and_stmts() raises:
    var src = (
        "trait A:\n"
        "    pass\n"
        "trait B:\n"
        "    pass\n"
        "struct Pair(A & B):\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "enum Color:\n"
        "    case Red\n"
        "    case Rgb(Int, Int, Int)\n"
        "def kitchen(var owned_val: Int, a: Int, b: Int, c: Int) raises:\n"
        "    var t = owned_val^\n"
        "    var x = a^b\n"
        "    var p = a**b\n"
        "    var neg = -(a**2)\n"
        "    var ch = a < b < c\n"
        "    var ni = a not in b\n"
        "    var isn = a is not b\n"
        "    var tern = a if a < b else b\n"
        "    var xs = [1, 2, 3]\n"
        "    var sl1 = xs[1:2:3]\n"
        "    var sl2 = xs[a+1:b+2]\n"
        "    var single_tup = (1,)\n"
        "    var comp = [i*2 for i in xs if i > 0]\n"
        "    var d = {'k': 1, 'm': 2}\n"
        "    var s = {1, 2, 3}\n"
        "    var lam = lambda z: z + 1\n"
        "    var dot = .some\n"
        "    var `in` = 5\n"
        "    var kw = foo(alpha=1, beta=2)\n"
        "    var m = __mlir_op.`index.add`(a, b)\n"
        "    var ty = type_of(a)\n"
        "    ref item = xs[0]\n"
        "    if (var_w := a) > 0:\n"
        "        pass; x += 1\n"
        "    try:\n"
        "        raise Error('boom')\n"
        "    except e:\n"
        "        pass\n"
        "    finally:\n"
        "        pass\n"
        "    match a:\n"
        "        case 0 | 1:\n"
        "            return\n"
        "        case _:\n"
        "            assert a >= 0, 'ok'\n"
    )
    _assert_idempotent_safe(src, FormatOptions(), "kitchen_sink")
    var r = format_source(src)
    assert_true(_find_substr(r.text, "var t = owned_val^\n") >= 0, "transfer x^")
    assert_true(_find_substr(r.text, "var x = a ^ b\n") >= 0, "xor a ^ b")
    assert_true(_find_substr(r.text, "var p = a**b\n") >= 0, "power a**b")
    assert_true(_find_substr(r.text, "var neg = -(a**2)\n") >= 0, "neg power")
    assert_true(_find_substr(r.text, "var ch = a < b < c\n") >= 0, "chained cmp")
    assert_true(_find_substr(r.text, "var ni = a not in b\n") >= 0, "not in")
    assert_true(_find_substr(r.text, "var isn = a is not b\n") >= 0, "is not")
    assert_true(_find_substr(r.text, "var sl1 = xs[1:2:3]\n") >= 0, "simple slice")
    assert_true(_find_substr(r.text, "var sl2 = xs[a + 1 : b + 2]\n") >= 0, "complex slice")
    assert_true(_find_substr(r.text, "var single_tup = (1,)\n") >= 0, "1-tuple comma")
    assert_true(_find_substr(r.text, "var `in` = 5\n") >= 0, "backtick ident")
    assert_true(_find_substr(r.text, "foo(alpha=1, beta=2)") >= 0, "keyword arg no spaces")
    assert_true(_find_substr(r.text, "__mlir_op.`index.add`(a, b)") >= 0, "mlir op")
    assert_true(_find_substr(r.text, "type_of(a)") >= 0, "intrinsic")
    assert_true(_find_substr(r.text, "ref item = xs[0]\n") >= 0, "ref local binding")
    assert_true(_find_substr(r.text, "pass; x += 1") >= 0, "semi simple stmts")


def test_bare_return_over_indented_continuation() raises:
    var src = (
        "def f(a: Int, b: Int) -> Int:\n"
        "    return\n"
        "        a + b\n"
    )
    _assert_idempotent_safe(src, FormatOptions(), "bare_return_cont")


def test_comments_all_positions() raises:
    # 1. Comment-only module (MUST NOT double-emit comments!)
    var cmt_only = "# first line\n# second line\n"
    _assert_fmt_roundtrip(cmt_only, cmt_only, FormatOptions(), "comment_only_mod")

    # 2. Comment-only block inside def (MUST NOT double-emit!)
    var cmt_blk = "def f():\n    # only comment\n"
    _assert_fmt_roundtrip(cmt_blk, cmt_blk, FormatOptions(), "comment_only_blk")

    # 3. Stacked decorators with intervening comment
    var dec_cmt = (
        "@dec1\n"
        "# between decorators\n"
        "@dec2(x=1)\n"
        "def f():\n"
        "    pass\n"
    )
    _assert_fmt_roundtrip(dec_cmt, dec_cmt, FormatOptions(), "stacked_dec_cmt")

    # 4. Comments between if/elif/else, try/except/finally, match/case
    var clauses = (
        "def f(x: Int):\n"
        "    var y = 1 # inline\n"
        "    if x == 0:\n"
        "        pass\n"
        "    # between if and elif\n"
        "    elif x == 1:\n"
        "        pass\n"
        "    # between elif and else\n"
        "    else:\n"
        "        pass\n"
        "    try:\n"
        "        pass\n"
        "    # between try and except\n"
        "    except:\n"
        "        pass\n"
        "    # between except and finally\n"
        "    finally:\n"
        "        pass\n"
        "    match x:\n"
        "        case 0:\n"
        "            pass\n"
        "        # between cases\n"
        "        case _:\n"
        "            pass\n"
    )
    var r = format_source(clauses)
    assert_true(r.ok, r.error)
    assert_true(_find_substr(r.text, "var y = 1  # inline\n") >= 0, "2-space inline comment")
    assert_true(_find_substr(r.text, "    # between if and elif\n    elif") >= 0, "if/elif comment")
    assert_true(_find_substr(r.text, "    # between try and except\n    except:") >= 0, "try/except comment")
    assert_true(_find_substr(r.text, "        # between cases\n        case _:") >= 0, "match/case comment")
    _assert_idempotent_safe(clauses, FormatOptions(), "clause_comments")

    # 5. Wrapped comptime/alias HEADER with flat interior TOK_COMMENT + TOK_NEWLINE
    var wrapped_ct = "comptime X: Int = # cmt\r\n    # rhs\r\n    5\r\n"
    var rw = format_source(wrapped_ct)
    assert_true(rw.ok, rw.error)
    assert_true(_find_substr(rw.text, "# cmt") >= 0, "wrapped comptime cmt kept")
    assert_true(_find_substr(rw.text, "# rhs") >= 0, "wrapped comptime rhs cmt kept")
    assert_true(_find_substr(rw.text, "5") >= 0, "wrapped comptime value kept")
    var sr = verify_format_safety(wrapped_ct, rw.text, FormatOptions())
    assert_true(sr[0], sr[1])

    # 6. EOF comment without trailing newline
    var eof_cmt = "var x = 1\n# trailing eof"
    _assert_fmt_roundtrip(
        eof_cmt,
        "var x = 1\n# trailing eof\n",
        FormatOptions(),
        "eof_comment",
    )


def test_fmt_off_on_and_skip() raises:
    var src = (
        "var a=1+2\n"
        "# fmt: off\n"
        "var   untouched=1+2   +   3\n"
        "var   also_raw  =  [1,2,3]\n"
        "# fmt: on\n"
        "var b=3+4\n"
    )
    var expected = (
        "var a = 1 + 2\n"
        "# fmt: off\n"
        "var   untouched=1+2   +   3\n"
        "var   also_raw  =  [1,2,3]\n"
        "# fmt: on\n"
        "var b = 3 + 4\n"
    )
    _assert_fmt_roundtrip(src, expected, FormatOptions(), "fmt_off_on_mod")

    # Nested inside function
    var nested = (
        "def f():\n"
        "    var a=1+2\n"
        "    # fmt: off\n"
        "    var   b=1+2   # keep spaces\n"
        "    # fmt: on\n"
        "    var c=3+4\n"
    )
    var r = format_source(nested)
    assert_true(r.ok, r.error)
    assert_true(_find_substr(r.text, "    var a = 1 + 2\n") >= 0)
    assert_true(_find_substr(r.text, "    var   b=1+2   # keep spaces\n") >= 0)
    assert_true(_find_substr(r.text, "    var c = 3 + 4\n") >= 0)
    _assert_idempotent_safe(nested, FormatOptions(), "fmt_off_on_nested")

    # Unclosed `# fmt: off` running to EOF
    var unclosed = "var a=1\n# fmt: off\nvar   b=1+2   \nvar   c=3+4"
    var ru = format_source(unclosed)
    assert_true(ru.ok, ru.error)
    assert_true(_find_substr(ru.text, "var a = 1\n") >= 0)
    assert_true(_find_substr(ru.text, "var   b=1+2   \nvar   c=3+4") >= 0)
    _assert_idempotent_safe(unclosed, FormatOptions(), "fmt_off_eof")

    # `# fmt: skip`
    var skip_src = "var a=1+2  # fmt: skip\nvar b=3+4\n"
    var skip_exp = "var a=1+2  # fmt: skip\nvar b = 3 + 4\n"
    _assert_fmt_roundtrip(skip_src, skip_exp, FormatOptions(), "fmt_skip")


def test_quotes_raw_triple_interp_and_concat() raises:
    var src = (
        "def f():\n"
        "    \"\"\"Docstring line 1.\n"
        "    Keep trailing space:   \n"
        "    \"\"\"\n"
        "    var a = 'hello'\n"
        "    var b = 'he\"llo'\n"
        "    var c = r\"foo\\\\\"\n"
        "    var d = r'bar\\\\'\n"
        "    var e = f'val={a}'\n"
        "    var f1 = 'ab' 'cd'\n"
    )
    var r = format_source(src)
    assert_true(r.ok, r.error)
    assert_true(_find_substr(r.text, 'var a = "hello"\n') >= 0, "double quotes")
    assert_true(_find_substr(r.text, "var b = 'he\"llo'\n") >= 0, "keep single when contains double")
    assert_true(_find_substr(r.text, 'var c = r"foo\\\\"\n') >= 0, "raw double backslash preserved")
    assert_true(_find_substr(r.text, "var d = r\"bar\\\\\"\n") >= 0, "raw single safe flip")
    assert_true(_find_substr(r.text, "var e = f'val={a}'\n") >= 0, "interp f-string preserved")
    assert_true(_find_substr(r.text, 'var f1 = "abcd"\n') >= 0, "implicit concat merged")
    assert_true(
        _find_substr(r.text, "Keep trailing space:   \n") >= 0,
        "multiline string interior not trimmed",
    )
    _assert_idempotent_safe(src, FormatOptions(), "quotes_double")

    # Single quote style
    var opt_single = FormatOptions(quote_style="single")
    var rs = format_source("var s = \"hello\"\nvar t = \"it's\"\n", opt_single)
    assert_true(rs.ok, rs.error)
    assert_equal(rs.text, "var s = 'hello'\nvar t = \"it's\"\n")
    _assert_idempotent_safe(rs.text, opt_single, "quotes_single")

    # Preserve quote style
    var opt_pres = FormatOptions(quote_style="preserve")
    var rp = format_source("var s = 'hello'\nvar t = \"world\"\n", opt_pres)
    assert_true(rp.ok, rp.error)
    assert_equal(rp.text, "var s = 'hello'\nvar t = \"world\"\n")


def test_magic_trailing_comma() raises:
    var src = "var xs = [1, 2, 3,]\nvar ys = [1, 2, 3]\nfoo(a, b,)\n"
    var exp_on = (
        "var xs = [\n"
        "    1,\n"
        "    2,\n"
        "    3,\n"
        "]\n"
        "var ys = [1, 2, 3]\n"
        "foo(\n"
        "    a,\n"
        "    b,\n"
        ")\n"
    )
    _assert_fmt_roundtrip(src, exp_on, FormatOptions(magic_trailing_comma=True), "magic_comma_on")

    var exp_off = "var xs = [1, 2, 3]\nvar ys = [1, 2, 3]\nfoo(a, b)\n"
    _assert_fmt_roundtrip(
        src,
        exp_off,
        FormatOptions(magic_trailing_comma=False),
        "magic_comma_off",
    )


def test_unicode_display_width_and_wrapping() raises:
    # CJK wide chars = 2 cols each; combining acute accent = 0 cols
    assert_equal(unicode_display_width("abc".as_bytes()), 3)
    assert_equal(unicode_display_width("你好".as_bytes()), 4)
    assert_equal(unicode_display_width("e\u0301".as_bytes()), 1)
    assert_equal(unicode_display_width("🔥".as_bytes()), 2)

    # 12 CJK chars = 24 display cols (36 UTF-8 bytes) — fits in 30 cols!
    var cjk_fits = "var s = \"你好世界你好世界你好\"\n"
    var rf = format_source(cjk_fits, FormatOptions(line_length=32))
    assert_true(rf.ok, rf.error)
    assert_equal(rf.text, cjk_fits)

    # Argument list wrapping triggered by Unicode display width (not byte count)
    var wide_call = "foo(\"你好世界你好世界\", \"你好世界你好世界\")\n"
    var rw = format_source(wide_call, FormatOptions(line_length=30))
    assert_true(rw.ok, rw.error)
    assert_true(
        _find_substr(rw.text, "foo(\n") >= 0,
        String(t"expected wide CJK call to wrap at 30 display cols, got:\n{rw.text}"),
    )
    _assert_idempotent_safe(wide_call, FormatOptions(line_length=30), "wide_wrap")


def test_formatting_options_tabs_ws_and_final_nl() raises:
    var tab_opts = FormatOptions(tab_size=4, insert_spaces=False)
    var rt = format_source("def f():\n    return 1\n", tab_opts)
    assert_true(rt.ok, rt.error)
    assert_equal(rt.text, "def f():\n\treturn 1\n")

    var no_nl_opts = FormatOptions(insert_final_newline=False, trim_final_newlines=True)
    var rn = format_source("var x=1\n\n\n", no_nl_opts)
    assert_true(rn.ok, rn.error)
    assert_equal(rn.text, "var x = 1")

    var keep_nl_opts = FormatOptions(insert_final_newline=True, trim_final_newlines=True)
    var rk = format_source("var x=1", keep_nl_opts)
    assert_true(rk.ok, rk.error)
    assert_equal(rk.text, "var x = 1\n")


def test_doc_ir_all_constructors_and_linear_memo() raises:
    var doc = DocBuilder()
    var g = doc.alloc_group_id()
    var variants = List[Int32]()
    variants.append(doc.text("short"))
    variants.append(doc.pair(doc.text("a"), doc.pair(doc.hard_line(), doc.text("b"))))
    var fill_parts = List[Int32]()
    fill_parts.append(doc.text("x"))
    fill_parts.append(doc.soft_line_or_space())
    fill_parts.append(doc.text("y"))
    var parts = List[Int32]()
    parts.append(doc.text("head"))
    parts.append(doc.space())
    parts.append(doc.if_break(doc.text("BRK"), doc.text("FLT"), g))
    parts.append(doc.soft_line())
    parts.append(doc.indent(doc.pair(doc.text("ind"), doc.dedent(doc.text("ded")))))
    parts.append(doc.empty_line())
    parts.append(doc.fill(fill_parts))
    parts.append(doc.best_fitting(variants))
    parts.append(doc.line_suffix(doc.text("  # suf")))
    parts.append(doc.expand_parent())
    var root = doc.group(doc.concat(parts), explicit_id=g)
    var pr = print_doc(doc, root, FormatOptions(line_length=40), CancelToken.none())
    assert_true(pr[0])
    assert_false(pr[2])
    assert_true(_find_substr(pr[1], "BRK") >= 0, "expand_parent forces group break")
    assert_true(_find_substr(pr[1], "# suf") >= 0, "line_suffix emitted")

    # Deeply nested groups must stay fast via flat-width memoization (no O(2^N) blowup)
    var deep = DocBuilder()
    var cur = deep.text("leaf")
    for _ in range(40):
        cur = deep.group(deep.triple(deep.text("("), deep.pair(deep.soft_line(), cur), deep.text(")")))
    var dr = print_doc(deep, cur, FormatOptions(line_length=20), CancelToken.none())
    assert_true(dr[0])
    assert_true(_find_substr(dr[1], "leaf") >= 0)


def test_format_range_cst_scoped() raises:
    var src = (
        "def outer():\n"
        "    var untouched=1+2\n"
        "    def inner():\n"
        "        var target=3+4\n"
        "        var also_target=5+6\n"
        "    var after=7+8\n"
    )
    var tree = parse_source(src, PARSE_STRUCTURED)
    var s = _find_substr(src, "var target=3+4")
    var e = _find_substr(src, "    var after=7+8")
    assert_true(s >= 0 and e > s)

    var rr = format_range(src, tree, s, e)
    assert_true(rr.ok, rr.error)
    assert_true(rr.changed)
    assert_true(
        _find_substr(rr.text, "    var untouched=1+2\n") >= 0,
        "code before selected range must stay byte-exact",
    )
    assert_true(
        _find_substr(rr.text, "        var target = 3 + 4\n") >= 0,
        "inner statement keeps real 8-space enclosing indent",
    )
    assert_true(
        _find_substr(rr.text, "        var also_target = 5 + 6\n") >= 0,
        "second selected inner statement formatted",
    )
    assert_true(
        _find_substr(rr.text, "    var after=7+8\n") >= 0,
        "code after selected range must stay byte-exact",
    )

    # Remaining width budget test: 26-col limit minus 8-space indent = 18 cols
    var narrow_src = (
        "def outer():\n"
        "    def inner():\n"
        "        foo(alpha, beta, gamma)\n"
    )
    var narrow_t = parse_source(narrow_src, PARSE_STRUCTURED)
    var ns = _find_substr(narrow_src, "foo(alpha")
    var narrow = format_range(
        narrow_src,
        narrow_t,
        ns,
        ns + 23,
        FormatOptions(line_length=26),
    )
    assert_true(narrow.ok, narrow.error)
    assert_true(
        _find_substr(narrow.text, "        foo(\n") >= 0,
        String(t"expected narrow range budget to wrap call, got:\n{narrow.text}"),
    )

    # Empty / inverted / out-of-bounds ranges are safe no-ops
    var r_empty = format_range(src, tree, 5, 5)
    assert_true(r_empty.ok)
    assert_false(r_empty.changed)
    var r_inv = format_range(src, tree, 20, 10)
    assert_true(r_inv.ok)
    assert_false(r_inv.changed)
    var r_oob = format_range(src, tree, 99999, 100000)
    assert_true(r_oob.ok)
    assert_false(r_oob.changed)

    # Passing PARSE_FULL tree transparently re-parses as PARSE_STRUCTURED
    var full_tree = parse_source(src, PARSE_FULL)
    var rf = format_tree(src, full_tree)
    assert_true(rf.ok, rf.error)
    assert_true(_find_substr(rf.text, "var untouched = 1 + 2") >= 0)


def test_syntax_error_bailout_and_cancellation() raises:
    var bad = "def broken(\n    var x = 1\n"
    var rb = format_source(bad)
    assert_false(rb.ok)
    assert_equal(rb.error_kind, FMT_ERR_SYNTAX)
    assert_equal(rb.text, bad)

    var tok = CancelToken.new()
    tok.cancel()
    var rc = format_source("var x = 1\n", FormatOptions(), tok)
    assert_false(rc.ok)
    assert_equal(rc.error_kind, FMT_ERR_CANCELLED)
    assert_equal(rc.text, "var x = 1\n")


def test_safety_verifier_catches_mutations() raises:
    var opts = FormatOptions()
    # Clean quote normalization passes
    var ok_q = verify_format_safety("var s = 'hi'\n", 'var s = "hi"\n', opts)
    assert_true(ok_q[0], ok_q[1])

    # Clean implicit concat passes
    var ok_c = verify_format_safety('var s = "ab" "cd"\n', 'var s = "abcd"\n', opts)
    assert_true(ok_c[0], ok_c[1])

    # Dropped token detected
    var bad_drop = verify_format_safety("var x = a + b\n", "var x = a\n", opts)
    assert_false(bad_drop[0], "must detect dropped token")

    # Mutated literal detected
    var bad_lit = verify_format_safety("var x = 42\n", "var x = 43\n", opts)
    assert_false(bad_lit[0], "must detect mutated literal")

    # Dropped comment detected
    var bad_cmt = verify_format_safety("var x = 1  # keep\n", "var x = 1\n", opts)
    assert_false(bad_cmt[0], "must detect dropped comment")

    # Reordered comment detected
    var bad_ord = verify_format_safety(
        "# first\n# second\nvar x = 1\n",
        "# second\n# first\nvar x = 1\n",
        opts,
    )
    assert_false(bad_ord[0], "must detect reordered comments")

    # Collapsed 1-element tuple comma detected!
    var bad_tup = verify_format_safety("var t = (1,)\n", "var t = (1)\n", opts)
    assert_false(bad_tup[0], "must detect dropped 1-tuple trailing comma")


def _assert_3pass_safe(
    src: String,
    opts: FormatOptions = FormatOptions(),
    label: String = "",
) raises -> String:
    var r1 = format_source(src, opts)
    assert_true(r1.ok, String(t"{label}: pass1 failed ({r1.error_kind}): {r1.error}"))
    assert_equal(r1.changed, r1.text != src, String(t"{label}: pass1 changed mismatch"))
    var r2 = format_source(r1.text, opts)
    assert_true(r2.ok, String(t"{label}: pass2 failed ({r2.error_kind}): {r2.error}"))
    assert_equal(r2.text, r1.text, String(t"{label}: pass2 non-idempotent"))
    assert_false(r2.changed, String(t"{label}: pass2 reported changed"))
    var r3 = format_source(r2.text, opts)
    assert_true(r3.ok, String(t"{label}: pass3 failed ({r3.error_kind}): {r3.error}"))
    assert_equal(r3.text, r2.text, String(t"{label}: pass3 non-idempotent"))
    assert_false(r3.changed, String(t"{label}: pass3 reported changed"))
    return r1.text


def test_m2_r2_doc_and_printer_regressions() raises:
    # Shared explicit_id propagation regardless of group order
    var d1 = DocBuilder()
    var gid = d1.alloc_group_id()
    var g1 = d1.group(d1.triple(d1.text("a"), d1.soft_line(), d1.text("b")), explicit_id=gid)
    var g2 = d1.group(d1.hard_line(), explicit_id=gid)
    var rsh = print_doc(d1, d1.pair(g1, g2), FormatOptions(line_length=40), CancelToken.none())
    assert_true(rsh[0])
    assert_equal(rsh[1], "a\nb\n")

    # Strict UTF-8 validation (overlong, surrogate, > U+10FFFF)
    var ol1 = List[UInt8]()
    ol1.append(0xC0)
    ol1.append(0xAF)
    var ol2 = List[UInt8]()
    ol2.append(0xC0)
    ol2.append(0x80)
    var sur = List[UInt8]()
    sur.append(0xED)
    sur.append(0xA0)
    sur.append(0x80)
    var oob = List[UInt8]()
    oob.append(0xF4)
    oob.append(0x90)
    oob.append(0x80)
    oob.append(0x80)
    assert_true(decode_utf8_at(ol1, 0) == (UInt32(0xFFFD), 1))
    assert_true(decode_utf8_at(ol2, 0) == (UInt32(0xFFFD), 1))
    assert_true(decode_utf8_at(sur, 0) == (UInt32(0xFFFD), 1))
    assert_true(decode_utf8_at(oob, 0) == (UInt32(0xFFFD), 1))

    # Regional indicator pairs and tab width
    assert_equal(unicode_display_width("🇺🇸".as_bytes()), 2)
    assert_equal(unicode_display_width("🇺🇸🇬🇧".as_bytes()), 4)
    assert_equal(unicode_display_width("🇺".as_bytes()), 2)
    assert_equal(unicode_display_width("\t".as_bytes()), 4)

    # DOC_FILL must not mutate/grow doc.elems or doc.children (O(N))
    var df = DocBuilder()
    var fp = List[Int32]()
    for i in range(400):
        if i > 0:
            fp.append(df.soft_line_or_space())
        fp.append(df.text("word"))
    var froot = df.fill(fp)
    var eb = len(df.elems)
    var cb = len(df.children)
    var rf = print_doc(df, froot, FormatOptions(line_length=40), CancelToken.none())
    assert_true(rf[0])
    assert_equal(len(df.elems), eb)
    assert_equal(len(df.children), cb)

    # DOC_IF_BREAK referencing an already-broken external group
    var dib = DocBuilder()
    var tg = dib.alloc_group_id()
    var tgroup = dib.group(dib.hard_line(), explicit_id=tg)
    var ib = dib.if_break(dib.text("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"), dib.text("x"), tg)
    var gtest = dib.group(dib.triple(ib, dib.soft_line(), dib.text("y")))
    var rib = print_doc(dib, dib.pair(tgroup, gtest), FormatOptions(line_length=20), CancelToken.none())
    assert_true(rib[0])
    assert_equal(rib[1], "\nAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\ny\n")

    var dib2 = DocBuilder()
    var tg2 = dib2.alloc_group_id()
    var tgroup2 = dib2.group(dib2.hard_line(), explicit_id=tg2)
    var ib2 = dib2.if_break(dib2.hard_line(), dib2.text(""), tg2)
    var gtest2 = dib2.group(dib2.triple(dib2.text("a"), ib2, dib2.text("b")))
    var rib2 = print_doc(dib2, dib2.pair(tgroup2, gtest2), FormatOptions(line_length=20), CancelToken.none())
    assert_true(rib2[0])
    assert_true(_find_substr(rib2[1], "a\nb") >= 0)

    # Deep non-fitting nested DOC_GROUP (O(N) early exit)
    var dg = DocBuilder()
    var cur = dg.text("1234567890123456789012345")
    for _ in range(600):
        cur = dg.group(dg.pair(dg.soft_line(), cur))
    var rg = print_doc(dg, cur, FormatOptions(line_length=20), CancelToken.none())
    assert_true(rg[0])

    # DOC_RAW_VERBATIM flushes pending line_suffix before embedded newline
    var drv = DocBuilder()
    var rvr = print_doc(
        drv,
        drv.triple(drv.text("x"), drv.line_suffix(drv.text("  # c")), drv.raw_verbatim("a\nb")),
        FormatOptions(),
        CancelToken.none(),
    )
    assert_true(rvr[0])
    assert_true(_find_substr(rvr[1], "xa  # c\nb") >= 0)

    # trim_final_newlines=False preserves trailing blank lines
    var tnl = format_source(
        "var x=1\n\n\n",
        FormatOptions(insert_final_newline=True, trim_final_newlines=False),
    )
    assert_true(tnl.ok, tnl.error)
    assert_equal(tnl.text, "var x = 1\n\n\n")


def test_m2_r2_safety_soundness_regressions() raises:
    var opts = FormatOptions()
    # Escape conflation checks
    assert_false(verify_format_safety('var s = "\\n"\n', 'var s = "\\\\n"\n', opts)[0])
    assert_false(verify_format_safety('var s = "\\t"\n', 'var s = "\\\\t"\n', opts)[0])
    assert_false(verify_format_safety('var s = "\\r"\n', 'var s = "\\\\r"\n', opts)[0])
    assert_false(verify_format_safety('var s = "\\0"\n', 'var s = "\\\\0"\n', opts)[0])
    assert_false(verify_format_safety('var s = "\\x41"\n', 'var s = "\\\\x41"\n', opts)[0])
    # Non-interpolated f/t string quote flips
    assert_true(verify_format_safety('var s = f"a\\"b"\n', "var s = f'a\"b'\n", FormatOptions(quote_style="single"))[0])
    assert_true(verify_format_safety('var s = t"a\\"b"\n', "var s = t'a\"b'\n", FormatOptions(quote_style="single"))[0])
    # Self(1,) call trailing comma
    assert_true(verify_format_safety("def f():\n    var x = Self(1,)\n", "def f():\n    var x = Self(1)\n", FormatOptions(magic_trailing_comma=False))[0])
    # Cross-boundary concat & escape boundary merges
    assert_false(verify_format_safety('def f():\n    "first"\n    "second"\n', 'def f():\n    "firstsecond"\n', opts)[0])
    assert_false(verify_format_safety('def f():\n    """doc"""\n    "body"\n', 'def f():\n    """doc""" "body"\n', opts)[0])
    assert_false(verify_format_safety('var s = (\n    "a"  # c\n    "b"\n)\n', 'var s = ("ab")  # c\n', opts)[0])
    assert_false(verify_format_safety('var s = "a\\\\" "n"\n', 'var s = "a\\n"\n', opts)[0])
    assert_false(verify_format_safety('var s = "\\x4" "1"\n', 'var s = "\\x41"\n', opts)[0])
    # Subscripts, statement boundaries, dedents, and comment relocation
    assert_false(verify_format_safety("var v = d[1,]\n", "var v = d[1]\n", opts)[0])
    assert_false(verify_format_safety("var v: Tuple[Int,]\n", "var v: Tuple[Int]\n", opts)[0])
    assert_false(verify_format_safety("if a:\n    foo()\n    bar()\n", "if a:\n    foo()\nbar()\n", opts)[0])
    assert_false(verify_format_safety("def f():\n    x = 1\n", "def f():\nx = 1\n", opts)[0])
    assert_false(verify_format_safety("def f(x: Int) -> Int:\n    return\n        x\n", "def f(x: Int) -> Int:\n    return x\n", opts)[0])
    assert_false(verify_format_safety("var x = y\n(1,)\n", "var x = y\n(1)\n", opts)[0])
    assert_false(verify_format_safety("foo()\n(1,)\n", "foo()\n(1)\n", opts)[0])
    assert_false(verify_format_safety("xs[0]\n(1,)\n", "xs[0]\n(1)\n", opts)[0])
    assert_false(verify_format_safety("var a = (1)\n(2)\n", "var a = (1)(2)\n", opts)[0])
    assert_false(verify_format_safety("x = a\n- b\n", "x = a - b\n", opts)[0])
    assert_false(verify_format_safety("var a = 1  # c\nvar b = 2\n", "var a = 1\nvar b = 2  # c\n", opts)[0])


def test_m2_r2_syntax_constructs_and_directives() raises:
    # PAREN_EXPR with comments (must never become 1-tuple)
    var pc = _assert_3pass_safe("comptime X = (\n    # c1\n    1\n    + 2  # c2\n)\n", FormatOptions(), "paren_cmt")
    assert_true(_find_substr(pc, "2,") < 0)
    _ = _assert_3pass_safe("var x = (\n    1  # just an int\n)\n", FormatOptions(), "paren_cmt_int")
    _ = _assert_3pass_safe('var g = (\n    "foo"  # c1\n    "bar"  # c2\n)\n', FormatOptions(), "paren_cmt_str")
    _ = _assert_3pass_safe("var x = (\n    a  # t\n    if c  # cond\n    else b  # f\n)\n", FormatOptions(), "paren_cmt_tern")

    # Non-comma delimited Mojo 1.3.0 constructs
    _ = _assert_3pass_safe("def f(var x: Int) raises {var x}:\n    pass\n", FormatOptions(), "raises_cap")
    _ = _assert_3pass_safe("def f(self) __accesses(imm self._raw_len):\n    pass\n", FormatOptions(), "accesses")
    _ = _assert_3pass_safe("def f[cb: def(Int) thin -> None]():\n    pass\n", FormatOptions(), "fn_type")
    _ = _assert_3pass_safe('struct S(not Deinitable else "msg", not Movable):\n    pass\n', FormatOptions(), "cond_conf")
    _ = _assert_3pass_safe("def f():\n    var g = lambda(x: Int, y: Int) => x + y\n", FormatOptions(), "lambda_typed")
    var lmut = _assert_3pass_safe("def f():\n    var r = join_pure(ctx, lambda (mut c: ComputeCtx) -> Int: 19)\n", FormatOptions(), "lambda_mut")
    assert_true(_find_substr(lmut, "mut c: ComputeCtx") >= 0)
    _ = _assert_3pass_safe("def f():\n    comptime match P:\n        case == Int:\n            pass\n", FormatOptions(), "comptime_match")
    _ = _assert_3pass_safe("var v = d[a,]\nvar t: Tuple[Int,]\n", FormatOptions(magic_trailing_comma=False), "sub_1tuple_off")

    # Bare return / yield indentation
    var br = _assert_3pass_safe("def f(a: Int, b: Int) -> Int:\n    return\n        a + b\n", FormatOptions(), "bare_ret")
    assert_true(_find_substr(br, "    return\n        a + b\n") >= 0)
    var by = _assert_3pass_safe("def f(a: Int, b: Int):\n    yield\n        a + b\n", FormatOptions(), "bare_yield")
    assert_true(_find_substr(by, "    yield\n        a + b\n") >= 0)

    # Unparenthesized breaks & relative/wrapped imports
    _ = _assert_3pass_safe('var s = r"very_long_raw_string_part_one_1234567890" "very_long_plain_string_part_two_1234567890"\n', FormatOptions(), "raw_str_long")
    _ = _assert_3pass_safe("def f():\n    return very_long_expression_number_one, very_long_expression_number_two, very_long_expression_number_three\n", FormatOptions(), "bare_tup_ret")
    _ = _assert_3pass_safe("def f[T: Intable, U: Intable]() where T.value == 1000000000000, U.value == 2000000000000:\n    pass\n", FormatOptions(), "where_long")
    var imp = _assert_3pass_safe("from .value import ComptimeStructVal, ComptimeValue, ComptimeValueKind, ComptimeValueStore\n", FormatOptions(), "imp_wrap")
    assert_true(_find_substr(imp, "from .value import (\n") >= 0)
    var rel = _assert_3pass_safe("from . import a, b\nfrom ..pkg import c\n", FormatOptions(), "rel_imp")
    assert_true(_find_substr(rel, "from . import a, b\n") >= 0)
    assert_true(_find_substr(rel, "from ..pkg import c\n") >= 0)

    # Directives (3-pass idempotency)
    var sk = _assert_3pass_safe("def f():\n    x=1+2  # fmt: skip\n    y=3+4\n", FormatOptions(), "skip_first")
    assert_true(_find_substr(sk, "def f():\n    x=1+2  # fmt: skip\n    y = 3 + 4\n") >= 0)
    var fo = _assert_3pass_safe("def f():\n    # fmt: off\n    x=1+2\n    # fmt: on\n    y=3+4\n", FormatOptions(), "off_first")
    assert_true(_find_substr(fo, "def f():\n    # fmt: off\n    x=1+2\n    # fmt: on\n    y = 3 + 4\n") >= 0)
    var mt = _assert_3pass_safe("# fmt: off\n# a\n# fmt: on\n# fmt: off\n# b\n# fmt: on\n", FormatOptions(), "multi_toggle")
    assert_true(_find_substr(mt, "# a") >= 0 and _find_substr(mt, "# b") >= 0)
    var io = _assert_3pass_safe("var a=1+2  # fmt: off\nvar   b=3+4\n# fmt: on\nvar c=5+6\n", FormatOptions(), "inline_off")
    assert_true(_find_substr(io, "var   b=3+4") >= 0 and _find_substr(io, "var c = 5 + 6") >= 0)
    var ion = _assert_3pass_safe("def f():\n    var a = 1\n    # fmt: off\n    var b   =   2\n    var c   =   3  # fmt: on\n    var d=4\n", FormatOptions(), "inline_on")
    assert_true(_find_substr(ion, "var b   =   2") >= 0 and _find_substr(ion, "var d = 4") >= 0)
    var fl = _assert_3pass_safe("var x = [\n    # fmt: off\n    1,  2,\n    # fmt: on\n    3,   4,\n]\n", FormatOptions(), "list_off")
    assert_true(_find_substr(fl, "1,  2,") >= 0 and _find_substr(fl, "    3, 4,") >= 0)
    var dc = _assert_3pass_safe("@dec1\n# fmt: off\n@dec2\ndef f():\n    var   x=1+2\n# fmt: on\n", FormatOptions(), "dec_off")
    assert_true(_find_substr(dc, "var   x=1+2") >= 0)

    # format_range outer fmt: off, blank line R08, skip R10, CRLF R16
    var d50 = "# fmt: off\ndef f():\n    var   a=1+2\n# fmt: on\n"
    var rd50 = format_range(d50, parse_source(d50, PARSE_STRUCTURED), 24, 35)
    assert_true(rd50.ok and not rd50.changed)
    var r08 = "def f():\n    var a=1+2\n\n    # my comment\n    var b=3+4\n"
    var rr08 = format_range(r08, parse_source(r08, PARSE_STRUCTURED), 28, 40)
    assert_true(rr08.ok and _find_substr(rr08.text, "var a=1+2\n\n    # my comment") >= 0)
    var r10 = "def f():\n    x=1+2  # fmt: skip\n    y=3+4\n"
    var rr10 = format_range(r10, parse_source(r10, PARSE_STRUCTURED), 13, 31)
    assert_true(rr10.ok and _find_substr(rr10.text, "def f():\n    x=1+2  # fmt: skip\n") >= 0)
    var r16 = "def f():\r\n    var   a=1+2\r\n"
    var rr16 = format_range(r16, parse_source(r16, PARSE_STRUCTURED), 14, 25)
    assert_true(rr16.ok and _find_substr(rr16.text, "var a = 1 + 2\r\n") >= 0)

    # Multi-comment decl headers, var-like headers, top-level comments
    _ = _assert_3pass_safe("def foo(x: Int)  # cmt1\n    -> Int:  # cmt2\n    return x\n", FormatOptions(), "hdr_2cmt")
    _ = _assert_3pass_safe("def foo(x: Int)\n    # between params and return\n    -> Int:\n    return x\n", FormatOptions(), "hdr_between")
    _ = _assert_3pass_safe("def foo[T: Intable](x: T)\n    where T.a == 1  # c1\n    and T.b == 2:  # c2\n    pass\n", FormatOptions(), "hdr_where_cmt")
    _ = _assert_3pass_safe("def f() ->  # ret\n    Int:\n    return 1\n", FormatOptions(), "ret_cmt")
    _ = _assert_3pass_safe("def _w(\n    a: Int,\n) {\n    imm x,\n    imm y,\n}:\n    pass\n", FormatOptions(), "cap_ml")
    _ = _assert_3pass_safe("comptime X =\n    1\n", FormatOptions(), "ct_eq_nl")
    _ = _assert_3pass_safe("alias A =  # c1\n    Int\n", FormatOptions(), "alias_cmt")
    _ = _assert_3pass_safe("comptime X: Bool = True\n    # cmt\n    and False\n", FormatOptions(), "ct_bool_nl")
    _ = _assert_3pass_safe("comptime X[T: Intable]\n    where True\n    = T\n", FormatOptions(), "ct_where")
    assert_equal(_assert_3pass_safe("# doc\ndef f():\n    pass\n", FormatOptions(), "e73"), "# doc\ndef f():\n    pass\n")
    assert_equal(_assert_3pass_safe("# top\n@foo\ndef f():\n    pass\n", FormatOptions(), "e74"), "# top\n@foo\ndef f():\n    pass\n")

    # Deep nesting safety (250 nested lists/calls/parens/dicts)
    var s_list = String("var x = ")
    for _ in range(250):
        s_list += "["
    s_list += "1"
    for _ in range(250):
        s_list += "]"
    s_list += "\n"
    assert_true(format_source(s_list).ok)


def test_m2_r3_regressions() raises:
    var opts = FormatOptions()

    # #1 EOF nested DOC_LINE_SUFFIX ordering
    var es = DocBuilder()
    var es_doc = es.pair(
        es.text("x"),
        es.line_suffix(
            es.pair(es.line_suffix(es.text("INNER")), es.text("AFTER"))
        ),
    )
    var es_res = print_doc(es, es_doc, FormatOptions(), CancelToken.none())
    assert_true(es_res[0])
    assert_equal(es_res[1], "xINNERAFTER\n")

    # #2 DAG-reused DOC_GROUP memo_gids soundness
    var dr = DocBuilder()
    var gd = dr.alloc_group_id()
    var shared_g = dr.group(
        dr.if_break(dr.text("BBBBBBBBBBBBBBBBBBBBBBBBBBBBBB"), dr.text("x"), gd),
        explicit_id=gd,
    )
    var parent_g = dr.group(
        dr.triple(dr.text("P"), dr.soft_line(), shared_g)
    )
    var dr_root = dr.triple(
        dr.pair(dr.text("12345678901234567890"), shared_g),
        dr.hard_line(),
        parent_g,
    )
    var dr_res = print_doc(dr, dr_root, FormatOptions(line_length=20), CancelToken.none())
    assert_true(dr_res[0])
    assert_equal(
        dr_res[1],
        "12345678901234567890BBBBBBBBBBBBBBBBBBBBBBBBBBBBBB\nP\nBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB\n",
    )

    # #3 comptime / alias 1-tuple & expression-position subscript protection
    assert_false(verify_format_safety("comptime (1,)\n", "comptime (1)\n", opts)[0])
    assert_false(verify_format_safety("alias (1,)\n", "alias (1)\n", opts)[0])
    assert_false(
        verify_format_safety(
            "var y = comptime d[1,]\n", "var y = comptime d[1]\n", opts
        )[0]
    )
    assert_true(
        verify_format_safety(
            "comptime X[T: Copyable,] = Int\n",
            "comptime X[T: Copyable] = Int\n",
            opts,
        )[0]
    )

    # #4 Contextual-keyword method calls wrapped at default ll=80 (and subscript stays protected)
    var kw_call = "def f() -> None:\n    var x = obj.read(very_long_argument_name_abcdefghijklmnopqrstuvwxyz_1234567890)\n    _ = x\n"
    _ = _assert_3pass_safe(kw_call, opts, "kw_method_read")
    var kw_match = "def f() -> None:\n    var x = obj.match(very_long_argument_name_abcdefghijklmnopqrstuvwxyz_1234567890)\n    _ = x\n"
    _ = _assert_3pass_safe(kw_match, opts, "kw_method_match")
    assert_false(
        verify_format_safety("var x = obj.read[T,]\n", "var x = obj.read[T]\n", opts)[0]
    )

    # #5 Import paren wrapper rejects `;` and `*`
    assert_false(
        verify_format_safety(
            "from foo import a; b = 1\n", "from foo import (a; b = 1)\n", opts
        )[0]
    )
    assert_false(
        verify_format_safety(
            "from foo import a; b = 1; c = 2\n",
            "from foo import (a; b = 1; c = 2)\n",
            opts,
        )[0]
    )
    assert_false(
        verify_format_safety("from foo import *\n", "from foo import (*)\n", opts)[0]
    )

    # #6 Long unclosed \N{... escape boundary
    assert_true(ends_with_ambiguous_escape("\\N{LATIN CAPITAL".as_bytes()))
    assert_false(ends_with_ambiguous_escape("\\N{SPACE}abc".as_bytes()))
    assert_false(
        verify_format_safety(
            'x = "\\N{LATIN CAPITAL" " LETTER A}"\n',
            'x = "\\N{LATIN CAPITAL LETTER A}"\n',
            opts,
        )[0]
    )

    # #7 Comment indent/block depth check
    assert_false(
        verify_format_safety(
            "if a:\n    x = 1\n    # inside\ny = 2\n",
            "if a:\n    x = 1\n# inside\ny = 2\n",
            opts,
        )[0]
    )
    assert_false(
        verify_format_safety(
            "def f():\n    var x = 1\n# c\n",
            "def f():\n    var x = 1\n    # c\n",
            opts,
        )[0]
    )

    # #8 True / False / None subscript trailing comma protection
    assert_false(verify_format_safety("var x = True[1,]\n", "var x = True[1]\n", opts)[0])
    assert_false(verify_format_safety("var x = False[1,]\n", "var x = False[1]\n", opts)[0])
    assert_false(verify_format_safety("var x = None[1,]\n", "var x = None[1]\n", opts)[0])

    # #9 Standalone decorator before # fmt: off must not drift blank lines
    var d9a = _assert_3pass_safe(
        "@dec1\n# fmt: off\n@dec2\nalias A=Int\n# fmt: on\nvar   b=1+2\n",
        opts,
        "dec_alias_off",
    )
    assert_true(_find_substr(d9a, "@dec1\n# fmt: off\n@dec2\nalias A=Int\n# fmt: on\n") >= 0)
    assert_true(_find_substr(d9a, "var b = 1 + 2\n") >= 0)
    var d9b = _assert_3pass_safe(
        "var a = 1\n@dec1\n# fmt: off\n@dec2\nalias A=Int\n# fmt: on\nvar   y=3+4\n",
        opts,
        "after_stmt_dec_alias",
    )
    assert_true(_find_substr(d9b, "var a = 1\n@dec1\n# fmt: off\n") >= 0)
    assert_true(_find_substr(d9b, "var y = 3 + 4\n") >= 0)

    # #10 Stray # fmt: on in HEADER / between decorators does not disable formatting
    var d10a = _assert_3pass_safe(
        "@dec1\n# fmt: on\n@dec2\ndef f():\n    var   x=1+2\n\n\ndef g():\n    var   y=3+4\n",
        opts,
        "stray_on_dec",
    )
    assert_true(_find_substr(d10a, "var x = 1 + 2") >= 0 and _find_substr(d10a, "var y = 3 + 4") >= 0)
    var d10b = _assert_3pass_safe(
        "def f():  # fmt: on\n    x=1+2\n\n\ndef g():\n    y=3+4\n",
        opts,
        "stray_on_hdr",
    )
    assert_true(_find_substr(d10b, "x = 1 + 2") >= 0 and _find_substr(d10b, "y = 3 + 4") >= 0)

    # #11 Re-opened unclosed # fmt: off after # fmt: on in same decl
    var d11 = _assert_3pass_safe(
        "def f():  # fmt: off\n    # fmt: on\n    x=1+2\n    # fmt: off\n    y=3+4\n\ndef g():\n    z=5+6\n",
        opts,
        "reopen_off_def",
    )
    assert_true(_find_substr(d11, "x = 1 + 2") >= 0 and _find_substr(d11, "y=3+4") >= 0 and _find_substr(d11, "z=5+6") >= 0)
    var d11b = _assert_3pass_safe(
        "def f():  # fmt: off\n    x = [\n        # fmt: on\n        1,  2,\n        # fmt: off\n        3,  4,\n    ]\n\ndef g():\n    y=5+6\n",
        opts,
        "reopen_off_list",
    )
    assert_true(_find_substr(d11b, "y=5+6") >= 0)

    # #12 Unclosed # fmt: off inside list propagates out, and trailing line stays indented
    var d12a = _assert_3pass_safe(
        "var a = [\n    # fmt: off\n    1,   2,\n]\nvar   b=3+4\n# fmt: on\n",
        opts,
        "list_unclosed_to_mod",
    )
    assert_true(_find_substr(d12a, "var   b=3+4") >= 0)
    var d12b = _assert_3pass_safe(
        "x = [\n    # fmt: off\n    1,  2,\n    # fmt: on\n    3,   4]  # c\n",
        opts,
        "list_trail_ind1",
    )
    assert_true(_find_substr(d12b, "\n    3, 4]  # c\n") >= 0)
    var d12c = _assert_3pass_safe(
        "x = [1,  2,  # fmt: off\n    3,   4,\n    # fmt: on\n    5,   6]\n",
        opts,
        "list_trail_ind2",
    )
    assert_true(_find_substr(d12c, "\n    5, 6]\n") >= 0)

    # #13 Outer # fmt: off closed inside def/struct body formats the remainder
    var d13a = _assert_3pass_safe(
        "# fmt: off\ndef f():\n    var   x=1+2\n    # fmt: on\n    var   y=3+4\n",
        opts,
        "off_mod_on_body",
    )
    assert_true(_find_substr(d13a, "var   x=1+2") >= 0 and _find_substr(d13a, "    var y = 3 + 4\n") >= 0)
    var d13b = _assert_3pass_safe(
        "@dec1\n# fmt: off\n@dec2\ndef f():\n    var   x=1+2\n    # fmt: on\n    var   y=3+4\n",
        opts,
        "off_dec_on_body",
    )
    assert_true(_find_substr(d13b, "var   x=1+2") >= 0 and _find_substr(d13b, "    var y = 3 + 4\n") >= 0)
    var d13c = _assert_3pass_safe(
        "# fmt: off\nstruct S:\n    def m(self):\n        var   x=1+2\n        # fmt: on\n        var   y=3+4\n",
        opts,
        "off_struct_on_method",
    )
    assert_true(_find_substr(d13c, "var   x=1+2") >= 0 and _find_substr(d13c, "        var y = 3 + 4\n") >= 0)

    # #14 format_range not poisoned by unclosed # fmt: off after selected range
    var r14 = "def f():\n    a=1+2\n    # fmt: off\n    x=1+2\n    y=3+4\n"
    var rr14a = format_range(r14, parse_source(r14, PARSE_STRUCTURED), 13, 18)
    assert_true(rr14a.ok and _find_substr(rr14a.text, "    a = 1 + 2\n") >= 0)
    var rr14b = format_range(r14, parse_source(r14, PARSE_STRUCTURED), 13, 53)
    assert_true(rr14b.ok and _find_substr(rr14b.text, "    a = 1 + 2\n") >= 0 and _find_substr(rr14b.text, "    x=1+2\n") >= 0)

    # #15 Commentless multiline def headers
    _ = _assert_3pass_safe("def f[T: Intable](x: T)\n    where True:\n    pass\n", opts, "hdr_where_single_nl")
    _ = _assert_3pass_safe("def f[T: Intable](x: T) where T.a == 1\n    and T.b == 2:\n    pass\n", opts, "hdr_where_and_nl")
    _ = _assert_3pass_safe("def f(x: Int)\n    -> Int:\n    return x\n", opts, "hdr_ret_nl")
    _ = _assert_3pass_safe("def f(x: Int)\n    raises -> Int:\n    return x\n", opts, "hdr_raises_nl")
    _ = _assert_3pass_safe("def f(x: Int) ->\n    Int:\n    return x\n", opts, "hdr_ret_after_arrow_nl")

    # #16 C19/E71 double-indent and comptime/alias 1 +\n    2
    var c19 = _assert_3pass_safe("comptime X =\n    1  # inline1\n    + 2  # inline2\n", opts, "c19")
    assert_true(_find_substr(c19, "\n    + 2  # inline2\n") >= 0)
    _ = _assert_3pass_safe("comptime X =\n    # c1\n    1  # v1\n    # c2\n    + 2  # v2\n", opts, "c19_multi")
    _ = _assert_3pass_safe("comptime A =  # c1\n    1 +\n    2\n", opts, "comptime_a_nl")
    _ = _assert_3pass_safe("alias A =  # c1\n    1 +\n    2\n", opts, "alias_a_nl")

    # #17 Bare tuple return w/ comment and bare return implicit string continuation
    var bt = _assert_3pass_safe(
        "def f(a: Int, b: Int) -> Tuple[Int, Int]:\n    return a,  # c\n        b\n",
        opts,
        "bare_tuple_cmt",
    )
    assert_true(_find_substr(bt, "    return a,  # c\n        b\n") >= 0)
    var brs = _assert_3pass_safe(
        'def f() -> String:\n    return\n        "hello "\n        "world"\n',
        opts,
        "bare_ret_str",
    )
    assert_true(_find_substr(brs, '    return\n        "hello "\n        "world"\n') >= 0)

    # #18 Standalone comments in bare yield, comptime match, and skipped header-only if
    var byc = _assert_3pass_safe(
        "def f(a: Int, b: Int):\n    yield\n        # val\n        a + b\n",
        opts,
        "bare_yield_cmt",
    )
    assert_true(_find_substr(byc, "        # val\n        a + b\n") >= 0)
    var cmc = _assert_3pass_safe(
        "comptime match T:\n    case Int:\n        alias X = 1\n    # next\n    case String:\n        alias X = 2\n",
        opts,
        "comptime_match_cmt",
    )
    assert_true(_find_substr(cmc, "\n    # next\n    case String:") >= 0)
    var skif = _assert_3pass_safe(
        "def f():\n    if True:  # fmt: skip\n        # only comment\n",
        opts,
        "fmt_skip_if_cmt",
    )
    assert_true(_find_substr(skif, "        # only comment\n") >= 0)

    # #19 IMPORT_ITEM keeps embedded comment
    var impc = format_source("from a import (\n    b  # comment\n    as c,\n)\n", opts)
    assert_true(impc.ok, impc.error)
    assert_true(_find_substr(impc.text, "# comment") >= 0)

    # #20 Relative import ellipsis spacing
    var rel3 = _assert_3pass_safe("from ...pkg import baz, qux\n", opts, "rel_ellipsis")
    assert_equal(rel3, "from ...pkg import baz, qux\n")

    # #21 Unclosed # fmt: off at EOF with no newline preserves missing trailing newline
    var eof_raw = "# fmt: off\nx=1+2"
    var reof = format_source(eof_raw, opts)
    assert_true(reof.ok, reof.error)
    assert_equal(reof.text, eof_raw)


def test_m2_r4_regressions() raises:
    var opts = FormatOptions()

    # Bug A: unclosed `# fmt: off` inside list/dict/call at EOF without trailing newline
    var a1 = "x = [\n    # fmt: off\n    1,  2]"
    assert_equal(_assert_3pass_safe(a1, opts, "r4_A_list_nonl"), a1)
    var ra1 = format_range(a1, parse_source(a1, PARSE_STRUCTURED), 0, a1.byte_length(), opts)
    assert_true(ra1.ok, ra1.error)
    assert_equal(ra1.text, a1)
    var a2 = "x = [\n    # fmt: off\n    1,  2,\n]"
    assert_equal(_assert_3pass_safe(a2, opts, "r4_A_list_trail_nonl"), a2)
    var a3 = "foo(\n    # fmt: off\n    1,  2)"
    assert_equal(_assert_3pass_safe(a3, opts, "r4_A_call_nonl"), a3)
    var a4 = 'd = {\n    # fmt: off\n    "a":   1}'
    assert_equal(_assert_3pass_safe(a4, opts, "r4_A_dict_nonl"), a4)
    var a5 = "x = [\n    1,  2,\n    # fmt: off\n    3,   4]  # c"
    var ra5 = _assert_3pass_safe(a5, opts, "r4_A_close_same_line_cmt")
    assert_true(_find_substr(ra5, "3,   4]  # c") >= 0)
    assert_equal(ra5.count("3,   4]"), 1)
    var a6 = "def f():\n    x = [\n        # fmt: off\n        1,  2]"
    assert_equal(_assert_3pass_safe(a6, opts, "r4_A_in_def_nonl"), a6)

    # Bug B: `_flush_fmt_off_into_decl` HEADER flush keeps `[on_end, sub_end)` and re-opened `# fmt: off`
    var f02 = "# fmt: off\ndef f(\n    a=1,\n    # fmt: on\n    b=2+3,\n):\n    x=1+2\n\ndef g():\n    y=3+4\n"
    var rf02 = _assert_3pass_safe(f02, opts, "r4_B_F02")
    assert_true(_find_substr(rf02, "b=2+3,\n):\n    x = 1 + 2\n\n\ndef g():\n    y = 3 + 4\n") >= 0)
    var r14 = format_range(f02, parse_source(f02, PARSE_STRUCTURED), 0, f02.byte_length(), opts)
    assert_true(r14.ok and _find_substr(r14.text, "b=2+3,\n):\n    x = 1 + 2\n") >= 0)
    var f03 = "# fmt: off\n@dec1\n# fmt: on\n@dec2\ndef f():\n    x=1+2\n\ndef g():\n    y=3+4\n"
    assert_true(_find_substr(_assert_3pass_safe(f03, opts, "r4_B_F03"), "@dec2\ndef f():\n    x = 1 + 2\n") >= 0)
    var b13k = "# fmt: off\nif (  # fmt: on\n    a):\n    x=1+2\nelse:\n    y=3+4\n"
    assert_true(_find_substr(_assert_3pass_safe(b13k, opts, "r4_B_13k"), "a):\n    x = 1 + 2\nelse:\n    y = 3 + 4\n") >= 0)
    var b13n = "# fmt: off\ndef f(\n    a:   Int,  # fmt: on\n    b:   Int,  # fmt: off\n):\n    var   y=3+4\n"
    assert_true(_find_substr(_assert_3pass_safe(b13n, opts, "r4_B_13n"), "b:   Int,  # fmt: off\n):\n    var   y=3+4\n") >= 0)
    var b11g = "# fmt: off\ndef f(\n    a:Int,  # fmt: on\n    b:Int,  # fmt: off\n):\n    x=1+2\n"
    assert_true(_find_substr(_assert_3pass_safe(b11g, opts, "r4_B_11g"), "b:Int,  # fmt: off\n):\n    x=1+2\n") >= 0)

    # Bug C: `_flush_fmt_off_into_decl` respects `sib_raw` without double-indenting
    var f11 = "# fmt: off\ndef f():  # fmt: on\n    x=1+2  # fmt: skip\n"
    assert_equal(_assert_3pass_safe(f11, opts, "r4_C_F11"), f11)
    var r16 = format_range(f11, parse_source(f11, PARSE_STRUCTURED), 0, f11.byte_length(), opts)
    assert_true(r16.ok and r16.text == f11)
    var f12 = "# fmt: off\ndef f():\n    a=1+2\n    # fmt: on\n    b=3+4  # fmt: skip\n    c=5+6\n"
    assert_equal(
        _assert_3pass_safe(f12, opts, "r4_C_F12"),
        "# fmt: off\ndef f():\n    a=1+2\n    # fmt: on\n    b=3+4  # fmt: skip\n    c = 5 + 6\n",
    )
    var f23 = "def f():  # fmt: off\n    a=1+2  # fmt: on\n    b=3+4  # fmt: skip\n"
    assert_equal(_assert_3pass_safe(f23, opts, "r4_C_F23"), f23)
    var b22 = "# fmt: off\ndef outer():\n    a=1+2  # fmt: on\n    def inner():  # fmt: skip\n        b=3+4\n    c=5+6\n"
    assert_equal(
        _assert_3pass_safe(b22, opts, "r4_C_B22"),
        "# fmt: off\ndef outer():\n    a=1+2  # fmt: on\n    def inner():  # fmt: skip\n        b=3+4\n\n    c = 5 + 6\n",
    )
    var b13p = "# fmt: off\nstruct S:\n    def m(self):\n        a=1+2  # fmt: on\n    def n(self):  # fmt: skip\n        b=3+4\n"
    assert_true(_find_substr(_assert_3pass_safe(b13p, opts, "r4_C_13p"), "\n    def n(self):  # fmt: skip\n        b=3+4\n") >= 0)

    # Bug D + 18n: per-comment-line indent inside `TRIVIA_GROUP` and bare `return`
    var d18c = "def f():\n    yield\n        # inner\n    # outer\n    x = 1\n"
    assert_equal(_assert_3pass_safe(d18c, opts, "r4_D_18c"), d18c)
    var d18h = "def f():\n    if True:  # fmt: skip\n        # inner\n    # outer\n    x = 1\n"
    assert_equal(_assert_3pass_safe(d18h, opts, "r4_D_18h"), d18h)
    var b19 = "def f():\n    yield  # fmt: skip\n        # note\n    # dedented\n    var x=1+2\n"
    assert_equal(
        _assert_3pass_safe(b19, opts, "r4_D_B19"),
        "def f():\n    yield  # fmt: skip\n        # note\n    # dedented\n    var x = 1 + 2\n",
    )
    var b20 = "def f():\n    comptime match T:  # fmt: skip\n        # inner\n    # outer\n    var x=1+2\n"
    assert_equal(
        _assert_3pass_safe(b20, opts, "r4_D_B20"),
        "def f():\n    comptime match T:  # fmt: skip\n        # inner\n    # outer\n    var x = 1 + 2\n",
    )
    var d18n = "def f():\n    return\n        # inner\n    # outer\n    x = 1\n"
    assert_equal(_assert_3pass_safe(d18n, opts, "r4_D_18n"), d18n)

    # Bug E: `comptime`/`alias` ending in bare trailing-comma tuple keeps continuation indented
    var e1 = "comptime A =  # c1\n    1,\n    2\n"
    assert_equal(_assert_3pass_safe(e1, opts, "r4_E_16l"), e1)
    var e2 = "def f():\n    comptime A =  # c1\n        1,\n        2\n"
    assert_equal(_assert_3pass_safe(e2, opts, "r4_E_16l_in_def"), e2)
    assert_equal(_assert_3pass_safe("comptime A = 1,\n    2\n", opts, "r4_E_16m"), "comptime A = 1,\n    2\n")
    assert_equal(_assert_3pass_safe("comptime A =\n    1,\n    2\n", opts, "r4_E_16n"), "comptime A =\n    1,\n    2\n")

    # Blocker 1: standalone decorator before `var` field not double-indented
    var bl1 = "struct LegacyHolder(Copyable, Deinitable):\n    @__allow_legacy_any_origin_fields\n    var p: Pointer[Int, MutAnyOrigin]\n"
    assert_equal(_assert_3pass_safe(bl1, opts, "r4_Blocker1"), bl1)

    # Blocker 2: intrinsics, `owned`/`deinit`, and `def <contextual_kw>` trailing commas
    _ = _assert_3pass_safe(
        "def f():\n    __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(very_long_value_name_abcdefghijklmnopqrstuvwxyz_1234567890))\n",
        opts,
        "r4_Blocker2_mvalue",
    )
    _ = _assert_3pass_safe(
        "def f():\n    var x = very_long_prefix_value | owned(Fn(very_long_function_name_abcdefghijkl))\n",
        opts,
        "r4_Blocker2_owned",
    )
    _ = _assert_3pass_safe(
        "def f():\n    deinit(very_long_owned_linear_variable_name_abcdefghijklmnopqrstuvwxyz_1234567890^)\n",
        opts,
        "r4_Blocker2_deinit",
    )
    _ = _assert_3pass_safe(
        "struct S:\n    @staticmethod\n    def read(value_with_very_long_param_name_abcdefghijklmnopqrstuvwxyz: Int) -> None:\n        pass\n",
        opts,
        "r4_Blocker2_def_read",
    )
    _ = _assert_3pass_safe(
        "def where(value_with_very_long_param_name_abcdefghijklmnopqrstuvwxyz_1234: Int) -> None:\n    pass\n",
        opts,
        "r4_Blocker2_def_where",
    )
    _ = _assert_3pass_safe(
        "def out(value_with_very_long_param_name_abcdefghijklmnopqrstuvwxyz_1234: Int) -> None:\n    pass\n",
        opts,
        "r4_Blocker2_def_out",
    )
    _ = _assert_3pass_safe(
        "def mut(value_with_very_long_param_name_abcdefghijklmnopqrstuvwxyz_1234: Int) -> None:\n    pass\n",
        opts,
        "r4_Blocker2_def_mut",
    )

    # Blocker 3: generic return type inside `lambda () -> Generic[Arg]:`
    var bl3 = _assert_3pass_safe(
        "def f():\n    var x = init(init_with=lambda () -> VeryLongGenericWrapperTypeName[VeryLongInnerTypeName]: foo)\n",
        opts,
        "r4_Blocker3_lambda",
    )
    assert_true(_find_substr(bl3, "VeryLongGenericWrapperTypeName[\n") >= 0)
    assert_true(_find_substr(bl3, "VeryLongInnerTypeName,") < 0)

    # Blocker 4: long `from ... import *` never wrapped in `(*,)`
    var bl4 = "from very_long_package_name.very_long_subpackage_name.subsubpackage_name.deep_module import *\n"
    assert_equal(_assert_3pass_safe(bl4, opts, "r4_Blocker4_star"), bl4)

    # Blocker 5: continued-string `return` variants keep continuation indented
    var bl5a = 'def f() -> String:\n    return "hello "\n        "world"\n'
    assert_equal(_assert_3pass_safe(bl5a, opts, "r4_Blocker5_a"), bl5a)
    var bl5b = 'def f() -> String:\n    return\n        "hello "\n    # dedented to col 4\n        "world"\n'
    assert_equal(_assert_3pass_safe(bl5b, opts, "r4_Blocker5_b"), bl5b)

    # Fix 11: L26/L27 over-indented standalone comments accepted; block-boundary moves still rejected
    var l26 = "def f():\n    var x = 1\n        # over-indented\n    var y = 2\n"
    _ = _assert_3pass_safe(l26, opts, "r4_L26")
    assert_true(
        verify_format_safety(
            l26, "def f():\n    var x = 1\n    # over-indented\n    var y = 2\n", opts
        )[0]
    )
    var l27 = "def f():\n    return\n        # under return\n"
    _ = _assert_3pass_safe(l27, opts, "r4_L27")
    assert_true(
        verify_format_safety(l27, "def f():\n    return\n    # under return\n", opts)[0]
    )
    assert_false(
        verify_format_safety(
            "if a:\n    x = 1\n    # inside\ny = 2\n",
            "if a:\n    x = 1\n# inside\ny = 2\n",
            opts,
        )[0],
        "S73c_cmt_if_exit must remain rejected",
    )
    assert_false(
        verify_format_safety(
            "if a:\n    # inside\n    x = 1\n",
            "if a:\n# inside\n    x = 1\n",
            opts,
        )[0],
        "post-colon comment dedent must remain rejected",
    )
    assert_false(
        verify_format_safety(
            "if a:\n    x = 1\n    # at 4\ny = 2\n",
            "if a:\n    x = 1\n        # at 4\ny = 2\n",
            opts,
        )[0],
        "d1_to_d2 comment over-indent must remain rejected",
    )
    assert_false(
        verify_format_safety(
            d18c,
            "def f():\n    yield\n        # inner\n        # outer\n    x = 1\n",
            opts,
        )[0],
        "18c indenting outer comment must remain rejected",
    )

    # Fix 12: Blocker 6 rejects `comptime[T,]` and `alias[T,]` subscripts while allowing decls
    assert_false(
        verify_format_safety("var x = comptime[T,]\n", "var x = comptime[T]\n", opts)[0],
        "var x = comptime[T,] must be rejected",
    )
    assert_false(
        verify_format_safety("var x = alias[T,]\n", "var x = alias[T]\n", opts)[0],
        "var x = alias[T,] must be rejected",
    )
    assert_true(
        verify_format_safety(
            "comptime X[T: Intable,] = Int\n", "comptime X[T: Intable] = Int\n", opts
        )[0]
    )


def test_m2_r5_regressions() raises:
    var opts = FormatOptions()
    var opts_nomagic = FormatOptions(magic_trailing_comma=False)
    var opts_ll40 = FormatOptions(line_length=40)
    var opts_ll20 = FormatOptions(line_length=20)
    var opts_tabs = FormatOptions(insert_spaces=False)

    # Fix 1: after_block_colon bypasses strictly rejected; weird-indent & col0/col4 comments pass
    assert_false(
        verify_format_safety(
            "if c:\n# col 0\n    # col 4\n    x = 1\n",
            "if c:\n# col 0\n# col 4\n    x = 1\n",
            opts,
        )[0],
        "ATK_post_colon_col0_then_col4_BYPASS must be rejected",
    )
    assert_false(
        verify_format_safety(
            "def f():\n    if c:\n        # col 8a\n    # col 4\n        # col 8b\n        x = 1\n",
            "def f():\n    if c:\n        # col 8a\n    # col 4\n    # col 8b\n        x = 1\n",
            opts,
        )[0],
        "ATK_nested_post_colon_col4_then_col8_BYPASS must be rejected",
    )
    assert_false(
        verify_format_safety(
            "if a:\n    x = 1\n  # col 2\ny = 2\n",
            "if a:\n    x = 1\n    # col 2\ny = 2\n",
            opts,
        )[0],
        "weird col-2 comment before outer exit must not shift into block",
    )
    assert_equal(
        _assert_3pass_safe("def f():\n    var x = 1\n  # col 2\n    var y = 2\n", opts, "r5_S_weird_def_2"),
        "def f():\n    var x = 1\n    # col 2\n    var y = 2\n",
    )
    assert_equal(
        _assert_3pass_safe("def f():\n    if c:\n        var x = 1\n      # col 6\n        var y = 2\n", opts, "r5_S_weird_if_6"),
        "def f():\n    if c:\n        var x = 1\n        # col 6\n        var y = 2\n",
    )
    assert_equal(
        _assert_3pass_safe("struct S:\n    var x: Int\n  # col 2\n    var y: Int\n", opts, "r5_S_weird_struct_2"),
        "struct S:\n    var x: Int\n    # col 2\n    var y: Int\n",
    )
    _ = _assert_3pass_safe("def f():\n    var x = 1\n # col 1\n    var y = 2\n", opts, "r5_S_weird_def_1")
    _ = _assert_3pass_safe("def f():\n    var x = 1\n   # col 3\n    var y = 2\n", opts, "r5_S_weird_def_3")
    var c04 = "if c:\n# col 0\n    # col 4\n    x = 1\n"
    assert_equal(_assert_3pass_safe(c04, opts, "r5_col0_col4"), c04)
    var c848 = "def f():\n    if c:\n        # col 8a\n    # col 4\n        # col 8b\n        x = 1\n"
    assert_equal(_assert_3pass_safe(c848, opts, "r5_col8a_col4_col8b"), c848)

    # Fix 2: soft keywords + comptime subscript protection, def alias decl exemption, COLON stmt boundary
    var soft_kws = List[String]()
    soft_kws.append("owned")
    soft_kws.append("deinit")
    soft_kws.append("read")
    soft_kws.append("mut")
    soft_kws.append("out")
    soft_kws.append("where")
    soft_kws.append("borrowed")
    soft_kws.append("inout")
    soft_kws.append("imm")
    soft_kws.append("raises")
    soft_kws.append("alias")
    soft_kws.append("comptime")
    for ki in range(len(soft_kws)):
        var kw = soft_kws[ki]
        assert_false(
            verify_format_safety("var a = " + kw + "[0,]\n", "var a = " + kw + "[0]\n", opts)[0],
            kw + "[0,] strip must be rejected",
        )
    assert_equal(
        _assert_3pass_safe("def alias[T: Copyable,](x: T):\n    pass\n", opts_nomagic, "r5_def_alias_tp"),
        "def alias[T: Copyable](x: T):\n    pass\n",
    )
    assert_equal(
        _assert_3pass_safe("def f():\n    if True: comptime X[T: Intable,] = Int\n", opts_nomagic, "r5_if_ct_nomagic"),
        "def f():\n    if True: comptime X[T: Intable] = Int\n",
    )
    _ = _assert_3pass_safe("def f():\n    if True: comptime X[T: Intable] = Int\n", opts_ll20, "r5_if_ct_ll20")
    assert_equal(
        _assert_3pass_safe("def f():\n    if True:\n        pass\n    else: comptime X[T: Intable,] = Int\n", opts_nomagic, "r5_else_ct_nomagic"),
        "def f():\n    if True:\n        pass\n    else: comptime X[T: Intable] = Int\n",
    )

    # Fix 3: struct/trait/enum/union contextual-keyword decls under magic_trailing_comma=False
    assert_equal(
        _assert_3pass_safe("struct read(Copyable,):\n    pass\n", opts_nomagic, "r5_struct_read"),
        "struct read(Copyable):\n    pass\n",
    )
    assert_equal(
        _assert_3pass_safe("trait read(Copyable,):\n    pass\n", opts_nomagic, "r5_trait_read"),
        "trait read(Copyable):\n    pass\n",
    )
    assert_equal(
        _assert_3pass_safe("enum read(Copyable,):\n    pass\n", opts_nomagic, "r5_enum_read"),
        "enum read(Copyable):\n    pass\n",
    )
    assert_equal(
        _assert_3pass_safe("union read(Copyable,):\n    pass\n", opts_nomagic, "r5_union_read"),
        "union read(Copyable):\n    pass\n",
    )

    # Fix 4: free-function contextual-keyword single-arg calls wrapping at ll=80/20
    var call_kws = List[String]()
    call_kws.append("read")
    call_kws.append("where")
    call_kws.append("out")
    call_kws.append("mut")
    call_kws.append("borrowed")
    call_kws.append("inout")
    call_kws.append("raises")
    call_kws.append("imm")
    call_kws.append("alias")
    for ki in range(len(call_kws)):
        var kw = call_kws[ki]
        var csrc = "var result = " + kw + "(some_very_very_very_very_very_very_very_long_argument_expression_name)\n"
        var cout = _assert_3pass_safe(csrc, opts, "r5_call_" + kw)
        assert_true(_find_substr(cout, "(\n") >= 0)
        _ = _assert_3pass_safe("var x = " + kw + "(very_long_expression_name)\n", opts_ll20, "r5_call20_" + kw)
    # Bare `comptime(expr)` is a prefix expression (NOT a call): never insert a trailing comma!
    var ct_expr_out = _assert_3pass_safe(
        "var result = comptime(some_very_very_very_very_very_very_very_long_argument_expression_name)\n",
        opts,
        "r5_prefix_comptime",
    )
    assert_true(_find_substr(ct_expr_out, "(\n") >= 0)
    assert_true(_find_substr(ct_expr_out, ",\n)") < 0, "bare comptime(expr) must not gain a trailing comma")
    # Static method `S.comptime(expr)` IS a call and wraps cleanly without a bogus single-arg trailing comma (`mojo format` parity).
    var s_ct_out = _assert_3pass_safe(
        "var result = S.comptime(some_very_very_very_very_very_very_very_long_argument_expression_name)\n",
        opts,
        "r5_method_comptime",
    )
    assert_true(_find_substr(s_ct_out, "(\n") >= 0)
    assert_true(_find_substr(s_ct_out, ",\n)") < 0)

    # Fix 5: 8-col tab stop + # fmt: skip tab normalization + format_range tab handling
    assert_equal(
        _assert_3pass_safe("def f():\n\treturn  # fmt: skip\n\t\t# inner\n\t# outer\n\tvar x = 1\n", opts, "r5_T_tab_ret_skip_t4"),
        "def f():\n    return  # fmt: skip\n        # inner\n    # outer\n    var x = 1\n",
    )
    assert_equal(
        _assert_3pass_safe("def f():\n\tif True:  # fmt: skip\n\t\t# inner\n\t\tvar a = 1\n\t# outer\n\tvar x = 1\n", opts, "r5_T_tab_if_stmt_skip_t4"),
        "def f():\n    if True:  # fmt: skip\n        # inner\n        var a = 1\n    # outer\n    var x = 1\n",
    )
    assert_equal(
        _assert_3pass_safe("def f():\n\tif True:  # fmt: skip\n\t\t# inner\n\t# outer\n\tx = 1\n", opts_tabs, "r5_T_tab_if_skip_tabs"),
        "def f():\n\tif True:  # fmt: skip\n\t\t# inner\n\t# outer\n\tx = 1\n",
    )
    assert_equal(
        _assert_3pass_safe("def f():\n\treturn  # fmt: skip\n\t\t# inner\n\t# outer\n\tvar x = 1\n", opts_tabs, "r5_T_tab_ret_skip_tabs"),
        "def f():\n\treturn  # fmt: skip\n\t\t# inner\n\t# outer\n\tvar x = 1\n",
    )
    assert_equal(
        _assert_3pass_safe("def f():\n\treturn\n\t\t# inner\n\t# outer\n\tvar x = 1\n", opts, "r5_D_tabs_return_default"),
        "def f():\n    return\n        # inner\n    # outer\n    var x = 1\n",
    )
    var rtab = "def f():\n\tx=1+2\n\ty=3+4\n"
    var rt_s = _find_substr(rtab, "\tx=1+2")
    var rt_out = format_range(rtab, parse_source(rtab, PARSE_STRUCTURED), rt_s, rt_s + 6, opts)
    assert_true(rt_out.ok, rt_out.error)
    assert_equal(rt_out.text, "def f():\n\tx = 1 + 2\n\ty=3+4\n")

    # Fix 6: 2+-element _LIST_TUPLE_BARE preserves trailing comma
    assert_equal(_assert_3pass_safe("comptime A = 1, 2,\n    3\n", opts, "r5_E_2_first"), "comptime A = 1, 2,\n    3\n")
    assert_equal(_assert_3pass_safe("comptime A = 1, 2,\n    3,\n", opts, "r5_E_2_trail"), "comptime A = 1, 2,\n    3,\n")
    assert_equal(_assert_3pass_safe("def f():\n    comptime A = 1, 2,\n        3\n", opts, "r5_E_2_def"), "def f():\n    comptime A = 1, 2,\n        3\n")
    assert_equal(_assert_3pass_safe("def f() -> Tuple[Int, Int, Int]:\n    return 1, 2,\n        3\n", opts, "r5_E_2_ret"), "def f() -> Tuple[Int, Int, Int]:\n    return 1, 2,\n        3\n")

    # Fix 7: qualified & chained lambda return-type generics
    assert_equal(_assert_3pass_safe("var g = lambda () -> M.Generic[Int]: M.Generic[Int]()\n", opts, "r5_lam_M_Gen"), "var g = lambda () -> M.Generic[Int]: M.Generic[Int]()\n")
    assert_equal(_assert_3pass_safe("var f = lambda () -> a.b[Int, String]: x\n", opts, "r5_lam_ab"), "var f = lambda () -> a.b[Int, String]: x\n")
    var lgen = _assert_3pass_safe("var g = lambda () -> Gen[Int].Inner[String]: List[String]()\n", opts_ll40, "r5_lam_gen_ll40")
    assert_true(_find_substr(lgen, "Gen [") < 0)
    assert_true(_find_substr(lgen, "Int,") < 0)
    assert_equal(_assert_3pass_safe("var f = lambda () -> P[1].Q[2]: 3\n", opts, "r5_lam_PQ"), "var f = lambda () -> P[1].Q[2]: 3\n")
    var lpq20 = _assert_3pass_safe("var f = lambda () -> P[1].Q[2]: 3\n", opts_ll20, "r5_lam_PQ_ll20")
    assert_true(_find_substr(lpq20, "P [") < 0)
    var labc20 = _assert_3pass_safe("var f = lambda () -> A[B][C]: x\n", opts_ll20, "r5_lam_ABC_ll20")
    assert_true(_find_substr(labc20, "A [") < 0)
    assert_equal(_assert_3pass_safe("var f = lambda () -> T: [1, 2]\n", opts, "r5_lam_body_list"), "var f = lambda () -> T: [1, 2]\n")

    # Fix 8: nested RETURN_STMT dedented comments & nested continued-string return
    var b5_ded = 'def f() -> String:\n    return\n    # dedented\n        "hello "\n        "world"\n'
    assert_equal(_assert_3pass_safe(b5_ded, opts, "r5_Bl5_ded"), b5_ded)
    var b5_if = 'def f(c: Bool) -> String:\n    if c:\n        return\n            "a "\n    # col 4\n        "b"\n    return "c"\n'
    assert_equal(_assert_3pass_safe(b5_if, opts, "r5_Bl5_if"), b5_if)

    # Fix 9: nested container unclosed # fmt: off propagates to outer container
    var a_nest = "x = [\n    [\n        # fmt: off\n        1,  2,\n    ],\n    3,   4,\n]\ny=5+6\n"
    assert_equal(_assert_3pass_safe(a_nest, opts, "r5_A_nested_list"), a_nest)

    # Fix 10: chained lambda x 300 lowered iteratively (no stack overflow)
    var lam300 = "x = "
    for _ in range(300):
        lam300 += "lambda y: "
    lam300 += "y\n"
    assert_equal(_assert_3pass_safe(lam300, opts, "r5_lam_300"), lam300)


def test_m2_r6_regressions() raises:
    var opts = FormatOptions()
    var opts_nomagic = FormatOptions(magic_trailing_comma=False)
    var opts_ll20 = FormatOptions(line_length=20)
    var opts_ll15 = FormatOptions(line_length=15)
    var opts_t2 = FormatOptions(tab_size=2)
    var opts_t8 = FormatOptions(tab_size=8)
    var opts_tabs = FormatOptions(insert_spaces=False)
    var opts_tabs4 = FormatOptions(insert_spaces=False, tab_size=4)

    # Item 1: bare comptime(expr) never becomes Tuple[T]; all 6 comptime (1,) strips rejected
    var ct_long = "var result = comptime(some_very_very_very_very_very_very_very_long_argument_expression_name)\n"
    var ct_out80 = _assert_3pass_safe(ct_long, opts, "r6_ct_long_80")
    assert_true(_find_substr(ct_out80, ",\n)") < 0)
    var ct_out20 = _assert_3pass_safe("var x = comptime(very_long_expression_name)\n", opts_ll20, "r6_ct_long_20")
    assert_true(_find_substr(ct_out20, ",\n)") < 0)
    var ct_tup = _assert_3pass_safe("var x = comptime(1,)\n", opts, "r6_ct_1tup")
    assert_true(_find_substr(ct_tup, "(1,)") >= 0)
    assert_false(verify_format_safety("var x = comptime (1,)\n", "var x = comptime (1)\n", opts)[0], "ct 1-tuple var")
    assert_false(verify_format_safety("def f():\n    return comptime (1,)\n", "def f():\n    return comptime (1)\n", opts)[0], "ct 1-tuple return")
    assert_false(verify_format_safety("if comptime (1,):\n    pass\n", "if comptime (1):\n    pass\n", opts)[0], "ct 1-tuple if")
    assert_false(verify_format_safety("f(comptime (1,))\n", "f(comptime (1))\n", opts)[0], "ct 1-tuple arg")
    assert_false(verify_format_safety("var x = (comptime (1,))\n", "var x = (comptime (1))\n", opts)[0], "ct 1-tuple paren")
    assert_false(verify_format_safety("comptime x = comptime (1,)\n", "comptime x = comptime (1)\n", opts)[0], "ct 1-tuple comptime")

    # Item 2: imm(...) and alias(...) free-fn calls accepted; alias (1,) rejected
    _ = _assert_3pass_safe("var r = imm(some_very_very_very_very_very_very_very_long_argument_expression_name)\n", opts, "r6_imm_80")
    _ = _assert_3pass_safe("var r = alias(some_very_very_very_very_very_very_very_long_argument_expression_name)\n", opts, "r6_alias_80")
    _ = _assert_3pass_safe("var r = imm(very_long_expression_name,)\n", opts_nomagic, "r6_imm_nmc")
    _ = _assert_3pass_safe("var r = alias(very_long_expression_name,)\n", opts_nomagic, "r6_alias_nmc")
    assert_false(verify_format_safety("alias (1,)\n", "alias (1)\n", opts)[0], "top alias (1,)")
    assert_false(verify_format_safety("def f():\n    alias (1,)\n", "def f():\n    alias (1)\n", opts)[0], "indented alias (1,)")
    assert_false(verify_format_safety("if True: alias (1,)\n", "if True: alias (1)\n", opts)[0], "colon alias (1,)")
    assert_false(verify_format_safety("x = 1; alias (1,)\n", "x = 1; alias (1)\n", opts)[0], "semi alias (1,)")

    # Item 3: 8-col tab stops everywhere matching lexer.mojo:scan_indent
    var sp_tab_cmt = "def f(c: Bool):\n    if c:\n        var x = 1\n\t# tab comment\n    var y = 2\n"
    var stc_out = _assert_3pass_safe(sp_tab_cmt, opts, "r6_sp4_if_sp8_tab_cmt_t4")
    assert_equal(stc_out, "def f(c: Bool):\n    if c:\n        var x = 1\n        # tab comment\n    var y = 2\n")
    _ = _assert_3pass_safe(sp_tab_cmt, opts_t2, "r6_sp4_if_sp8_tab_cmt_t2")
    _ = _assert_3pass_safe(sp_tab_cmt, opts_tabs, "r6_sp4_if_sp8_tab_cmt_tabs")
    assert_false(
        verify_format_safety(
            sp_tab_cmt,
            "def f(c: Bool):\n    if c:\n        var x = 1\n    # tab comment\n    var y = 2\n",
            opts,
        )[0],
        "ATK_tab_cmt_exit_if_BYPASS must be rejected",
    )
    assert_false(
        verify_format_safety(
            "def f(c: Bool):\n    if c:\n        var x = 1\n    # col 4\n    var y = 2\n",
            "def f(c: Bool):\n    if c:\n        var x = 1\n\t# col 4\n    var y = 2\n",
            opts,
        )[0],
        "ATK_tab_cmt_enter_if_BYPASS must be rejected",
    )
    # Mixed tab+space # fmt: skip must match 8-col stops (never move control flow out of if)
    var smn = "def f():\n    if True:  # fmt: skip\n        var a = 1\n        if False:\n            var b = 2\n\t    var c = 3\n"
    var smn_res = format_source(smn, opts)
    if smn_res.ok:
        assert_true(_find_substr(smn_res.text, "            var c = 3") >= 0, "skip_mixed_nested_if must keep var c at col 12")
    var sm8 = "def f():\n    if True:  # fmt: skip\n        var a = 1\n\tvar b = 2\n"
    var sm8_res = format_source(sm8, opts)
    if sm8_res.ok:
        assert_true(_find_substr(sm8_res.text, "        var b = 2") >= 0, "skip_mixed_sp4_sp8_vs_tab must keep var b at col 8")
    var smi = "def f():\n    if True:  # fmt: skip\n\tvar x = 1\n"
    var smi_res = format_source(smi, opts)
    if smi_res.ok:
        assert_true(_find_substr(smi_res.text, "        var x = 1") >= 0, "skip_mixed_sp4_tab8_if must keep var x at col 8")

    # Item 4: COLON stmt boundary restricted to delim_depth==0; anonymous decl_kw (a,): rejected
    assert_false(verify_format_safety("d = {k: alias X[T,]}\n", "d = {k: alias X[T]}\n", opts)[0], "dict alias X[T,]")
    assert_false(verify_format_safety("d = {k: comptime X[T,]}\n", "d = {k: comptime X[T]}\n", opts)[0], "dict comptime X[T,]")
    assert_false(verify_format_safety("def (a,):\n    pass\n", "def (a):\n    pass\n", opts)[0], "anon def (a,):")
    assert_false(verify_format_safety("if True: def (a,):\n    pass\n", "if True: def (a):\n    pass\n", opts)[0], "anon if def (a,):")
    assert_false(verify_format_safety("struct (a,):\n    pass\n", "struct (a):\n    pass\n", opts)[0], "anon struct (a,):")
    assert_false(verify_format_safety("trait (a,):\n    pass\n", "trait (a):\n    pass\n", opts)[0], "anon trait (a,):")
    assert_false(verify_format_safety("enum (a,):\n    pass\n", "enum (a):\n    pass\n", opts)[0], "anon enum (a,):")
    assert_false(verify_format_safety("union (a,):\n    pass\n", "union (a):\n    pass\n", opts)[0], "anon union (a,):")
    _ = _assert_3pass_safe("comptime ThreadStartFn = def(MutOpaquePointer[MutUnsafeUntrackedOrigin]) thin -> MutOpaquePointer[MutUnsafeUntrackedOrigin]\n", opts, "r6_fn_type_alias")
    _ = _assert_3pass_safe("var f: def(def(def(Int)))\n", opts_ll20, "r6_fn_type_nested_20")

    # Item 5: weird-indent comment block-depth matching + ret_if_weird_col2 + yield_if_col4
    assert_equal(
        _assert_3pass_safe("def f(c: Bool):\n    if c:\n        var x = 1\n  # col 2\n        var y = 2\n", opts, "r6_W_nested_if_col2"),
        "def f(c: Bool):\n    if c:\n        var x = 1\n        # col 2\n        var y = 2\n",
    )
    assert_equal(
        _assert_3pass_safe("def f(a: Bool, b: Bool):\n    if a:\n        if b:\n            var x = 1\n      # c6\n            var y = 2\n", opts, "r6_W_nested_if_if_col6"),
        "def f(a: Bool, b: Bool):\n    if a:\n        if b:\n            var x = 1\n            # c6\n            var y = 2\n",
    )
    assert_equal(
        _assert_3pass_safe("def f():\n    if True:\n        var x = 1\n# col 0\n  # col 2\n        var y = 2\n", opts, "r6_PW_fmt_c0_c2"),
        "def f():\n    if True:\n        var x = 1\n# col 0\n        # col 2\n        var y = 2\n",
    )
    _ = _assert_3pass_safe(
        'def f(c: Bool) -> String:\n    if c:\n        return\n            "a "\n  # col 2\n        "b"\n    return "c"\n',
        opts,
        "r6_S5_if_weird_col2",
    )
    _ = _assert_3pass_safe(
        'def f(c: Bool) -> String:\n    if c:\n        return\n  # col 2\n            "a "\n            "b"\n',
        opts,
        "r6_ret_if_weird_col2",
    )
    _ = _assert_3pass_safe(
        'def f(c: Bool) -> String:\n    if c:\n        yield\n    # col 4\n            "a "\n            "b"\n',
        opts,
        "r6_yield_if_col4",
    )
    assert_false(
        verify_format_safety(
            "def f():\n    if a:\n        if b:\n            x = 1\n      # c6\n            y = 2\n",
            "def f():\n    if a:\n        if b:\n            x = 1\n        # c6\n            y = 2\n",
            opts,
        )[0],
        "ATK_pw_move_col6_to_col8_in_3lvl must be rejected",
    )
    assert_false(
        verify_format_safety(
            "def f(x: Int):\n    match x:\n        case 1:\n            pass\n    # c4\n        case 2:\n            pass\n",
            "def f(x: Int):\n    match x:\n        case 1:\n            pass\n        # c4\n        case 2:\n            pass\n",
            opts,
        )[0],
        "match_c4_c8_dedent must be rejected",
    )

    # Item 6: pure-tab files with # fmt: off / # fmt: on expand only leading TOK_WS tabs
    var t1 = "def f():\n\t# fmt: off\n\tvar x=1+2\n\t# fmt: on\n\tvar y=3+4\n"
    assert_equal(
        _assert_3pass_safe(t1, opts, "r6_T_1lvl_off_t4"),
        "def f():\n    # fmt: off\n    var x=1+2\n    # fmt: on\n    var y = 3 + 4\n",
    )
    assert_equal(
        _assert_3pass_safe(t1, opts_t2, "r6_T_1lvl_off_t2"),
        "def f():\n  # fmt: off\n  var x=1+2\n  # fmt: on\n  var y = 3 + 4\n",
    )
    assert_equal(
        _assert_3pass_safe(t1, opts_t8, "r6_T_1lvl_off_t8"),
        "def f():\n        # fmt: off\n        var x=1+2\n        # fmt: on\n        var y = 3 + 4\n",
    )
    var t2 = "def f(a: Bool):\n\tif a:\n\t\t# fmt: off\n\t\tvar x=1+2\n\t\t# fmt: on\n\t\tvar y=3+4\n"
    assert_equal(
        _assert_3pass_safe(t2, opts, "r6_T_2lvl_off_t4"),
        "def f(a: Bool):\n    if a:\n        # fmt: off\n        var x=1+2\n        # fmt: on\n        var y = 3 + 4\n",
    )
    var t3 = "def f(a: Bool, items: List[Int]):\n\tif a:\n\t\t# fmt: off\n\t\tfor x in items:\n\t\t\tvar y=x+1\n\t\t# fmt: on\n\t\tvar w=3+4\n\tvar q=5+6\n"
    assert_equal(
        _assert_3pass_safe(t3, opts, "r6_T_3lvl_off_t4"),
        "def f(a: Bool, items: List[Int]):\n    if a:\n        # fmt: off\n        for x in items:\n            var y=x+1\n        # fmt: on\n        var w = 3 + 4\n    var q = 5 + 6\n",
    )
    var t_str = "def f():\n\t# fmt: off\n\tvar s=\"a\tb\"  # c\td\n\t# fmt: on\n\tvar y=1+2\n"
    assert_equal(
        _assert_3pass_safe(t_str, opts, "r6_T_off_internal_tab"),
        "def f():\n    # fmt: off\n    var s=\"a\tb\"  # c\td\n    # fmt: on\n    var y = 1 + 2\n",
    )

    # Item 7: insert_spaces=False, tab_size=4 dedented col 4 comment inside 8-space if
    _ = _assert_3pass_safe(
        "def f(c: Bool):\n        if c:\n    # col 4\n                var x = 1\n",
        opts_tabs4,
        "r6_tabs4_sp8_if_c4",
    )
    _ = _assert_3pass_safe(
        "def f():\n        if True:\n    # col 4\n                var x = 1\n",
        opts_tabs4,
        "r6_tabs4_first_cmt_col4",
    )

    # Item 8: _flush_fmt_off_into_decl preserves enclosing outer_indents
    assert_equal(
        _assert_3pass_safe("# fmt: off\ndef f(c: Bool):\n    if c:  # fmt: on\n# col 0\n        var x=1+2\n", opts, "r6_OFF_hdr_on_col0"),
        "# fmt: off\ndef f(c: Bool):\n    if c:  # fmt: on\n# col 0\n        var x = 1 + 2\n",
    )
    assert_equal(
        _assert_3pass_safe('# fmt: off\ndef f(c: Bool) -> String:\n    if c:  # fmt: on\n        return\n            "a "\n# col 0\n            "b"\n    return "c"\n', opts, "r6_OFF_hdr_on_s5_col0"),
        '# fmt: off\ndef f(c: Bool) -> String:\n    if c:  # fmt: on\n        return\n            "a "\n# col 0\n            "b"\n    return "c"\n',
    )

    # Item 9: wrapped lambda generic CALL_EXPR return types
    var lcall1 = _assert_3pass_safe("var f = lambda () -> A[B](): x\n", opts_ll20, "r6_lam_call_AB_20")
    assert_true(_find_substr(lcall1, "B,") < 0)
    var lcall2 = _assert_3pass_safe("var f = lambda () -> A[1, 2](3): x\n", opts_ll20, "r6_lam_call_123_20")
    assert_true(_find_substr(lcall2, "2,\n]") < 0)
    var lcall3 = _assert_3pass_safe("var f = lambda () -> A[1, 2][3, 4](5, 6): x\n", opts_ll15, "r6_lam_call_123456_15")
    assert_true(_find_substr(lcall3, "2,\n]") < 0)

    # Item 10: parenthesized lambda return types
    var lp80_src = "def f():\n    var g = lambda () -> (VeryLongReturnTypeNameForLambdaTestThatExceedsEightyColumnsEasily): VeryLongReturnTypeNameForLambdaTestThatExceedsEightyColumnsEasily()\n    _ = g\n"
    var lp80_out = _assert_3pass_safe(lp80_src, opts, "r6_lam_paren_80")
    assert_true(_find_substr(lp80_out, "-> (") >= 0)
    assert_true(_find_substr(lp80_out, "Easily,") < 0)
    var lp80_nmc = _assert_3pass_safe(lp80_src, opts_nomagic, "r6_lam_paren_80_nmc")
    assert_true(_find_substr(lp80_nmc, "-> (") >= 0)
    assert_true(_find_substr(lp80_nmc, "Easily,") < 0)
    var lp20_out = _assert_3pass_safe("def f():\n    var g = lambda () -> (Int): 1\n", opts_ll20, "r6_lam_paren_int_20")
    assert_true(_find_substr(lp20_out, "-> (") >= 0)
    assert_true(_find_substr(lp20_out, "Int,") < 0)
    var lpsub_out = _assert_3pass_safe("def f():\n    var g = lambda () -> (A[B])[C]: x\n", opts_ll20, "r6_lam_paren_sub_20")
    assert_true(_find_substr(lpsub_out, "-> (") >= 0)
    assert_true(_find_substr(lpsub_out, "A[B],") < 0)

    # Item 11: deep fn_type / ref_type / slice chains (full ulimit -s 2048 verified in probe)
    var fnt = "var f: "
    var rft = "var x: "
    var slc = "x = "
    var slc_end = ""
    for _ in range(150):
        fnt += "def() -> "
        rft += "ref[o] "
        slc += "a["
        slc_end += ":2]"
    fnt += "Int\n"
    rft += "Int\n"
    slc += "1" + slc_end + "\n"
    _ = _assert_3pass_safe(fnt, opts, "r6_fn_type_150")
    _ = _assert_3pass_safe(rft, opts, "r6_ref_type_150")
    _ = _assert_3pass_safe(slc, opts, "r6_slice_150")


def test_m2_r7_regressions() raises:
    var opts = FormatOptions()
    var opts_t2 = FormatOptions(tab_size=2)
    var opts_t8 = FormatOptions(tab_size=8)
    var opts_tabs4 = FormatOptions(tab_size=4, insert_spaces=False)

    # Item 1: _emit_comment_segment preserves outer_indents & dedents in TRIVIA_GROUP
    assert_equal(
        _assert_3pass_safe("# fmt: off\ndef f(c: Bool):\n    if c:\n        var a=1+2\n        # fmt: on\n# col 0\n        var b=3+4\n", opts, "r7_off_blk_same_tg_col0"),
        "# fmt: off\ndef f(c: Bool):\n    if c:\n        var a=1+2\n        # fmt: on\n# col 0\n        var b = 3 + 4\n",
    )
    assert_equal(
        _assert_3pass_safe("# fmt: off\ndef f(a: Bool, b: Bool):\n    if a:\n        if b:\n            var x=1+2\n            # fmt: on\n\n    # col 4\n            var y=3+4\n", opts, "r7_off_blk_2lvl_c4"),
        "# fmt: off\ndef f(a: Bool, b: Bool):\n    if a:\n        if b:\n            var x=1+2\n            # fmt: on\n\n    # col 4\n            var y = 3 + 4\n",
    )
    assert_equal(
        _assert_3pass_safe("# fmt: off\ndef f(a: Bool, b: Bool):\n    if a:  # fmt: on\n# col 0\n        var x=1+2\n        if b:\n            # fmt: off\n            var y=3+4\n            # fmt: on\n    # col 4\n            var z=5+6\n", opts, "r7_off_reopen"),
        "# fmt: off\ndef f(a: Bool, b: Bool):\n    if a:  # fmt: on\n# col 0\n        var x = 1 + 2\n        if b:\n            # fmt: off\n            var y=3+4\n            # fmt: on\n    # col 4\n            var z = 5 + 6\n",
    )
    assert_equal(
        _assert_3pass_safe("def f(c: Bool):\n    if c:\n        # fmt: off\n        var a=1+2\n        # fmt: on\n# col 0\n        var b=3+4\n", opts, "r7_nf"),
        "def f(c: Bool):\n    if c:\n        # fmt: off\n        var a=1+2\n        # fmt: on\n# col 0\n        var b = 3 + 4\n",
    )
    assert_equal(
        _assert_3pass_safe("def f():\n    # fmt: off\n    if True:\n        # fmt: on\n# col 0\n        var x = 1\n    var y = 2\n", opts, "r7_flush_off_on_blk_col0"),
        "def f():\n    # fmt: off\n    if True:\n        # fmt: on\n# col 0\n        var x = 1\n    var y = 2\n",
    )
    assert_equal(
        _assert_3pass_safe("# fmt: off\ndef f(c: Bool):\n    if c:\n        var x = 1\n        # fmt: on\n\n# col 0\n        var y=1+2\n", opts, "r7_OFF_hdr_on_trivia_blank_col0"),
        "# fmt: off\ndef f(c: Bool):\n    if c:\n        var x = 1\n        # fmt: on\n\n# col 0\n        var y = 1 + 2\n",
    )
    assert_equal(
        _assert_3pass_safe("def f(c: Bool):\n    if c:\n# col 0\n        # fmt: off\n        var a=1+2\n        # fmt: on\n        var x=3+4\n", opts, "r7_B_c0_before_off"),
        "def f(c: Bool):\n    if c:\n# col 0\n        # fmt: off\n        var a=1+2\n        # fmt: on\n        var x = 3 + 4\n",
    )
    assert_equal(
        _assert_3pass_safe("def f(c: Bool):\n    if c:\n        var a=1+2  # fmt: off\n        # fmt: on\n# col 0\n        var x=3+4\n", opts, "r7_B_off_after_stmt"),
        "def f(c: Bool):\n    if c:\n        var a=1+2  # fmt: off\n        # fmt: on\n# col 0\n        var x = 3 + 4\n",
    )

    # Item 2: CST-based file-wide mixed leading indent detection
    assert_equal(
        _assert_3pass_safe('def f():\n\tif True:\n\t\t# fmt: off\n\t\tvar s = """\n    hello\n"""\n\t\t# fmt: on\n\t\tvar y=1+2\n', opts, "r7_t_ml_str_off"),
        'def f():\n    if True:\n        # fmt: off\n        var s = """\n    hello\n"""\n        # fmt: on\n        var y = 1 + 2\n',
    )
    assert_equal(
        _assert_3pass_safe('def f():\n\tif True:\n\t\tvar s = """\n    hello\n"""  # fmt: skip\n\t\tvar y=1+2\n', opts, "r7_t_ml_str_skip"),
        'def f():\n    if True:\n        var s = """\n    hello\n"""  # fmt: skip\n        var y = 1 + 2\n',
    )
    var adv_tab = "def f(c: Bool):\n    if c:\n        var x = 1\n\t# fmt: off\n\t# tab col8 inside if\n\t# fmt: on\n        var y = 2\n"
    assert_equal(
        _assert_3pass_safe(adv_tab, opts, "r7_ADV_tab_off_t4"),
        "def f(c: Bool):\n    if c:\n        var x = 1\n        # fmt: off\n        # tab col8 inside if\n        # fmt: on\n        var y = 2\n",
    )
    assert_equal(
        _assert_3pass_safe(adv_tab, opts_tabs4, "r7_ADV_tab_off_tabs4"),
        "def f(c: Bool):\n\tif c:\n\t\tvar x = 1\n\t\t# fmt: off\n\t\t# tab col8 inside if\n\t\t# fmt: on\n\t\tvar y = 2\n",
    )
    # Under tab_size=2/8 on a 4-space file with 8-col tab `# fmt: off`, fail closed via safety.
    var adv_t2 = format_source(adv_tab, opts_t2)
    assert_true(not adv_t2.ok and adv_t2.error_kind == FMT_ERR_SAFETY)
    var adv_t8 = format_source(adv_tab, opts_t8)
    assert_true(not adv_t8.ok and adv_t8.error_kind == FMT_ERR_SAFETY)
    assert_equal(
        _assert_3pass_safe("def f(a: Bool, b: Bool):\n    if a:\n        if b:\n            var x = 1\n\t\t# fmt: off\n\t\t# two tabs col16\n\t\t# fmt: on\n            var y = 2\n", opts, "r7_B_tab2_3lvl_t4"),
        "def f(a: Bool, b: Bool):\n    if a:\n        if b:\n            var x = 1\n                # fmt: off\n                # two tabs col16\n                # fmt: on\n            var y = 2\n",
    )
    assert_equal(
        _assert_3pass_safe("def f(c: Bool):\n  if c:\n    var x = 1\n\t# fmt: off\n\t# tab col8\n\t# fmt: on\n    var y = 2\n", opts_t2, "r7_B_tab_sp2_t2"),
        "def f(c: Bool):\n  if c:\n    var x = 1\n        # fmt: off\n        # tab col8\n        # fmt: on\n    var y = 2\n",
    )

    # Item 3: insert_spaces=False normalizes space-indented fmt: off / skip consistently
    assert_equal(
        _assert_3pass_safe("# fmt: off\ndef f(c: Bool):\n    if c:  # fmt: on\n# col 0\n        var x=1+2\n", opts_tabs4, "r7_OFF_hdr_on_col0_tabs4"),
        "# fmt: off\ndef f(c: Bool):\n\tif c:  # fmt: on\n# col 0\n\t\tvar x = 1 + 2\n",
    )
    assert_equal(
        _assert_3pass_safe("def f(c: Bool):\n    if c:\n        var x=1+2  # fmt: skip\n        var y=3+4\n", opts_tabs4, "r7_OFF_skip_sp_tabs4"),
        "def f(c: Bool):\n\tif c:\n\t\tvar x=1+2  # fmt: skip\n\t\tvar y = 3 + 4\n",
    )

    # Item 4: format_range under insert_spaces=False keeps dedented col 4 comment & space style
    var rng_src = "def f(c: Bool):\n        if c:\n    # col 4\n                var x = 1\n"
    var c_pos = _find_substr(rng_src, "    # col 4")
    var rng_tree = parse_source(rng_src, PARSE_STRUCTURED)
    var rr1 = format_range(rng_src, rng_tree, c_pos, c_pos + 11, opts_tabs4, CancelToken())
    assert_true(rr1.ok)
    assert_equal(rr1.text, rng_src)
    var rr2 = format_range(rng_src, rng_tree, c_pos, rng_src.byte_length(), opts_tabs4, CancelToken())
    assert_true(rr2.ok)
    assert_equal(rr2.text, rng_src)
    var rr3 = format_range(rng_src, rng_tree, c_pos + 4, c_pos + 11, opts_tabs4, CancelToken())
    assert_true(rr3.ok)
    assert_equal(rr3.text, rng_src)

    # Item 5: bare-return continuation comments stay aligned when preceded by dedented comment
    assert_equal(
        _assert_3pass_safe('def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                "a "\n      # col 6\n              # col 14\n                "b"\n    return "c"\n', opts, "r7_bare_ret_c6_c14"),
        'def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                "a "\n            # col 6\n                # col 14\n                "b"\n    return "c"\n',
    )
    assert_equal(
        _assert_3pass_safe('def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                "a "\n            # col 12\n              # col 14\n                "b"\n    return "c"\n', opts, "r7_bare_ret_c12_c14"),
        'def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                "a "\n            # col 12\n                # col 14\n                "b"\n    return "c"\n',
    )
    assert_equal(
        _assert_3pass_safe('def f(c: Bool) -> String:\n    if c:\n        return\n            "a "\n  # col 2\n          # col 10\n            "b"\n    return "c"\n', opts, "r7_bare_ret_c2_c10_if"),
        'def f(c: Bool) -> String:\n    if c:\n        return\n            "a "\n        # col 2\n            # col 10\n            "b"\n    return "c"\n',
    )
    assert_equal(
        _assert_3pass_safe('def f(c: Bool) -> String:\n    if c:\n        return\n            "a "\n    # col 4\n          # col 10\n            "b"\n    return "c"\n', opts, "r7_bare_ret_c4_c10_if"),
        'def f(c: Bool) -> String:\n    if c:\n        return\n            "a "\n    # col 4\n            # col 10\n            "b"\n    return "c"\n',
    )
    assert_equal(
        _assert_3pass_safe('def f() -> String:\n    return\n        "a "\n  # col 2\n      # col 6\n        "b"\n', opts, "r7_bare_ret_c2_c10_top"),
        'def f() -> String:\n    return\n        "a "\n    # col 2\n        # col 6\n        "b"\n',
    )
    assert_true(
        not verify_format_safety(
            "def f():\n    if a:\n        if b:\n            x = 1\n      # c6\n            y = 2\n",
            "def f():\n    if a:\n        if b:\n            x = 1\n        # c6\n            y = 2\n",
            opts,
        )[0]
    )
    assert_true(
        not verify_format_safety(
            'def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                "a "\n            # col 12\n              # col 14\n                "b"\n    return "c"\n',
            'def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                "a "\n            # col 12\n            # col 14\n                "b"\n    return "c"\n',
            opts,
        )[0]
    )
    assert_true(
        not verify_format_safety(
            'def f(c: Bool) -> String:\n    if c:\n        return\n            "a "\n  # col 2\n          # col 10\n            "b"\n    return "c"\n',
            'def f(c: Bool) -> String:\n    if c:\n        return\n            "a "\n    # col 2\n        # col 10\n            "b"\n    return "c"\n',
            opts,
        )[0]
    )

    # Item 6: iterative lowering for comprehensions, walrus, patterns & commented slices
    var lc = "x = "
    var lc_end = ""
    var dc = "x = "
    var dc_end = ""
    var wl = "x = "
    var wl_end = ""
    var ap = "def f(x: Int):\n    match x:\n        case "
    var ap_end = ""
    var sc = "x = "
    var sc_end = ""
    for _ in range(100):
        lc += "[a for a in "
        lc_end += "]"
        dc += "{k: v for k, v in "
        dc_end += "}"
        wl += "(a := "
        wl_end += ")"
        ap += "("
        ap_end += " as a)"
        sc += "a["
        sc_end += " # c\n:2]"
    _ = _assert_3pass_safe(lc + "xs" + lc_end + "\n", opts, "r7_list_comp_100")
    _ = _assert_3pass_safe(dc + "xs" + dc_end + "\n", opts, "r7_dict_comp_100")
    _ = _assert_3pass_safe(wl + "1" + wl_end + "\n", opts, "r7_walrus_100")
    _ = _assert_3pass_safe(ap + "1" + ap_end + ":\n            pass\n", opts, "r7_as_pattern_100")
    _ = _assert_3pass_safe(sc + "1" + sc_end + "\n", opts, "r7_slice_cmt_100")


def test_m2_r8_regressions() raises:
    var t4 = FormatOptions()
    var tabs2 = FormatOptions(tab_size=2, insert_spaces=False)
    var tabs4 = FormatOptions(tab_size=4, insert_spaces=False)
    var tabs8 = FormatOptions(tab_size=8, insert_spaces=False)

    # Item 1: `_flush_fmt_off_into_decl` arity fix (`allow_leading_nl_dedent=True, file_has_mixed`) + blank lines
    var l5360_1 = "# fmt: off\ndef f(c: Bool):\n    if c:  # fmt: on\n        var x = 1\n\t# fmt: off\n\t# tab col8 inside if\n\t# fmt: on\n        var y = 2\n"
    _ = _assert_3pass_safe(l5360_1, t4, "r8_L5360_hdr_on_tab_off_t4")
    _ = _assert_3pass_safe(l5360_1, tabs4, "r8_L5360_hdr_on_tab_off_tabs4")
    var l5360_2 = "# fmt: off\ndef f(a: Bool, b: Bool):\n    if a:\n        if b:  # fmt: on\n            var x = 1\n\t\t# fmt: off\n\t\t# two tabs col16\n\t\t# fmt: on\n            var y = 2\n"
    _ = _assert_3pass_safe(l5360_2, t4, "r8_L5360_hdr_on_nested_tab_t4")
    _ = _assert_3pass_safe(l5360_2, tabs4, "r8_L5360_hdr_on_nested_tab_tabs4")
    _ = _assert_3pass_safe("# fmt: off\ndef f(a: Bool, b: Bool):\n    if a:\n        if b:  # fmt: on\n    # col 4\n            var x = 1\n", tabs4, "r8_L5360_hdr_on_sp_c4_tabs4")
    _ = _assert_3pass_safe("# fmt: off\ndef f(a: Bool, b: Bool):\n\tif a:\n\t\tif b:  # fmt: on\n\t# col 8\n\t\t\tvar x = 1\n", t4, "r8_L5360_hdr_on_tab_c8_t4")
    var reopen = "# fmt: off\ndef f(c: Bool):\n    if c:\n        # fmt: on\n\n        # fmt: off\n        var x = 1\n        # fmt: on\n        var y = 2\n"
    assert_equal(_assert_3pass_safe(reopen, t4, "r8_reopen_blank_in_tg"), reopen)
    var hdr_b0 = "# fmt: off\ndef f(c: Bool):\n    if c:  # fmt: on\n\n# col 0\n        var x = 1\n"
    assert_equal(_assert_3pass_safe(hdr_b0, t4, "r8_hdr_on_blank_col0"), hdr_b0)
    var hdr_b4 = "# fmt: off\ndef f(a: Bool, b: Bool):\n    if a:\n        if b:  # fmt: on\n\n    # col 4\n\n            var x = 1\n"
    assert_equal(_assert_3pass_safe(hdr_b4, t4, "r8_hdr_on_blank_c4_nested"), hdr_b4)

    # Item 2: sound, non-oscillating `insert_spaces=False` verbatim handling
    var hdr_on = "# fmt: off\ndef f(c: Bool):\n    if c:  # fmt: on\n# col 0\n        var x=1+2\n"
    assert_equal(_assert_3pass_safe(hdr_on, tabs4, "r8_hdr_on_tabs4"), "# fmt: off\ndef f(c: Bool):\n\tif c:  # fmt: on\n# col 0\n\t\tvar x = 1 + 2\n")
    assert_equal(_assert_3pass_safe(hdr_on, tabs8, "r8_hdr_on_tabs8"), "# fmt: off\ndef f(c: Bool):\n    if c:  # fmt: on\n# col 0\n        var x = 1 + 2\n")
    assert_equal(_assert_3pass_safe(hdr_on, tabs2, "r8_hdr_on_tabs2"), "# fmt: off\ndef f(c: Bool):\n    if c:  # fmt: on\n# col 0\n        var x = 1 + 2\n")
    assert_equal(
        _assert_3pass_safe("def f():\n    var x = [  # fmt: off\n        1,  2,\n        # fmt: on\n        3, 4,\n    ]\n", tabs4, "r8_inline_list_off_tabs4"),
        "def f():\n\tvar x = [  # fmt: off\n\t\t1,  2,\n\t\t# fmt: on\n\t\t3, 4,\n\t]\n",
    )
    var list_mid = "def f():\n    var x = [\n        1,  2,\n        # fmt: off\n        3,   4,\n        # fmt: on\n        5,  6,\n    ]\n    _ = x\n"
    _ = _assert_3pass_safe(list_mid, tabs4, "r8_list_mid_off_tabs4")
    _ = _assert_3pass_safe(list_mid, tabs8, "r8_list_mid_off_tabs8")
    var nlist_unbal = "def f():\n    var x = [\n        [\n            # fmt: off\n            1,  2,\n        ],\n        [3,   4],\n    ]\n    var y=5+6\n"
    _ = _assert_3pass_safe(nlist_unbal, tabs4, "r8_nlist_unbal_tabs4")
    _ = _assert_3pass_safe(nlist_unbal, tabs8, "r8_nlist_unbal_tabs8")
    var arr_2sp = "def f():\n    # fmt: off\n    var x = [\n      1,\n      2,\n    ]\n    # fmt: on\n"
    assert_equal(_assert_3pass_safe(arr_2sp, tabs4, "r8_arr_2sp_off_tabs4"), arr_2sp)
    var cmt_2sp = "def f():\n    # fmt: off\n  # banner at col 2\n    var x = 1\n    # fmt: on\n"
    assert_equal(_assert_3pass_safe(cmt_2sp, tabs4, "r8_cmt_2sp_off_tabs4"), cmt_2sp)
    var col6_off = "def f(c: Bool):\n    if c:\n        # fmt: off\n      # col 6\n        var x=1+2\n        # fmt: on\n        var y=3+4\n"
    assert_equal(_assert_3pass_safe(col6_off, tabs4, "r8_col6_fmt_off_tabs4"), "def f(c: Bool):\n    if c:\n        # fmt: off\n      # col 6\n        var x=1+2\n        # fmt: on\n        var y = 3 + 4\n")
    var adv_tab = "def f(c: Bool):\n    if c:\n        var x = 1\n\t# fmt: off\n\t# tab col8 inside if\n\t# fmt: on\n        var y = 2\n"
    _ = _assert_3pass_safe(adv_tab, tabs2, "r8_adv_tab_tabs2")
    _ = _assert_3pass_safe(adv_tab, tabs4, "r8_adv_tab_tabs4")
    _ = _assert_3pass_safe(adv_tab, tabs8, "r8_adv_tab_tabs8")

    # Item 3: `_has_mixed_leading_indent_node` ignores `delim_depth > 0` and space comments in tab files
    var g1_tab_tg = "def f(a: Bool, b: Bool):\n\tif a:\n\t\tif b:\n\t\t\t# fmt: off\n\t\t\tvar x=1+2\n\t\t\t# fmt: on\n    # sp col 4\n\t# tab col 8\n\t\t\tvar y=3+4\n"
    _ = _assert_3pass_safe(g1_tab_tg, t4, "r8_G1_tab_tg_sp4_t4")
    _ = _assert_3pass_safe(g1_tab_tg, tabs4, "r8_G1_tab_tg_sp4_tabs4")
    var tab_list = "def f(c: Bool):\n\tif c:\n\t\t# fmt: off\n\t\tvar y = [\n\t\t    1,\n\t\t    2,\n\t\t]\n\t\t# fmt: on\n"
    _ = _assert_3pass_safe(tab_list, t4, "r8_tab_list_sp_off_t4")
    _ = _assert_3pass_safe(tab_list, tabs4, "r8_tab_list_sp_off_tabs4")
    _ = _assert_3pass_safe(tab_list, tabs2, "r8_tab_list_sp_off_tabs2")
    var tab_paren = "def f(c: Bool):\n\tif c:\n\t\tvar y = (\n\t\t    # sp comment\n\t\t    1 + 2\n\t\t)\n\t\t# fmt: off\n\t\tvar x=1+2\n\t\t# fmt: on\n\t\t_ = y\n"
    _ = _assert_3pass_safe(tab_paren, t4, "r8_tab_paren_sp_cmt_t4")
    _ = _assert_3pass_safe(tab_paren, tabs4, "r8_tab_paren_sp_cmt_tabs4")

    # Item 4: iterative `_FK_DELIM_DIR_LIST` lowering for nested directive dicts/lists/tuples
    var dn = "x = "
    var dn_end = ""
    for _ in range(100):
        dn += "{k: # fmt: off\n"
        dn_end += "\n# fmt: on\n}"
    _ = _assert_3pass_safe(dn + "1" + dn_end + "\n", t4, "r8_dict_fmt_off_nest_100")

    # Item 5: bare-`return` decreasing/zigzag continuations & comments after final string
    assert_equal(
        _assert_3pass_safe('def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                "a "\n      # col 6\n              # col 14\n              "b"\n    return "c"\n', t4, "r8_F_c6_c14_b14"),
        'def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                    "a "\n            # col 6\n            # col 14\n                "b"\n    return "c"\n',
    )
    assert_equal(
        _assert_3pass_safe('def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                    "a "\n               # col 15\n              "b"\n    return "c"\n', t4, "r8_dec_20_15_14"),
        'def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                    "a "\n            # col 15\n                "b"\n    return "c"\n',
    )
    assert_equal(
        _assert_3pass_safe('def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                    "a "\n              # col 14\n                "b"\n    return "c"\n', t4, "r8_dec_20_14_16"),
        'def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                    "a "\n            # col 14\n                "b"\n    return "c"\n',
    )
    _ = _assert_3pass_safe('def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                    "a "\n            # col 12\n              # col 14\n                "b"\n    return "c"\n', t4, "r8_dec_20_12_14_16")
    _ = _assert_3pass_safe('def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                    "a "\n             # col 13\n                "b"\n    return "c"\n', t4, "r8_dec_20_13_16")
    _ = _assert_3pass_safe('def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                "a "\n            # col 12\n              # col 14\n                    "b "\n              # col 14b\n                "c"\n    return "d"\n', t4, "r8_3str_zigzag")
    _ = _assert_3pass_safe('def f() -> String:\n    return\n        "a "\n\n# col 0\n\n      # col 6\n        "b"  # tail\n      # col 6 eof\n', t4, "r8_top_blanks_tail_eof")
    assert_equal(
        _assert_3pass_safe('def f() -> String:\n    return\n        "a "\n        "b"\n      # col 6\n    var x = 1\n    _ = x\n    return "c"\n', t4, "r8_br_c6_before_var_x"),
        'def f() -> String:\n    return\n        "a "\n        "b"\n    # col 6\n    var x = 1\n    _ = x\n    return "c"\n',
    )
    assert_equal(
        _assert_3pass_safe('def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                "a "\n                "b"\n              # col 14\n            var x = 1\n            _ = x\n    return "c"\n', t4, "r8_br_3lvl_c14_before_var_x"),
        'def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                "a "\n                "b"\n            # col 14\n            var x = 1\n            _ = x\n    return "c"\n',
    )

    # Item 6: `format_range` preserves uniform 8-space indent width so `# col 8` does not shift to col 12
    var sp8 = "def f(c: Bool):\n        if c:\n    # col 4\n        # col 8\n                var x=1+2\n"
    var sp8_exp = "def f(c: Bool):\n        if c:\n    # col 4\n        # col 8\n                var x = 1 + 2\n"
    var sp8_pos = _find_substr(sp8, "    # col 4")
    var sp8_tree = parse_source(sp8, PARSE_STRUCTURED)
    var r_tabs4 = format_range(sp8, sp8_tree, sp8_pos, sp8.byte_length(), tabs4, CancelToken())
    assert_true(r_tabs4.ok)
    assert_equal(r_tabs4.text, sp8_exp)
    var r_t4 = format_range(sp8, sp8_tree, sp8_pos, sp8.byte_length(), t4, CancelToken())
    assert_true(r_t4.ok)
    assert_equal(r_t4.text, sp8_exp)
    var r_tabs8 = format_range(sp8, sp8_tree, sp8_pos, sp8.byte_length(), tabs8, CancelToken())
    assert_true(r_tabs8.ok)
    assert_equal(r_tabs8.text, sp8_exp)


def test_m2_r9_regressions() raises:
    var t4 = FormatOptions(line_length=80, tab_size=4, insert_spaces=True)
    var t2 = FormatOptions(line_length=80, tab_size=2, insert_spaces=True)
    var tabs4 = FormatOptions(line_length=80, tab_size=4, insert_spaces=False)
    var tabs2 = FormatOptions(line_length=80, tab_size=2, insert_spaces=False)
    var tabs8 = FormatOptions(line_length=80, tab_size=8, insert_spaces=False)

    # Item 1: `TOK_CONTINUATION` (`\\\n`) resets line-start state in verbatim WS helpers
    assert_equal(
        _assert_3pass_safe(
            "def f():\n    var x = 1 + \\\n      2  # fmt: skip\n    var y=3+4\n    _ = x + y\n",
            tabs4,
            "r9_E2_skip_6sp_bs_tabs4",
        ),
        "def f():\n    var x = 1 + \\\n      2  # fmt: skip\n    var y = 3 + 4\n    _ = x + y\n",
    )
    assert_equal(
        _assert_3pass_safe(
            "def f():\n    # fmt: off\n    var x = 1 + \\\n      2\n    # fmt: on\n    var y=3+4\n    _ = x + y\n",
            tabs4,
            "r9_cont_sp_off_6_tabs4",
        ),
        "def f():\n    # fmt: off\n    var x = 1 + \\\n      2\n    # fmt: on\n    var y = 3 + 4\n    _ = x + y\n",
    )
    assert_equal(
        _assert_3pass_safe(
            "def f():\n\t# fmt: off\n\tvar x = 1 + \\\n\t\t2\n\t# fmt: on\n\tvar y=3+4\n\t_ = x + y\n",
            t4,
            "r9_cont_tab_off_t4",
        ),
        "def f():\n    # fmt: off\n    var x = 1 + \\\n        2\n    # fmt: on\n    var y = 3 + 4\n    _ = x + y\n",
    )
    assert_equal(
        _assert_3pass_safe(
            "def f():\n\tvar x = 1 + \\\n\t\t2  # fmt: skip\n\tvar y=3+4\n\t_ = x + y\n",
            t4,
            "r9_cont_tab_skip_t4",
        ),
        "def f():\n    var x = 1 + \\\n        2  # fmt: skip\n    var y = 3 + 4\n    _ = x + y\n",
    )
    assert_equal(
        _assert_3pass_safe(
            "def f():\n    var x = [\n        # fmt: off\n        1 + \\\n\t\t2,\n        # fmt: on\n        3,\n    ]\n    _ = x\n",
            t4,
            "r9_cont_in_delim_tab_t4",
        ),
        "def f():\n    var x = [\n        # fmt: off\n        1 + \\\n        2,\n        # fmt: on\n        3,\n    ]\n    _ = x\n",
    )

    # Item 2: header-reopened `# fmt: off` does not double-emit a leading blank line
    assert_equal(
        _assert_3pass_safe(
            "# fmt: off\ndef f(  # fmt: on\n    a: Int,\n):  # fmt: off\n\n    var x=1+2\n# fmt: on\n    var y=3+4\n",
            t4,
            "r9_hdr_reopen_def_blank",
        ),
        "# fmt: off\ndef f(  # fmt: on\n    a: Int,\n):  # fmt: off\n\n    var x=1+2\n# fmt: on\n    var y = 3 + 4\n",
    )
    assert_equal(
        _assert_3pass_safe(
            "# fmt: off\ndef f(c: Bool):\n    if (  # fmt: on\n        c\n    ):  # fmt: off\n\n        var x=1+2\n# fmt: on\n        var y=3+4\n",
            t4,
            "r9_hdr_reopen_if_blank",
        ),
        "# fmt: off\ndef f(c: Bool):\n    if (  # fmt: on\n        c\n    ):  # fmt: off\n\n        var x=1+2\n# fmt: on\n        var y = 3 + 4\n",
    )

    # Item 3: `_build_delim_dir_state` emits pure tabs instead of `\t    ` alongside `\t\t`
    var dl_ts = "def f():\n\tvar xs = [\n\t    # fmt: off\n\t    1,  2,\n\t    # fmt: on\n\t    3,  4,\n\t]\n\t_ = xs\n"
    assert_equal(
        _assert_3pass_safe(dl_ts, tabs4, "r9_dl_tab_sp_in_list_tabs4"),
        "def f():\n\tvar xs = [\n\t\t# fmt: off\n\t\t1,  2,\n\t\t# fmt: on\n\t\t3, 4,\n\t]\n\t_ = xs\n",
    )
    assert_equal(
        _assert_3pass_safe(dl_ts, tabs2, "r9_dl_tab_sp_in_list_tabs2"),
        "def f():\n\tvar xs = [\n\t\t\t# fmt: off\n\t\t\t1,  2,\n\t\t\t# fmt: on\n\t\t3, 4,\n\t]\n\t_ = xs\n",
    )
    assert_equal(
        _assert_3pass_safe(dl_ts, tabs8, "r9_dl_tab_sp_in_list_tabs8"),
        "def f():\n\tvar xs = [\n\t\t# fmt: off\n\t\t1,  2,\n\t\t# fmt: on\n\t\t3, 4,\n\t]\n\t_ = xs\n",
    )
    var dl_ts2 = "def f():\n\tvar xs = [\n\t  # fmt: off\n\t  1,  2,\n\t  # fmt: on\n\t  3,  4,\n\t]\n\t_ = xs\n"
    assert_equal(
        _assert_3pass_safe(dl_ts2, tabs4, "r9_dl_tab_sp2_in_list_tabs4"),
        "def f():\n\tvar xs = [\n\t\t# fmt: off\n\t\t1,  2,\n\t\t# fmt: on\n\t\t3, 4,\n\t]\n\t_ = xs\n",
    )

    # Item 4: `_str_cont_comment_indents` uses sorted ranks and strict `<` matching `safety.mojo`
    _ = _assert_3pass_safe(
        'def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n                "a "\n                    "b "\n                # col 16\n                    "c"\n    return "x"\n',
        t4,
        "r9_HYP2_c16_eq_stack0_before_20",
    )
    _ = _assert_3pass_safe(
        'def f() -> String:\n    return\n        "a "\n            "b "\n        # col 8\n            "c"\n',
        t4,
        "r9_HYP2_c8_top_before_12",
    )
    assert_equal(
        _assert_3pass_safe(
            'def f() -> String:\n    return\n            "a "\n                "b "\n              # c_14\n        "c"\n',
            t4,
            "r9_min_zz_min2",
        ),
        'def f() -> String:\n    return\n            "a "\n                "b "\n            # c_14\n        "c"\n',
    )
    assert_equal(
        _assert_3pass_safe(
            'def f() -> String:\n    return\n        "a "\n            "b "\n          # c_10\n      "c "\n          "d"\n',
            t4,
            "r9_min_zz_min",
        ),
        'def f() -> String:\n    return\n            "a "\n                    "b "\n            # c_10\n        "c "\n                "d"\n',
    )
    assert_equal(
        _assert_3pass_safe(
            'def f(a: Bool) -> String:\n    if a:\n        return\n                    "a "\n            # col 12\n              "b "\n                # col 16\n                      "c "\n              # col 14\n                "d "\n                  # col 18\n            "e"\n    return "x"\n',
            t4,
            "r9_adv_ret_4lvl_zz",
        ),
        'def f(a: Bool) -> String:\n    if a:\n        return\n                        "a "\n        # col 12\n                "b "\n                # col 16\n                            "c "\n                # col 14\n                    "d "\n                    # col 18\n            "e"\n    return "x"\n',
    )
    assert_equal(
        _assert_3pass_safe(
            'def f() -> String:\n    return\n                "a "\n          "b "\n            # col 12\n                  "c "\n          # col 10\n            "d "\n              # col 14\n        "e"\n',
            t4,
            "r9_zz_min_drift",
        ),
        'def f() -> String:\n    return\n                    "a "\n            "b "\n            # col 12\n                        "c "\n            # col 10\n                "d "\n                # col 14\n        "e"\n',
    )
    assert_equal(
        _assert_3pass_safe(
            'def f() -> String:\n    return\n            "a "\n              # col 14\n        "b"\n',
            t4,
            "r9_simple_12_cmt14_8",
        ),
        'def f() -> String:\n    return\n            "a "\n            # col 14\n        "b"\n',
    )
    assert_equal(
        _assert_3pass_safe(
            'def f() -> String:\n    return\n        "a "\n            "b "\n                "c "\n                    "d "\n                 # col 17\n            "e"\n',
            t4,
            "r9_adv_ret_rank4_cmt17",
        ),
        'def f() -> String:\n    return\n        "a "\n            "b "\n                "c "\n                    "d "\n                # col 17\n            "e"\n',
    )
    var zz_odd = 'def f() -> String:\n    return\n       "a "\n             "b "\n        # c8\n     "c "\n          # c10\n           "d "\n      # c6\n         "e"\n'
    _ = _assert_3pass_safe(zz_odd, t4, "r9_zz_odd_cols_t4")
    _ = _assert_3pass_safe(zz_odd, t2, "r9_zz_odd_cols_t2")
    _ = _assert_3pass_safe(zz_odd, tabs4, "r9_zz_odd_cols_tabs4")

    # Item 5: `_bare_return_comment_dedent` accounts for `extra_cont_indents`
    _ = _assert_3pass_safe(
        'def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n            # col 12\n                    "a "\n                "b"\n    return "x"\n',
        t4,
        "r9_HYP1_c12_before_20_16",
    )
    _ = _assert_3pass_safe(
        'def f(a: Bool, b: Bool) -> String:\n    if a:\n        if b:\n            return\n    # col 4\n                        "a "\n                    "b "\n                "c"\n    return "x"\n',
        t4,
        "r9_HYP1_3lvl_c4",
    )
    assert_equal(
        _assert_3pass_safe(
            'def f() -> String:\n    return\n    # c_4\n                "a "\n        "b"\n',
            t4,
            "r9_min_bug2_exact",
        ),
        'def f() -> String:\n    return\n    # c_4\n            "a "\n        "b"\n',
    )
    assert_equal(
        _assert_3pass_safe(
            'def f() -> String:\n    return\n  # c_2_outer\n                "a "\n        "b "\n            "c"\n',
            t4,
            "r9_bug2_cmt2_in_ret_extra",
        ),
        'def f() -> String:\n    return\n    # c_2_outer\n                "a "\n        "b "\n            "c"\n',
    )

    # Item 6: `# fmt: skip` refreshes/clears `cont_rank_levels`
    _ = _assert_3pass_safe(
        'def f(c: Bool) -> String:\n    if c:\n        return\n            "p "\n        "q"\n    return\n        "a "  # fmt: skip\n            "b "\n        "c"\n',
        t4,
        "r9_HYP3_skip_stale_ranks",
    )
    assert_equal(
        _assert_3pass_safe(
            'def f(c: Bool) -> String:\n    if c:\n        return\n                    "p "\n            "q"\n    return\n            "a "  # fmt: skip\n        "b"\n',
            t4,
            "r9_HYP3_skip_stale_ranks_2",
        ),
        'def f(c: Bool) -> String:\n    if c:\n        return\n                "p "\n            "q"\n    return\n            "a "  # fmt: skip\n        "b"\n',
    )
    _ = _assert_3pass_safe(
        'def f() -> String:\n    return\n        "a "  # fmt: skip\n            "b "\n        "c"\n',
        t4,
        "r9_HYP3_skip_no_prior_ret",
    )


def test_m2_r10_regressions() raises:
    var t4 = FormatOptions(line_length=80, tab_size=4, insert_spaces=True)
    var t2 = FormatOptions(line_length=80, tab_size=2, insert_spaces=True)
    var tabs4 = FormatOptions(line_length=80, tab_size=4, insert_spaces=False)
    var ll20 = FormatOptions(line_length=20, tab_size=4, insert_spaces=True)

    # B1: mid-chain `# fmt: skip` preserves entire bare-`return` string continuation chain
    var b1_nocmt = 'def f() -> String:\n    return\n            "a "\n                "b "  # fmt: skip\n        "c"\n'
    assert_equal(_assert_3pass_safe(b1_nocmt, t4, "r10_b1_nocmt_t4"), b1_nocmt)
    assert_equal(_assert_3pass_safe(b1_nocmt, t2, "r10_b1_nocmt_t2"), b1_nocmt)
    assert_equal(
        _assert_3pass_safe(b1_nocmt, tabs4, "r10_b1_nocmt_tabs4"),
        'def f() -> String:\n\treturn\n\t\t\t"a "\n\t\t\t\t"b "  # fmt: skip\n\t\t"c"\n',
    )
    var b1_cmt = 'def f() -> String:\n    return\n            "a "\n                "b "  # fmt: skip\n              # c_14\n        "c"\n'
    assert_equal(_assert_3pass_safe(b1_cmt, t4, "r10_b1_cmt_t4"), b1_cmt)
    assert_equal(_assert_3pass_safe(b1_cmt, t2, "r10_b1_cmt_t2"), b1_cmt)
    assert_equal(_assert_3pass_safe(b1_cmt, tabs4, "r10_b1_cmt_tabs4"), b1_cmt)
    var b1_same_col = 'def f() -> String:\n    return\n          "a "\n          "b "  # fmt: skip\n      "c"\n'
    assert_equal(_assert_3pass_safe(b1_same_col, t4, "r10_b1_same_col_t4"), b1_same_col)
    var b1_tail_cmt = 'def f() -> String:\n    return\n            "a "\n          "b "  # fmt: skip\n          # c_10\n    # c_4\n    var x = 1\n'
    assert_equal(_assert_3pass_safe(b1_tail_cmt, t4, "r10_b1_tail_cmt_t4"), b1_tail_cmt)
    assert_equal(_assert_3pass_safe(b1_tail_cmt, tabs4, "r10_b1_tail_cmt_tabs4"), b1_tail_cmt)
    var b1_tail_blank = 'def f() -> String:\n    return\n          "a "\n          "b "  # fmt: skip\n          # c_10\n\n    # c_4\n    var x = 1\n'
    assert_equal(_assert_3pass_safe(b1_tail_blank, t4, "r10_b1_tail_blank_t4"), b1_tail_blank)

    # B2: root `# fmt: skip` preserves entire bare-`return` continuation chain & interleaved comments
    var fz13 = 'def f() -> String:\n    return\n                            "s0 "  # fmt: skip\n                  # c0_0_18\n        "s1 "\n                        "s2 "\n                         # c2_0_25\n        # c2_1_8\n        "s3 "\n                            "s4 "\n        "s5"\n'
    assert_equal(_assert_3pass_safe(fz13, t2, "r10_fz13_t2"), fz13)
    assert_equal(_assert_3pass_safe(fz13, t4, "r10_fz13_t4"), fz13)
    assert_equal(_assert_3pass_safe(fz13, tabs4, "r10_fz13_tabs4"), fz13)
    assert_equal(_assert_3pass_safe(fz13, ll20, "r10_fz13_ll20"), fz13)
    var fz13_nocmt = 'def f() -> String:\n    return\n                            "s0 "  # fmt: skip\n        "s1 "\n                        "s2 "\n        "s3"\n'
    assert_equal(_assert_3pass_safe(fz13_nocmt, t2, "r10_fz13_nocmt_t2"), fz13_nocmt)
    var g4_r1 = 'def f() -> String:\n    return\n      "a "  # fmt: skip\n      # c_6\n          "b"\n'
    assert_equal(_assert_3pass_safe(g4_r1, t4, "r10_g4_r1_t4"), g4_r1)
    assert_equal(_assert_3pass_safe(g4_r1, tabs4, "r10_g4_r1_tabs4"), g4_r1)
    var g4_r2 = 'def f(c: Bool) -> String:\n    if c:\n        return\n                    "p "\n            "q"\n    return\n      "a "  # fmt: skip\n      # c_6\n          "b"\n'
    assert_equal(
        _assert_3pass_safe(g4_r2, t4, "r10_g4_r2_t4"),
        'def f(c: Bool) -> String:\n    if c:\n        return\n                "p "\n            "q"\n    return\n      "a "  # fmt: skip\n      # c_6\n          "b"\n',
    )
    var g4_r3 = 'def f() -> String:\n    return\n          "a "  # fmt: skip\n          # c_10\n              "b "\n        "c"\n'
    assert_equal(_assert_3pass_safe(g4_r3, t4, "r10_g4_r3_t4"), g4_r3)
    var fz65 = 'def f(a: Bool) -> String:\n    if a:\n        return\n              "s0 "  # fmt: skip\n# c0_0_0\n              "s1 "\n        # c1_0_8\n                        "s2 "\n                        "s3"\n    return "end"\n'
    assert_equal(_assert_3pass_safe(fz65, tabs4, "r10_fz65_tabs4"), fz65)
    assert_equal(_assert_3pass_safe(fz65, t4, "r10_fz65_t4"), fz65)
    var odd_t2 = 'def f() -> String:\n    return\n         "a "  # fmt: skip\n     # c_5\n       "b "\n             "c"\n'
    assert_equal(_assert_3pass_safe(odd_t2, t2, "r10_odd_t2"), odd_t2)
    var zz_ll20 = 'def f() -> String:\n    return\n            "alpha beta "  # fmt: skip\n      # c_6\n                "gamma delta "\n        "epsilon"\n'
    assert_equal(_assert_3pass_safe(zz_ll20, ll20, "r10_zz_ll20"), zz_ll20)
    var odd_tabs4 = 'def f() -> String:\n    return\n       "a "  # fmt: skip\n         # c_9\n             "b "\n     "c"\n'
    assert_equal(_assert_3pass_safe(odd_tabs4, tabs4, "r10_odd_tabs4"), odd_tabs4)
    var combo_off = 'def f() -> String:\n    return\n        "a "  # fmt: skip\n        # fmt: off\n            "b "\n        # fmt: on\n        "c"\n'
    assert_equal(_assert_3pass_safe(combo_off, t4, "r10_combo_off_t4"), combo_off)
    var combo_off_trail = 'def f() -> String:\n    return\n        "a "  # fmt: skip\n          "b "\n          # c_10\n        # fmt: off\n        var x=1+2\n        # fmt: on\n    var y=3+4\n'
    assert_equal(
        _assert_3pass_safe(combo_off_trail, t4, "r10_combo_off_trail_t4"),
        'def f() -> String:\n    return\n        "a "  # fmt: skip\n          "b "\n          # c_10\n        # fmt: off\n        var x=1+2\n        # fmt: on\n    var y = 3 + 4\n',
    )
    var combo_sp_cmt_tabs4 = 'def f() -> String:\n    return\n        "a "  # fmt: skip\n          # c_10\n            "b"\n'
    assert_equal(_assert_3pass_safe(combo_sp_cmt_tabs4, tabs4, "r10_combo_sp_cmt_tabs4"), combo_sp_cmt_tabs4)
    var combo_trail_sp_cmt_tabs4 = 'def f() -> String:\n    return\n        "a "  # fmt: skip\n            "b "\n          # c_10\n'
    assert_equal(_assert_3pass_safe(combo_trail_sp_cmt_tabs4, tabs4, "r10_combo_trail_sp_cmt_tabs4"), combo_trail_sp_cmt_tabs4)

    # B3: `verify_format_safety` rejects detaching/attaching across bare-`return`/`yield` boundary
    var broken_b1 = 'def f() -> String:\n    return\n            "a "\n                "b "  # fmt: skip\n    "c"\n'
    assert_false(verify_format_safety(b1_nocmt, broken_b1, t4)[0], "B3 must reject mid-chain detach")
    var broken_b2 = 'def f() -> String:\n    return\n                            "s0 "  # fmt: skip\n  # c0_0_18\n    "s1 "\n        "s2 "\n         # c2_0_25\n    # c2_1_8\n    "s3 "\n          "s4 "\n    "s5"\n'
    assert_false(verify_format_safety(fz13, broken_b2, t2)[0], "B3 must reject root-skip detach")
    var broken_fz13n = 'def f() -> String:\n    return\n                            "s0 "  # fmt: skip\n    "s1 "\n        "s2 "\n    "s3"\n'
    assert_false(verify_format_safety(fz13_nocmt, broken_fz13n, t2)[0], "B3 must reject comment-free root-skip detach")
    var rev_orig = 'def f() -> String:\n    return\n            "a "\n                "b "\n    "c"\n'
    var rev_attach = 'def f() -> String:\n    return\n            "a "\n                "b "\n        "c"\n'
    assert_false(verify_format_safety(rev_orig, rev_attach, t4)[0], "B3 must reject attaching dead string into return")
    var y_orig = 'def f() -> String:\n    yield\n            "a "\n                "b "\n        "c"\n'
    var y_broken = 'def f() -> String:\n    yield\n            "a "\n                "b "\n    "c"\n'
    assert_false(verify_format_safety(y_orig, y_broken, t4)[0], "B3 must reject yield continuation detach")
    var reind_ok = 'def f() -> String:\n  return\n      "a "\n        "b "\n    "c"\n'
    assert_true(
        verify_format_safety(
            'def f() -> String:\n    return\n            "a "\n                "b "\n        "c"\n',
            reind_ok,
            t2,
        )[0],
        "B3 must allow re-indenting when all continuations remain strictly > return indent",
    )

    # M2 r11: multiline delimited prefix before `; return` preserves `stmt_indent_cols`
    var ml_f_orig = 'def f() -> String:\n    var _ = (\n        1\n    ); return\n            "x "\n                "y "\n        "z"\n'
    var ml_f_det = 'def f() -> String:\n    var _ = (\n        1\n    ); return\n            "x "\n                "y "\n    "z"\n'
    var ml_f_res = verify_format_safety(ml_f_orig, ml_f_det, t4)
    assert_false(ml_f_res[0], "B3 must reject f_orig/f_detached after multiline var ; return")
    assert_true("return/yield continuation boundary mismatch" in ml_f_res[1], ml_f_res[1])
    var ml_g_orig = 'def g() -> String:\n    var _ = (\n        1\n    ); return\n            "x "\n    "y"\n'
    var ml_g_att = 'def g() -> String:\n    var _ = (\n        1\n    ); return\n            "x "\n        "y"\n'
    var ml_g_res = verify_format_safety(ml_g_orig, ml_g_att, t4)
    assert_false(ml_g_res[0], "B3 must reject g_orig/g_attached after multiline var ; return")
    assert_true("return/yield continuation boundary mismatch" in ml_g_res[1], ml_g_res[1])
    var ml_nif_d_orig = 'def f(c: Bool) -> String:\n    if c:\n        var _ = (\n            1\n        ); return\n                "x "\n                    "y "\n            "z"\n    return "end"\n'
    var ml_nif_d_det = 'def f(c: Bool) -> String:\n    if c:\n        var _ = (\n            1\n        ); return\n                "x "\n                    "y "\n        "z"\n    return "end"\n'
    var ml_nif_d_res = verify_format_safety(ml_nif_d_orig, ml_nif_d_det, t4)
    assert_false(ml_nif_d_res[0], "B3 must reject nested_if_ml_var_semi_detach")
    assert_true("return/yield continuation boundary mismatch" in ml_nif_d_res[1], ml_nif_d_res[1])
    var ml_nif_r_orig = 'def f(c: Bool) -> String:\n    if c:\n        var _ = (\n            1\n        ); return\n                "x "\n        "y"\n    return "end"\n'
    var ml_nif_r_att = 'def f(c: Bool) -> String:\n    if c:\n        var _ = (\n            1\n        ); return\n                "x "\n            "y"\n    return "end"\n'
    var ml_nif_r_res = verify_format_safety(ml_nif_r_orig, ml_nif_r_att, t4)
    assert_false(ml_nif_r_res[0], "B3 must reject nested_if_ml_var_semi_rev_attach")
    assert_true("return/yield continuation boundary mismatch" in ml_nif_r_res[1], ml_nif_r_res[1])
    var ml_dict_orig = 'def f() -> String:\n    var _ = {\n        "k": 1\n    }; return\n            "x "\n                "y "\n        "z"\n'
    var ml_dict_det = 'def f() -> String:\n    var _ = {\n        "k": 1\n    }; return\n            "x "\n                "y "\n    "z"\n'
    var ml_dict_res = verify_format_safety(ml_dict_orig, ml_dict_det, t4)
    assert_false(ml_dict_res[0], "B3 must reject ml_dict_semi_bare_ret detach")
    assert_true("return/yield continuation boundary mismatch" in ml_dict_res[1], ml_dict_res[1])

    var ll15 = FormatOptions(line_length=15, tab_size=4, insert_spaces=True)
    var reach_ll15 = 'def f(c: Bool) -> String:\n    if c:\n        var x = (1 + 2); return "a"\n    else:\n        return "b"\n'
    assert_equal(
        _assert_3pass_safe(reach_ll15, ll15, "r11_reachable_ll15_semi_else"),
        'def f(\n    c: Bool,\n) -> String:\n    if c:\n        var x = (\n            1\n            + 2\n        ); return "a"\n    else:\n        return "b"\n',
    )
    var reach_t4 = 'def f(c: Bool) -> String:\n    if c:\n        var x = (1234567890 + 1234567890 + 1234567890 + 1234567890 + 1234567890); return "a"\n    else:\n        return "b"\n'
    var reach_t4_out = _assert_3pass_safe(reach_t4, t4, "r11_reachable_default_t4_semi_else")
    assert_true("(\n" in reach_t4_out, "expected default-t4 line to wrap inside parentheses")

    # `format_range` idempotency on `zz_ret_to_end_{t4,tabs4}`
    var zz = 'def f() -> String:\n    return\n            "a "\n                "b "\n              # c_14\n        "c"\n'
    var zz_t4_r1 = format_range(zz, parse_source(zz, PARSE_STRUCTURED), 19, zz.byte_length(), t4)
    assert_true(zz_t4_r1.ok and zz_t4_r1.changed)
    var zz_t4_exp = 'def f() -> String:\n    return\n            "a "\n                "b "\n            # c_14\n        "c"\n'
    assert_equal(zz_t4_r1.text, zz_t4_exp)
    var zz_t4_r2 = format_range(zz_t4_r1.text, parse_source(zz_t4_r1.text, PARSE_STRUCTURED), 19, zz_t4_r1.text.byte_length(), t4)
    assert_true(zz_t4_r2.ok and not zz_t4_r2.changed and zz_t4_r2.text == zz_t4_r1.text)
    var zz_t4_r3 = format_range(zz_t4_r2.text, parse_source(zz_t4_r2.text, PARSE_STRUCTURED), 19, zz_t4_r2.text.byte_length(), t4)
    assert_true(zz_t4_r3.ok and not zz_t4_r3.changed and zz_t4_r3.text == zz_t4_r2.text)
    var zz_tabs_r1 = format_range(zz, parse_source(zz, PARSE_STRUCTURED), 19, zz.byte_length(), tabs4)
    assert_true(zz_tabs_r1.ok and zz_tabs_r1.changed)
    assert_equal(zz_tabs_r1.text, zz_t4_exp)
    var zz_tabs_r2 = format_range(zz_tabs_r1.text, parse_source(zz_tabs_r1.text, PARSE_STRUCTURED), 19, zz_tabs_r1.text.byte_length(), tabs4)
    assert_true(zz_tabs_r2.ok and not zz_tabs_r2.changed and zz_tabs_r2.text == zz_tabs_r1.text)
    var zz_tabs_r3 = format_range(zz_tabs_r2.text, parse_source(zz_tabs_r2.text, PARSE_STRUCTURED), 19, zz_tabs_r2.text.byte_length(), tabs4)
    assert_true(zz_tabs_r3.ok and not zz_tabs_r3.changed and zz_tabs_r3.text == zz_tabs_r2.text)


def test_m3_r2_regressions() raises:
    # 1. `DocBuilder._append_and_measure` matches `unicode_display_width` on `\t` and ASCII controls
    var samples = List[String]()
    samples.append("\t")
    samples.append("a\tb\tc")
    samples.append("a\x07b")
    samples.append("a\x00b")
    samples.append("a\x7fb")
    samples.append("\x1b[31mred\x1b[0m")
    samples.append("a\x0bb\x0cc")
    for i in range(len(samples)):
        var s = samples[i]
        var exp_w = Int32(unicode_display_width(s.as_bytes()))
        var d = DocBuilder()
        var tid = d.text_bytes(s.as_bytes())
        var rid = d.raw_verbatim_bytes(s.as_bytes())
        assert_equal(d.elems[Int(tid)].width, exp_w, String(t"text_bytes width mismatch sample {i}"))
        assert_equal(d.elems[Int(rid)].width, exp_w, String(t"raw_verbatim_bytes width mismatch sample {i}"))

    var ascii_tabs = "def f(x: String = \"a\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\") -> Int:\n    return 0\n"
    var utf8_tabs = "def f(x: String = \"é\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\") -> Int:\n    return 0\n"
    var ra = _assert_3pass_safe(ascii_tabs, FormatOptions(), "m3_r2_ascii_tabs")
    var ru = _assert_3pass_safe(utf8_tabs, FormatOptions(), "m3_r2_utf8_tabs")
    assert_true(_find_substr(ra, "def f(\n") >= 0, String(t"expected ASCII tabs header to wrap, got:\n{ra}"))
    assert_true(_find_substr(ru, "def f(\n") >= 0, String(t"expected UTF-8 tabs header to wrap, got:\n{ru}"))

    # 2. `_LIST_CONFORMANCE` with `magic_trailing_comma=False` is 3-pass idempotent
    var conf_nomtc = "struct aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaS(Copyable, Movable,):\n    pass\n"
    var conf_out = _assert_3pass_safe(
        conf_nomtc,
        FormatOptions(magic_trailing_comma=False),
        "m3_r2_conf_nomtc",
    )
    assert_equal(
        conf_out,
        "struct aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaS(\n    Copyable, Movable\n):\n    pass\n",
    )

    # 3. Single-item `_LIST_IMPORT` with `magic_trailing_comma=False` is 3-pass idempotent
    var imp_nomtc = "from mo_v4.lifetimes.match_space import MatchExhaustivenessResult\n"
    var imp_out = _assert_3pass_safe(
        imp_nomtc,
        FormatOptions(line_length=60, magic_trailing_comma=False),
        "m3_r2_single_import_nomtc",
    )
    assert_equal(
        imp_out,
        "from mo_v4.lifetimes.match_space import (\n    MatchExhaustivenessResult,\n)\n",
    )


def main() raises:
    var runner = TestRunner("fmt")
    runner.run("empty_and_whitespace", test_empty_and_whitespace)
    runner.run("decls_blank_lines_and_imports", test_decls_blank_lines_and_imports)
    runner.run("header_independent_groups_and_conventions", test_header_independent_groups_and_conventions)
    runner.run("mojo_constructs_expressions_and_stmts", test_mojo_constructs_expressions_and_stmts)
    runner.run("bare_return_over_indented_continuation", test_bare_return_over_indented_continuation)
    runner.run("comments_all_positions", test_comments_all_positions)
    runner.run("fmt_off_on_and_skip", test_fmt_off_on_and_skip)
    runner.run("quotes_raw_triple_interp_and_concat", test_quotes_raw_triple_interp_and_concat)
    runner.run("magic_trailing_comma", test_magic_trailing_comma)
    runner.run("unicode_display_width_and_wrapping", test_unicode_display_width_and_wrapping)
    runner.run("formatting_options_tabs_ws_and_final_nl", test_formatting_options_tabs_ws_and_final_nl)
    runner.run("doc_ir_all_constructors_and_linear_memo", test_doc_ir_all_constructors_and_linear_memo)
    runner.run("format_range_cst_scoped", test_format_range_cst_scoped)
    runner.run("syntax_error_bailout_and_cancellation", test_syntax_error_bailout_and_cancellation)
    runner.run("safety_verifier_catches_mutations", test_safety_verifier_catches_mutations)
    runner.run("m2_r2_doc_and_printer_regressions", test_m2_r2_doc_and_printer_regressions)
    runner.run("m2_r2_safety_soundness_regressions", test_m2_r2_safety_soundness_regressions)
    runner.run("m2_r2_syntax_constructs_and_directives", test_m2_r2_syntax_constructs_and_directives)
    runner.run("m2_r3_regressions", test_m2_r3_regressions)
    runner.run("m2_r4_regressions", test_m2_r4_regressions)
    runner.run("m2_r5_regressions", test_m2_r5_regressions)
    runner.run("m2_r6_regressions", test_m2_r6_regressions)
    runner.run("m2_r7_regressions", test_m2_r7_regressions)
    runner.run("m2_r8_regressions", test_m2_r8_regressions)
    runner.run("m2_r9_regressions", test_m2_r9_regressions)
    runner.run("m2_r10_regressions", test_m2_r10_regressions)
    runner.run("m3_r2_regressions", test_m3_r2_regressions)
    runner.finish()
