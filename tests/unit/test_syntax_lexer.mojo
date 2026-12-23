"""Unit tests for mo_check.syntax.lexer and mo_check.syntax.tokens."""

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
from mo_check.syntax.lexer import lex_source
from mo_check.syntax.tokens import TokenKind


def test_lexer_byte_spans_and_utf8() raises:
    var src = String('var s = "αβ"\nvar y = 42\n')
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var stream = lex_source(FileId(1), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)

    # var (0..3), s (4..5), = (6..7), "αβ" (8..14, 2+2 UTF-8 bytes + 2 quotes), newline (14..15)
    assert_true(stream.tokens[0].kind == TokenKind.kw_var)
    assert_equal(stream.tokens[0].span, FileSpan(FileId(1), 0, 3))
    assert_equal(stream.tokens[0].line, UInt32(1))
    assert_equal(stream.tokens[0].col, UInt32(1))

    assert_true(stream.tokens[1].kind == TokenKind.identifier)
    assert_equal(stream.tokens[1].span, FileSpan(FileId(1), 4, 5))
    assert_equal(interner.resolve(stream.tokens[1].sym), "s")

    assert_true(stream.tokens[2].kind == TokenKind.equal)
    assert_equal(stream.tokens[2].span, FileSpan(FileId(1), 6, 7))

    assert_true(stream.tokens[3].kind == TokenKind.string_lit)
    assert_equal(stream.tokens[3].span, FileSpan(FileId(1), 8, 14))

    assert_true(stream.tokens[4].kind == TokenKind.newline)
    assert_true(stream.tokens[5].kind == TokenKind.kw_var)
    assert_equal(stream.tokens[5].line, UInt32(2))
    assert_equal(stream.tokens[5].col, UInt32(1))
    assert_equal(stream.tokens[5].span, FileSpan(FileId(1), 15, 18))


def test_lexer_indent_dedent_and_eof_unwinding() raises:
    var src = String(
        "def f():\n"
        "    # comment ignored\n"
        "\n"
        "    if True:\n"
        "        pass\n"
        "var x = 1"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var stream = lex_source(FileId(2), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)

    var indent_count = 0
    var dedent_count = 0
    for i in range(len(stream.tokens)):
        if stream.tokens[i].kind == TokenKind.indent:
            indent_count += 1
        elif stream.tokens[i].kind == TokenKind.dedent:
            dedent_count += 1
    assert_equal(indent_count, 2)
    assert_equal(dedent_count, 2)
    assert_true(stream.tokens[len(stream.tokens) - 1].kind == TokenKind.eof)


def test_lexer_continuations() raises:
    var src = String("var a = (\n    1 +\n    2\n)\nvar b = 3 + \\\n    4\n")
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var stream = lex_source(FileId(3), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)

    var newlines = 0
    var indents = 0
    for i in range(len(stream.tokens)):
        if stream.tokens[i].kind == TokenKind.newline:
            newlines += 1
        elif stream.tokens[i].kind == TokenKind.indent:
            indents += 1
    assert_equal(newlines, 2)
    assert_equal(indents, 0)


def test_lexer_strings_tstrings_and_nesting() raises:
    var src = String(
        'var s1 = r"a\\nb"\n'
        "var s2 = '''multi\nline'''\n"
        'var s3 = b"bytes" + rb"raw"\n'
        'var t1 = t"hello {"world"}"\n'
        "var t2 = t'hello {'world'}'\n"
        'var t3 = TR"L1 {t\'L2 {t"L3 {val}"}\'}"\n'
        'var t4 = rt"{{escaped}} {x + 1}"\n'
        'var f1 = f"legacy {y}"\n'
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var stream = lex_source(FileId(4), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)

    var t_count = 0
    var f_count = 0
    for i in range(len(stream.tokens)):
        if stream.tokens[i].kind == TokenKind.t_string_lit:
            t_count += 1
        elif stream.tokens[i].kind == TokenKind.f_string_lit:
            f_count += 1
    assert_equal(t_count, 4)
    assert_equal(f_count, 1)


def test_lexer_numbers_and_backticks() raises:
    var src = String(
        "var a = 0b1010_01 + 0o755 + 0xDEAD_BEEF + 00 + 1_000\n"
        "var b = 30. + .5e001 + 1e-8\n"
        "var c = __mlir_type.`!pop.array<1, `\n"
        "var d = __mlir_op.`\\\\`\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var stream = lex_source(FileId(5), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)

    var ints = 0
    var floats = 0
    var backticks = 0
    for i in range(len(stream.tokens)):
        var tok = stream.tokens[i]
        if tok.kind == TokenKind.int_lit:
            ints += 1
        elif tok.kind == TokenKind.float_lit:
            floats += 1
        elif tok.kind == TokenKind.escaped_identifier:
            backticks += 1
    assert_equal(ints, 5)
    assert_equal(floats, 3)
    assert_equal(backticks, 2)


def test_lexer_soft_vs_hard_keywords() raises:
    var src = String(
        "out mut imm read deinit where raises thin abi capturing escaping"
        " register_passable\n"
        "fn comptime __enum __union __extension __async async __await await"
        " __guard var ref Self _\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var stream = lex_source(FileId(6), src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)

    for i in range(12):
        assert_true(stream.tokens[i].kind == TokenKind.identifier)

    assert_true(stream.tokens[13].kind == TokenKind.kw_fn)
    assert_true(stream.tokens[14].kind == TokenKind.kw_comptime)
    assert_true(stream.tokens[15].kind == TokenKind.kw_enum)
    assert_true(stream.tokens[16].kind == TokenKind.kw_union)
    assert_true(stream.tokens[17].kind == TokenKind.kw_extension)
    assert_true(stream.tokens[18].kind == TokenKind.kw_async)
    assert_false(stream.tokens[18].is_unprefixed_async)
    assert_true(stream.tokens[19].kind == TokenKind.kw_async)
    assert_true(stream.tokens[19].is_unprefixed_async)
    assert_true(stream.tokens[20].kind == TokenKind.kw_await)
    assert_false(stream.tokens[20].is_unprefixed_async)
    assert_true(stream.tokens[21].kind == TokenKind.kw_await)
    assert_true(stream.tokens[21].is_unprefixed_async)
    assert_true(stream.tokens[22].kind == TokenKind.kw_guard)
    assert_true(stream.tokens[23].kind == TokenKind.kw_var)
    assert_true(stream.tokens[24].kind == TokenKind.kw_ref)
    assert_true(stream.tokens[25].kind == TokenKind.kw_self_type)
    assert_true(stream.tokens[26].kind == TokenKind.kw_underscore)


def _assert_lex_error(src: String) raises:
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var stream = lex_source(FileId(99), src, interner, diag)
    assert_true(diag.committed_error_count() > 0)
    var saw_err_tok = False
    for i in range(len(stream.tokens)):
        if stream.tokens[i].kind == TokenKind.error:
            assert_true(stream.tokens[i].diag_id.is_valid())
            saw_err_tok = True
    assert_true(saw_err_tok)


def test_lexer_errors_emit_valid_diag_ids() raises:
    _assert_lex_error("if True:\n    var a = 1\n  var b = 2\n")
    _assert_lex_error("if True:\n \tvar a = 1\n")
    _assert_lex_error("var x = \\ 1\n")
    _assert_lex_error('var s = "unterminated\n')
    _assert_lex_error('var s = "\\x1"\n')
    _assert_lex_error('var s = "\\uD800"\n')
    _assert_lex_error("var n = 0123\n")
    _assert_lex_error("var n = 007\n")
    _assert_lex_error("var n = 0_07\n")
    _assert_lex_error("var n = 0x\n")
    _assert_lex_error("var f = 1e+\n")
    _assert_lex_error("var b = ``\n")
    _assert_lex_error("var b = `unterminated\n")
    _assert_lex_error("var bang = !x\n")
    _assert_lex_error('var t = t"hello }"\n')
    _assert_lex_error('var f = f"hello }"\n')
    _assert_lex_error('var t2 = t"a {t"b }"}"\n')


def test_lexer_regression_tstring_comments_and_leading_zeros() raises:
    # Multiline t-string with `# }` comment inside `{ ... }` must keep scanning to real `}`
    var ok_src = String(
        'var t = t"""{\n'
        "    x # }\n"
        '}"""\n'
        "var ok = 0 + 0_0 + 0.5 + 0e0 + 0x07 + 0b01 + 0o07\n"
        'var esc = t"a {{x}} {y} }} z"\n'
        'var raw_path = rt"C:\\Users\\{name}" + rt"AB\\\\{x}"\n'
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var ok_stream = lex_source(FileId(10), ok_src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)
    assert_true(ok_stream.tokens[3].kind == TokenKind.t_string_lit)

    # `007` must emit one E-LEX-LEADING-ZERO covering the full 3-byte token (not `00` + `7`)
    var bad_num = String("var x = 007\n")
    var d2 = DiagnosticEngine()
    var s2 = lex_source(FileId(11), bad_num, interner, d2)
    assert_equal(d2.committed_error_count(), 1)
    assert_true(s2.tokens[3].kind == TokenKind.error)
    assert_equal(s2.tokens[3].span, FileSpan(FileId(11), 8, 11))
    assert_true(s2.tokens[4].kind == TokenKind.newline)
    assert_equal(d2.records[0].code, "E-LEX-LEADING-ZERO")

    # Unmatched single `}` emits E-LEX-UNMATCHED-BRACE
    var bad_brace = String('var s = t"a {t"b }"}"\n')
    var d3 = DiagnosticEngine()
    _ = lex_source(FileId(12), bad_brace, interner, d3)
    assert_true(d3.committed_error_count() >= 1)
    assert_equal(d3.records[0].code, "E-LEX-UNMATCHED-BRACE")


def test_lexer_leading_zero_floats_and_single_line_tstring_hash() raises:
    var ok_src = String(
        "var a = 00.5 + 0_0.5 + 00e0 + 0_0e0 + .5e001\n"
        'var b = t"{x # abc\n}"\n'
        'var c = t"{x\n}"\n'
        'var d = t"""{\n x # }\n }"""\n'
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    _ = lex_source(FileId(13), ok_src, interner, diag)
    assert_equal(diag.committed_error_count(), 0)

    var bad_nums = [
        String("var x = 007.5\n"),
        String("var x = 0_07.5\n"),
        String("var x = 07.5\n"),
        String("var x = 007e1\n"),
    ]
    for i in range(len(bad_nums)):
        var d = DiagnosticEngine()
        _ = lex_source(FileId(UInt32(20 + i)), bad_nums[i], interner, d)
        assert_true(d.committed_error_count() >= 1)
        assert_equal(d.records[0].code, "E-LEX-LEADING-ZERO")

    var d_ts = DiagnosticEngine()
    _ = lex_source(FileId(25), String('var s = t"{x # }\n}"\n'), interner, d_ts)
    assert_true(d_ts.committed_error_count() >= 1)
    assert_equal(d_ts.records[0].code, "E-LEX-UNTERMINATED-STRING")


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_syntax_lexer", filter)
    runner.run("test_lexer_byte_spans_and_utf8", test_lexer_byte_spans_and_utf8)
    runner.run(
        "test_lexer_indent_dedent_and_eof_unwinding",
        test_lexer_indent_dedent_and_eof_unwinding,
    )
    runner.run("test_lexer_continuations", test_lexer_continuations)
    runner.run(
        "test_lexer_strings_tstrings_and_nesting",
        test_lexer_strings_tstrings_and_nesting,
    )
    runner.run(
        "test_lexer_numbers_and_backticks", test_lexer_numbers_and_backticks
    )
    runner.run(
        "test_lexer_soft_vs_hard_keywords", test_lexer_soft_vs_hard_keywords
    )
    runner.run(
        "test_lexer_errors_emit_valid_diag_ids",
        test_lexer_errors_emit_valid_diag_ids,
    )
    runner.run(
        "test_lexer_regression_tstring_comments_and_leading_zeros",
        test_lexer_regression_tstring_comments_and_leading_zeros,
    )
    runner.run(
        "test_lexer_leading_zero_floats_and_single_line_tstring_hash",
        test_lexer_leading_zero_floats_and_single_line_tstring_hash,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
