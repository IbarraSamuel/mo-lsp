"""Full Mojo 1.3.0 indentation-aware lexer and shared fast logical-line scanner.

Promotes S0 spike with Wave 2 recommendations:
- Inline 16-byte `BracketStack` (heap spill only above nesting depth 16) so
  `scan_logical_line` and `_skip_indented_body` allocate zero heap memory on
  typical Mojo code.
- Full Mojo 1.3.0 string coverage: plain, triple (`'''`/`\"\"\"`), raw (`r`/`R`,
  including `r\"\\\\\"` and `r\"abc\\\"\"`), bytes (`b`/`B`), interpolated `f`/`t`
  strings with nested `{...}`/`{{`/`}}`/quotes/format-specs/comments, combined
  prefixes (`rt`/`tr`/`rf`/`fr`/`rb`/`br`), and triple-quote opening backslash
  (`\"\"\"\\`).
- Backtick identifiers, CRLF/LF/CR, escaped newlines, tabs (8-col stops) and
  mixed space/tab detection, non-ASCII UTF-8 preservation.
- Col-0 delimiter recovery: when an unclosed `(`, `[`, or `{` leaks into a
  col-0 top-level declaration starter, emits `ERROR` / `E-LEX-UNCLOSED-DELIM`,
  resets bracket depth, and resumes clean declaration/indentation tracking.
"""

from std.collections import Array, List

from .green import GreenArena, GreenHandle, SyntaxDiagnostic, count_newlines
from .syntax_kind import (
    FLAG_COL0_RECOVERY,
    FLAG_EOF_NO_NL,
    FLAG_HAS_CONTINUATION,
    FLAG_HAS_ERROR,
    FLAG_HAS_LEX_ERROR,
    FLAG_HAS_TAB,
    FLAG_HAS_TRIPLE,
    FLAG_MISMATCH_DELIM,
    FLAG_MIXED_INDENT,
    FLAG_STR_RAW,
    FLAG_TRAILING_CONTINUATION,
    FLAG_UNCLOSED_BACKTICK,
    FLAG_UNCLOSED_DELIM,
    FLAG_UNCLOSED_STR,
    FLAG_UNCLOSED_TRIPLE,
    HDR_COMPOUND,
    HDR_DECL_ALIAS,
    HDR_DECL_COMPTIME,
    HDR_DECL_ENUM,
    HDR_DECL_EXTENSION,
    HDR_DECL_FUNC,
    HDR_DECL_STRUCT,
    HDR_DECL_TRAIT,
    HDR_DECL_UNION,
    HDR_DECL_VAR,
    HDR_IMPORT,
    HDR_NONE,
    LINE_BLANK,
    LINE_CODE,
    LINE_COMMENT,
    SyntaxKind,
    lookup_keyword,
)


# ---------------------------------------------------------------------------
# Inline 16-byte bracket stack (zero heap alloc for depth <= 16)
# ---------------------------------------------------------------------------


struct BracketStack(Copyable, Movable):
    """Inline 16-byte delimiter stack spilling to heap only at depth > 16."""

    var inline: Array[UInt8, 16]
    var inline_len: Int
    var spill: List[UInt8]

    def __init__(out self):
        self.inline = Array[UInt8, 16](fill=0)
        self.inline_len = 0
        self.spill = List[UInt8]()

    def __init__(out self, *, copy: Self):
        self.inline = copy.inline.copy()
        self.inline_len = copy.inline_len
        self.spill = copy.spill.copy()

    @always_inline
    def len(self) -> Int:
        return self.inline_len + len(self.spill)

    @always_inline
    def is_empty(self) -> Bool:
        return self.inline_len == 0 and len(self.spill) == 0

    @always_inline
    def push(mut self, b: UInt8):
        if self.inline_len < 16:
            self.inline[self.inline_len] = b
            self.inline_len += 1
        else:
            self.spill.append(b)

    @always_inline
    def top(self) -> UInt8:
        if len(self.spill) > 0:
            return self.spill[len(self.spill) - 1]
        if self.inline_len > 0:
            return self.inline[self.inline_len - 1]
        return 0

    @always_inline
    def pop(mut self) -> UInt8:
        if len(self.spill) > 0:
            return self.spill.pop()
        if self.inline_len > 0:
            self.inline_len -= 1
            return self.inline[self.inline_len]
        return 0

    @always_inline
    def clear(mut self):
        self.inline_len = 0
        self.spill.clear()


# ---------------------------------------------------------------------------
# Byte-level lexical predicates & shared helpers
# ---------------------------------------------------------------------------


@always_inline
def _is_alpha(b: UInt8) -> Bool:
    return (b >= UInt8(ord("a")) and b <= UInt8(ord("z"))) or (
        b >= UInt8(ord("A")) and b <= UInt8(ord("Z"))
    )


@always_inline
def _is_digit(b: UInt8) -> Bool:
    return b >= UInt8(ord("0")) and b <= UInt8(ord("9"))


@always_inline
def _is_ident_start(b: UInt8) -> Bool:
    return _is_alpha(b) or b == UInt8(ord("_"))


@always_inline
def _is_ident_cont(b: UInt8) -> Bool:
    return (
        _is_alpha(b)
        or _is_digit(b)
        or b == UInt8(ord("_"))
        or b == UInt8(ord("$"))
    )


@always_inline
def _is_quote(b: UInt8) -> Bool:
    return b == UInt8(ord("'")) or b == UInt8(ord('"'))


@always_inline
def _is_eol(b: UInt8) -> Bool:
    return b == UInt8(ord("\n")) or b == UInt8(ord("\r"))


@always_inline
def _consume_eol(bytes: Span[UInt8, _], pos: Int, end: Int) -> Int:
    if pos >= end:
        return pos
    var b = bytes[pos]
    if b == UInt8(ord("\r")):
        if pos + 1 < end and bytes[pos + 1] == UInt8(ord("\n")):
            return pos + 2
        return pos + 1
    if b == UInt8(ord("\n")):
        return pos + 1
    return pos


@always_inline
def _match_ci(b: UInt8, lower: UInt8) -> Bool:
    return b == lower or b == (lower - 32)


@always_inline
def _is_triple_at(
    bytes: Span[UInt8, _], pos: Int, end: Int, quote: UInt8
) -> Bool:
    return (
        pos + 2 < end
        and bytes[pos] == quote
        and bytes[pos + 1] == quote
        and bytes[pos + 2] == quote
    )


@always_inline
def _bracket_match(open_b: UInt8, close_b: UInt8) -> Bool:
    return (
        (open_b == UInt8(ord("(")) and close_b == UInt8(ord(")")))
        or (open_b == UInt8(ord("[")) and close_b == UInt8(ord("]")))
        or (open_b == UInt8(ord("{")) and close_b == UInt8(ord("}")))
    )


@always_inline
def _span_eq_kw(
    bytes: Span[UInt8, _], start: Int, end: Int, kw: StaticString
) -> Bool:
    var kbs = kw.as_bytes()
    if end - start != len(kbs):
        return False
    for i in range(len(kbs)):
        if bytes[start + i] != kbs[i]:
            return False
    return True


@always_inline
def _match_kw_at(
    bytes: Span[UInt8, _], pos: Int, end: Int, kw: StaticString
) -> Bool:
    var kbs = kw.as_bytes()
    var klen = len(kbs)
    if pos + klen > end:
        return False
    for i in range(klen):
        if bytes[pos + i] != kbs[i]:
            return False
    if pos + klen < end and _is_ident_cont(bytes[pos + klen]):
        return False
    return True


def is_col0_top_level_decl_starter(
    bytes: Span[UInt8, _], pos: Int, end: Int
) -> Bool:
    """True iff `bytes[pos:]` begins a col-0 top-level declaration starter."""
    if pos >= end:
        return False
    var b0 = bytes[pos]
    if b0 == UInt8(ord("@")):
        return pos + 1 >= end or bytes[pos + 1] != UInt8(ord("="))
    if b0 == UInt8(ord("d")):
        return _match_kw_at(bytes, pos, end, "def")
    if b0 == UInt8(ord("f")):
        return _match_kw_at(bytes, pos, end, "fn") or _match_kw_at(
            bytes, pos, end, "from"
        )
    if b0 == UInt8(ord("s")):
        return _match_kw_at(bytes, pos, end, "struct")
    if b0 == UInt8(ord("t")):
        return _match_kw_at(bytes, pos, end, "trait")
    if b0 == UInt8(ord("e")):
        return _match_kw_at(bytes, pos, end, "enum")
    if b0 == UInt8(ord("u")):
        return _match_kw_at(bytes, pos, end, "union")
    if b0 == UInt8(ord("c")):
        return _match_kw_at(bytes, pos, end, "comptime") or _match_kw_at(
            bytes, pos, end, "class"
        )
    if b0 == UInt8(ord("i")):
        return _match_kw_at(bytes, pos, end, "import")
    if b0 == UInt8(ord("a")):
        return _match_kw_at(bytes, pos, end, "alias")
    if b0 == UInt8(ord("_")):
        return (
            _match_kw_at(bytes, pos, end, "__enum")
            or _match_kw_at(bytes, pos, end, "__union")
            or _match_kw_at(bytes, pos, end, "__extension")
        )
    return False


def _is_non_dec_method_recovery_starter(
    bytes: Span[UInt8, _], pos: Int, end: Int
) -> Bool:
    """True iff `bytes[pos:]` begins a non-decorator declaration starter."""
    if pos >= end:
        return False
    var b0 = bytes[pos]
    if b0 == UInt8(ord("d")):
        return _match_kw_at(bytes, pos, end, "def")
    if b0 == UInt8(ord("f")):
        return _match_kw_at(bytes, pos, end, "fn")
    if b0 == UInt8(ord("s")):
        return _match_kw_at(bytes, pos, end, "struct")
    if b0 == UInt8(ord("t")):
        return _match_kw_at(bytes, pos, end, "trait")
    if b0 == UInt8(ord("e")):
        return _match_kw_at(bytes, pos, end, "enum")
    if b0 == UInt8(ord("u")):
        return _match_kw_at(bytes, pos, end, "union")
    if b0 == UInt8(ord("c")):
        return _match_kw_at(bytes, pos, end, "class")
    if b0 == UInt8(ord("a")):
        if _match_kw_at(bytes, pos, end, "async"):
            var q = pos + 5
            while q < end and (
                bytes[q] == UInt8(ord(" ")) or bytes[q] == UInt8(ord("\t"))
            ):
                q += 1
            return _match_kw_at(bytes, q, end, "def") or _match_kw_at(
                bytes, q, end, "fn"
            )
    if b0 == UInt8(ord("_")):
        return (
            _match_kw_at(bytes, pos, end, "__enum")
            or _match_kw_at(bytes, pos, end, "__union")
            or _match_kw_at(bytes, pos, end, "__extension")
        )
    return False


def _is_named_decl_starter(
    bytes: Span[UInt8, _], pos: Int, end: Int
) -> Bool:
    """True for non-decorator decl starters, excluding anonymous `def(`/`fn(` closures."""
    if not _is_non_dec_method_recovery_starter(bytes, pos, end):
        return False
    var kw_end = pos
    if _match_kw_at(bytes, pos, end, "async"):
        kw_end = pos + 5
        while kw_end < end and (
            bytes[kw_end] == UInt8(ord(" "))
            or bytes[kw_end] == UInt8(ord("\t"))
        ):
            kw_end += 1
    if _match_kw_at(bytes, kw_end, end, "def"):
        kw_end += 3
    elif _match_kw_at(bytes, kw_end, end, "fn"):
        kw_end += 2
    else:
        return True
    while kw_end < end and (
        bytes[kw_end] == UInt8(ord(" ")) or bytes[kw_end] == UInt8(ord("\t"))
    ):
        kw_end += 1
    if kw_end >= end:
        return False
    return bytes[kw_end] != UInt8(ord("(")) and bytes[kw_end] != UInt8(ord("["))


def _is_decorator_followed_by_decl(
    bytes: Span[UInt8, _], pos: Int, end: Int, dec_indent: Int
) -> Bool:
    """True iff `@<ident>` (plus stacked/parenthesized decorators) precedes a decl starter."""
    if pos + 1 >= end or not _is_ident_start(bytes[pos + 1]):
        return False
    var p = pos + 1
    var paren_bal = 0
    var cur_dec_indent = dec_indent
    var code_lines_seen = 0
    var raw_lines_seen = 0
    while p < end and code_lines_seen < 16 and raw_lines_seen < 256:
        var b = bytes[p]
        if b == UInt8(ord("#")):
            while p < end and not _is_eol(bytes[p]):
                p += 1
            continue
        if (
            b == UInt8(ord("("))
            or b == UInt8(ord("["))
            or b == UInt8(ord("{"))
        ):
            paren_bal += 1
            p += 1
            continue
        if (
            b == UInt8(ord(")"))
            or b == UInt8(ord("]"))
            or b == UInt8(ord("}"))
        ) and paren_bal > 0:
            paren_bal -= 1
            p += 1
            continue
        var sp = _detect_str_prefix(bytes, p, end)
        if sp.matched and (
            sp.prefix_len == 0 or not _is_ident_cont(bytes[p - 1])
        ):
            p += sp.prefix_len + (3 if sp.is_triple else 1)
            if sp.is_interp():
                _ = _skip_interp_str(
                    bytes, p, end, sp.quote, sp.is_triple, sp.is_raw, 0
                )
            else:
                _ = _skip_plain_str(
                    bytes, p, end, sp.quote, sp.is_triple, sp.is_raw
                )
            continue
        if _is_eol(b):
            p = _consume_eol(bytes, p, end)
            code_lines_seen += 1
            raw_lines_seen += 1
            while p < end and code_lines_seen < 16 and raw_lines_seen < 256:
                var q_ind = scan_indent(bytes, p, end)
                var qp = q_ind[0]
                if qp >= end:
                    return False
                if _is_eol(bytes[qp]):
                    p = _consume_eol(bytes, qp, end)
                    raw_lines_seen += 1
                    continue
                if bytes[qp] == UInt8(ord("#")):
                    p = qp
                    while p < end and not _is_eol(bytes[p]):
                        p += 1
                    if p < end:
                        p = _consume_eol(bytes, p, end)
                    raw_lines_seen += 1
                    continue
                if paren_bal > 0:
                    if q_ind[1] <= cur_dec_indent and _is_named_decl_starter(
                        bytes, qp, end
                    ):
                        return True
                    p = qp
                    break
                if q_ind[1] > cur_dec_indent:
                    return False
                if (
                    bytes[qp] == UInt8(ord("@"))
                    and qp + 1 < end
                    and _is_ident_start(bytes[qp + 1])
                ):
                    cur_dec_indent = q_ind[1]
                    p = qp + 1
                    break
                return _is_non_dec_method_recovery_starter(bytes, qp, end)
            continue
        p += 1
    return False


def _is_indented_method_recovery_starter(
    bytes: Span[UInt8, _],
    pos: Int,
    end: Int,
    start_indent: Int,
    open_indent: Int,
) -> Bool:
    """True iff `bytes[pos:]` starts a sibling declaration for indented unclosed-delim recovery.

    Binary `@` (`__matmul__`) can appear on continuation lines inside open delimiters, so
    `@<ident>` only triggers recovery when strictly dedented from `open_indent` and followed
    by a declaration starter.
    """
    if pos >= end or start_indent > open_indent:
        return False
    if bytes[pos] == UInt8(ord("@")):
        if start_indent >= open_indent:
            return False
        return _is_decorator_followed_by_decl(bytes, pos, end, start_indent)
    return _is_non_dec_method_recovery_starter(bytes, pos, end)


def _is_method_recovery_starter(
    bytes: Span[UInt8, _], pos: Int, end: Int
) -> Bool:
    """True iff `bytes[pos:]` begins a declaration starter for indented recovery.
    """
    if pos >= end:
        return False
    if bytes[pos] == UInt8(ord("@")):
        var ls = pos
        while ls > 0 and (
            bytes[ls - 1] == UInt8(ord(" ")) or bytes[ls - 1] == UInt8(ord("\t"))
        ):
            ls -= 1
        if ls > 0 and not _is_eol(bytes[ls - 1]):
            return False
        return _is_decorator_followed_by_decl(
            bytes, pos, end, scan_indent(bytes, ls, pos)[1]
        )
    return _is_non_dec_method_recovery_starter(bytes, pos, end)


# ---------------------------------------------------------------------------
# String & backtick scanning (Mojo 1.3.0 r/b/f/t/triple/raw-backslash aware)
# ---------------------------------------------------------------------------


@fieldwise_init
struct StrPrefix(ImplicitlyCopyable, TrivialRegisterPassable):
    var matched: Bool
    var is_raw: Bool
    var is_bytes: Bool
    var is_fstring: Bool
    var is_tstring: Bool
    var is_triple: Bool
    var quote: UInt8
    var prefix_len: Int

    @always_inline
    def is_interp(self) -> Bool:
        return self.is_fstring or self.is_tstring

    @always_inline
    def token_kind(self) -> SyntaxKind:
        if self.is_tstring:
            return SyntaxKind.TOK_TSTRING
        if self.is_fstring:
            return SyntaxKind.TOK_FSTRING
        if self.is_bytes:
            return SyntaxKind.TOK_BYTES
        if self.is_raw:
            return SyntaxKind.TOK_RAW_STRING
        if self.is_triple:
            return SyntaxKind.TOK_TRIPLE_STRING
        return SyntaxKind.TOK_STRING


def _detect_str_prefix(bytes: Span[UInt8, _], pos: Int, end: Int) -> StrPrefix:
    if pos >= end:
        return StrPrefix(False, False, False, False, False, False, 0, 0)
    var b0 = bytes[pos]
    if _is_quote(b0):
        return StrPrefix(
            True,
            False,
            False,
            False,
            False,
            _is_triple_at(bytes, pos, end, b0),
            b0,
            0,
        )
    if pos + 1 < end and _is_quote(bytes[pos + 1]):
        var q = bytes[pos + 1]
        var tr = _is_triple_at(bytes, pos + 1, end, q)
        if _match_ci(b0, UInt8(ord("r"))):
            return StrPrefix(True, True, False, False, False, tr, q, 1)
        if _match_ci(b0, UInt8(ord("b"))):
            return StrPrefix(True, False, True, False, False, tr, q, 1)
        if _match_ci(b0, UInt8(ord("f"))):
            return StrPrefix(True, False, False, True, False, tr, q, 1)
        if _match_ci(b0, UInt8(ord("t"))):
            return StrPrefix(True, False, False, False, True, tr, q, 1)
    if pos + 2 < end and _is_quote(bytes[pos + 2]):
        var b1 = bytes[pos + 1]
        var q = bytes[pos + 2]
        var tr = _is_triple_at(bytes, pos + 2, end, q)
        var r0 = _match_ci(b0, UInt8(ord("r")))
        var r1 = _match_ci(b1, UInt8(ord("r")))
        if r0 and _match_ci(b1, UInt8(ord("t"))):
            return StrPrefix(True, True, False, False, True, tr, q, 2)
        if _match_ci(b0, UInt8(ord("t"))) and r1:
            return StrPrefix(True, True, False, False, True, tr, q, 2)
        if r0 and _match_ci(b1, UInt8(ord("f"))):
            return StrPrefix(True, True, False, True, False, tr, q, 2)
        if _match_ci(b0, UInt8(ord("f"))) and r1:
            return StrPrefix(True, True, False, True, False, tr, q, 2)
        if r0 and _match_ci(b1, UInt8(ord("b"))):
            return StrPrefix(True, True, True, False, False, tr, q, 2)
        if _match_ci(b0, UInt8(ord("b"))) and r1:
            return StrPrefix(True, True, True, False, False, tr, q, 2)
    return StrPrefix(False, False, False, False, False, False, 0, 0)


def _skip_plain_str(
    bytes: Span[UInt8, _],
    mut pos: Int,
    end: Int,
    quote: UInt8,
    is_triple: Bool,
    is_raw: Bool,
) -> UInt16:
    """Assumes `pos` is right after opening quote(s). Returns error flags."""
    while pos < end:
        var b = bytes[pos]
        if b == UInt8(ord("\\")):
            if is_raw:
                if pos + 1 < end and (
                    bytes[pos + 1] == quote
                    or bytes[pos + 1] == UInt8(ord("\\"))
                ):
                    pos += 2
                elif (
                    not is_triple and pos + 1 < end and _is_eol(bytes[pos + 1])
                ):
                    pos = _consume_eol(bytes, pos + 1, end)
                else:
                    pos += 1
            else:
                if pos + 1 < end and _is_eol(bytes[pos + 1]):
                    pos = _consume_eol(bytes, pos + 1, end)
                elif pos + 1 < end:
                    pos += 2
                else:
                    pos += 1
            continue
        if is_triple:
            if _is_triple_at(bytes, pos, end, quote):
                pos += 3
                return 0
            if _is_eol(b):
                pos = _consume_eol(bytes, pos, end)
            else:
                pos += 1
        else:
            if b == quote:
                pos += 1
                return 0
            if _is_eol(b):
                return FLAG_UNCLOSED_STR
            pos += 1
    if is_triple:
        return FLAG_UNCLOSED_TRIPLE
    return FLAG_UNCLOSED_STR


def _skip_interp_expr(
    bytes: Span[UInt8, _],
    mut pos: Int,
    end: Int,
    is_triple: Bool,
    depth: Int,
    mut unclosed_interp: Bool,
) -> UInt16:
    if depth > 20:
        pos += 1
        unclosed_interp = True
        return FLAG_UNCLOSED_STR
    pos += 1
    var brace_depth = 1
    var paren_depth = 0
    var in_fmt = False
    while pos < end and brace_depth > 0:
        var b = bytes[pos]
        if b == UInt8(ord("{")):
            brace_depth += 1
            pos += 1
        elif b == UInt8(ord("}")):
            brace_depth -= 1
            if brace_depth == 0:
                pos += 1
                return 0
            pos += 1
        elif b == UInt8(ord("(")) or b == UInt8(ord("[")):
            paren_depth += 1
            pos += 1
        elif b == UInt8(ord(")")) or b == UInt8(ord("]")):
            if paren_depth > 0:
                paren_depth -= 1
            pos += 1
        elif (
            brace_depth == 1
            and paren_depth == 0
            and not in_fmt
            and b == UInt8(ord(":"))
            and not (pos + 1 < end and bytes[pos + 1] == UInt8(ord("=")))
        ):
            in_fmt = True
            pos += 1
        elif is_triple and not in_fmt and b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
        elif b == UInt8(ord("\\")):
            if pos + 1 < end and _is_eol(bytes[pos + 1]):
                pos = _consume_eol(bytes, pos + 1, end)
            elif pos + 1 < end:
                pos += 2
            else:
                pos += 1
        elif _is_eol(b):
            if not is_triple:
                unclosed_interp = True
                return FLAG_UNCLOSED_STR
            pos = _consume_eol(bytes, pos, end)
        elif _is_ident_start(b):
            var pfx = _detect_str_prefix(bytes, pos, end)
            if pfx.matched:
                pos += pfx.prefix_len + (3 if pfx.is_triple else 1)
                if pfx.is_interp():
                    var _nested_ui = False
                    var fl = _skip_interp_str_checked(
                        bytes,
                        pos,
                        end,
                        pfx.quote,
                        pfx.is_triple,
                        pfx.is_raw,
                        depth + 1,
                        _nested_ui,
                    )
                    if fl != 0:
                        unclosed_interp = True
                        return fl
                else:
                    var fl = _skip_plain_str(
                        bytes, pos, end, pfx.quote, pfx.is_triple, pfx.is_raw
                    )
                    if fl != 0:
                        unclosed_interp = True
                        return fl
            else:
                pos += 1
                while pos < end and _is_ident_cont(bytes[pos]):
                    pos += 1
        elif _is_quote(b):
            var tr = _is_triple_at(bytes, pos, end, b)
            pos += 3 if tr else 1
            var fl = _skip_plain_str(bytes, pos, end, b, tr, False)
            if fl != 0:
                unclosed_interp = True
                return fl
        else:
            pos += 1
    unclosed_interp = True
    if is_triple:
        return FLAG_UNCLOSED_TRIPLE
    return FLAG_UNCLOSED_STR


def _skip_interp_str(
    bytes: Span[UInt8, _],
    mut pos: Int,
    end: Int,
    quote: UInt8,
    is_triple: Bool,
    is_raw: Bool,
    depth: Int,
) -> UInt16:
    var _ui = False
    return _skip_interp_str_checked(
        bytes, pos, end, quote, is_triple, is_raw, depth, _ui
    )


def _skip_interp_str_checked(
    bytes: Span[UInt8, _],
    mut pos: Int,
    end: Int,
    quote: UInt8,
    is_triple: Bool,
    is_raw: Bool,
    depth: Int,
    mut unclosed_interp: Bool,
) -> UInt16:
    while pos < end:
        var b = bytes[pos]
        if b == UInt8(ord("{")):
            if pos + 1 < end and bytes[pos + 1] == UInt8(ord("{")):
                pos += 2
                continue
            var fl = _skip_interp_expr(
                bytes, pos, end, is_triple, depth, unclosed_interp
            )
            if fl != 0:
                return fl
            continue
        if b == UInt8(ord("}")):
            if pos + 1 < end and bytes[pos + 1] == UInt8(ord("}")):
                pos += 2
                continue
            pos += 1
            continue
        if b == UInt8(ord("\\")):
            if is_raw:
                if pos + 1 < end and (
                    bytes[pos + 1] == quote
                    or bytes[pos + 1] == UInt8(ord("\\"))
                ):
                    pos += 2
                elif (
                    not is_triple and pos + 1 < end and _is_eol(bytes[pos + 1])
                ):
                    pos = _consume_eol(bytes, pos + 1, end)
                else:
                    pos += 1
            else:
                if pos + 1 < end and _is_eol(bytes[pos + 1]):
                    pos = _consume_eol(bytes, pos + 1, end)
                elif pos + 1 < end:
                    pos += 2
                else:
                    pos += 1
            continue
        if is_triple:
            if _is_triple_at(bytes, pos, end, quote):
                pos += 3
                return 0
            if _is_eol(b):
                pos = _consume_eol(bytes, pos, end)
            else:
                pos += 1
        else:
            if b == quote:
                pos += 1
                return 0
            if _is_eol(b):
                return FLAG_UNCLOSED_STR
            pos += 1
    if is_triple:
        return FLAG_UNCLOSED_TRIPLE
    return FLAG_UNCLOSED_STR


def _skip_backtick(bytes: Span[UInt8, _], mut pos: Int, end: Int) -> UInt16:
    pos += 1
    while pos < end:
        var b = bytes[pos]
        if b == UInt8(ord("`")):
            pos += 1
            return 0
        if _is_eol(b):
            return FLAG_UNCLOSED_BACKTICK
        pos += 1
    return FLAG_UNCLOSED_BACKTICK


# ---------------------------------------------------------------------------
# Header classification & logical line scanner (uses inline BracketStack)
# ---------------------------------------------------------------------------


def _classify_header_start(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> UInt8:
    var i = start
    while i < end and _is_ident_cont(bytes[i]):
        i += 1
    if i == start:
        return HDR_NONE
    if _span_eq_kw(bytes, start, i, "async") or _span_eq_kw(
        bytes, start, i, "__async"
    ):
        var j = i
        while j < end and (
            bytes[j] == UInt8(ord(" ")) or bytes[j] == UInt8(ord("\t"))
        ):
            j += 1
        var k = j
        while k < end and _is_ident_cont(bytes[k]):
            k += 1
        if _span_eq_kw(bytes, j, k, "def") or _span_eq_kw(bytes, j, k, "fn"):
            return HDR_DECL_FUNC
        if _span_eq_kw(bytes, j, k, "for") or _span_eq_kw(bytes, j, k, "with"):
            return HDR_COMPOUND
        return HDR_NONE
    if _span_eq_kw(bytes, start, i, "def") or _span_eq_kw(
        bytes, start, i, "fn"
    ):
        return HDR_DECL_FUNC
    if _span_eq_kw(bytes, start, i, "struct") or _span_eq_kw(
        bytes, start, i, "class"
    ):
        return HDR_DECL_STRUCT
    if _span_eq_kw(bytes, start, i, "trait"):
        return HDR_DECL_TRAIT
    if _span_eq_kw(bytes, start, i, "enum") or _span_eq_kw(
        bytes, start, i, "__enum"
    ):
        return HDR_DECL_ENUM
    if _span_eq_kw(bytes, start, i, "union") or _span_eq_kw(
        bytes, start, i, "__union"
    ):
        return HDR_DECL_UNION
    if _span_eq_kw(bytes, start, i, "__extension"):
        return HDR_DECL_EXTENSION
    if _span_eq_kw(bytes, start, i, "alias"):
        return HDR_DECL_ALIAS
    if _span_eq_kw(bytes, start, i, "comptime"):
        var j = i
        while j < end and (
            bytes[j] == UInt8(ord(" ")) or bytes[j] == UInt8(ord("\t"))
        ):
            j += 1
        var k = j
        while k < end and _is_ident_cont(bytes[k]):
            k += 1
        if (
            _span_eq_kw(bytes, j, k, "if")
            or _span_eq_kw(bytes, j, k, "for")
            or _span_eq_kw(bytes, j, k, "guard")
            or _span_eq_kw(bytes, j, k, "__guard")
        ):
            return HDR_COMPOUND
        return HDR_DECL_COMPTIME
    if _span_eq_kw(bytes, start, i, "var"):
        return HDR_DECL_VAR
    if _span_eq_kw(bytes, start, i, "import") or _span_eq_kw(
        bytes, start, i, "from"
    ):
        return HDR_IMPORT
    if (
        _span_eq_kw(bytes, start, i, "if")
        or _span_eq_kw(bytes, start, i, "elif")
        or _span_eq_kw(bytes, start, i, "else")
        or _span_eq_kw(bytes, start, i, "for")
        or _span_eq_kw(bytes, start, i, "while")
        or _span_eq_kw(bytes, start, i, "with")
        or _span_eq_kw(bytes, start, i, "try")
        or _span_eq_kw(bytes, start, i, "except")
        or _span_eq_kw(bytes, start, i, "finally")
        or _span_eq_kw(bytes, start, i, "match")
        or _span_eq_kw(bytes, start, i, "case")
        or _span_eq_kw(bytes, start, i, "__match")
        or _span_eq_kw(bytes, start, i, "guard")
        or _span_eq_kw(bytes, start, i, "__guard")
    ):
        return HDR_COMPOUND
    return HDR_NONE


@always_inline
def _header_takes_block(header_kind: UInt8) -> Bool:
    return (
        header_kind == HDR_DECL_FUNC
        or header_kind == HDR_DECL_STRUCT
        or header_kind == HDR_DECL_TRAIT
        or header_kind == HDR_DECL_ENUM
        or header_kind == HDR_DECL_UNION
        or header_kind == HDR_DECL_EXTENSION
        or header_kind == HDR_COMPOUND
    )


@fieldwise_init
struct LineInfo(Copyable, ImplicitlyCopyable, Movable):
    var start: Int
    var end: Int
    var kind: UInt8
    var indent_cols: Int
    var is_decorator: Bool
    var header_kind: UInt8
    var has_block_colon: Bool
    var has_inline_suite: Bool
    var flags: UInt16


def scan_indent(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Tuple[Int, Int, UInt16]:
    """Return `(pos_after_ws, indent_cols, indent_flags)` using 8-column tab stops.
    """
    var pos = start
    var cols = 0
    var has_sp = False
    var has_tab = False
    while pos < end:
        var b = bytes[pos]
        if b == UInt8(ord(" ")):
            has_sp = True
            cols += 1
            pos += 1
        elif b == UInt8(ord("\t")):
            has_tab = True
            cols += 8 - (cols % 8)
            pos += 1
        else:
            break
    var flags: UInt16 = 0
    if has_tab:
        flags |= FLAG_HAS_TAB
        if has_sp:
            flags |= FLAG_MIXED_INDENT
    return (pos, cols, flags)


def scan_logical_line(
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    allow_col0_recovery: Bool = True,
) -> LineInfo:
    """Scan one complete logical line using an inline 16-byte bracket stack."""
    var ind = scan_indent(bytes, start, end)
    var pos = ind[0]
    var indent_cols = ind[1]
    var flags = ind[2]

    if pos >= end:
        return LineInfo(
            start,
            end,
            LINE_BLANK,
            indent_cols,
            False,
            HDR_NONE,
            False,
            False,
            flags | FLAG_EOF_NO_NL,
        )

    var b0 = bytes[pos]
    if _is_eol(b0):
        pos = _consume_eol(bytes, pos, end)
        return LineInfo(
            start,
            pos,
            LINE_BLANK,
            indent_cols,
            False,
            HDR_NONE,
            False,
            False,
            flags,
        )
    if b0 == UInt8(ord("#")):
        while pos < end and not _is_eol(bytes[pos]):
            pos += 1
        if pos < end:
            pos = _consume_eol(bytes, pos, end)
        else:
            flags |= FLAG_EOF_NO_NL
        return LineInfo(
            start,
            pos,
            LINE_COMMENT,
            indent_cols,
            False,
            HDR_NONE,
            False,
            False,
            flags,
        )

    var is_decorator = b0 == UInt8(ord("@")) and (
        pos + 1 >= end or bytes[pos + 1] != UInt8(ord("="))
    )
    var header_kind = HDR_NONE if is_decorator else _classify_header_start(
        bytes, pos, end
    )

    var bstack = BracketStack()
    var last_sig_byte: UInt8 = 0
    var saw_depth0_colon = False
    var saw_token_after_d0_colon = False
    var ends_with_nl = False
    var at_phys_line_start = False

    while pos < end:
        if allow_col0_recovery and at_phys_line_start and not bstack.is_empty():
            var recover_here = is_col0_top_level_decl_starter(bytes, pos, end)
            if not recover_here and indent_cols > 0:
                var q_ind = scan_indent(bytes, pos, end)
                if (
                    q_ind[0] < end
                    and q_ind[1] <= indent_cols
                    and _is_indented_method_recovery_starter(
                        bytes, q_ind[0], end, q_ind[1], indent_cols
                    )
                ):
                    recover_here = True
            if recover_here:
                flags |= (
                    FLAG_UNCLOSED_DELIM | FLAG_COL0_RECOVERY | FLAG_HAS_ERROR
                )
                bstack.clear()
                ends_with_nl = True
                break

        var b = bytes[pos]
        if b == UInt8(ord(" ")) or b == UInt8(ord("\t")):
            at_phys_line_start = False
            pos += 1
            continue
        if _is_eol(b):
            pos = _consume_eol(bytes, pos, end)
            if bstack.is_empty():
                ends_with_nl = True
                break
            at_phys_line_start = True
            continue
        at_phys_line_start = False
        if b == UInt8(ord("\\")):
            if pos + 1 < end and _is_eol(bytes[pos + 1]):
                flags |= FLAG_HAS_CONTINUATION
                pos = _consume_eol(bytes, pos + 1, end)
                if pos >= end:
                    flags |= FLAG_TRAILING_CONTINUATION | FLAG_EOF_NO_NL
                continue
            pos += 1
            last_sig_byte = b
            if saw_depth0_colon:
                saw_token_after_d0_colon = True
            continue
        if b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("`")):
            var fl = _skip_backtick(bytes, pos, end)
            flags |= fl
            last_sig_byte = UInt8(ord("a"))
            if saw_depth0_colon:
                saw_token_after_d0_colon = True
            continue
        if _is_quote(b):
            var tr = _is_triple_at(bytes, pos, end, b)
            if tr:
                flags |= FLAG_HAS_TRIPLE
            pos += 3 if tr else 1
            var fl = _skip_plain_str(bytes, pos, end, b, tr, False)
            flags |= fl
            last_sig_byte = b
            if saw_depth0_colon:
                saw_token_after_d0_colon = True
            continue
        if _is_ident_start(b):
            var pfx = _detect_str_prefix(bytes, pos, end)
            if pfx.matched:
                if pfx.is_triple:
                    flags |= FLAG_HAS_TRIPLE
                if pfx.is_raw:
                    flags |= FLAG_STR_RAW
                pos += pfx.prefix_len + (3 if pfx.is_triple else 1)
                var fl: UInt16
                if pfx.is_interp():
                    fl = _skip_interp_str(
                        bytes, pos, end, pfx.quote, pfx.is_triple, pfx.is_raw, 0
                    )
                else:
                    fl = _skip_plain_str(
                        bytes, pos, end, pfx.quote, pfx.is_triple, pfx.is_raw
                    )
                flags |= fl
                last_sig_byte = pfx.quote
            else:
                pos += 1
                while pos < end and _is_ident_cont(bytes[pos]):
                    pos += 1
                last_sig_byte = UInt8(ord("a"))
            if saw_depth0_colon:
                saw_token_after_d0_colon = True
            continue
        if b == UInt8(ord("(")) or b == UInt8(ord("[")) or b == UInt8(ord("{")):
            bstack.push(b)
            last_sig_byte = b
            if saw_depth0_colon:
                saw_token_after_d0_colon = True
            pos += 1
            continue
        if b == UInt8(ord(")")) or b == UInt8(ord("]")) or b == UInt8(ord("}")):
            if not bstack.is_empty():
                if not _bracket_match(bstack.top(), b):
                    flags |= FLAG_MISMATCH_DELIM
                _ = bstack.pop()
            else:
                flags |= FLAG_MISMATCH_DELIM
            last_sig_byte = b
            if saw_depth0_colon:
                saw_token_after_d0_colon = True
            pos += 1
            continue
        if b == UInt8(ord(":")):
            if bstack.is_empty() and _header_takes_block(header_kind):
                var is_walrus = pos + 1 < end and bytes[pos + 1] == UInt8(
                    ord("=")
                )
                if not is_walrus and not saw_depth0_colon:
                    saw_depth0_colon = True
                    last_sig_byte = b
                    pos += 1
                    continue
                if is_walrus:
                    pos += 2
                    last_sig_byte = UInt8(ord("="))
                    if saw_depth0_colon:
                        saw_token_after_d0_colon = True
                    continue
            last_sig_byte = b
            if saw_depth0_colon:
                saw_token_after_d0_colon = True
            pos += 1
            continue

        last_sig_byte = b
        if saw_depth0_colon:
            saw_token_after_d0_colon = True
        pos += 1

    if not bstack.is_empty():
        flags |= FLAG_UNCLOSED_DELIM
    if (flags & FLAG_HAS_LEX_ERROR) != 0:
        flags |= FLAG_HAS_ERROR
    if pos >= end and not ends_with_nl:
        flags |= FLAG_EOF_NO_NL

    var has_block_colon = (
        _header_takes_block(header_kind)
        and saw_depth0_colon
        and not saw_token_after_d0_colon
        and last_sig_byte == UInt8(ord(":"))
    )
    var has_inline_suite = (
        _header_takes_block(header_kind)
        and saw_depth0_colon
        and saw_token_after_d0_colon
    )
    return LineInfo(
        start,
        pos,
        LINE_CODE,
        indent_cols,
        is_decorator,
        header_kind,
        has_block_colon,
        has_inline_suite,
        flags,
    )


def peek_next_code_indent(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Tuple[Bool, Int, Int]:
    """Skip blank/comment lines; return `(found_code, code_indent, code_start_pos)`.
    """
    var p = start
    while p < end:
        var ind = scan_indent(bytes, p, end)
        var q = ind[0]
        if q >= end:
            return (False, 0, end)
        var b = bytes[q]
        if _is_eol(b):
            p = _consume_eol(bytes, q, end)
            continue
        if b == UInt8(ord("#")):
            while q < end and not _is_eol(bytes[q]):
                q += 1
            p = _consume_eol(bytes, q, end)
            continue
        return (True, ind[1], p)
    return (False, 0, end)


def skip_indented_body(
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    body_indent: Int,
) -> Tuple[Int, UInt16]:
    """Fast LazyParsing body-skip returning `(body_end, flags)` matching full block flags.
    """
    var p = start
    var last_in_block = start
    var flags: UInt16 = 0
    var pending_blank_flags: UInt16 = 0
    while p < end:
        var line = scan_logical_line(bytes, p, end)
        if line.kind == LINE_BLANK:
            pending_blank_flags |= line.flags
            p = line.end
            continue
        if line.indent_cols < body_indent:
            break
        flags |= pending_blank_flags | line.flags
        pending_blank_flags = 0
        last_in_block = line.end
        p = line.end
    return (last_in_block, flags)


def find_body_end(
    bytes: Span[UInt8, _], start: Int, end: Int, body_indent: Int
) -> Int:
    """Locate the end byte offset of an indented block (excluding trailing blank lines).
    """
    var p = start
    var last_in_block = start
    while p < end:
        var ind = scan_indent(bytes, p, end)
        var q = ind[0]
        if q >= end:
            break
        var b = bytes[q]
        if _is_eol(b):
            p = _consume_eol(bytes, q, end)
            continue
        if b == UInt8(ord("#")):
            while q < end and not _is_eol(bytes[q]):
                q += 1
            p = _consume_eol(bytes, q, end)
            if ind[1] >= body_indent:
                last_in_block = p
            continue
        if ind[1] < body_indent:
            break
        var line = scan_logical_line(bytes, p, end)
        last_in_block = line.end
        p = line.end
    return last_in_block


# ---------------------------------------------------------------------------
# Number & punctuator scanners (exact SyntaxKind classification)
# ---------------------------------------------------------------------------


def _scan_number(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Tuple[Int, SyntaxKind]:
    var p = start
    var is_float = False
    if p < end and bytes[p] == UInt8(ord(".")):
        is_float = True
        p += 1
        while p < end and (_is_digit(bytes[p]) or bytes[p] == UInt8(ord("_"))):
            p += 1
    elif (
        p + 1 < end
        and bytes[p] == UInt8(ord("0"))
        and (
            _match_ci(bytes[p + 1], UInt8(ord("x")))
            or _match_ci(bytes[p + 1], UInt8(ord("b")))
            or _match_ci(bytes[p + 1], UInt8(ord("o")))
        )
    ):
        p += 2
        while p < end and (
            _is_digit(bytes[p])
            or _is_alpha(bytes[p])
            or bytes[p] == UInt8(ord("_"))
        ):
            p += 1
        return (p, SyntaxKind.TOK_INT)
    else:
        while p < end and (_is_digit(bytes[p]) or bytes[p] == UInt8(ord("_"))):
            p += 1
        if p < end and bytes[p] == UInt8(ord(".")):
            if p + 1 < end and bytes[p + 1] == UInt8(ord(".")):
                return (p, SyntaxKind.TOK_INT)
            is_float = True
            p += 1
            while p < end and (
                _is_digit(bytes[p]) or bytes[p] == UInt8(ord("_"))
            ):
                p += 1
    if p < end and _match_ci(bytes[p], UInt8(ord("e"))):
        var q = p + 1
        if q < end and (
            bytes[q] == UInt8(ord("+")) or bytes[q] == UInt8(ord("-"))
        ):
            q += 1
        if q < end and _is_digit(bytes[q]):
            is_float = True
            p = q
            while p < end and (
                _is_digit(bytes[p]) or bytes[p] == UInt8(ord("_"))
            ):
                p += 1
    if p < end and _match_ci(bytes[p], UInt8(ord("j"))):
        is_float = True
        p += 1
    return (p, SyntaxKind.TOK_FLOAT if is_float else SyntaxKind.TOK_INT)


def _scan_punct(
    bytes: Span[UInt8, _], pos: Int, end: Int
) -> Tuple[Int, SyntaxKind]:
    var b = bytes[pos]
    var b1: UInt8 = bytes[pos + 1] if pos + 1 < end else 0
    var b2: UInt8 = bytes[pos + 2] if pos + 2 < end else 0

    # 3-char punctuators
    if b == UInt8(ord(".")) and b1 == UInt8(ord(".")) and b2 == UInt8(ord(".")):
        return (pos + 3, SyntaxKind.ELLIPSIS)
    if b == UInt8(ord("*")) and b1 == UInt8(ord("*")) and b2 == UInt8(ord("=")):
        return (pos + 3, SyntaxKind.STAR_STAR_EQ)
    if b == UInt8(ord("/")) and b1 == UInt8(ord("/")) and b2 == UInt8(ord("=")):
        return (pos + 3, SyntaxKind.SLASH_SLASH_EQ)
    if b == UInt8(ord("<")) and b1 == UInt8(ord("<")) and b2 == UInt8(ord("=")):
        return (pos + 3, SyntaxKind.LSHIFT_EQ)
    if b == UInt8(ord(">")) and b1 == UInt8(ord(">")) and b2 == UInt8(ord("=")):
        return (pos + 3, SyntaxKind.RSHIFT_EQ)

    # 2-char punctuators
    if b1 == UInt8(ord("=")):
        if b == UInt8(ord("!")):
            return (pos + 2, SyntaxKind.NEQ)
        if b == UInt8(ord("%")):
            return (pos + 2, SyntaxKind.PERCENT_EQ)
        if b == UInt8(ord("&")):
            return (pos + 2, SyntaxKind.AMP_EQ)
        if b == UInt8(ord("*")):
            return (pos + 2, SyntaxKind.STAR_EQ)
        if b == UInt8(ord("+")):
            return (pos + 2, SyntaxKind.PLUS_EQ)
        if b == UInt8(ord("-")):
            return (pos + 2, SyntaxKind.MINUS_EQ)
        if b == UInt8(ord("/")):
            return (pos + 2, SyntaxKind.SLASH_EQ)
        if b == UInt8(ord(":")):
            return (pos + 2, SyntaxKind.COLON_EQ)
        if b == UInt8(ord("<")):
            return (pos + 2, SyntaxKind.LEQ)
        if b == UInt8(ord("=")):
            return (pos + 2, SyntaxKind.EQ_EQ)
        if b == UInt8(ord(">")):
            return (pos + 2, SyntaxKind.GEQ)
        if b == UInt8(ord("@")):
            return (pos + 2, SyntaxKind.AT_EQ)
        if b == UInt8(ord("^")):
            return (pos + 2, SyntaxKind.CARET_EQ)
        if b == UInt8(ord("|")):
            return (pos + 2, SyntaxKind.PIPE_EQ)
    if b == UInt8(ord("-")) and b1 == UInt8(ord(">")):
        return (pos + 2, SyntaxKind.ARROW)
    if b == UInt8(ord("*")) and b1 == UInt8(ord("*")):
        return (pos + 2, SyntaxKind.STAR_STAR)
    if b == UInt8(ord("/")) and b1 == UInt8(ord("/")):
        return (pos + 2, SyntaxKind.SLASH_SLASH)
    if b == UInt8(ord("<")) and b1 == UInt8(ord("<")):
        return (pos + 2, SyntaxKind.LSHIFT)
    if b == UInt8(ord(">")) and b1 == UInt8(ord(">")):
        return (pos + 2, SyntaxKind.RSHIFT)
    if b == UInt8(ord("<")) and b1 == UInt8(ord(">")):
        return (pos + 2, SyntaxKind.NEQ_DIAMOND)

    # 1-char punctuators
    if b == UInt8(ord("%")):
        return (pos + 1, SyntaxKind.PERCENT)
    if b == UInt8(ord("&")):
        return (pos + 1, SyntaxKind.AMP)
    if b == UInt8(ord("(")):
        return (pos + 1, SyntaxKind.L_PAREN)
    if b == UInt8(ord(")")):
        return (pos + 1, SyntaxKind.R_PAREN)
    if b == UInt8(ord("*")):
        return (pos + 1, SyntaxKind.STAR)
    if b == UInt8(ord("+")):
        return (pos + 1, SyntaxKind.PLUS)
    if b == UInt8(ord(",")):
        return (pos + 1, SyntaxKind.COMMA)
    if b == UInt8(ord("-")):
        return (pos + 1, SyntaxKind.MINUS)
    if b == UInt8(ord(".")):
        return (pos + 1, SyntaxKind.DOT)
    if b == UInt8(ord("/")):
        return (pos + 1, SyntaxKind.SLASH)
    if b == UInt8(ord(":")):
        return (pos + 1, SyntaxKind.COLON)
    if b == UInt8(ord(";")):
        return (pos + 1, SyntaxKind.SEMI)
    if b == UInt8(ord("<")):
        return (pos + 1, SyntaxKind.LESS)
    if b == UInt8(ord("=")):
        return (pos + 1, SyntaxKind.EQUAL)
    if b == UInt8(ord(">")):
        return (pos + 1, SyntaxKind.GREATER)
    if b == UInt8(ord("@")):
        return (pos + 1, SyntaxKind.AT)
    if b == UInt8(ord("[")):
        return (pos + 1, SyntaxKind.L_BRACKET)
    if b == UInt8(ord("]")):
        return (pos + 1, SyntaxKind.R_BRACKET)
    if b == UInt8(ord("^")):
        return (pos + 1, SyntaxKind.CARET)
    if b == UInt8(ord("{")):
        return (pos + 1, SyntaxKind.L_BRACE)
    if b == UInt8(ord("|")):
        return (pos + 1, SyntaxKind.PIPE)
    if b == UInt8(ord("}")):
        return (pos + 1, SyntaxKind.R_BRACE)
    if b == UInt8(ord("~")):
        return (pos + 1, SyntaxKind.TILDE)
    if b == UInt8(ord("\\")):
        return (pos + 1, SyntaxKind.BACKSLASH)
    return (pos + 1, SyntaxKind.ERROR)


# ---------------------------------------------------------------------------
# Lossless GreenArena tokenizer (retains every single byte + trivia)
# ---------------------------------------------------------------------------


def tokenize_range(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    mut out: List[GreenHandle],
    mut diags: List[SyntaxDiagnostic],
    base_line: UInt32 = 0,
    allow_col0_recovery: Bool = True,
):
    """Losslessly tokenize `bytes[start:end]` into interned GreenHandles."""
    var pos = start
    var line = base_line
    var line_start = start
    var bstack = BracketStack()
    var at_phys_line_start = True
    var cur_line_indent = 0
    var open_line_indent = 0

    while pos < end:
        if allow_col0_recovery and at_phys_line_start and not bstack.is_empty():
            var recover_here = is_col0_top_level_decl_starter(bytes, pos, end)
            var recover_msg: StaticString = (
                "unclosed delimiter before top-level declaration"
            )
            if not recover_here and open_line_indent > 0:
                var q_ind = scan_indent(bytes, pos, end)
                if (
                    q_ind[0] < end
                    and q_ind[1] <= open_line_indent
                    and _is_indented_method_recovery_starter(
                        bytes, q_ind[0], end, q_ind[1], open_line_indent
                    )
                ):
                    recover_here = True
                    recover_msg = "unclosed delimiter before declaration"
            if recover_here:
                var err_tok = arena.intern_empty_token(
                    SyntaxKind.ERROR,
                    FLAG_COL0_RECOVERY | FLAG_UNCLOSED_DELIM | FLAG_HAS_ERROR,
                )
                out.append(err_tok)
                diags.append(
                    SyntaxDiagnostic(
                        "E-LEX-UNCLOSED-DELIM",
                        recover_msg,
                        UInt32(pos),
                        UInt32(pos),
                        line,
                        UInt32(pos - line_start),
                    )
                )
                bstack.clear()
                open_line_indent = 0
                cur_line_indent = 0

        var b = bytes[pos]
        if b == UInt8(ord(" ")) or b == UInt8(ord("\t")):
            var was_line_start = at_phys_line_start
            at_phys_line_start = False
            var s = pos
            pos += 1
            while pos < end and (
                bytes[pos] == UInt8(ord(" ")) or bytes[pos] == UInt8(ord("\t"))
            ):
                pos += 1
            if was_line_start and bstack.is_empty():
                cur_line_indent = scan_indent(bytes, s, pos)[1]
            out.append(
                arena.intern_token_bytes_with_nl(
                    SyntaxKind.TOK_WS, 0, bytes[s:pos], 0
                )
            )
            continue
        if _is_eol(b):
            var s = pos
            pos = _consume_eol(bytes, pos, end)
            out.append(
                arena.intern_token_bytes_with_nl(
                    SyntaxKind.TOK_NEWLINE, 0, bytes[s:pos], 1
                )
            )
            line += 1
            line_start = pos
            at_phys_line_start = True
            if bstack.is_empty():
                cur_line_indent = 0
            continue
        at_phys_line_start = False
        if b == UInt8(ord("\\")):
            if pos + 1 < end and _is_eol(bytes[pos + 1]):
                var s = pos
                pos = _consume_eol(bytes, pos + 1, end)
                out.append(
                    arena.intern_token_bytes_with_nl(
                        SyntaxKind.TOK_CONTINUATION,
                        FLAG_HAS_CONTINUATION,
                        bytes[s:pos],
                        1,
                    )
                )
                line += 1
                line_start = pos
                continue
            out.append(
                arena.intern_token_bytes_with_nl(
                    SyntaxKind.BACKSLASH, 0, bytes[pos : pos + 1], 0
                )
            )
            pos += 1
            continue
        if b == UInt8(ord("#")):
            var s = pos
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            out.append(
                arena.intern_token_bytes_with_nl(
                    SyntaxKind.TOK_COMMENT, 0, bytes[s:pos], 0
                )
            )
            continue
        if b == UInt8(ord("`")):
            var s = pos
            var fl = _skip_backtick(bytes, pos, end)
            if fl != 0:
                fl |= FLAG_HAS_ERROR
                diags.append(
                    SyntaxDiagnostic(
                        "E-LEX-UNCLOSED-BACKTICK",
                        "unterminated backtick identifier",
                        UInt32(s),
                        UInt32(pos),
                        line,
                        UInt32(s - line_start),
                    )
                )
            out.append(
                arena.intern_token_bytes_with_nl(
                    SyntaxKind.TOK_BACKTICK, fl, bytes[s:pos], 0
                )
            )
            continue
        if _is_quote(b):
            var s = pos
            var tr = _is_triple_at(bytes, pos, end, b)
            pos += 3 if tr else 1
            var fl = _skip_plain_str(bytes, pos, end, b, tr, False)
            if tr:
                fl |= FLAG_HAS_TRIPLE
            if (fl & FLAG_HAS_LEX_ERROR) != 0:
                fl |= FLAG_HAS_ERROR
                diags.append(
                    SyntaxDiagnostic(
                        "E-LEX-UNCLOSED-STR",
                        "unterminated string literal",
                        UInt32(s),
                        UInt32(pos),
                        line,
                        UInt32(s - line_start),
                    )
                )
            var tok_kind = (
                SyntaxKind.TOK_TRIPLE_STRING if tr else SyntaxKind.TOK_STRING
            )
            var nl = count_newlines(bytes[s:pos]) if tr else UInt32(0)
            out.append(
                arena.intern_token_bytes_with_nl(tok_kind, fl, bytes[s:pos], nl)
            )
            if nl > 0:
                line += nl
            continue
        if _is_ident_start(b):
            var pfx = _detect_str_prefix(bytes, pos, end)
            if pfx.matched:
                var s = pos
                pos += pfx.prefix_len + (3 if pfx.is_triple else 1)
                var fl: UInt16
                var _unclosed_interp = False
                if pfx.is_interp():
                    fl = _skip_interp_str_checked(
                        bytes,
                        pos,
                        end,
                        pfx.quote,
                        pfx.is_triple,
                        pfx.is_raw,
                        0,
                        _unclosed_interp,
                    )
                else:
                    fl = _skip_plain_str(
                        bytes, pos, end, pfx.quote, pfx.is_triple, pfx.is_raw
                    )
                if pfx.is_triple:
                    fl |= FLAG_HAS_TRIPLE
                if pfx.is_raw:
                    fl |= FLAG_STR_RAW
                if (fl & FLAG_HAS_LEX_ERROR) != 0:
                    fl |= FLAG_HAS_ERROR
                    var _str_err_msg = String("unterminated string literal")
                    if pfx.is_tstring:
                        # upstream: Mojo/lib/MojoParser/Lexer.cpp:928-931
                        if (
                            not _unclosed_interp
                            and pos < end
                            and _is_eol(bytes[pos])
                        ):
                            _str_err_msg = String(
                                "t-string cannot contain unescaped newline (use"
                                " triple quotes or escape as \\n)"
                            )
                        else:
                            _str_err_msg = String(
                                "unterminated t-string (missing closing quote)"
                            )
                    diags.append(
                        SyntaxDiagnostic(
                            "E-LEX-UNCLOSED-STR",
                            _str_err_msg,
                            UInt32(s),
                            UInt32(pos),
                            line,
                            UInt32(s - line_start),
                        )
                    )
                var nl = count_newlines(bytes[s:pos]) if (
                    pfx.is_triple or pfx.is_interp()
                ) else UInt32(0)
                out.append(
                    arena.intern_token_bytes_with_nl(
                        pfx.token_kind(), fl, bytes[s:pos], nl
                    )
                )
                if nl > 0:
                    line += nl
                continue
            var s = pos
            pos += 1
            while pos < end and _is_ident_cont(bytes[pos]):
                pos += 1
            var kind = lookup_keyword(bytes, s, pos)
            out.append(
                arena.intern_token_bytes_with_nl(kind, 0, bytes[s:pos], 0)
            )
            continue
        if _is_digit(b) or (
            b == UInt8(ord(".")) and pos + 1 < end and _is_digit(bytes[pos + 1])
        ):
            var s = pos
            var num = _scan_number(bytes, s, end)
            pos = num[0]
            out.append(
                arena.intern_token_bytes_with_nl(num[1], 0, bytes[s:pos], 0)
            )
            continue
        if b < 128:
            var s = pos
            var p = _scan_punct(bytes, s, end)
            pos = p[0]
            var pk = p[1]
            var fl: UInt16 = 0
            if pk.is_open_delim():
                if bstack.is_empty():
                    open_line_indent = cur_line_indent
                bstack.push(b)
            elif pk.is_close_delim():
                if not bstack.is_empty():
                    if not _bracket_match(bstack.top(), b):
                        fl |= FLAG_MISMATCH_DELIM | FLAG_HAS_ERROR
                        diags.append(
                            SyntaxDiagnostic(
                                "E-LEX-MISMATCH-DELIM",
                                "mismatched closing delimiter",
                                UInt32(s),
                                UInt32(pos),
                                line,
                                UInt32(s - line_start),
                            )
                        )
                    _ = bstack.pop()
                else:
                    fl |= FLAG_MISMATCH_DELIM | FLAG_HAS_ERROR
                    diags.append(
                        SyntaxDiagnostic(
                            "E-LEX-MISMATCH-DELIM",
                            "unexpected closing delimiter",
                            UInt32(s),
                            UInt32(pos),
                            line,
                            UInt32(s - line_start),
                        )
                    )
            elif pk == SyntaxKind.ERROR:
                fl |= FLAG_HAS_ERROR
                diags.append(
                    SyntaxDiagnostic(
                        "E-LEX-INVALID-CHAR",
                        "unexpected character in source",
                        UInt32(s),
                        UInt32(pos),
                        line,
                        UInt32(s - line_start),
                    )
                )
            out.append(
                arena.intern_token_bytes_with_nl(pk, fl, bytes[s:pos], 0)
            )
            continue
        # Non-ASCII UTF-8 bytes outside string/comment: retain losslessly as ERROR.
        var s = pos
        pos += 1
        while pos < end and bytes[pos] >= 128:
            pos += 1
        out.append(
            arena.intern_token_bytes_with_nl(
                SyntaxKind.ERROR, FLAG_HAS_ERROR, bytes[s:pos], 0
            )
        )
        diags.append(
            SyntaxDiagnostic(
                "E-LEX-INVALID-CHAR",
                "non-ASCII bytes outside string or comment",
                UInt32(s),
                UInt32(pos),
                line,
                UInt32(s - line_start),
            )
        )


# ---------------------------------------------------------------------------
# Standalone indentation-aware token stream (emits INDENT / DEDENT / ERROR)
# ---------------------------------------------------------------------------


@fieldwise_init
struct LexToken(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var kind: SyntaxKind
    var start_byte: UInt32
    var end_byte: UInt32
    var line: UInt32
    var col: UInt32
    var flags: UInt16


struct LexOutput(Copyable, Movable):
    var tokens: List[LexToken]
    var diagnostics: List[SyntaxDiagnostic]

    def __init__(out self):
        self.tokens = List[LexToken]()
        self.diagnostics = List[SyntaxDiagnostic]()

    def __init__(out self, *, copy: Self):
        self.tokens = copy.tokens.copy()
        self.diagnostics = copy.diagnostics.copy()


def lex_source(source: String) -> LexOutput:
    """Indentation-aware Mojo 1.3.0 lexer emitting INDENT/DEDENT and col-0 recovery.
    """
    var out = LexOutput()
    var bytes = source.as_bytes()
    var end = len(bytes)
    var pos = 0
    var line: UInt32 = 0
    var line_start = 0
    var at_logical_start = True
    var bstack = BracketStack()
    var indent_stack = List[Int]()
    indent_stack.append(0)
    var saw_style: UInt8 = 0  # 0=none, 1=spaces, 2=tabs
    var cur_line_indent = 0
    var open_line_indent = 0

    while pos < end:
        if not bstack.is_empty() and pos == line_start:
            var recover_here = is_col0_top_level_decl_starter(bytes, pos, end)
            var recover_msg: StaticString = (
                "unclosed delimiter before top-level declaration"
            )
            if not recover_here and open_line_indent > 0:
                var q_ind = scan_indent(bytes, pos, end)
                if (
                    q_ind[0] < end
                    and q_ind[1] <= open_line_indent
                    and _is_indented_method_recovery_starter(
                        bytes, q_ind[0], end, q_ind[1], open_line_indent
                    )
                ):
                    recover_here = True
                    recover_msg = "unclosed delimiter before declaration"
            if recover_here:
                out.diagnostics.append(
                    SyntaxDiagnostic(
                        "E-LEX-UNCLOSED-DELIM",
                        recover_msg,
                        UInt32(pos),
                        UInt32(pos),
                        line,
                        0,
                    )
                )
                out.tokens.append(
                    LexToken(
                        SyntaxKind.ERROR,
                        UInt32(pos),
                        UInt32(pos),
                        line,
                        0,
                        FLAG_COL0_RECOVERY
                        | FLAG_UNCLOSED_DELIM
                        | FLAG_HAS_ERROR,
                    )
                )
                bstack.clear()
                open_line_indent = 0
                at_logical_start = True

        if at_logical_start and bstack.is_empty():
            var ind = scan_indent(bytes, pos, end)
            var next_pos = ind[0]
            var ind_cols = ind[1]
            var ind_flags = ind[2]
            cur_line_indent = ind_cols
            if next_pos < end and _is_eol(bytes[next_pos]):
                var eol_end = _consume_eol(bytes, next_pos, end)
                pos = eol_end
                line += 1
                line_start = pos
                continue
            if next_pos < end and bytes[next_pos] == UInt8(ord("#")):
                pos = next_pos
                while pos < end and not _is_eol(bytes[pos]):
                    pos += 1
                if pos < end:
                    pos = _consume_eol(bytes, pos, end)
                    line += 1
                    line_start = pos
                continue
            if next_pos >= end:
                break

            if (ind_flags & FLAG_MIXED_INDENT) != 0:
                out.diagnostics.append(
                    SyntaxDiagnostic(
                        "E-LEX-MIXED-INDENT",
                        "mixed tabs and spaces in indentation",
                        UInt32(pos),
                        UInt32(next_pos),
                        line,
                        0,
                    )
                )
            elif next_pos > pos:
                var cur_style: UInt8 = (
                    2 if (ind_flags & FLAG_HAS_TAB) != 0 else 1
                )
                if saw_style == 0:
                    saw_style = cur_style
                elif saw_style != cur_style:
                    out.diagnostics.append(
                        SyntaxDiagnostic(
                            "E-LEX-MIXED-INDENT",
                            "inconsistent tabs and spaces across lines",
                            UInt32(pos),
                            UInt32(next_pos),
                            line,
                            0,
                        )
                    )

            var top = indent_stack[len(indent_stack) - 1]
            if ind_cols > top:
                indent_stack.append(ind_cols)
                out.tokens.append(
                    LexToken(
                        SyntaxKind.TOK_INDENT,
                        UInt32(pos),
                        UInt32(next_pos),
                        line,
                        UInt32(next_pos - line_start),
                        ind_flags,
                    )
                )
            else:
                while ind_cols < indent_stack[len(indent_stack) - 1]:
                    _ = indent_stack.pop()
                    out.tokens.append(
                        LexToken(
                            SyntaxKind.TOK_DEDENT,
                            UInt32(pos),
                            UInt32(next_pos),
                            line,
                            UInt32(next_pos - line_start),
                            0,
                        )
                    )
                if ind_cols != indent_stack[len(indent_stack) - 1]:
                    out.diagnostics.append(
                        SyntaxDiagnostic(
                            "E-LEX-BAD-DEDENT",
                            "dedent does not match any outer indentation level",
                            UInt32(pos),
                            UInt32(next_pos),
                            line,
                            0,
                        )
                    )
            pos = next_pos
            at_logical_start = False
            continue

        var b = bytes[pos]
        if b == UInt8(ord(" ")) or b == UInt8(ord("\t")):
            pos += 1
            continue
        if _is_eol(b):
            var s = pos
            pos = _consume_eol(bytes, pos, end)
            if bstack.is_empty():
                out.tokens.append(
                    LexToken(
                        SyntaxKind.TOK_NEWLINE,
                        UInt32(s),
                        UInt32(pos),
                        line,
                        UInt32(s - line_start),
                        0,
                    )
                )
                at_logical_start = True
            line += 1
            line_start = pos
            continue
        if b == UInt8(ord("\\")):
            if pos + 1 < end and _is_eol(bytes[pos + 1]):
                pos = _consume_eol(bytes, pos + 1, end)
                line += 1
                line_start = pos
                continue
            out.tokens.append(
                LexToken(
                    SyntaxKind.BACKSLASH,
                    UInt32(pos),
                    UInt32(pos + 1),
                    line,
                    UInt32(pos - line_start),
                    0,
                )
            )
            pos += 1
            continue
        if b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("`")):
            var s = pos
            var fl = _skip_backtick(bytes, pos, end)
            if fl != 0:
                fl |= FLAG_HAS_ERROR
                out.diagnostics.append(
                    SyntaxDiagnostic(
                        "E-LEX-UNCLOSED-BACKTICK",
                        "unterminated backtick identifier",
                        UInt32(s),
                        UInt32(pos),
                        line,
                        UInt32(s - line_start),
                    )
                )
            out.tokens.append(
                LexToken(
                    SyntaxKind.TOK_BACKTICK,
                    UInt32(s),
                    UInt32(pos),
                    line,
                    UInt32(s - line_start),
                    fl,
                )
            )
            continue
        if _is_quote(b):
            var s = pos
            var tr = _is_triple_at(bytes, pos, end, b)
            pos += 3 if tr else 1
            var fl = _skip_plain_str(bytes, pos, end, b, tr, False)
            if tr:
                fl |= FLAG_HAS_TRIPLE
            if (fl & FLAG_HAS_LEX_ERROR) != 0:
                fl |= FLAG_HAS_ERROR
                out.diagnostics.append(
                    SyntaxDiagnostic(
                        "E-LEX-UNCLOSED-STR",
                        "unterminated string literal",
                        UInt32(s),
                        UInt32(pos),
                        line,
                        UInt32(s - line_start),
                    )
                )
            var tk = (
                SyntaxKind.TOK_TRIPLE_STRING if tr else SyntaxKind.TOK_STRING
            )
            out.tokens.append(
                LexToken(
                    tk,
                    UInt32(s),
                    UInt32(pos),
                    line,
                    UInt32(s - line_start),
                    fl,
                )
            )
            if tr:
                line += count_newlines(bytes[s:pos])
            continue
        if _is_ident_start(b):
            var pfx = _detect_str_prefix(bytes, pos, end)
            if pfx.matched:
                var s = pos
                pos += pfx.prefix_len + (3 if pfx.is_triple else 1)
                var fl: UInt16
                if pfx.is_interp():
                    fl = _skip_interp_str(
                        bytes, pos, end, pfx.quote, pfx.is_triple, pfx.is_raw, 0
                    )
                else:
                    fl = _skip_plain_str(
                        bytes, pos, end, pfx.quote, pfx.is_triple, pfx.is_raw
                    )
                if pfx.is_triple:
                    fl |= FLAG_HAS_TRIPLE
                if pfx.is_raw:
                    fl |= FLAG_STR_RAW
                if (fl & FLAG_HAS_LEX_ERROR) != 0:
                    fl |= FLAG_HAS_ERROR
                    out.diagnostics.append(
                        SyntaxDiagnostic(
                            "E-LEX-UNCLOSED-STR",
                            "unterminated string literal",
                            UInt32(s),
                            UInt32(pos),
                            line,
                            UInt32(s - line_start),
                        )
                    )
                out.tokens.append(
                    LexToken(
                        pfx.token_kind(),
                        UInt32(s),
                        UInt32(pos),
                        line,
                        UInt32(s - line_start),
                        fl,
                    )
                )
                if pfx.is_triple or pfx.is_interp():
                    line += count_newlines(bytes[s:pos])
                continue
            var s = pos
            pos += 1
            while pos < end and _is_ident_cont(bytes[pos]):
                pos += 1
            out.tokens.append(
                LexToken(
                    lookup_keyword(bytes, s, pos),
                    UInt32(s),
                    UInt32(pos),
                    line,
                    UInt32(s - line_start),
                    0,
                )
            )
            continue
        if _is_digit(b) or (
            b == UInt8(ord(".")) and pos + 1 < end and _is_digit(bytes[pos + 1])
        ):
            var s = pos
            var num = _scan_number(bytes, s, end)
            pos = num[0]
            out.tokens.append(
                LexToken(
                    num[1],
                    UInt32(s),
                    UInt32(pos),
                    line,
                    UInt32(s - line_start),
                    0,
                )
            )
            continue
        if b < 128:
            var s = pos
            var p = _scan_punct(bytes, s, end)
            pos = p[0]
            var pk = p[1]
            var fl: UInt16 = 0
            if pk.is_open_delim():
                if bstack.is_empty():
                    open_line_indent = cur_line_indent
                bstack.push(b)
            elif pk.is_close_delim():
                if not bstack.is_empty():
                    if not _bracket_match(bstack.top(), b):
                        fl |= FLAG_MISMATCH_DELIM | FLAG_HAS_ERROR
                    _ = bstack.pop()
                else:
                    fl |= FLAG_MISMATCH_DELIM | FLAG_HAS_ERROR
            out.tokens.append(
                LexToken(
                    pk,
                    UInt32(s),
                    UInt32(pos),
                    line,
                    UInt32(s - line_start),
                    fl,
                )
            )
            continue
        var s = pos
        pos += 1
        while pos < end and bytes[pos] >= 128:
            pos += 1
        out.tokens.append(
            LexToken(
                SyntaxKind.ERROR,
                UInt32(s),
                UInt32(pos),
                line,
                UInt32(s - line_start),
                FLAG_HAS_ERROR,
            )
        )

    while len(indent_stack) > 1:
        _ = indent_stack.pop()
        out.tokens.append(
            LexToken(
                SyntaxKind.TOK_DEDENT,
                UInt32(end),
                UInt32(end),
                line,
                UInt32(end - line_start),
                0,
            )
        )
    out.tokens.append(
        LexToken(
            SyntaxKind.TOK_EOF,
            UInt32(end),
            UInt32(end),
            line,
            UInt32(end - line_start),
            0,
        )
    )
    return out^
