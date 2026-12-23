"""Indentation-aware Mojo 1.3.* lexer producing TokenStream with exact byte FileSpans."""

from std.collections import List
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.ir.ids import DiagId, FileId, FileSpan, SliceSpan
from mo_check.ir.interner import StringInterner
from mo_check.ir.sync import CancelToken
from .tokens import (
    StringLitFlags,
    Token,
    TokenKind,
    TokenStream,
    TriviaItem,
    TriviaKind,
    lookup_keyword,
)


def _is_alpha(b: UInt8) -> Bool:
    return (b >= UInt8(ord("a")) and b <= UInt8(ord("z"))) or (
        b >= UInt8(ord("A")) and b <= UInt8(ord("Z"))
    )


def _is_digit(b: UInt8) -> Bool:
    return b >= UInt8(ord("0")) and b <= UInt8(ord("9"))


def _is_octal_digit(b: UInt8) -> Bool:
    return b >= UInt8(ord("0")) and b <= UInt8(ord("7"))


def _is_hex_digit(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or (b >= UInt8(ord("a")) and b <= UInt8(ord("f")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("F")))
    )


def _hex_val(b: UInt8) -> UInt32:
    if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
        return UInt32(b - UInt8(ord("0")))
    if b >= UInt8(ord("a")) and b <= UInt8(ord("f")):
        return UInt32(10 + b - UInt8(ord("a")))
    return UInt32(10 + b - UInt8(ord("A")))


def _is_ident_start(b: UInt8) -> Bool:
    return _is_alpha(b) or b == UInt8(ord("_"))


def _is_ident_cont(b: UInt8) -> Bool:
    return (
        _is_alpha(b)
        or _is_digit(b)
        or b == UInt8(ord("_"))
        or b == UInt8(ord("$"))
    )


def _is_quote(b: UInt8) -> Bool:
    return b == UInt8(ord("'")) or b == UInt8(ord('"'))


def _is_eol_byte(b: UInt8) -> Bool:
    return (
        b == UInt8(ord("\n")) or b == UInt8(ord("\r")) or b == 0x0B or b == 0x0C
    )


def _is_horiz_ws(b: UInt8) -> Bool:
    return b == UInt8(ord(" ")) or b == UInt8(ord("\t"))


def _match_prefix(b: UInt8, target_lower: UInt8) -> Bool:
    return b == target_lower or b == (target_lower - 32)


def _is_triple_at(
    bytes: Span[UInt8, _], pos: Int, end: Int, quote: UInt8
) -> Bool:
    return (
        pos + 2 < end
        and bytes[pos] == quote
        and bytes[pos + 1] == quote
        and bytes[pos + 2] == quote
    )


def _match_kw_at(
    bytes: Span[UInt8, _], pos: Int, end: Int, kw: StaticString
) -> Bool:
    var kw_bytes = kw.as_bytes()
    var klen = len(kw_bytes)
    if pos + klen > end:
        return False
    for i in range(klen):
        if bytes[pos + i] != kw_bytes[i]:
            return False
    if pos + klen < end and _is_ident_cont(bytes[pos + klen]):
        return False
    return True


def _is_col0_top_level_decl_starter(
    bytes: Span[UInt8, _], pos: Int, end: Int
) -> Bool:
    """Returns True iff `bytes[pos:]` starts a col-0 top-level declaration starter
    (`def`, `fn`, `struct`, `trait`, `enum`, `__enum`, `union`, `__union`,
    `__extension`, `comptime`, `from`, `import`, `@`).
    """
    if pos >= end:
        return False
    var b0 = bytes[pos]
    if b0 == UInt8(ord("@")):
        # Exclude `@=` (in-place matmul) from decorator starters.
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
        return _match_kw_at(bytes, pos, end, "comptime")
    if b0 == UInt8(ord("i")):
        return _match_kw_at(bytes, pos, end, "import")
    if b0 == UInt8(ord("_")):
        return (
            _match_kw_at(bytes, pos, end, "__enum")
            or _match_kw_at(bytes, pos, end, "__union")
            or _match_kw_at(bytes, pos, end, "__extension")
        )
    return False


struct _LexerState[origin: ImmOrigin](Movable):
    var file_id: FileId
    var source: StringSpan[Self.origin]
    var start: Int
    var end: Int
    var pos: Int
    var line: UInt32
    var line_start: Int
    var bracket_depth: Int
    var open_delim_stack: List[FileSpan]
    var at_logical_line_start: Bool
    var indent_stack: List[UInt32]
    var indent_style: UInt8
    var last_indent_start: Int
    var last_indent_len: Int
    var pending_indent_col: Int32
    var pending_trivia_start: UInt32
    var is_subrange: Bool
    var stream: TokenStream
    var cancel: CancelToken

    def __init__(
        out self,
        file_id: FileId,
        source: StringSpan[Self.origin],
        start: Int,
        end: Int,
        base_line: UInt32,
        base_line_start: Int,
        is_subrange: Bool,
        cancel: CancelToken = CancelToken.none(),
    ):
        self.file_id = file_id
        self.source = source
        self.start = start
        self.end = end
        self.pos = start
        self.line = base_line
        self.line_start = base_line_start
        self.bracket_depth = 1 if is_subrange else 0
        self.open_delim_stack = List[FileSpan]()
        self.at_logical_line_start = not is_subrange
        self.indent_stack = List[UInt32]()
        self.indent_stack.append(UInt32(0))
        self.indent_style = 0
        self.last_indent_start = -1
        self.last_indent_len = 0
        self.pending_indent_col = 0 if not is_subrange else -1
        self.pending_trivia_start = UInt32(0)
        self.is_subrange = is_subrange
        self.stream = TokenStream(file_id)
        self.cancel = cancel

    def take_stream(deinit self) -> TokenStream:
        return self.stream^

    def _span(self, s: Int, e: Int) -> FileSpan:
        return FileSpan(self.file_id, UInt32(s), UInt32(e))

    def _col(self, p: Int) -> UInt32:
        var diff = p - self.line_start
        if diff < 0:
            return UInt32(1)
        return UInt32(diff + 1)

    def _add_trivia(mut self, kind: TriviaKind, s: Int, e: Int):
        if e > s:
            self.stream.trivia.append(
                TriviaItem(kind=kind, span=self._span(s, e))
            )

    def _take_trivia_span(mut self) -> SliceSpan:
        var cur_len = UInt32(len(self.stream.trivia))
        var count = cur_len - self.pending_trivia_start
        var span = SliceSpan(self.pending_trivia_start, count)
        self.pending_trivia_start = cur_len
        return span

    def _emit_tok(
        mut self,
        kind: TokenKind,
        s: Int,
        e: Int,
        tok_line: UInt32,
        tok_col: UInt32,
        sym: UInt32 = 0,
        int_val: UInt64 = 0,
        int_overflow: Bool = False,
        str_flags: StringLitFlags = StringLitFlags.NONE,
        diag_id: DiagId = DiagId.INVALID,
        is_unprefixed_async: Bool = False,
    ):
        var trivia_span = self._take_trivia_span()
        var indent_col = self.pending_indent_col
        self.pending_indent_col = -1
        self.stream.tokens.append(
            Token(
                kind=kind,
                span=self._span(s, e),
                line=tok_line,
                col=tok_col,
                indent_col=indent_col,
                sym=sym,
                int_val=int_val,
                int_overflow=int_overflow,
                str_flags=str_flags,
                trivia_span=trivia_span,
                diag_id=diag_id,
                is_unprefixed_async=is_unprefixed_async,
            )
        )

    def _emit_error_tok(
        mut self,
        mut diag: DiagnosticEngine,
        code: String,
        s: Int,
        e: Int,
        tok_line: UInt32,
        tok_col: UInt32,
        message: String,
    ):
        var span = self._span(s, e)
        var did = diag.emit(code, span, message, DiagnosticSeverity.error)
        self._emit_tok(
            TokenKind.error,
            s,
            e,
            tok_line,
            tok_col,
            diag_id=did,
        )

    def _consume_eol(mut self, bytes: Span[UInt8, _]) -> Int:
        var s = self.pos
        var b = bytes[self.pos]
        self.pos += 1
        if (
            b == UInt8(ord("\r"))
            and self.pos < self.end
            and bytes[self.pos] == UInt8(ord("\n"))
        ):
            self.pos += 1
        self.line += 1
        self.line_start = self.pos
        return self.pos - s

    def _advance_pos_tracking_lines(mut self, bytes: Span[UInt8, _]):
        var b = bytes[self.pos]
        self.pos += 1
        if b == UInt8(ord("\n")) or b == 0x0B or b == 0x0C:
            self.line += 1
            self.line_start = self.pos
        elif b == UInt8(ord("\r")):
            if self.pos < self.end and bytes[self.pos] == UInt8(ord("\n")):
                self.pos += 1
            self.line += 1
            self.line_start = self.pos

    def _skip_comment(mut self, bytes: Span[UInt8, _]):
        var s = self.pos
        while self.pos < self.end and not _is_eol_byte(bytes[self.pos]):
            self.pos += 1
        self._add_trivia(TriviaKind.comment, s, self.pos)

    def _detect_string_prefix_at(
        self, bytes: Span[UInt8, _], p: Int
    ) -> Tuple[Bool, StringLitFlags]:
        """Check if `p` starts a plain, raw, bytes, t-string, or f-string literal.
        """
        if p >= self.end:
            return (False, StringLitFlags.NONE)
        var b0 = bytes[p]
        if _is_quote(b0):
            var is_triple = _is_triple_at(bytes, p, self.end, b0)
            return (
                True,
                StringLitFlags(False, is_triple, False, False, False, b0, 0),
            )

        if p + 1 < self.end and _is_quote(bytes[p + 1]):
            var q = bytes[p + 1]
            var is_triple = _is_triple_at(bytes, p + 1, self.end, q)
            if _match_prefix(b0, UInt8(ord("r"))):
                return (
                    True,
                    StringLitFlags(True, is_triple, False, False, False, q, 1),
                )
            if _match_prefix(b0, UInt8(ord("b"))):
                return (
                    True,
                    StringLitFlags(False, is_triple, True, False, False, q, 1),
                )
            if _match_prefix(b0, UInt8(ord("t"))):
                return (
                    True,
                    StringLitFlags(False, is_triple, False, True, False, q, 1),
                )
            if _match_prefix(b0, UInt8(ord("f"))):
                return (
                    True,
                    StringLitFlags(False, is_triple, False, False, True, q, 1),
                )

        if p + 2 < self.end and _is_quote(bytes[p + 2]):
            var b1 = bytes[p + 1]
            var q = bytes[p + 2]
            var is_triple = _is_triple_at(bytes, p + 2, self.end, q)
            if (
                _match_prefix(b0, UInt8(ord("r")))
                and _match_prefix(b1, UInt8(ord("t")))
            ) or (
                _match_prefix(b0, UInt8(ord("t")))
                and _match_prefix(b1, UInt8(ord("r")))
            ):
                return (
                    True,
                    StringLitFlags(True, is_triple, False, True, False, q, 2),
                )
            if (
                _match_prefix(b0, UInt8(ord("r")))
                and _match_prefix(b1, UInt8(ord("b")))
            ) or (
                _match_prefix(b0, UInt8(ord("b")))
                and _match_prefix(b1, UInt8(ord("r")))
            ):
                return (
                    True,
                    StringLitFlags(True, is_triple, True, False, False, q, 2),
                )
            if (
                _match_prefix(b0, UInt8(ord("r")))
                and _match_prefix(b1, UInt8(ord("f")))
            ) or (
                _match_prefix(b0, UInt8(ord("f")))
                and _match_prefix(b1, UInt8(ord("r")))
            ):
                return (
                    True,
                    StringLitFlags(True, is_triple, False, False, True, q, 2),
                )

        return (False, StringLitFlags.NONE)

    def _skip_plain_string_body_silent(
        mut self,
        bytes: Span[UInt8, _],
        quote: UInt8,
        is_triple: Bool,
        is_raw: Bool,
    ) -> Bool:
        """Advance past plain string body inside an interpolation without diagnostics.
        """
        while self.pos < self.end:
            var b = bytes[self.pos]
            if b == UInt8(ord("\\")):
                if is_raw:
                    if self.pos + 1 < self.end and (
                        bytes[self.pos + 1] == quote
                        or bytes[self.pos + 1] == UInt8(ord("\\"))
                    ):
                        self.pos += 2
                    else:
                        self.pos += 1
                    continue
                if self.pos + 1 < self.end and (
                    bytes[self.pos + 1] == UInt8(ord("{"))
                    or bytes[self.pos + 1] == UInt8(ord("}"))
                ):
                    self.pos += 1
                    continue
                self.pos += 1
                if self.pos >= self.end:
                    return False
                self._advance_pos_tracking_lines(bytes)
                continue
            if b == quote:
                if not is_triple:
                    self.pos += 1
                    return True
                if _is_triple_at(bytes, self.pos, self.end, quote):
                    self.pos += 3
                    return True
                self.pos += 1
                continue
            if b == UInt8(ord("\n")) or b == UInt8(ord("\r")):
                if not is_triple:
                    return False
                self._advance_pos_tracking_lines(bytes)
                continue
            self.pos += 1
        return False

    def _find_interp_end(
        mut self,
        bytes: Span[UInt8, _],
        is_triple: Bool,
        depth: Int,
        mut diag: DiagnosticEngine,
        tok_start: Int,
        tok_line: UInt32,
        tok_col: UInt32,
    ) -> Bool:
        """Scan `{ ... }` interpolation up to depth 20, handling nested strings/braces.
        """
        if depth > 20:
            self._emit_error_tok(
                diag,
                "E-LEX-TSTRING-DEPTH",
                tok_start,
                self.pos,
                tok_line,
                tok_col,
                "t-string interpolation nesting depth (20) exceeded",
            )
            return False

        self.pos += 1  # consume '{'
        var brace_depth = 1
        var paren_depth = 0
        var in_format_spec = False
        while self.pos < self.end and brace_depth > 0:
            var b = bytes[self.pos]
            if b == UInt8(ord("{")):
                brace_depth += 1
                self.pos += 1
            elif b == UInt8(ord("}")):
                brace_depth -= 1
                if brace_depth > 0:
                    self.pos += 1
            elif b == UInt8(ord("(")) or b == UInt8(ord("[")):
                paren_depth += 1
                self.pos += 1
            elif b == UInt8(ord(")")) or b == UInt8(ord("]")):
                if paren_depth > 0:
                    paren_depth -= 1
                self.pos += 1
            elif (
                brace_depth == 1
                and paren_depth == 0
                and not in_format_spec
                and b == UInt8(ord(":"))
                and not (
                    self.pos + 1 < self.end
                    and bytes[self.pos + 1] == UInt8(ord("="))
                )
            ):
                in_format_spec = True
                self.pos += 1
            elif is_triple and not in_format_spec and b == UInt8(ord("#")):
                while self.pos < self.end and not _is_eol_byte(bytes[self.pos]):
                    self.pos += 1
            elif b == UInt8(ord("\\")):
                self.pos += 1
                if self.pos < self.end:
                    self._advance_pos_tracking_lines(bytes)
            elif _is_eol_byte(b):
                self._advance_pos_tracking_lines(bytes)
            else:
                var detected = self._detect_string_prefix_at(bytes, self.pos)
                if detected[0]:
                    var flags = detected[1]
                    var open_len = Int(flags.prefix_len) + (
                        3 if flags.is_triple else 1
                    )
                    self.pos += open_len
                    if flags.is_tstring or flags.is_fstring:
                        if not self._skip_interp_string_body(
                            bytes,
                            flags.quote_char,
                            flags.is_triple,
                            flags.is_raw,
                            depth + 1,
                            diag,
                            tok_start,
                            tok_line,
                            tok_col,
                        ):
                            return False
                    else:
                        if not self._skip_plain_string_body_silent(
                            bytes,
                            flags.quote_char,
                            flags.is_triple,
                            flags.is_raw,
                        ):
                            return False
                else:
                    self.pos += 1

        if brace_depth == 0:
            self.pos += 1  # consume closing '}'
            return True
        return False

    def _skip_interp_string_body(
        mut self,
        bytes: Span[UInt8, _],
        quote: UInt8,
        is_triple: Bool,
        is_raw: Bool,
        depth: Int,
        mut diag: DiagnosticEngine,
        tok_start: Int,
        tok_line: UInt32,
        tok_col: UInt32,
    ) -> Bool:
        while self.pos < self.end:
            var b = bytes[self.pos]
            if b == UInt8(ord("{")):
                if self.pos + 1 < self.end and bytes[self.pos + 1] == UInt8(
                    ord("{")
                ):
                    self.pos += 2
                    continue
                if not self._find_interp_end(
                    bytes, is_triple, depth, diag, tok_start, tok_line, tok_col
                ):
                    return False
                continue
            if b == UInt8(ord("}")):
                if self.pos + 1 < self.end and bytes[self.pos + 1] == UInt8(
                    ord("}")
                ):
                    self.pos += 2
                    continue
                var brace_pos = self.pos
                self._emit_error_tok(
                    diag,
                    "E-LEX-UNMATCHED-BRACE",
                    brace_pos,
                    brace_pos + 1,
                    self.line,
                    self._col(brace_pos),
                    (
                        "single '}' is not allowed in format/template string;"
                        " use '}}' to escape"
                    ),
                )
                self.pos += 1
                continue
            if b == UInt8(ord("\\")):
                if is_raw:
                    if self.pos + 1 < self.end and (
                        bytes[self.pos + 1] == quote
                        or bytes[self.pos + 1] == UInt8(ord("\\"))
                    ):
                        self.pos += 2
                    else:
                        self.pos += 1
                    continue
                if self.pos + 1 < self.end and (
                    bytes[self.pos + 1] == UInt8(ord("{"))
                    or bytes[self.pos + 1] == UInt8(ord("}"))
                ):
                    self.pos += 1
                    continue
                self.pos += 1
                if self.pos >= self.end:
                    return False
                self._advance_pos_tracking_lines(bytes)
                continue
            if b == quote:
                if not is_triple:
                    self.pos += 1
                    return True
                if _is_triple_at(bytes, self.pos, self.end, quote):
                    self.pos += 3
                    return True
                self.pos += 1
                continue
            if b == UInt8(ord("\n")) or b == UInt8(ord("\r")):
                if not is_triple:
                    return False
                self._advance_pos_tracking_lines(bytes)
                continue
            self.pos += 1
        return False

    def _lex_string(
        mut self,
        bytes: Span[UInt8, _],
        flags: StringLitFlags,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ):
        var tok_start = self.pos
        var tok_line = self.line
        var tok_col = self._col(tok_start)
        var open_len = Int(flags.prefix_len) + (3 if flags.is_triple else 1)
        self.pos += open_len

        if flags.is_tstring or flags.is_fstring:
            var prev_errors = diag.committed_error_count()
            var ok = self._skip_interp_string_body(
                bytes,
                flags.quote_char,
                flags.is_triple,
                flags.is_raw,
                0,
                diag,
                tok_start,
                tok_line,
                tok_col,
            )
            if ok and diag.committed_error_count() == prev_errors:
                var kind = (
                    TokenKind.t_string_lit if flags.is_tstring else TokenKind.f_string_lit
                )
                var sym = interner.intern(
                    self.source[byte = tok_start : self.pos]
                )
                self._emit_tok(
                    kind,
                    tok_start,
                    self.pos,
                    tok_line,
                    tok_col,
                    sym=sym,
                    str_flags=flags,
                )
                return
            if diag.committed_error_count() == prev_errors:
                if self.pos < self.end and (
                    bytes[self.pos] == UInt8(ord("\n"))
                    or bytes[self.pos] == UInt8(ord("\r"))
                ):
                    self._emit_error_tok(
                        diag,
                        "E-LEX-UNTERMINATED-STRING",
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                        (
                            "interpolated string cannot contain unescaped"
                            " newline (use triple quotes or \\n)"
                        ),
                    )
                else:
                    self._emit_error_tok(
                        diag,
                        "E-LEX-UNTERMINATED-STRING",
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                        "unterminated interpolated string literal",
                    )
            return

        # Plain, raw, or bytes string literal
        var has_escape_err = False
        var err_start = tok_start
        var err_end = tok_start
        var err_msg = String("")
        var terminated = False

        while self.pos < self.end:
            var b = bytes[self.pos]
            if b == UInt8(ord("\\")):
                if flags.is_raw:
                    self.pos += 1
                    if self.pos >= self.end:
                        break
                    self._advance_pos_tracking_lines(bytes)
                    continue

                var esc_start = self.pos
                self.pos += 1
                if self.pos >= self.end:
                    break
                var ec = bytes[self.pos]
                if _is_octal_digit(ec):
                    var cnt = 0
                    while (
                        self.pos < self.end
                        and _is_octal_digit(bytes[self.pos])
                        and cnt < 3
                    ):
                        self.pos += 1
                        cnt += 1
                elif ec == UInt8(ord("x")):
                    self.pos += 1
                    var cnt = 0
                    while (
                        self.pos < self.end
                        and _is_hex_digit(bytes[self.pos])
                        and cnt < 2
                    ):
                        self.pos += 1
                        cnt += 1
                    if cnt != 2 and not has_escape_err:
                        has_escape_err = True
                        err_start = esc_start
                        err_end = self.pos
                        err_msg = (
                            "invalid hex escape sequence: exactly two hex"
                            " digits needed"
                        )
                elif ec == UInt8(ord("u")) or ec == UInt8(ord("U")):
                    var need = 4 if ec == UInt8(ord("u")) else 8
                    self.pos += 1
                    var cnt = 0
                    var cp: UInt32 = 0
                    while (
                        self.pos < self.end
                        and _is_hex_digit(bytes[self.pos])
                        and cnt < need
                    ):
                        cp = (cp << 4) | _hex_val(bytes[self.pos])
                        self.pos += 1
                        cnt += 1
                    if cnt != need and not has_escape_err:
                        has_escape_err = True
                        err_start = esc_start
                        err_end = self.pos
                        err_msg = "invalid unicode escape sequence"
                    elif cp > 0x10FFFF and not has_escape_err:
                        has_escape_err = True
                        err_start = esc_start
                        err_end = self.pos
                        err_msg = (
                            "unicode escape sequence out of range (> U+10FFFF)"
                        )
                    elif (cp >= 0xD800 and cp <= 0xDFFF) and not has_escape_err:
                        has_escape_err = True
                        err_start = esc_start
                        err_end = self.pos
                        err_msg = (
                            "unicode escape sequences do not support surrogate"
                            " code points"
                        )
                elif (
                    ec == UInt8(ord("\\"))
                    or ec == UInt8(ord('"'))
                    or ec == UInt8(ord("'"))
                    or ec == UInt8(ord("\n"))
                    or ec == UInt8(ord("\r"))
                    or ec == UInt8(ord("a"))
                    or ec == UInt8(ord("b"))
                    or ec == UInt8(ord("f"))
                    or ec == UInt8(ord("n"))
                    or ec == UInt8(ord("r"))
                    or ec == UInt8(ord("t"))
                    or ec == UInt8(ord("v"))
                ):
                    self._advance_pos_tracking_lines(bytes)
                else:
                    if not has_escape_err:
                        has_escape_err = True
                        err_start = esc_start
                        err_end = self.pos + 1
                        err_msg = "invalid escape sequence"
                    self.pos += 1
                continue

            if b == flags.quote_char:
                if not flags.is_triple:
                    self.pos += 1
                    terminated = True
                    break
                if _is_triple_at(bytes, self.pos, self.end, flags.quote_char):
                    self.pos += 3
                    terminated = True
                    break
                self.pos += 1
                continue

            if b == UInt8(ord("\n")) or b == UInt8(ord("\r")):
                if not flags.is_triple:
                    break
                self._advance_pos_tracking_lines(bytes)
                continue

            self.pos += 1

        if not terminated:
            self._emit_error_tok(
                diag,
                "E-LEX-UNTERMINATED-STRING",
                tok_start,
                self.pos,
                tok_line,
                tok_col,
                "unterminated string literal",
            )
            return

        if has_escape_err:
            self._emit_error_tok(
                diag,
                "E-LEX-INVALID-ESCAPE",
                err_start,
                err_end,
                tok_line,
                tok_col,
                err_msg,
            )
            return

        var sym = interner.intern(self.source[byte = tok_start : self.pos])
        self._emit_tok(
            TokenKind.string_lit,
            tok_start,
            self.pos,
            tok_line,
            tok_col,
            sym=sym,
            str_flags=flags,
        )

    def _lex_float(
        mut self,
        bytes: Span[UInt8, _],
        tok_start: Int,
        tok_line: UInt32,
        tok_col: UInt32,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ):
        self.pos = tok_start
        if self.pos < self.end and _is_digit(bytes[self.pos]):
            while self.pos < self.end and (
                _is_digit(bytes[self.pos]) or bytes[self.pos] == UInt8(ord("_"))
            ):
                self.pos += 1
        if self.pos < self.end and bytes[self.pos] == UInt8(ord(".")):
            self.pos += 1
        if self.pos < self.end and _is_digit(bytes[self.pos]):
            while self.pos < self.end and (
                _is_digit(bytes[self.pos]) or bytes[self.pos] == UInt8(ord("_"))
            ):
                self.pos += 1
        if self.pos < self.end and (
            bytes[self.pos] == UInt8(ord("e"))
            or bytes[self.pos] == UInt8(ord("E"))
        ):
            self.pos += 1
            if self.pos < self.end and (
                bytes[self.pos] == UInt8(ord("+"))
                or bytes[self.pos] == UInt8(ord("-"))
            ):
                self.pos += 1
            if self.pos >= self.end or not _is_digit(bytes[self.pos]):
                self._emit_error_tok(
                    diag,
                    "E-LEX-BAD-EXPONENT",
                    tok_start,
                    self.pos,
                    tok_line,
                    tok_col,
                    "expected a digit after the exponent",
                )
                return
            while self.pos < self.end and (
                _is_digit(bytes[self.pos]) or bytes[self.pos] == UInt8(ord("_"))
            ):
                self.pos += 1

        var sym = interner.intern(self.source[byte = tok_start : self.pos])
        self._emit_tok(
            TokenKind.float_lit,
            tok_start,
            self.pos,
            tok_line,
            tok_col,
            sym=sym,
        )

    def _lex_number(
        mut self,
        bytes: Span[UInt8, _],
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ):
        var tok_start = self.pos
        var tok_line = self.line
        var tok_col = self._col(tok_start)
        var radix: UInt64 = 10
        var digit_start = tok_start

        if bytes[self.pos] == UInt8(ord("0")):
            self.pos += 1
            if self.pos < self.end and (
                bytes[self.pos] == UInt8(ord("b"))
                or bytes[self.pos] == UInt8(ord("B"))
            ):
                radix = 2
                self.pos += 1
                digit_start = self.pos
                var has_digits = False
                while self.pos < self.end and (
                    bytes[self.pos] == UInt8(ord("0"))
                    or bytes[self.pos] == UInt8(ord("1"))
                    or bytes[self.pos] == UInt8(ord("_"))
                ):
                    if bytes[self.pos] != UInt8(ord("_")):
                        has_digits = True
                    self.pos += 1
                if not has_digits:
                    self._emit_error_tok(
                        diag,
                        "E-LEX-NO-DIGITS",
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                        "no digits specified for binary literal",
                    )
                    return
            elif self.pos < self.end and (
                bytes[self.pos] == UInt8(ord("o"))
                or bytes[self.pos] == UInt8(ord("O"))
            ):
                radix = 8
                self.pos += 1
                digit_start = self.pos
                var has_digits = False
                while self.pos < self.end and (
                    _is_octal_digit(bytes[self.pos])
                    or bytes[self.pos] == UInt8(ord("_"))
                ):
                    if bytes[self.pos] != UInt8(ord("_")):
                        has_digits = True
                    self.pos += 1
                if not has_digits:
                    self._emit_error_tok(
                        diag,
                        "E-LEX-NO-DIGITS",
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                        "no digits specified for octal literal",
                    )
                    return
            elif self.pos < self.end and (
                bytes[self.pos] == UInt8(ord("x"))
                or bytes[self.pos] == UInt8(ord("X"))
            ):
                radix = 16
                self.pos += 1
                digit_start = self.pos
                var has_digits = False
                while self.pos < self.end and (
                    _is_hex_digit(bytes[self.pos])
                    or bytes[self.pos] == UInt8(ord("_"))
                ):
                    if bytes[self.pos] != UInt8(ord("_")):
                        has_digits = True
                    self.pos += 1
                if not has_digits:
                    self._emit_error_tok(
                        diag,
                        "E-LEX-NO-DIGITS",
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                        "no digits specified for hex literal",
                    )
                    return
            elif self.pos < self.end and (
                bytes[self.pos] == UInt8(ord("."))
                or bytes[self.pos] == UInt8(ord("e"))
                or bytes[self.pos] == UInt8(ord("E"))
            ):
                self._lex_float(
                    bytes, tok_start, tok_line, tok_col, interner, diag
                )
                return
            elif self.pos < self.end and (
                _is_digit(bytes[self.pos]) or bytes[self.pos] == UInt8(ord("_"))
            ):
                var has_nonzero = False
                while self.pos < self.end and (
                    _is_digit(bytes[self.pos])
                    or bytes[self.pos] == UInt8(ord("_"))
                ):
                    if _is_digit(bytes[self.pos]) and bytes[self.pos] != UInt8(
                        ord("0")
                    ):
                        has_nonzero = True
                    self.pos += 1
                if has_nonzero:
                    self._emit_error_tok(
                        diag,
                        "E-LEX-LEADING-ZERO",
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                        (
                            "decimal integer literals must not use leading"
                            " zeros; add '0o' for octal literals"
                        ),
                    )
                    return
        else:
            while self.pos < self.end and (
                _is_digit(bytes[self.pos]) or bytes[self.pos] == UInt8(ord("_"))
            ):
                self.pos += 1

        if (
            radix == 10
            and self.pos < self.end
            and (
                bytes[self.pos] == UInt8(ord("."))
                or bytes[self.pos] == UInt8(ord("e"))
                or bytes[self.pos] == UInt8(ord("E"))
            )
        ):
            self._lex_float(bytes, tok_start, tok_line, tok_col, interner, diag)
            return

        # Compute integer value with overflow tracking
        var max_u64: UInt64 = ~UInt64(0)
        var acc: UInt64 = 0
        var overflow = False
        for i in range(digit_start, self.pos):
            var b = bytes[i]
            if b == UInt8(ord("_")):
                continue
            var d = UInt64(_hex_val(b))
            if acc > (max_u64 - d) // radix:
                overflow = True
            else:
                acc = acc * radix + d

        var sym = interner.intern(self.source[byte = tok_start : self.pos])
        self._emit_tok(
            TokenKind.int_lit,
            tok_start,
            self.pos,
            tok_line,
            tok_col,
            sym=sym,
            int_val=acc,
            int_overflow=overflow,
        )

    def _lex_backtick_identifier(
        mut self,
        bytes: Span[UInt8, _],
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ):
        var tok_start = self.pos
        var tok_line = self.line
        var tok_col = self._col(tok_start)
        self.pos += 1  # consume opening '`'

        while self.pos < self.end:
            var b = bytes[self.pos]
            if b == UInt8(ord("`")):
                var inner_start = tok_start + 1
                var inner_end = self.pos
                self.pos += 1
                if inner_end == inner_start:
                    self._emit_error_tok(
                        diag,
                        "E-LEX-EMPTY-BACKTICK",
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                        "backtick identifier must not be empty",
                    )
                    return
                var sym = interner.intern(
                    self.source[byte=inner_start:inner_end]
                )
                self._emit_tok(
                    TokenKind.escaped_identifier,
                    tok_start,
                    self.pos,
                    tok_line,
                    tok_col,
                    sym=sym,
                )
                return
            if _is_eol_byte(b):
                self._emit_error_tok(
                    diag,
                    "E-LEX-UNTERMINATED-BACKTICK",
                    tok_start,
                    self.pos,
                    tok_line,
                    tok_col,
                    "unterminated backtick identifier",
                )
                return
            self.pos += 1

        self._emit_error_tok(
            diag,
            "E-LEX-UNTERMINATED-BACKTICK",
            tok_start,
            self.pos,
            tok_line,
            tok_col,
            "unterminated backtick identifier",
        )

    def _lex_identifier_or_keyword(
        mut self, bytes: Span[UInt8, _], mut interner: StringInterner
    ):
        var tok_start = self.pos
        var tok_line = self.line
        var tok_col = self._col(tok_start)
        self.pos += 1
        while self.pos < self.end and _is_ident_cont(bytes[self.pos]):
            self.pos += 1
        var slice = self.source[byte = tok_start : self.pos]
        var kw = lookup_keyword(slice)
        var sym = interner.intern(slice)
        self._emit_tok(
            kw[0],
            tok_start,
            self.pos,
            tok_line,
            tok_col,
            sym=sym,
            is_unprefixed_async=kw[1],
        )

    def _handle_line_start(
        mut self, bytes: Span[UInt8, _], mut diag: DiagnosticEngine
    ) -> Bool:
        """Process indentation at logical start of line. Returns True if more tokens remain.
        """
        while self.pos < self.end:
            var ws_start = self.pos
            var saw_space = False
            var saw_tab = False
            while self.pos < self.end and _is_horiz_ws(bytes[self.pos]):
                if bytes[self.pos] == UInt8(ord(" ")):
                    saw_space = True
                else:
                    saw_tab = True
                self.pos += 1
            var indent_len = self.pos - ws_start

            if self.pos >= self.end:
                self._add_trivia(TriviaKind.whitespace, ws_start, self.pos)
                return False

            var next_b = bytes[self.pos]
            if next_b == UInt8(ord("#")):
                self._add_trivia(TriviaKind.whitespace, ws_start, self.pos)
                self._skip_comment(bytes)
                if self.pos < self.end and _is_eol_byte(bytes[self.pos]):
                    var eol_s = self.pos
                    _ = self._consume_eol(bytes)
                    self._add_trivia(TriviaKind.newline, eol_s, self.pos)
                continue

            if _is_eol_byte(next_b):
                self._add_trivia(TriviaKind.whitespace, ws_start, self.pos)
                var eol_s = self.pos
                _ = self._consume_eol(bytes)
                self._add_trivia(TriviaKind.newline, eol_s, self.pos)
                continue

            if next_b == UInt8(ord("\\")):
                var scan = self.pos + 1
                while scan < self.end and _is_horiz_ws(bytes[scan]):
                    scan += 1
                if scan < self.end and _is_eol_byte(bytes[scan]):
                    self._add_trivia(TriviaKind.whitespace, ws_start, self.pos)
                    var cont_s = self.pos
                    self.pos = scan
                    _ = self._consume_eol(bytes)
                    self._add_trivia(
                        TriviaKind.line_continuation, cont_s, self.pos
                    )
                    self.at_logical_line_start = False
                    self.pending_indent_col = -1
                    return True

            # Real token starts this logical line: check indentation consistency.
            if indent_len > 0:
                var mixed = saw_space and saw_tab
                if not mixed and self.indent_style != 0:
                    var cur_style = UInt8(ord(" ")) if saw_space else UInt8(
                        ord("\t")
                    )
                    if cur_style != self.indent_style:
                        mixed = True
                if not mixed and self.last_indent_start >= 0:
                    var cmp_len = (
                        indent_len if indent_len
                        < self.last_indent_len else self.last_indent_len
                    )
                    for k in range(cmp_len):
                        if (
                            bytes[self.last_indent_start + k]
                            != bytes[ws_start + k]
                        ):
                            mixed = True
                            break
                if mixed:
                    self._emit_error_tok(
                        diag,
                        "E-LEX-MIXED-INDENT",
                        ws_start,
                        self.pos,
                        self.line,
                        self._col(self.pos),
                        (
                            "indentation must not mix tabs and spaces; select"
                            " one style"
                        ),
                    )
                elif self.indent_style == 0:
                    self.indent_style = UInt8(ord(" ")) if saw_space else UInt8(
                        ord("\t")
                    )
                self.last_indent_start = ws_start
                self.last_indent_len = indent_len
            else:
                self.last_indent_start = ws_start
                self.last_indent_len = 0

            self._add_trivia(TriviaKind.whitespace, ws_start, self.pos)

            var cur_indent = UInt32(indent_len)
            var top_indent = self.indent_stack[len(self.indent_stack) - 1]
            if cur_indent > top_indent:
                self.indent_stack.append(cur_indent)
                self.pending_indent_col = -1
                self._emit_tok(
                    TokenKind.indent,
                    ws_start,
                    self.pos,
                    self.line,
                    self._col(self.pos),
                )
            elif cur_indent < top_indent:
                while (
                    len(self.indent_stack) > 1
                    and cur_indent
                    < self.indent_stack[len(self.indent_stack) - 1]
                ):
                    _ = self.indent_stack.pop()
                    self.pending_indent_col = -1
                    self._emit_tok(
                        TokenKind.dedent,
                        self.pos,
                        self.pos,
                        self.line,
                        self._col(self.pos),
                    )
                if cur_indent != self.indent_stack[len(self.indent_stack) - 1]:
                    self._emit_error_tok(
                        diag,
                        "E-LEX-BAD-DEDENT",
                        ws_start,
                        self.pos,
                        self.line,
                        self._col(self.pos),
                        "unindent does not match any outer indentation level",
                    )

            self.at_logical_line_start = False
            self.pending_indent_col = Int32(cur_indent)
            return True

        return False

    def lex_all(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ):
        var bytes = self.source.as_bytes()
        var poll_iters: UInt32 = 0
        while self.pos < self.end:
            if (poll_iters & 0xFF) == 0 and self.cancel.is_cancelled():
                self.stream.was_cancelled = True
                break
            poll_iters += 1
            # Col-0 delimiter recovery: if an unclosed `(`, `[`, or `{` leaks into
            # a column-0 top-level declaration starter, emit `E-LEX-UNCLOSED-DELIM`,
            # reset `bracket_depth = 0`, and emit clean line/dedent boundaries so
            # subsequent top-level declarations parse normally.
            if (
                self.bracket_depth > 0
                and not self.is_subrange
                and self.pos == self.line_start
                and _is_col0_top_level_decl_starter(bytes, self.pos, self.end)
            ):
                var err_span = self.open_delim_stack[
                    len(self.open_delim_stack) - 1
                ] if len(self.open_delim_stack) > 0 else self._span(
                    self.pos, self.pos
                )
                _ = diag.emit(
                    "E-LEX-UNCLOSED-DELIM",
                    err_span,
                    "unclosed delimiter before top-level declaration",
                    DiagnosticSeverity.error,
                )
                self.open_delim_stack.clear()
                self.bracket_depth = 0
                self._emit_tok(
                    TokenKind.newline,
                    self.pos,
                    self.pos,
                    self.line,
                    self._col(self.pos),
                )
                self.at_logical_line_start = True

            if self.at_logical_line_start and self.bracket_depth == 0:
                if not self._handle_line_start(bytes, diag):
                    break

            if self.pos >= self.end:
                break

            var b = bytes[self.pos]

            if _is_horiz_ws(b):
                var ws_s = self.pos
                while self.pos < self.end and _is_horiz_ws(bytes[self.pos]):
                    self.pos += 1
                self._add_trivia(TriviaKind.whitespace, ws_s, self.pos)
                continue

            if b == UInt8(ord("#")):
                self._skip_comment(bytes)
                continue

            if b == UInt8(ord("\\")):
                var bs_s = self.pos
                var bs_line = self.line
                var bs_col = self._col(bs_s)
                var scan = self.pos + 1
                while scan < self.end and _is_horiz_ws(bytes[scan]):
                    scan += 1
                if scan < self.end and _is_eol_byte(bytes[scan]):
                    self.pos = scan
                    _ = self._consume_eol(bytes)
                    self._add_trivia(
                        TriviaKind.line_continuation, bs_s, self.pos
                    )
                else:
                    self.pos += 1
                    self._emit_error_tok(
                        diag,
                        "E-LEX-STRAY-BACKSLASH",
                        bs_s,
                        self.pos,
                        bs_line,
                        bs_col,
                        (
                            "unexpected '\\'; use line continuation only at end"
                            " of line"
                        ),
                    )
                continue

            if _is_eol_byte(b):
                var eol_s = self.pos
                var eol_line = self.line
                var eol_col = self._col(eol_s)
                _ = self._consume_eol(bytes)
                if self.bracket_depth == 0 and not self.is_subrange:
                    self._emit_tok(
                        TokenKind.newline,
                        eol_s,
                        self.pos,
                        eol_line,
                        eol_col,
                    )
                    self.at_logical_line_start = True
                else:
                    self._add_trivia(TriviaKind.newline, eol_s, self.pos)
                continue

            # String literals (including r/b/t/f/rt/tr/rb/br/rf/fr prefixes)
            var str_check = self._detect_string_prefix_at(bytes, self.pos)
            if str_check[0]:
                self._lex_string(bytes, str_check[1], interner, diag)
                continue

            # Identifiers and keywords
            if _is_ident_start(b):
                self._lex_identifier_or_keyword(bytes, interner)
                continue

            # Backtick verbatim identifiers
            if b == UInt8(ord("`")):
                self._lex_backtick_identifier(bytes, interner, diag)
                continue

            # Numeric literals
            if _is_digit(b):
                self._lex_number(bytes, interner, diag)
                continue

            var tok_start = self.pos
            var tok_line = self.line
            var tok_col = self._col(tok_start)
            self.pos += 1

            if b == UInt8(ord(".")):
                if self.pos < self.end and _is_digit(bytes[self.pos]):
                    self._lex_float(
                        bytes, tok_start, tok_line, tok_col, interner, diag
                    )
                elif (
                    self.pos + 1 < self.end
                    and bytes[self.pos] == UInt8(ord("."))
                    and bytes[self.pos + 1] == UInt8(ord("."))
                ):
                    self.pos += 2
                    self._emit_tok(
                        TokenKind.dot_dot_dot,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                else:
                    self._emit_tok(
                        TokenKind.dot, tok_start, self.pos, tok_line, tok_col
                    )
                continue

            if b == UInt8(ord("(")):
                self.bracket_depth += 1
                self.open_delim_stack.append(self._span(tok_start, self.pos))
                self._emit_tok(
                    TokenKind.l_paren, tok_start, self.pos, tok_line, tok_col
                )
            elif b == UInt8(ord(")")):
                if self.bracket_depth > 0:
                    self.bracket_depth -= 1
                if len(self.open_delim_stack) > 0:
                    _ = self.open_delim_stack.pop()
                self._emit_tok(
                    TokenKind.r_paren, tok_start, self.pos, tok_line, tok_col
                )
            elif b == UInt8(ord("[")):
                self.bracket_depth += 1
                self.open_delim_stack.append(self._span(tok_start, self.pos))
                self._emit_tok(
                    TokenKind.l_square, tok_start, self.pos, tok_line, tok_col
                )
            elif b == UInt8(ord("]")):
                if self.bracket_depth > 0:
                    self.bracket_depth -= 1
                if len(self.open_delim_stack) > 0:
                    _ = self.open_delim_stack.pop()
                self._emit_tok(
                    TokenKind.r_square, tok_start, self.pos, tok_line, tok_col
                )
            elif b == UInt8(ord("{")):
                self.bracket_depth += 1
                self.open_delim_stack.append(self._span(tok_start, self.pos))
                self._emit_tok(
                    TokenKind.l_brace, tok_start, self.pos, tok_line, tok_col
                )
            elif b == UInt8(ord("}")):
                if self.bracket_depth > 0:
                    self.bracket_depth -= 1
                if len(self.open_delim_stack) > 0:
                    _ = self.open_delim_stack.pop()
                self._emit_tok(
                    TokenKind.r_brace, tok_start, self.pos, tok_line, tok_col
                )
            elif b == UInt8(ord(",")):
                self._emit_tok(
                    TokenKind.comma, tok_start, self.pos, tok_line, tok_col
                )
            elif b == UInt8(ord(";")):
                self._emit_tok(
                    TokenKind.semi, tok_start, self.pos, tok_line, tok_col
                )
            elif b == UInt8(ord("~")):
                self._emit_tok(
                    TokenKind.tilde, tok_start, self.pos, tok_line, tok_col
                )
            elif b == UInt8(ord("%")):
                if self.pos < self.end and bytes[self.pos] == UInt8(ord("=")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.percent_equal,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                else:
                    self._emit_tok(
                        TokenKind.percent,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
            elif b == UInt8(ord("&")):
                if self.pos < self.end and bytes[self.pos] == UInt8(ord("=")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.amp_equal,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                else:
                    self._emit_tok(
                        TokenKind.amp, tok_start, self.pos, tok_line, tok_col
                    )
            elif b == UInt8(ord("*")):
                if self.pos < self.end and bytes[self.pos] == UInt8(ord("=")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.star_equal,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                elif self.pos < self.end and bytes[self.pos] == UInt8(ord("*")):
                    self.pos += 1
                    if self.pos < self.end and bytes[self.pos] == UInt8(
                        ord("=")
                    ):
                        self.pos += 1
                        self._emit_tok(
                            TokenKind.star_star_equal,
                            tok_start,
                            self.pos,
                            tok_line,
                            tok_col,
                        )
                    else:
                        self._emit_tok(
                            TokenKind.star_star,
                            tok_start,
                            self.pos,
                            tok_line,
                            tok_col,
                        )
                else:
                    self._emit_tok(
                        TokenKind.star, tok_start, self.pos, tok_line, tok_col
                    )
            elif b == UInt8(ord("+")):
                if self.pos < self.end and bytes[self.pos] == UInt8(ord("=")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.plus_equal,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                else:
                    self._emit_tok(
                        TokenKind.plus, tok_start, self.pos, tok_line, tok_col
                    )
            elif b == UInt8(ord("-")):
                if self.pos < self.end and bytes[self.pos] == UInt8(ord("=")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.minus_equal,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                elif self.pos < self.end and bytes[self.pos] == UInt8(ord(">")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.minus_greater,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                else:
                    self._emit_tok(
                        TokenKind.minus, tok_start, self.pos, tok_line, tok_col
                    )
            elif b == UInt8(ord("/")):
                if self.pos < self.end and bytes[self.pos] == UInt8(ord("=")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.slash_equal,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                elif self.pos < self.end and bytes[self.pos] == UInt8(ord("/")):
                    self.pos += 1
                    if self.pos < self.end and bytes[self.pos] == UInt8(
                        ord("=")
                    ):
                        self.pos += 1
                        self._emit_tok(
                            TokenKind.slash_slash_equal,
                            tok_start,
                            self.pos,
                            tok_line,
                            tok_col,
                        )
                    else:
                        self._emit_tok(
                            TokenKind.slash_slash,
                            tok_start,
                            self.pos,
                            tok_line,
                            tok_col,
                        )
                else:
                    self._emit_tok(
                        TokenKind.slash, tok_start, self.pos, tok_line, tok_col
                    )
            elif b == UInt8(ord(":")):
                if self.pos < self.end and bytes[self.pos] == UInt8(ord("=")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.colon_equal,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                else:
                    self._emit_tok(
                        TokenKind.colon, tok_start, self.pos, tok_line, tok_col
                    )
            elif b == UInt8(ord("<")):
                if self.pos < self.end and bytes[self.pos] == UInt8(ord("=")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.less_equal,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                elif self.pos < self.end and bytes[self.pos] == UInt8(ord(">")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.less_greater,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                elif self.pos < self.end and bytes[self.pos] == UInt8(ord("<")):
                    self.pos += 1
                    if self.pos < self.end and bytes[self.pos] == UInt8(
                        ord("=")
                    ):
                        self.pos += 1
                        self._emit_tok(
                            TokenKind.less_less_equal,
                            tok_start,
                            self.pos,
                            tok_line,
                            tok_col,
                        )
                    else:
                        self._emit_tok(
                            TokenKind.less_less,
                            tok_start,
                            self.pos,
                            tok_line,
                            tok_col,
                        )
                else:
                    self._emit_tok(
                        TokenKind.less, tok_start, self.pos, tok_line, tok_col
                    )
            elif b == UInt8(ord("=")):
                if self.pos < self.end and bytes[self.pos] == UInt8(ord("=")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.equal_equal,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                else:
                    self._emit_tok(
                        TokenKind.equal, tok_start, self.pos, tok_line, tok_col
                    )
            elif b == UInt8(ord(">")):
                if self.pos < self.end and bytes[self.pos] == UInt8(ord("=")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.greater_equal,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                elif self.pos < self.end and bytes[self.pos] == UInt8(ord(">")):
                    self.pos += 1
                    if self.pos < self.end and bytes[self.pos] == UInt8(
                        ord("=")
                    ):
                        self.pos += 1
                        self._emit_tok(
                            TokenKind.right_right_equal,
                            tok_start,
                            self.pos,
                            tok_line,
                            tok_col,
                        )
                    else:
                        self._emit_tok(
                            TokenKind.right_right,
                            tok_start,
                            self.pos,
                            tok_line,
                            tok_col,
                        )
                else:
                    self._emit_tok(
                        TokenKind.greater,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
            elif b == UInt8(ord("@")):
                if self.pos < self.end and bytes[self.pos] == UInt8(ord("=")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.at_equal,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                else:
                    self._emit_tok(
                        TokenKind.at, tok_start, self.pos, tok_line, tok_col
                    )
            elif b == UInt8(ord("^")):
                if self.pos < self.end and bytes[self.pos] == UInt8(ord("=")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.caret_equal,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                else:
                    self._emit_tok(
                        TokenKind.caret, tok_start, self.pos, tok_line, tok_col
                    )
            elif b == UInt8(ord("|")):
                if self.pos < self.end and bytes[self.pos] == UInt8(ord("=")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.pipe_equal,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                else:
                    self._emit_tok(
                        TokenKind.pipe, tok_start, self.pos, tok_line, tok_col
                    )
            elif b == UInt8(ord("!")):
                if self.pos < self.end and bytes[self.pos] == UInt8(ord("=")):
                    self.pos += 1
                    self._emit_tok(
                        TokenKind.exclaim_equal,
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                    )
                else:
                    self._emit_error_tok(
                        diag,
                        "E-LEX-UNEXPECTED-CHAR",
                        tok_start,
                        self.pos,
                        tok_line,
                        tok_col,
                        (
                            "unexpected character '!' (use 'not' for logical"
                            " negation)"
                        ),
                    )
            else:
                self._emit_error_tok(
                    diag,
                    "E-LEX-UNEXPECTED-CHAR",
                    tok_start,
                    self.pos,
                    tok_line,
                    tok_col,
                    "unexpected character in source",
                )

        # EOF unwinding
        var eof_col = self._col(self.end)
        if not self.is_subrange:
            if not self.at_logical_line_start:
                self._emit_tok(
                    TokenKind.newline, self.end, self.end, self.line, eof_col
                )
            while len(self.indent_stack) > 1:
                _ = self.indent_stack.pop()
                self._emit_tok(
                    TokenKind.dedent, self.end, self.end, self.line, eof_col
                )

        self._emit_tok(TokenKind.eof, self.end, self.end, self.line, eof_col)


def lex_source(
    file_id: FileId,
    source: StringSpan[_],
    mut interner: StringInterner,
    mut diag: DiagnosticEngine,
    cancel: CancelToken = CancelToken.none(),
) -> TokenStream:
    """Lex a full Mojo 1.3.* source buffer into a TokenStream."""
    var state = _LexerState(
        file_id=file_id,
        source=source,
        start=0,
        end=source.byte_length(),
        base_line=UInt32(1),
        base_line_start=0,
        is_subrange=False,
        cancel=cancel,
    )
    state.lex_all(interner, diag)
    return state^.take_stream()


def lex_subrange(
    file_id: FileId,
    full_source: StringSpan[_],
    start_byte: Int,
    end_byte: Int,
    base_line: UInt32,
    base_line_start: Int,
    mut interner: StringInterner,
    mut diag: DiagnosticEngine,
    cancel: CancelToken = CancelToken.none(),
) -> TokenStream:
    """Lex a subrange `{...}` inside an interpolated string preserving exact byte FileSpans.
    """
    var state = _LexerState(
        file_id=file_id,
        source=full_source,
        start=start_byte,
        end=end_byte,
        base_line=base_line,
        base_line_start=base_line_start,
        is_subrange=True,
        cancel=cancel,
    )
    state.lex_all(interner, diag)
    return state^.take_stream()
