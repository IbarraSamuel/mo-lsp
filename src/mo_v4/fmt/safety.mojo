"""Token & comment equivalence safety verifier for `mo_v4.fmt`."""

from std.collections import List

from mo_v4.syntax import (
    GreenArena,
    GreenHandle,
    PARSE_STRUCTURED,
    SyntaxDiagnostic,
    SyntaxKind,
    parse_source,
    tokenize_range,
)

from .options import FormatOptions


@fieldwise_init
struct _NormTok(Copyable, Movable):
    var kind: SyntaxKind
    var text: String
    var str_kind: UInt8  # 0=non-string, 1=str, 2=bytes, 3=fstr, 4=tstr, 5=raw_str, 6=raw_bytes, 7=raw_fstr, 8=raw_tstr
    var ambig_esc_end: Bool
    var delim_depth: Int32
    var in_ret_cont: Bool

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.text = copy.text
        self.str_kind = copy.str_kind
        self.ambig_esc_end = copy.ambig_esc_end
        self.delim_depth = copy.delim_depth
        self.in_ret_cont = copy.in_ret_cont


@fieldwise_init
struct _CommentCtx(Copyable, Movable):
    var text: String
    var is_inline: Bool
    var code_stmts_before: Int
    var indent_depth: Int
    var is_over_indented: Bool

    def __init__(out self, *, copy: Self):
        self.text = copy.text
        self.is_inline = copy.is_inline
        self.code_stmts_before = copy.code_stmts_before
        self.indent_depth = copy.indent_depth
        self.is_over_indented = copy.is_over_indented


@always_inline
def _is_hws(b: UInt8) -> Bool:
    return b == UInt8(ord(" ")) or b == UInt8(ord("\t"))


@always_inline
def _is_hex_digit(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or (b >= UInt8(ord("a")) and b <= UInt8(ord("f")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("F")))
    )


@always_inline
def _is_oct_digit(b: UInt8) -> Bool:
    return b >= UInt8(ord("0")) and b <= UInt8(ord("7"))


def ends_with_ambiguous_escape(body: Span[UInt8, _]) -> Bool:
    """Return True if appending another string body could alter an escape at the boundary."""
    var n = len(body)
    if n == 0:
        return False
    # Check trailing odd backslash
    var bs_cnt = 0
    var k = n - 1
    while k >= 0 and body[k] == UInt8(ord("\\")):
        bs_cnt += 1
        k -= 1
    if (bs_cnt & 1) == 1:
        return True
    # Check `\x` + 0..1 hex, `\u` + 0..3 hex, `\U` + 0..7 hex, `\0..7` + 0..1 oct, `\N{...`
    # Scan back to literal content start so long unclosed `\N{...` fragments are caught.
    for i in range(n - 1, -1, -1):
        if body[i] != UInt8(ord("\\")):
            continue
        # Ensure this backslash itself is not escaped by an odd preceding run
        var p_bs = 0
        var p = i - 1
        while p >= 0 and body[p] == UInt8(ord("\\")):
            p_bs += 1
            p -= 1
        if (p_bs & 1) == 1:
            continue
        var rem = n - (i + 1)
        if rem <= 0:
            return True
        var e = body[i + 1]
        if e == UInt8(ord("x")):
            if rem <= 2:
                var all_hex = True
                for j in range(i + 2, n):
                    if not _is_hex_digit(body[j]):
                        all_hex = False
                        break
                if all_hex:
                    return True
        elif e == UInt8(ord("u")):
            if rem <= 4:
                var all_hex = True
                for j in range(i + 2, n):
                    if not _is_hex_digit(body[j]):
                        all_hex = False
                        break
                if all_hex:
                    return True
        elif e == UInt8(ord("U")):
            if rem <= 8:
                var all_hex = True
                for j in range(i + 2, n):
                    if not _is_hex_digit(body[j]):
                        all_hex = False
                        break
                if all_hex:
                    return True
        elif _is_oct_digit(e):
            if rem <= 2:
                var all_oct = True
                for j in range(i + 2, n):
                    if not _is_oct_digit(body[j]):
                        all_oct = False
                        break
                if all_oct:
                    return True
        elif e == UInt8(ord("N")):
            var closed = False
            for j in range(i + 2, n):
                if body[j] == UInt8(ord("}")):
                    closed = True
                    break
            if not closed:
                return True
        break
    return False


def _decode_string_token(raw: StringSpan[_]) -> Tuple[UInt8, String, Bool]:
    """Decode a Mojo string/bytes literal into `(prefix_class, canonical_payload, ambig_esc_end)`.

    Keeps `\\` as two canonical bytes `\\\\` while non-quote escapes like `\\n`, `\\t`,
    `\\r`, `\\0`, `\\x41` keep their single leading `\\` so `\\\\n` and `\\n` never conflate.
    Raw strings and interpolated f/t strings (containing `{`) keep interiors verbatim.
    """
    var bs = raw.as_bytes()
    var n = len(bs)
    var p_end = 0
    var is_raw = False
    var is_bytes = False
    var is_fstr = False
    var is_tstr = False
    while p_end < n:
        var c = bs[p_end]
        if c == UInt8(ord("'")) or c == UInt8(ord('"')):
            break
        if c == UInt8(ord("r")) or c == UInt8(ord("R")):
            is_raw = True
        elif c == UInt8(ord("b")) or c == UInt8(ord("B")):
            is_bytes = True
        elif c == UInt8(ord("f")) or c == UInt8(ord("F")):
            is_fstr = True
        elif c == UInt8(ord("t")) or c == UInt8(ord("T")):
            is_tstr = True
        p_end += 1

    var skind: UInt8 = 1
    if is_raw:
        if is_bytes:
            skind = 6
        elif is_fstr:
            skind = 7
        elif is_tstr:
            skind = 8
        else:
            skind = 5
    else:
        if is_bytes:
            skind = 2
        elif is_fstr:
            skind = 3
        elif is_tstr:
            skind = 4

    if p_end >= n:
        return (skind, String(raw), False)
    var q = bs[p_end]
    var delim_len = 1
    if p_end + 2 < n and bs[p_end + 1] == q and bs[p_end + 2] == q:
        delim_len = 3
    if n < p_end + delim_len * 2:
        return (skind, String(raw), False)
    var body_start = p_end + delim_len
    var body_end = n - delim_len

    if is_raw:
        return (
            skind,
            String(StringSpan(unsafe_from_utf8=bs[body_start:body_end])),
            False,
        )

    # Preserve interpolated f-string and t-string interiors strictly when `{` appears.
    if is_fstr or is_tstr:
        var has_brace = False
        for k in range(body_start, body_end):
            if bs[k] == UInt8(ord("{")):
                has_brace = True
                break
        if has_brace:
            return (
                skind,
                String(StringSpan(unsafe_from_utf8=bs[body_start:body_end])),
                False,
            )

    var ambig = ends_with_ambiguous_escape(bs[body_start:body_end])

    # Unescape quote escapes (`\'`, `\"`) and line continuations only.
    # Keep `\\` as two bytes `\\` so `\\n` (`\\` + `n`, 3 bytes) NEVER equals `\n` (2 bytes)!
    var out = List[UInt8](capacity=body_end - body_start)
    var i = body_start
    while i < body_end:
        var b = bs[i]
        if b == UInt8(ord("\\")) and i + 1 < body_end:
            var nxt = bs[i + 1]
            if nxt == UInt8(ord("'")):
                out.append(UInt8(ord("'")))
                i += 2
                continue
            if nxt == UInt8(ord('"')):
                out.append(UInt8(ord('"')))
                i += 2
                continue
            if nxt == UInt8(ord("\\")):
                out.append(UInt8(ord("\\")))
                out.append(UInt8(ord("\\")))
                i += 2
                continue
            if nxt == UInt8(ord("\n")):
                i += 2
                continue
            if nxt == UInt8(ord("\r")):
                i += 3 if (
                    i + 2 < body_end and bs[i + 2] == UInt8(ord("\n"))
                ) else 2
                continue
            out.append(b)
            out.append(nxt)
            i += 2
            continue
        out.append(b)
        i += 1
    return (skind, String(unsafe_from_utf8=out), ambig)


def _is_stmt_boundary_tok(k: SyntaxKind, delim_depth: Int32 = 0) -> Bool:
    return (
        k == SyntaxKind.TOK_NEWLINE
        or k == SyntaxKind.TOK_INDENT
        or k == SyntaxKind.TOK_DEDENT
        or k == SyntaxKind.SEMI
        or (k == SyntaxKind.COLON and delim_depth == 0)
    )


def _collect_tokens_and_comments(
    src: String,
    trim_trailing_ws: Bool,
) -> Tuple[List[_NormTok], List[_CommentCtx]]:
    var arena = GreenArena()
    var raw = List[GreenHandle]()
    var diags = List[SyntaxDiagnostic]()
    var bs = src.as_bytes()
    tokenize_range(arena, bs, 0, len(bs), raw, diags, 0, True)

    var toks = List[_NormTok](capacity=len(raw))
    var comments = List[_CommentCtx]()
    var indent_stack = List[Int]()
    indent_stack.append(0)
    var indent_is_cont = List[Bool]()
    indent_is_cont.append(False)
    # Match `lexer.mojo:scan_indent` 8-column tab stops unconditionally.
    var tw = 8
    var at_line_start = True
    var line_indent_cols = 0
    var stmt_indent_cols = 0
    var delim_depth = 0
    var saw_code_on_line = False
    var saw_code_in_stmt = False
    var saw_continuation = False
    var saw_comment_since_last = False
    var code_stmts_before = 0
    var saw_code_at_all = False
    var last_code_kind = SyntaxKind.TOK_EOF
    var after_block_colon = False
    var pending_block_indent = -1
    var pw_idx = List[Int]()
    var pw_lo = List[Int]()
    var pw_hi = List[Int]()
    var ret_cont_col = -1
    var in_ret_cont = False

    for i in range(len(raw)):
        var h = raw[i]
        var k = arena.child_kind(h)
        if k == SyntaxKind.TOK_EOF:
            break
        if k == SyntaxKind.TOK_WS:
            if at_line_start and delim_depth == 0:
                var wbs = arena.token_bytes_span(h)
                for wi in range(len(wbs)):
                    var b = wbs[wi]
                    if b == UInt8(ord("\t")):
                        line_indent_cols = (line_indent_cols // tw + 1) * tw
                    else:
                        line_indent_cols += 1
            continue
        if k == SyntaxKind.TOK_CONTINUATION:
            saw_continuation = True
            at_line_start = False
            continue
        if k == SyntaxKind.TOK_COMMENT:
            var cbs = arena.token_bytes_span(h)
            var end = len(cbs)
            if trim_trailing_ws:
                while end > 0 and _is_hws(cbs[end - 1]):
                    end -= 1
            var c_depth = -1
            var c_over = False
            if not saw_code_on_line and delim_depth == 0:
                var top_ind = indent_stack[len(indent_stack) - 1]
                if after_block_colon and line_indent_cols > top_ind:
                    c_depth = len(indent_stack)
                    if pending_block_indent < 0:
                        pending_block_indent = line_indent_cols
                    elif line_indent_cols > pending_block_indent:
                        c_over = True
                elif line_indent_cols > top_ind:
                    # Over-indented standalone comment stays anchored to enclosing block depth.
                    c_depth = len(indent_stack) - 1
                    c_over = True
                else:
                    # Keep `after_block_colon` active across outer comments until code opens/closes the block.
                    c_depth = 0
                    for si in range(len(indent_stack)):
                        if indent_stack[si] <= line_indent_cols:
                            c_depth = si
                        else:
                            break
                    # Record comments strictly between two indent levels so they anchor to the inner
                    # block if the next code line stays at/inside that inner level (e.g. `  # col 2`).
                    if (
                        indent_stack[c_depth] < line_indent_cols
                        and c_depth + 1 < len(indent_stack)
                        and line_indent_cols < indent_stack[c_depth + 1]
                    ):
                        pw_idx.append(len(comments))
                        pw_lo.append(c_depth)
                        pw_hi.append(indent_stack[c_depth + 1])
            comments.append(
                _CommentCtx(
                    String(StringSpan(unsafe_from_utf8=cbs[0:end])),
                    saw_code_on_line,
                    code_stmts_before,
                    c_depth,
                    c_over,
                )
            )
            saw_comment_since_last = True
            at_line_start = False
            continue
        if k == SyntaxKind.TOK_NEWLINE:
            var line_had_code = saw_code_on_line
            saw_code_on_line = False
            if saw_continuation:
                saw_continuation = False
                continue
            at_line_start = True
            line_indent_cols = 0
            if delim_depth == 0:
                if line_had_code:
                    after_block_colon = last_code_kind == SyntaxKind.COLON
                    pending_block_indent = -1
                if saw_code_in_stmt:
                    code_stmts_before += 1
                    saw_code_in_stmt = False
                # Collapse consecutive logical newlines so blank-line normalization passes.
                if saw_code_at_all and len(toks) > 0:
                    var lk = toks[len(toks) - 1].kind
                    if (
                        lk != SyntaxKind.TOK_NEWLINE
                        and lk != SyntaxKind.TOK_INDENT
                        and lk != SyntaxKind.TOK_DEDENT
                    ):
                        toks.append(_NormTok(SyntaxKind.TOK_NEWLINE, "\n", 0, False, 0, False))
            continue
        if k == SyntaxKind.TOK_INDENT or k == SyntaxKind.TOK_DEDENT:
            saw_continuation = False
            if delim_depth == 0:
                after_block_colon = False
                pending_block_indent = -1
                ret_cont_col = -1
                in_ret_cont = False
                if saw_code_in_stmt:
                    code_stmts_before += 1
                    saw_code_in_stmt = False
                toks.append(_NormTok(k, "", 0, False, 0, False))
            continue

        # First real code token on a logical line at delim_depth == 0 updates the indent stack.
        if at_line_start and delim_depth == 0:
            stmt_indent_cols = line_indent_cols
            if len(pw_idx) > 0:
                var raw_next_depth = 0
                if line_indent_cols > indent_stack[len(indent_stack) - 1]:
                    if after_block_colon:
                        raw_next_depth = len(indent_stack)
                    else:
                        raw_next_depth = len(indent_stack) - 1
                else:
                    for si in range(len(indent_stack)):
                        if indent_stack[si] <= line_indent_cols:
                            raw_next_depth = si
                        else:
                            break
                for pi in range(len(pw_idx)):
                    if line_indent_cols >= pw_hi[pi]:
                        var nd = raw_next_depth
                        var min_d = pw_lo[pi] + 1
                        while (
                            nd > min_d
                            and nd < len(indent_is_cont)
                            and indent_is_cont[nd]
                        ):
                            nd -= 1
                        comments[pw_idx[pi]].indent_depth = nd
                pw_idx.clear()
                pw_lo.clear()
                pw_hi.clear()
            var was_after_block_colon = after_block_colon
            after_block_colon = False
            pending_block_indent = -1
            var top_ind = indent_stack[len(indent_stack) - 1]
            if line_indent_cols > top_ind:
                indent_stack.append(line_indent_cols)
                indent_is_cont.append(not was_after_block_colon)
                toks.append(_NormTok(SyntaxKind.TOK_INDENT, "", 0, False, 0, False))
            else:
                while (
                    len(indent_stack) > 1
                    and line_indent_cols < indent_stack[len(indent_stack) - 1]
                ):
                    _ = indent_stack.pop()
                    _ = indent_is_cont.pop()
                    toks.append(_NormTok(SyntaxKind.TOK_DEDENT, "", 0, False, 0, False))
            if ret_cont_col >= 0 and line_indent_cols <= ret_cont_col:
                ret_cont_col = -1
                in_ret_cont = False
        at_line_start = False

        var was_stmt_start = delim_depth == 0 and (
            not saw_code_in_stmt or last_code_kind == SyntaxKind.COLON
        )
        if was_stmt_start and (
            k == SyntaxKind.KW_RETURN or k == SyntaxKind.KW_YIELD
        ):
            ret_cont_col = stmt_indent_cols
            in_ret_cont = True

        saw_continuation = False
        saw_code_at_all = True
        saw_code_on_line = True
        saw_code_in_stmt = True
        var tok_dd = Int32(delim_depth)
        if delim_depth == 0:
            last_code_kind = k

        if k == SyntaxKind.SEMI and delim_depth == 0:
            code_stmts_before += 1
            saw_code_in_stmt = False
            after_block_colon = False
            pending_block_indent = -1
            ret_cont_col = -1
            in_ret_cont = False

        if k.is_open_delim():
            delim_depth += 1
        elif k.is_close_delim() and delim_depth > 0:
            delim_depth -= 1

        if k.is_string_literal():
            var span = StringSpan(unsafe_from_utf8=arena.token_bytes_span(h))
            var dec = _decode_string_token(span)
            var skind = dec[0]
            var payload = dec[1]
            var ambig = dec[2]
            # Merge adjacent plain/raw/bytes string literals only when no newline/indent/dedent/comment
            # separates them at delim_depth == 0 and no ambiguous escape sits at the boundary.
            if (
                not saw_comment_since_last
                and (skind == 1 or skind == 2 or skind == 5 or skind == 6)
                and len(toks) > 0
            ):
                var last_idx = len(toks) - 1
                if (
                    toks[last_idx].str_kind == skind
                    and not toks[last_idx].ambig_esc_end
                    and toks[last_idx].in_ret_cont == in_ret_cont
                ):
                    toks[last_idx].text += payload
                    toks[last_idx].ambig_esc_end = ambig
                    continue
            toks.append(_NormTok(k, payload, skind, ambig, tok_dd, in_ret_cont))
        else:
            toks.append(_NormTok(k, arena.token_text(h), 0, False, tok_dd, in_ret_cont))
        saw_comment_since_last = False

    # Strip trailing logical TOK_NEWLINE and close open indents at EOF.
    while len(toks) > 0 and toks[len(toks) - 1].kind == SyntaxKind.TOK_NEWLINE:
        _ = toks.pop()
    while len(indent_stack) > 1:
        _ = indent_stack.pop()
        _ = indent_is_cont.pop()
        toks.append(_NormTok(SyntaxKind.TOK_DEDENT, "", 0, False, 0, False))
    return (toks^, comments^)


def _is_expr_ending_before_bracket(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.TOK_IDENT
        or k == SyntaxKind.TOK_BACKTICK
        or k == SyntaxKind.R_PAREN
        or k == SyntaxKind.R_BRACKET
        or k == SyntaxKind.R_BRACE
        or k == SyntaxKind.CARET
        or k == SyntaxKind.KW_SELF_TYPE
        or k == SyntaxKind.KW_TRUE
        or k == SyntaxKind.KW_FALSE
        or k == SyntaxKind.KW_NONE
        or k == SyntaxKind.KW_COMPTIME
        or k == SyntaxKind.KW_ALIAS
        or k == SyntaxKind.TOK_INT
        or k == SyntaxKind.TOK_FLOAT
        or k.is_soft_keyword()
        or k.is_string_literal()
    )


def _is_decl_kw(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.KW_DEF
        or k == SyntaxKind.KW_FN
        or k == SyntaxKind.KW_STRUCT
        or k == SyntaxKind.KW_TRAIT
        or k == SyntaxKind.KW_ENUM
        or k == SyntaxKind.KW_UNION
        or k == SyntaxKind.KW_COMPTIME
        or k == SyntaxKind.KW_ALIAS
    )


def _is_optional_trailing_comma(
    toks: List[_NormTok], idx: Int
) -> Bool:
    """Allow skipping/adding trailing `,` immediately before `}`, non-subscript `]`, or multi-item/call `)`."""
    if idx < 0 or idx + 1 >= len(toks):
        return False
    if toks[idx].kind != SyntaxKind.COMMA:
        return False
    var next_k = toks[idx + 1].kind
    if next_k == SyntaxKind.R_BRACE:
        return True
    if next_k == SyntaxKind.R_BRACKET:
        # Reject stripping `,` inside subscript `[...]` (e.g. `d[1,]`, `Tuple[Int,]`).
        var pdepth = 0
        var j = idx - 1
        while j >= 0:
            var jk = toks[j].kind
            if jk.is_close_delim():
                pdepth += 1
            elif jk.is_open_delim():
                if pdepth == 0:
                    if jk != SyntaxKind.L_BRACKET:
                        return False
                    if j > 0:
                        var pk = toks[j - 1].kind
                        if _is_expr_ending_before_bracket(pk) or (
                            j >= 2 and toks[j - 2].kind == SyntaxKind.DOT
                        ):
                            # Allow decl type-param lists `def f[T: Intable,](...)`
                            if (
                                j >= 2
                                and pk.is_ident_like()
                                and _is_decl_kw(toks[j - 2].kind)
                                and (
                                    (
                                        toks[j - 2].kind != SyntaxKind.KW_COMPTIME
                                        and toks[j - 2].kind != SyntaxKind.KW_ALIAS
                                    )
                                    or j == 2
                                    or _is_stmt_boundary_tok(
                                        toks[j - 3].kind,
                                        toks[j - 3].delim_depth,
                                    )
                                )
                            ):
                                return True
                            return False
                    return True
                pdepth -= 1
            j -= 1
        return False
    if next_k == SyntaxKind.R_PAREN:
        # Guard against collapsing a 1-element tuple `(x,)` into `(x)`.
        # Scan backwards to matching `(` at delim depth 0; allow only if there is
        # at least one other comma OR a same-line call/param/import token precedes `(`.
        var pdepth = 0
        var j = idx - 1
        while j >= 0:
            var jk = toks[j].kind
            if jk.is_close_delim():
                pdepth += 1
            elif jk.is_open_delim():
                if pdepth == 0:
                    if jk != SyntaxKind.L_PAREN:
                        return False
                    if j > 0:
                        var pk = toks[j - 1].kind
                        if (
                            pk == SyntaxKind.TOK_IDENT
                            or pk == SyntaxKind.TOK_BACKTICK
                            or pk == SyntaxKind.R_BRACKET
                            or pk == SyntaxKind.R_PAREN
                            or pk == SyntaxKind.KW_SELF_TYPE
                            or pk == SyntaxKind.KW_TYPE_OF
                            or pk == SyntaxKind.KW_ORIGIN_OF
                            or pk == SyntaxKind.KW_CONFORMS_TO
                            or pk == SyntaxKind.KW_GET_MVALUE_AS_LITREF
                            or pk == SyntaxKind.KW_GET_LITREF_AS_MVALUE
                            or pk == SyntaxKind.KW_GET_ADDRESS_AS_UNINIT_LVALUE
                            or pk == SyntaxKind.KW_GET_ADDRESS_AS_OWNED_VALUE
                            or pk == SyntaxKind.KW_STRUCT_FIELD_REF
                            or pk == SyntaxKind.KW_FUNCTIONS_IN_MODULE
                            or pk == SyntaxKind.KW_GET_CURRENT_FUNCTION_NAME
                            or pk == SyntaxKind.KW_IS_RUN_IN_COMPTIME_INTERPRETER
                            or pk == SyntaxKind.KW_OWNED
                            or pk == SyntaxKind.KW_DEINIT
                            or pk == SyntaxKind.KW_READ
                            or pk == SyntaxKind.KW_WHERE
                            or pk == SyntaxKind.KW_OUT
                            or pk == SyntaxKind.KW_MUT
                            or pk == SyntaxKind.KW_BORROWED
                            or pk == SyntaxKind.KW_INOUT
                            or pk == SyntaxKind.KW_RAISES
                            or pk == SyntaxKind.KW_IMM
                            or (
                                pk == SyntaxKind.KW_ALIAS
                                and j >= 2
                                and not _is_stmt_boundary_tok(
                                    toks[j - 2].kind,
                                    toks[j - 2].delim_depth,
                                )
                            )
                            or pk == SyntaxKind.KW_IMPORT
                            or (
                                pk == SyntaxKind.KW_DEF
                                and j >= 2
                                and toks[j - 2].kind != SyntaxKind.TOK_NEWLINE
                                and toks[j - 2].kind != SyntaxKind.TOK_INDENT
                                and toks[j - 2].kind != SyntaxKind.TOK_DEDENT
                                and toks[j - 2].kind != SyntaxKind.SEMI
                                and not (
                                    toks[j - 2].kind == SyntaxKind.COLON
                                    and toks[j - 2].delim_depth == 0
                                    and idx + 2 < len(toks)
                                    and toks[idx + 2].kind == SyntaxKind.COLON
                                )
                            )
                            or (
                                j >= 2
                                and (
                                    toks[j - 2].kind == SyntaxKind.DOT
                                    or (
                                        _is_decl_kw(toks[j - 2].kind)
                                        and toks[j - 2].kind != SyntaxKind.KW_COMPTIME
                                        and toks[j - 2].kind != SyntaxKind.KW_ALIAS
                                        and toks[j - 1].kind.is_ident_like()
                                    )
                                )
                            )
                        ):
                            return True
                    return False
                pdepth -= 1
            elif pdepth == 0 and jk == SyntaxKind.COMMA:
                return True
            j -= 1
    return False


def _is_import_paren_open(toks: List[_NormTok], idx: Int) -> Bool:
    """Return True if `toks[idx]` is `(` immediately following `from ... import`."""
    if idx < 1 or idx >= len(toks):
        return False
    if toks[idx].kind != SyntaxKind.L_PAREN:
        return False
    if toks[idx - 1].kind != SyntaxKind.KW_IMPORT:
        return False
    var is_from = False
    var j = idx - 2
    while j >= 0:
        var jk = toks[j].kind
        if _is_stmt_boundary_tok(jk, toks[j].delim_depth):
            return False
        if jk == SyntaxKind.KW_FROM:
            is_from = True
            break
        j -= 1
    if not is_from:
        return False
    # Reject wrapping parens containing `;` or bare `*`, or unclosed `(`.
    var pdepth = 0
    var k = idx + 1
    while k < len(toks):
        var kk = toks[k].kind
        if kk.is_open_delim():
            pdepth += 1
        elif kk.is_close_delim():
            if pdepth == 0:
                return kk == SyntaxKind.R_PAREN
            pdepth -= 1
        elif pdepth == 0 and (kk == SyntaxKind.SEMI or kk == SyntaxKind.STAR):
            return False
        k += 1
    return False


def _compare_normalized_tokens(
    orig: List[_NormTok], fmt: List[_NormTok]
) -> Tuple[Bool, String]:
    var i = 0
    var j = 0
    var n = len(orig)
    var m = len(fmt)
    var in_wrapped_import_fmt = False
    while i < n or j < m:
        if i < n and j < m:
            var a = orig[i].copy()
            var b = fmt[j].copy()
            if a.str_kind != 0 and b.str_kind != 0:
                if a.str_kind == b.str_kind and a.text == b.text:
                    if a.in_ret_cont != b.in_ret_cont:
                        return (
                            False,
                            String(
                                t"return/yield continuation boundary mismatch at token {i}: orig='{a.text}' (in_ret_cont={a.in_ret_cont}) vs fmt='{b.text}' (in_ret_cont={b.in_ret_cont})"
                            ),
                        )
                    i += 1
                    j += 1
                    continue
                return (
                    False,
                    String(
                        t"string literal mismatch at token {i}: orig='{a.text}' vs fmt='{b.text}'"
                    ),
                )
            if a.kind == b.kind and a.text == b.text:
                if a.in_ret_cont != b.in_ret_cont:
                    return (
                        False,
                        String(
                            t"return/yield continuation boundary mismatch at token {i}: orig='{a.text}' (in_ret_cont={a.in_ret_cont}) vs fmt='{b.text}' (in_ret_cont={b.in_ret_cont})"
                        ),
                    )
                i += 1
                j += 1
                continue

        # Allow wrapping an unparenthesized `from ... import a, b, ...` in a single `(...)` pair.
        if (
            not in_wrapped_import_fmt
            and j < m
            and _is_import_paren_open(fmt, j)
            and (i >= n or orig[i].kind != SyntaxKind.L_PAREN)
        ):
            in_wrapped_import_fmt = True
            j += 1
            continue
        if in_wrapped_import_fmt and j < m:
            if fmt[j].kind == SyntaxKind.R_PAREN and (
                i >= n
                or _is_stmt_boundary_tok(orig[i].kind, orig[i].delim_depth)
            ):
                in_wrapped_import_fmt = False
                j += 1
                continue
            if (
                fmt[j].kind == SyntaxKind.COMMA
                and j + 1 < m
                and fmt[j + 1].kind == SyntaxKind.R_PAREN
                and (
                    i >= n
                    or _is_stmt_boundary_tok(orig[i].kind, orig[i].delim_depth)
                )
            ):
                j += 1
                continue

        # Optional trailing comma before closing delimiter
        if i < n and _is_optional_trailing_comma(orig, i):
            if j < m and fmt[j].kind == orig[i + 1].kind:
                i += 1
                continue
        if j < m and _is_optional_trailing_comma(fmt, j):
            if i < n and orig[i].kind == fmt[j + 1].kind:
                j += 1
                continue

        if i >= n:
            return (
                False,
                String(
                    t"extra token inserted at index {j}: '{fmt[j].text}' ({fmt[j].kind})"
                ),
            )
        if j >= m:
            return (
                False,
                String(
                    t"token dropped at index {i}: '{orig[i].text}' ({orig[i].kind})"
                ),
            )
        return (
            False,
            String(
                t"token mismatch at orig[{i}]='{orig[i].text}' ({orig[i].kind}) vs fmt[{j}]='{fmt[j].text}' ({fmt[j].kind})"
            ),
        )
    if in_wrapped_import_fmt:
        return (False, "unclosed inserted import parenthesis")
    return (True, "")


def verify_format_safety(
    orig_src: String, fmt_src: String, opts: FormatOptions
) -> Tuple[Bool, String]:
    """Verify formatting preserved all non-trivia code tokens, comments, statement structure, and parse validity."""
    var orig_data = _collect_tokens_and_comments(
        orig_src, opts.trim_trailing_whitespace
    )
    var fmt_data = _collect_tokens_and_comments(
        fmt_src, opts.trim_trailing_whitespace
    )

    var orig_comments = orig_data[1].copy()
    var fmt_comments = fmt_data[1].copy()
    if len(orig_comments) != len(fmt_comments):
        return (
            False,
            String(
                t"comment count mismatch: orig={len(orig_comments)} vs fmt={len(fmt_comments)}"
            ),
        )
    for i in range(len(orig_comments)):
        var oc = orig_comments[i].copy()
        var fc = fmt_comments[i].copy()
        if oc.text != fc.text:
            return (
                False,
                String(
                    t"comment mismatch at index {i}: orig='{oc.text}' vs fmt='{fc.text}'"
                ),
            )
        if (
            oc.is_inline != fc.is_inline
            or oc.code_stmts_before != fc.code_stmts_before
            or oc.indent_depth != fc.indent_depth
            or (fc.is_over_indented and not oc.is_over_indented)
        ):
            return (
                False,
                String(
                    t"comment context mismatch at index {i}: orig=(inline={oc.is_inline},stmt={oc.code_stmts_before},depth={oc.indent_depth},over={oc.is_over_indented}) vs fmt=(inline={fc.is_inline},stmt={fc.code_stmts_before},depth={fc.indent_depth},over={fc.is_over_indented})"
                ),
            )

    var tok_res = _compare_normalized_tokens(orig_data[0], fmt_data[0])
    if not tok_res[0]:
        return tok_res

    var fmt_tree = parse_source(fmt_src, PARSE_STRUCTURED)
    if fmt_tree.has_errors():
        var d0 = fmt_tree.diagnostics[][0].copy()
        return (
            False,
            String(
                t"formatted output failed to parse: {d0.code}: {d0.message} at byte {d0.start_byte}"
            ),
        )
    return (True, "")
