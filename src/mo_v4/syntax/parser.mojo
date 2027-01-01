"""Full lossless CST parser with recovery, dual-phase body skipping, and incremental reparse.

Features:
- Lossless byte-exact green tree construction (`render(parse(s)) == s`) across all
  three `LazyParsing.md` modes (`PARSE_FULL`, `PARSE_LAZY_DECL`, `PARSE_TOP_SKIP`).
- Syntax recovery matching v3 semantics:
  - Missing-node insertion (`SyntaxKind.MISSING` with `FLAG_IS_MISSING | FLAG_HAS_ERROR`)
    for unclosed `(`/`[`/`{`, unclosed call/subscript argument lists, and missing `:`.
  - Col-0 delimiter recovery when an unclosed delimiter leaks into a col-0 top-level
    declaration starter (`E-LEX-UNCLOSED-DELIM`).
  - Partial `foo.` and bare `.` nodes wrapped in `ATTR_EXPR` with `MISSING` member
    and `E-PARSE-EXPECTED-MEMBER`.
  - Unclosed `foo(x` / `foo[x` wrapped in `CALL_EXPR`/`ARG_LIST`/`SUBSCRIPT_LIST`
    with `MISSING` closer and `E-PARSE-UNCLOSED-CALL` / `E-PARSE-UNCLOSED-SUBSCRIPT`.
- Indentation-block incremental reparse (`reparse_edit` and zero-copy
  `reparse_edit_in_place`) preserving all 6 block-isolation invariants + trailing
  colon safety + ancestor escalation + clean fallback to full-file parse.
"""

from std.collections import List

from .green import GreenArena, GreenHandle, GreenTree, SyntaxDiagnostic
from .lexer import (
    LineInfo,
    _is_method_recovery_starter,
    is_col0_top_level_decl_starter,
    peek_next_code_indent,
    scan_indent,
    scan_logical_line,
    skip_indented_body,
    tokenize_range,
)
from .structured_parser import (
    build_structured_trailing_trivia,
    parse_structured_block,
    parse_structured_block_bounded,
    parse_structured_into_arena,
)
from .syntax_kind import (
    FLAG_COL0_RECOVERY,
    FLAG_EOF_NO_NL,
    FLAG_HAS_ERROR,
    FLAG_HAS_LEX_ERROR,
    FLAG_IS_MISSING,
    FLAG_MISMATCH_DELIM,
    FLAG_MIXED_INDENT,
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
    PARSE_FULL,
    PARSE_LAZY_DECL,
    PARSE_STRUCTURED,
    PARSE_TOP_SKIP,
    SyntaxKind,
)

comptime MAX_EXPR_NEST_DEPTH: Int = 1000
comptime EXPR_TOO_DEEP_CODE: StaticString = "E_EXPR_TOO_DEEP"
comptime EXPR_TOO_DEEP_MSG: StaticString = (
    "expression is nested too deeply; split it into smaller expressions"
)


@always_inline
def _effective_max_expr_depth(max_expr_nesting_depth: Int) -> Int:
    if max_expr_nesting_depth <= 0:
        return MAX_EXPR_NEST_DEPTH
    return max_expr_nesting_depth


@always_inline
def _is_binary_expr_op(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.PLUS
        or k == SyntaxKind.MINUS
        or k == SyntaxKind.STAR
        or k == SyntaxKind.SLASH
        or k == SyntaxKind.SLASH_SLASH
        or k == SyntaxKind.PERCENT
        or k == SyntaxKind.STAR_STAR
        or k == SyntaxKind.AT
        or k == SyntaxKind.LSHIFT
        or k == SyntaxKind.RSHIFT
        or k == SyntaxKind.AMP
        or k == SyntaxKind.PIPE
        or k == SyntaxKind.CARET
        or k == SyntaxKind.EQ_EQ
        or k == SyntaxKind.NEQ
        or k == SyntaxKind.NEQ_DIAMOND
        or k == SyntaxKind.LESS
        or k == SyntaxKind.LEQ
        or k == SyntaxKind.GREATER
        or k == SyntaxKind.GEQ
        or k == SyntaxKind.KW_AND
        or k == SyntaxKind.KW_OR
        or k == SyntaxKind.KW_IN
        or k == SyntaxKind.KW_IS
    )


@always_inline
def _is_expr_chain_reset(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.COMMA
        or k == SyntaxKind.SEMI
        or k == SyntaxKind.COLON
        or k == SyntaxKind.EQUAL
        or k == SyntaxKind.COLON_EQ
        or k == SyntaxKind.PLUS_EQ
        or k == SyntaxKind.MINUS_EQ
        or k == SyntaxKind.STAR_EQ
        or k == SyntaxKind.SLASH_EQ
        or k == SyntaxKind.SLASH_SLASH_EQ
        or k == SyntaxKind.PERCENT_EQ
        or k == SyntaxKind.STAR_STAR_EQ
        or k == SyntaxKind.AMP_EQ
        or k == SyntaxKind.PIPE_EQ
        or k == SyntaxKind.CARET_EQ
        or k == SyntaxKind.LSHIFT_EQ
        or k == SyntaxKind.RSHIFT_EQ
        or k == SyntaxKind.AT_EQ
    )


@always_inline
def _emit_expr_too_deep(
    mut diags: List[SyntaxDiagnostic],
    mut expr_too_deep: Bool,
    off: UInt32,
    tok_len: UInt32,
    line: UInt32,
):
    # upstream: Mojo/lib/MojoParser/SharedState.cpp:checkExprTooDeep
    if not expr_too_deep:
        expr_too_deep = True
        diags.append(
            SyntaxDiagnostic(
                String(EXPR_TOO_DEEP_CODE),
                String(EXPR_TOO_DEEP_MSG),
                off,
                off + tok_len,
                line,
                0,
            )
        )


@always_inline
def _hdr_to_node_kind(hdr_kind: UInt8) -> SyntaxKind:
    if hdr_kind == HDR_DECL_FUNC:
        return SyntaxKind.DECL_FUNC
    if hdr_kind == HDR_DECL_STRUCT:
        return SyntaxKind.DECL_STRUCT
    if hdr_kind == HDR_DECL_TRAIT:
        return SyntaxKind.DECL_TRAIT
    if hdr_kind == HDR_DECL_ENUM:
        return SyntaxKind.DECL_ENUM
    if hdr_kind == HDR_DECL_UNION:
        return SyntaxKind.DECL_UNION
    if hdr_kind == HDR_DECL_EXTENSION:
        return SyntaxKind.DECL_EXTENSION
    if hdr_kind == HDR_DECL_ALIAS:
        return SyntaxKind.DECL_ALIAS
    if hdr_kind == HDR_DECL_COMPTIME:
        return SyntaxKind.DECL_COMPTIME
    if hdr_kind == HDR_DECL_VAR:
        return SyntaxKind.DECL_VAR
    if hdr_kind == HDR_IMPORT:
        return SyntaxKind.IMPORT_STMT
    return SyntaxKind.COMPOUND_STMT


@always_inline
def _is_decl_with_decorators(hdr_kind: UInt8) -> Bool:
    return (
        hdr_kind == HDR_DECL_FUNC
        or hdr_kind == HDR_DECL_STRUCT
        or hdr_kind == HDR_DECL_TRAIT
        or hdr_kind == HDR_DECL_ENUM
        or hdr_kind == HDR_DECL_UNION
        or hdr_kind == HDR_DECL_EXTENSION
    )


@always_inline
def _is_decl_with_param_lists(hdr_kind: UInt8) -> Bool:
    return (
        hdr_kind == HDR_DECL_FUNC
        or hdr_kind == HDR_DECL_STRUCT
        or hdr_kind == HDR_DECL_TRAIT
        or hdr_kind == HDR_DECL_ENUM
        or hdr_kind == HDR_DECL_UNION
        or hdr_kind == HDR_DECL_EXTENSION
    )


@always_inline
def _is_postfix_receiver_kind(k: SyntaxKind) -> Bool:
    return (
        k.is_ident_like()
        or k.is_literal()
        or k == SyntaxKind.KW_SELF_TYPE
        or k == SyntaxKind.KW_TRUE
        or k == SyntaxKind.KW_FALSE
        or k == SyntaxKind.KW_NONE
        or k == SyntaxKind.R_PAREN
        or k == SyntaxKind.R_BRACKET
        or k == SyntaxKind.R_BRACE
        or k == SyntaxKind.CALL_EXPR
        or k == SyntaxKind.ATTR_EXPR
        or k == SyntaxKind.SUBSCRIPT_LIST
    )


@always_inline
def _is_attr_member_kind(k: SyntaxKind) -> Bool:
    return k.is_ident_like() or k.is_keyword()


@always_inline
def _matching_close_kind(open_k: SyntaxKind) -> SyntaxKind:
    if open_k == SyntaxKind.L_PAREN:
        return SyntaxKind.R_PAREN
    if open_k == SyntaxKind.L_BRACKET:
        return SyntaxKind.R_BRACKET
    return SyntaxKind.R_BRACE


@always_inline
def _is_ident_byte(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or b == UInt8(ord("_"))
    )


def _line_first_code_pos(bytes: Span[UInt8, _], start: Int, end: Int) -> Int:
    var p = start
    while p < end and (
        bytes[p] == UInt8(ord(" ")) or bytes[p] == UInt8(ord("\t"))
    ):
        p += 1
    return p


def _starts_with_kw(
    bytes: Span[UInt8, _], pos: Int, end: Int, kw: StaticString
) -> Bool:
    var kbs = kw.as_bytes()
    var klen = len(kbs)
    if pos + klen > end:
        return False
    for i in range(klen):
        if bytes[pos + i] != kbs[i]:
            return False
    if pos + klen < end and _is_ident_byte(bytes[pos + klen]):
        return False
    return True


def _scan_header_line_tail(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Tuple[Bool, Bool, Bool, UInt8, Bool]:
    """Scan a logical header line returning `(has_block_colon, has_inline_suite, has_d0_eq, last_sig_byte, ends_with_arrow)`.
    """
    var p = start
    var depth = 0
    var in_quote: UInt8 = 0
    var triple = False
    var saw_d0_colon = False
    var saw_tok_after_colon = False
    var has_d0_eq = False
    var prev_sig: UInt8 = 0
    var last_sig: UInt8 = 0
    while p < end:
        var b = bytes[p]
        if in_quote != 0:
            if b == UInt8(ord("\\")) and p + 1 < end:
                p += 2
                continue
            if triple:
                if (
                    p + 2 < end
                    and bytes[p] == in_quote
                    and bytes[p + 1] == in_quote
                    and bytes[p + 2] == in_quote
                ):
                    in_quote = 0
                    triple = False
                    p += 3
                    continue
                p += 1
                continue
            if b == in_quote:
                in_quote = 0
            p += 1
            continue
        if b == UInt8(ord("#")):
            while (
                p < end
                and bytes[p] != UInt8(ord("\n"))
                and bytes[p] != UInt8(ord("\r"))
            ):
                p += 1
            continue
        if (
            b == UInt8(ord(" "))
            or b == UInt8(ord("\t"))
            or b == UInt8(ord("\n"))
            or b == UInt8(ord("\r"))
            or b == UInt8(ord("\\"))
        ):
            p += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            in_quote = b
            if p + 2 < end and bytes[p + 1] == b and bytes[p + 2] == b:
                triple = True
                p += 3
            else:
                triple = False
                p += 1
            prev_sig = last_sig
            last_sig = b
            if saw_d0_colon:
                saw_tok_after_colon = True
            continue
        if b == UInt8(ord("(")) or b == UInt8(ord("[")) or b == UInt8(ord("{")):
            depth += 1
            prev_sig = last_sig
            last_sig = b
            if saw_d0_colon:
                saw_tok_after_colon = True
            p += 1
            continue
        if b == UInt8(ord(")")) or b == UInt8(ord("]")) or b == UInt8(ord("}")):
            if depth > 0:
                depth -= 1
            prev_sig = last_sig
            last_sig = b
            if saw_d0_colon:
                saw_tok_after_colon = True
            p += 1
            continue
        if depth == 0 and b == UInt8(ord(":")):
            if p + 1 < end and bytes[p + 1] == UInt8(ord("=")):
                prev_sig = b
                last_sig = UInt8(ord("="))
                if saw_d0_colon:
                    saw_tok_after_colon = True
                p += 2
                continue
            if not saw_d0_colon:
                saw_d0_colon = True
                prev_sig = last_sig
                last_sig = b
                p += 1
                continue
        if depth == 0 and b == UInt8(ord("=")):
            var prev_cmp = p > start and (
                bytes[p - 1] == UInt8(ord("="))
                or bytes[p - 1] == UInt8(ord("!"))
                or bytes[p - 1] == UInt8(ord("<"))
                or bytes[p - 1] == UInt8(ord(">"))
            )
            var next_eq = p + 1 < end and bytes[p + 1] == UInt8(ord("="))
            if not prev_cmp and not next_eq:
                has_d0_eq = True
        prev_sig = last_sig
        last_sig = b
        if saw_d0_colon:
            saw_tok_after_colon = True
        p += 1
    var has_block_colon = (
        saw_d0_colon and not saw_tok_after_colon and last_sig == UInt8(ord(":"))
    )
    var has_inline_suite = saw_d0_colon and saw_tok_after_colon
    var ends_with_arrow = prev_sig == UInt8(ord("-")) and last_sig == UInt8(
        ord(">")
    )
    return (
        has_block_colon,
        has_inline_suite,
        has_d0_eq,
        last_sig,
        ends_with_arrow,
    )


def _is_decl_header_continuation(
    bytes: Span[UInt8, _],
    nxt_start: Int,
    nxt_end: Int,
    nxt_indent: Int,
    hdr_indent: Int,
    hdr_kind: UInt8,
    last_sig_byte: UInt8,
    has_d0_eq: Bool,
    prev_ends_arrow: Bool = False,
) -> Bool:
    var p = _line_first_code_pos(bytes, nxt_start, nxt_end)
    if p >= nxt_end:
        return False
    if hdr_kind == HDR_DECL_COMPTIME or hdr_kind == HDR_DECL_ALIAS:
        if has_d0_eq:
            return False
        return _starts_with_kw(bytes, p, nxt_end, "where")
    if _starts_with_kw(bytes, p, nxt_end, "where"):
        return True
    if nxt_indent > hdr_indent:
        if prev_ends_arrow:
            return True
        if bytes[p] == UInt8(ord("(")) and last_sig_byte == UInt8(ord("]")):
            return True
        if (
            p + 1 < nxt_end
            and bytes[p] == UInt8(ord("-"))
            and bytes[p + 1] == UInt8(ord(">"))
        ):
            return True
        if (
            _starts_with_kw(bytes, p, nxt_end, "raises")
            or _starts_with_kw(bytes, p, nxt_end, "capturing")
            or _starts_with_kw(bytes, p, nxt_end, "__accesses")
        ):
            return True
    return False


def _next_non_trivia_kind(
    arena: GreenArena, tokens: List[GreenHandle], start_idx: Int, end_idx: Int
) -> SyntaxKind:
    var i = start_idx
    while i < end_idx:
        var k = arena.child_kind(tokens[i])
        if not k.is_trivia():
            return k
        i += 1
    return SyntaxKind.TOK_EOF


def _find_group_end(
    arena: GreenArena,
    tokens: List[GreenHandle],
    open_idx: Int,
    end_idx: Int,
    open_k: SyntaxKind,
    close_k: SyntaxKind,
) -> Int:
    """Return index of matching `close_k`, or `-1` if unclosed within `[open_idx, end_idx)`.
    """
    var depth = 0
    for i in range(open_idx, end_idx):
        var k = arena.child_kind(tokens[i])
        if k == open_k:
            depth += 1
        elif k == close_k:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _structure_header_tokens(
    mut arena: GreenArena,
    tokens: List[GreenHandle],
    start_idx: Int,
    end_idx: Int,
    hdr_kind: UInt8,
    has_colon_or_inline: Bool,
    base_offset: UInt32,
    base_line: UInt32,
    mut out: List[GreenHandle],
    mut diags: List[SyntaxDiagnostic],
    structure_inline_fn_body: Bool = False,
    max_expr_nesting_depth: Int = MAX_EXPR_NEST_DEPTH,
    suppress_missing_colon: Bool = False,
):
    """Wrap decl header `[...]`/`(...)` into `PARAM_LIST` with missing-delim/colon recovery.
    """
    var i = start_idx
    var off = base_offset
    var line = base_line
    var param_lists_seen = 0
    var stopped_params = False
    var in_params_phase = _is_decl_with_param_lists(hdr_kind)
    var paren_d = 0
    var bracket_d = 0
    var brace_d = 0

    while i < end_idx:
        var th = tokens[i]
        var tk = arena.child_kind(th)
        if in_params_phase and not stopped_params:
            if (
                tk == SyntaxKind.COLON
                or tk == SyntaxKind.ARROW
                or tk == SyntaxKind.KW_WHERE
                or tk == SyntaxKind.KW_RAISES
            ):
                stopped_params = True
            elif (
                param_lists_seen > 0
                and tk == SyntaxKind.TOK_IDENT
                and (
                    arena.token_text(th) == "__accesses"
                    or arena.token_text(th) == "abi"
                )
            ):
                var pk = i + 1
                while pk < end_idx and arena.child_kind(tokens[pk]).is_trivia():
                    pk += 1
                if (
                    pk < end_idx
                    and arena.child_kind(tokens[pk]) == SyntaxKind.L_PAREN
                ):
                    stopped_params = True

        if (
            in_params_phase
            and not stopped_params
            and param_lists_seen < 3
            and (tk == SyntaxKind.L_PAREN or tk == SyntaxKind.L_BRACKET)
        ):
            var close_k = _matching_close_kind(tk)
            var close_idx = _find_group_end(
                arena, tokens, i, end_idx, tk, close_k
            )
            var kids = List[GreenHandle]()
            var extra_flags: UInt16 = 0
            if close_idx >= 0:
                for j in range(i, close_idx + 1):
                    var jt = tokens[j]
                    kids.append(jt)
                    off += arena.child_text_len(jt)
                    line += arena.child_nl_count(jt)
                i = close_idx + 1
            else:
                for j in range(i, end_idx):
                    var jt = tokens[j]
                    kids.append(jt)
                    off += arena.child_text_len(jt)
                    line += arena.child_nl_count(jt)
                var miss = arena.intern_empty_token(
                    SyntaxKind.MISSING, FLAG_IS_MISSING | FLAG_HAS_ERROR
                )
                kids.append(miss)
                extra_flags |= (
                    FLAG_UNCLOSED_DELIM | FLAG_IS_MISSING | FLAG_HAS_ERROR
                )
                diags.append(
                    SyntaxDiagnostic(
                        "E-PARSE-UNCLOSED-DELIM",
                        "unclosed parameter list delimiter",
                        off,
                        off,
                        line,
                        0,
                    )
                )
                i = end_idx
            out.append(
                arena.intern_node(SyntaxKind.PARAM_LIST, 0, kids, extra_flags)
            )
            param_lists_seen += 1
            continue

        if tk == SyntaxKind.L_PAREN:
            paren_d += 1
        elif tk == SyntaxKind.R_PAREN and paren_d > 0:
            paren_d -= 1
        elif tk == SyntaxKind.L_BRACKET:
            bracket_d += 1
        elif tk == SyntaxKind.R_BRACKET and bracket_d > 0:
            bracket_d -= 1
        elif tk == SyntaxKind.L_BRACE:
            brace_d += 1
        elif tk == SyntaxKind.R_BRACE and brace_d > 0:
            brace_d -= 1
        elif (
            structure_inline_fn_body
            and tk == SyntaxKind.COLON
            and paren_d == 0
            and bracket_d == 0
            and brace_d == 0
        ):
            out.append(th)
            off += arena.child_text_len(th)
            line += arena.child_nl_count(th)
            i += 1
            if i < end_idx:
                var expr_too_deep = False
                _structure_expr_tokens(
                    arena,
                    tokens,
                    i,
                    end_idx,
                    off,
                    line,
                    0,
                    max_expr_nesting_depth,
                    expr_too_deep,
                    out,
                    diags,
                )
            return

        out.append(th)
        off += arena.child_text_len(th)
        line += arena.child_nl_count(th)
        i += 1

    # Missing colon recovery on declarations requiring `:`.
    # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:2513
    if (
        _is_decl_with_param_lists(hdr_kind)
        and not has_colon_or_inline
        and not suppress_missing_colon
    ):
        var miss_col = arena.intern_empty_token(
            SyntaxKind.MISSING, FLAG_IS_MISSING | FLAG_HAS_ERROR
        )
        # Insert missing colon right before trailing newline/ws/comment if present,
        # and anchor the diagnostic before trailing newline so it stays on the header line.
        var insert_pos = len(out)
        var diag_off = off
        var diag_line = line
        while (
            insert_pos > 0 and arena.child_kind(out[insert_pos - 1]).is_trivia()
        ):
            insert_pos -= 1
            diag_off -= arena.child_text_len(out[insert_pos])
            diag_line -= arena.child_nl_count(out[insert_pos])
        var miss_msg = String("expected ':' after declaration header")
        var miss_code = String("E-PARSE-EXPECTED-COLON")
        if hdr_kind == HDR_DECL_FUNC:
            miss_msg = String("expected ':' in function definition")
        elif hdr_kind == HDR_DECL_UNION or hdr_kind == HDR_DECL_ENUM:
            var _nt_cnt = 0
            for _ti in range(start_idx, end_idx):
                var _tk = arena.child_kind(tokens[_ti])
                if not _tk.is_trivia() and _tk != SyntaxKind.TOK_EOF:
                    _nt_cnt += 1
            if _nt_cnt <= 1:
                miss_code = String("E-PARSE-EXPECTED-NAME")
                miss_msg = String(
                    "expected union name"
                ) if hdr_kind == HDR_DECL_UNION else String(
                    "expected enum name"
                )
            else:
                miss_msg = String(
                    "expected ':' in union definition"
                ) if hdr_kind == HDR_DECL_UNION else String(
                    "expected ':' in enum definition"
                )
        if miss_code == "E-PARSE-EXPECTED-COLON":
            out.insert(insert_pos, miss_col)
        diags.append(
            SyntaxDiagnostic(
                miss_code,
                miss_msg,
                diag_off,
                diag_off,
                diag_line,
                0,
            )
        )


def _structure_expr_tokens(
    mut arena: GreenArena,
    tokens: List[GreenHandle],
    start_idx: Int,
    end_idx: Int,
    base_offset: UInt32,
    base_line: UInt32,
    depth: Int,
    max_expr_nesting_depth: Int,
    mut expr_too_deep: Bool,
    mut out: List[GreenHandle],
    mut diags: List[SyntaxDiagnostic],
):
    """Build CALL_EXPR / ARG_LIST / SUBSCRIPT_LIST / ATTR_EXPR with v3-parity recovery.
    """
    var i = start_idx
    var off = base_offset
    var line = base_line
    var prev_sig_kind = SyntaxKind.TOK_EOF
    var prev_sig_out_idx = -1
    var expr_depth = 0
    var local_brace_depth = 0

    while i < end_idx:
        var th = tokens[i]
        var tk = arena.child_kind(th)

        if tk.is_trivia():
            out.append(th)
            off += arena.child_text_len(th)
            line += arena.child_nl_count(th)
            i += 1
            continue

        if _is_expr_chain_reset(tk):
            expr_depth = 0
        elif tk == SyntaxKind.L_BRACE:
            local_brace_depth += 1
            if depth + expr_depth + local_brace_depth > max_expr_nesting_depth:
                _emit_expr_too_deep(
                    diags, expr_too_deep, off, arena.child_text_len(th), line
                )
        elif tk == SyntaxKind.R_BRACE:
            if local_brace_depth > 0:
                local_brace_depth -= 1
            expr_depth = 0
        elif _is_binary_expr_op(tk) and _is_postfix_receiver_kind(
            prev_sig_kind
        ):
            expr_depth += 1
            if (
                depth + expr_depth + local_brace_depth + 1
                > max_expr_nesting_depth
            ):
                _emit_expr_too_deep(
                    diags, expr_too_deep, off, arena.child_text_len(th), line
                )

        if tk == SyntaxKind.DOT:
            var next_k = _next_non_trivia_kind(arena, tokens, i + 1, end_idx)
            if not _is_attr_member_kind(next_k):
                # Partial `foo.` or bare `.` recovery (matching v3 E-PARSE-EXPECTED-MEMBER).
                var attr_kids = List[GreenHandle]()
                if (
                    _is_postfix_receiver_kind(prev_sig_kind)
                    and prev_sig_out_idx >= 0
                    and prev_sig_out_idx < len(out)
                ):
                    for k in range(prev_sig_out_idx, len(out)):
                        attr_kids.append(out[k])
                    out.resize(prev_sig_out_idx, GreenHandle.INVALID)
                attr_kids.append(th)
                var dot_start = off
                off += arena.child_text_len(th)
                line += arena.child_nl_count(th)
                var miss = arena.intern_empty_token(
                    SyntaxKind.MISSING, FLAG_IS_MISSING | FLAG_HAS_ERROR
                )
                attr_kids.append(miss)
                var attr_node = arena.intern_node(
                    SyntaxKind.ATTR_EXPR,
                    0,
                    attr_kids,
                    FLAG_IS_MISSING | FLAG_HAS_ERROR,
                )
                prev_sig_out_idx = len(out)
                out.append(attr_node)
                prev_sig_kind = SyntaxKind.ATTR_EXPR
                diags.append(
                    SyntaxDiagnostic(
                        "E-PARSE-EXPECTED-MEMBER",
                        "expected member identifier after '.'",
                        dot_start,
                        off,
                        line,
                        0,
                    )
                )
                i += 1
                continue

        if not expr_too_deep and tk == SyntaxKind.L_PAREN:
            var child_depth = depth + expr_depth + local_brace_depth + 1
            if child_depth > max_expr_nesting_depth:
                _emit_expr_too_deep(
                    diags, expr_too_deep, off, arena.child_text_len(th), line
                )
            else:
                var close_idx = _find_group_end(
                    arena,
                    tokens,
                    i,
                    end_idx,
                    SyntaxKind.L_PAREN,
                    SyntaxKind.R_PAREN,
                )
                var is_call = _is_postfix_receiver_kind(prev_sig_kind)
                var arg_kids = List[GreenHandle]()
                var extra_flags: UInt16 = 0
                arg_kids.append(th)
                var inner_off = off + arena.child_text_len(th)
                var inner_line = line + arena.child_nl_count(th)
                if close_idx >= 0:
                    _structure_expr_tokens(
                        arena,
                        tokens,
                        i + 1,
                        close_idx,
                        inner_off,
                        inner_line,
                        child_depth,
                        max_expr_nesting_depth,
                        expr_too_deep,
                        arg_kids,
                        diags,
                    )
                    var rtok = tokens[close_idx]
                    arg_kids.append(rtok)
                    for j in range(i, close_idx + 1):
                        off += arena.child_text_len(tokens[j])
                        line += arena.child_nl_count(tokens[j])
                    i = close_idx + 1
                else:
                    _structure_expr_tokens(
                        arena,
                        tokens,
                        i + 1,
                        end_idx,
                        inner_off,
                        inner_line,
                        child_depth,
                        max_expr_nesting_depth,
                        expr_too_deep,
                        arg_kids,
                        diags,
                    )
                    for j in range(i, end_idx):
                        off += arena.child_text_len(tokens[j])
                        line += arena.child_nl_count(tokens[j])
                    var miss = arena.intern_empty_token(
                        SyntaxKind.MISSING, FLAG_IS_MISSING | FLAG_HAS_ERROR
                    )
                    arg_kids.append(miss)
                    extra_flags |= (
                        FLAG_UNCLOSED_DELIM | FLAG_IS_MISSING | FLAG_HAS_ERROR
                    )
                    diags.append(
                        SyntaxDiagnostic(
                            "E-PARSE-UNCLOSED-CALL" if is_call else "E-PARSE-UNCLOSED-DELIM",
                            "expected ')' in call argument list" if is_call else "expected ')' to close delimiter",
                            off,
                            off,
                            line,
                            0,
                        )
                    )
                    i = end_idx

                if is_call:
                    var arg_list = arena.intern_node(
                        SyntaxKind.ARG_LIST, 0, arg_kids, extra_flags
                    )
                    var call_kids = List[GreenHandle]()
                    if prev_sig_out_idx >= 0 and prev_sig_out_idx < len(out):
                        for k in range(prev_sig_out_idx, len(out)):
                            call_kids.append(out[k])
                        out.resize(prev_sig_out_idx, GreenHandle.INVALID)
                    call_kids.append(arg_list)
                    var call_node = arena.intern_node(
                        SyntaxKind.CALL_EXPR, 0, call_kids, extra_flags
                    )
                    prev_sig_out_idx = len(out)
                    out.append(call_node)
                    prev_sig_kind = SyntaxKind.CALL_EXPR
                else:
                    # Grouped expression / tuple: emit tokens cleanly (preserving MISSING if unclosed).
                    for k in range(len(arg_kids)):
                        out.append(arg_kids[k])
                    prev_sig_out_idx = len(out) - 1
                    prev_sig_kind = SyntaxKind.R_PAREN
                continue

        if not expr_too_deep and tk == SyntaxKind.L_BRACKET:
            var child_depth = depth + expr_depth + local_brace_depth + 1
            if child_depth > max_expr_nesting_depth:
                _emit_expr_too_deep(
                    diags, expr_too_deep, off, arena.child_text_len(th), line
                )
            else:
                var close_idx = _find_group_end(
                    arena,
                    tokens,
                    i,
                    end_idx,
                    SyntaxKind.L_BRACKET,
                    SyntaxKind.R_BRACKET,
                )
                var sub_kids = List[GreenHandle]()
                var extra_flags: UInt16 = 0
                sub_kids.append(th)
                var inner_off = off + arena.child_text_len(th)
                var inner_line = line + arena.child_nl_count(th)
                if close_idx >= 0:
                    _structure_expr_tokens(
                        arena,
                        tokens,
                        i + 1,
                        close_idx,
                        inner_off,
                        inner_line,
                        child_depth,
                        max_expr_nesting_depth,
                        expr_too_deep,
                        sub_kids,
                        diags,
                    )
                    sub_kids.append(tokens[close_idx])
                    for j in range(i, close_idx + 1):
                        off += arena.child_text_len(tokens[j])
                        line += arena.child_nl_count(tokens[j])
                    i = close_idx + 1
                else:
                    _structure_expr_tokens(
                        arena,
                        tokens,
                        i + 1,
                        end_idx,
                        inner_off,
                        inner_line,
                        child_depth,
                        max_expr_nesting_depth,
                        expr_too_deep,
                        sub_kids,
                        diags,
                    )
                    for j in range(i, end_idx):
                        off += arena.child_text_len(tokens[j])
                        line += arena.child_nl_count(tokens[j])
                    var miss = arena.intern_empty_token(
                        SyntaxKind.MISSING, FLAG_IS_MISSING | FLAG_HAS_ERROR
                    )
                    sub_kids.append(miss)
                    extra_flags |= (
                        FLAG_UNCLOSED_DELIM | FLAG_IS_MISSING | FLAG_HAS_ERROR
                    )
                    diags.append(
                        SyntaxDiagnostic(
                            "E-PARSE-UNCLOSED-SUBSCRIPT",
                            "expected ']' in subscript expression",
                            off,
                            off,
                            line,
                            0,
                        )
                    )
                    i = end_idx
                var sub_node = arena.intern_node(
                    SyntaxKind.SUBSCRIPT_LIST, 0, sub_kids, extra_flags
                )
                prev_sig_out_idx = len(out)
                out.append(sub_node)
                prev_sig_kind = SyntaxKind.SUBSCRIPT_LIST
                continue

        prev_sig_out_idx = len(out)
        prev_sig_kind = tk
        out.append(th)
        off += arena.child_text_len(th)
        line += arena.child_nl_count(th)
        i += 1


# ---------------------------------------------------------------------------
# Node builders
# ---------------------------------------------------------------------------


def _build_trivia_group(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    indent_cols: Int16,
    flags: UInt16,
    mut diags: List[SyntaxDiagnostic],
) -> GreenHandle:
    var kids = List[GreenHandle]()
    tokenize_range(arena, bytes, start, end, kids, diags, 0, False)
    return arena.intern_node(SyntaxKind.TRIVIA_GROUP, indent_cols, kids, flags)


def _build_decorator_node(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    indent_cols: Int16,
    flags: UInt16,
    mode: UInt8,
    mut diags: List[SyntaxDiagnostic],
    max_expr_nesting_depth: Int = MAX_EXPR_NEST_DEPTH,
) -> GreenHandle:
    var raw = List[GreenHandle]()
    tokenize_range(arena, bytes, start, end, raw, diags, 0, True)
    if mode == PARSE_FULL:
        var structured = List[GreenHandle](capacity=len(raw))
        var expr_too_deep = False
        _structure_expr_tokens(
            arena,
            raw,
            0,
            len(raw),
            UInt32(start),
            0,
            0,
            _effective_max_expr_depth(max_expr_nesting_depth),
            expr_too_deep,
            structured,
            diags,
        )
        return arena.intern_node(
            SyntaxKind.DECORATOR, indent_cols, structured, flags
        )
    return arena.intern_node(SyntaxKind.DECORATOR, indent_cols, raw, flags)


def _build_header_node(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    dec_spans: List[Tuple[Int, Int, Int, UInt16]],
    decl_start: Int,
    decl_end: Int,
    hdr_indent: Int16,
    hdr_flags: UInt16,
    hdr_kind: UInt8,
    has_colon_or_inline: Bool,
    mode: UInt8,
    mut diags: List[SyntaxDiagnostic],
    max_expr_nesting_depth: Int = MAX_EXPR_NEST_DEPTH,
    suppress_missing_colon: Bool = False,
) -> GreenHandle:
    var eff_max = _effective_max_expr_depth(max_expr_nesting_depth)
    var kids = List[GreenHandle]()
    for di in range(len(dec_spans)):
        var sp = dec_spans[di]
        if sp[2] < 0:
            kids.append(
                _build_trivia_group(
                    arena, bytes, sp[0], sp[1], Int16(-sp[2] - 1), sp[3], diags
                )
            )
        else:
            kids.append(
                _build_decorator_node(
                    arena,
                    bytes,
                    sp[0],
                    sp[1],
                    Int16(sp[2]),
                    sp[3],
                    mode,
                    diags,
                    eff_max,
                )
            )
    var raw = List[GreenHandle]()
    tokenize_range(arena, bytes, decl_start, decl_end, raw, diags, 0, True)
    if _is_decl_with_param_lists(hdr_kind):
        _structure_header_tokens(
            arena,
            raw,
            0,
            len(raw),
            hdr_kind,
            has_colon_or_inline,
            UInt32(decl_start),
            0,
            kids,
            diags,
            structure_inline_fn_body=(
                mode == PARSE_FULL and hdr_kind == HDR_DECL_FUNC
            ),
            max_expr_nesting_depth=eff_max,
            suppress_missing_colon=suppress_missing_colon,
        )
    elif mode == PARSE_FULL and hdr_kind != HDR_IMPORT:
        var expr_too_deep = False
        _structure_expr_tokens(
            arena,
            raw,
            0,
            len(raw),
            UInt32(decl_start),
            0,
            0,
            eff_max,
            expr_too_deep,
            kids,
            diags,
        )
    else:
        for j in range(len(raw)):
            kids.append(raw[j])
    return arena.intern_node(SyntaxKind.HEADER, hdr_indent, kids, hdr_flags)


def _build_stmt_node(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    indent_cols: Int16,
    flags: UInt16,
    mode: UInt8,
    mut diags: List[SyntaxDiagnostic],
    max_expr_nesting_depth: Int = MAX_EXPR_NEST_DEPTH,
) -> GreenHandle:
    var raw = List[GreenHandle]()
    tokenize_range(arena, bytes, start, end, raw, diags, 0, True)
    if mode == PARSE_FULL:
        var structured = List[GreenHandle](capacity=len(raw))
        var expr_too_deep = False
        _structure_expr_tokens(
            arena,
            raw,
            0,
            len(raw),
            UInt32(start),
            0,
            0,
            _effective_max_expr_depth(max_expr_nesting_depth),
            expr_too_deep,
            structured,
            diags,
        )
        return arena.intern_node(
            SyntaxKind.STMT_LINE, indent_cols, structured, flags
        )
    return arena.intern_node(SyntaxKind.STMT_LINE, indent_cols, raw, flags)


def _is_bare_return_line(bytes: Span[UInt8, _], start: Int, end: Int) -> Bool:
    """Return True iff the logical line `[start, end)` contains only `return` (and trivia/comment).
    """
    var p = _line_first_code_pos(bytes, start, end)
    if not _starts_with_kw(bytes, p, end, "return"):
        return False
    p += 6
    while p < end:
        var b = bytes[p]
        if (
            b == UInt8(ord(" "))
            or b == UInt8(ord("\t"))
            or b == UInt8(ord("\r"))
            or b == UInt8(ord("\n"))
        ):
            p += 1
            continue
        if b == UInt8(ord("#")):
            return True
        return False
    return True


def _has_top_level_assign_or_semi(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Bool:
    """Return True iff `[start, end)` has a depth-0 assignment (`=`, `+=`, ...) or `;`.
    """
    var p = start
    var depth = 0
    var in_quote: UInt8 = 0
    var triple = False
    while p < end:
        var b = bytes[p]
        if in_quote != 0:
            if b == UInt8(ord("\\")) and p + 1 < end:
                p += 2
                continue
            if triple:
                if (
                    p + 2 < end
                    and bytes[p] == in_quote
                    and bytes[p + 1] == in_quote
                    and bytes[p + 2] == in_quote
                ):
                    in_quote = 0
                    triple = False
                    p += 3
                    continue
                p += 1
                continue
            if b == in_quote:
                in_quote = 0
            p += 1
            continue
        if b == UInt8(ord("#")):
            while (
                p < end
                and bytes[p] != UInt8(ord("\n"))
                and bytes[p] != UInt8(ord("\r"))
            ):
                p += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            in_quote = b
            if p + 2 < end and bytes[p + 1] == b and bytes[p + 2] == b:
                triple = True
                p += 3
            else:
                triple = False
                p += 1
            continue
        if b == UInt8(ord("(")) or b == UInt8(ord("[")) or b == UInt8(ord("{")):
            depth += 1
            p += 1
            continue
        if b == UInt8(ord(")")) or b == UInt8(ord("]")) or b == UInt8(ord("}")):
            if depth > 0:
                depth -= 1
            p += 1
            continue
        if depth == 0:
            if b == UInt8(ord(";")) or b == UInt8(ord(":")):
                return True
            if b == UInt8(ord("=")):
                var prev_b: UInt8 = bytes[p - 1] if p > start else UInt8(0)
                var next_b: UInt8 = bytes[p + 1] if p + 1 < end else UInt8(0)
                if (
                    next_b == UInt8(ord("="))
                    or prev_b == UInt8(ord("="))
                    or prev_b == UInt8(ord("!"))
                    or prev_b == UInt8(ord("<"))
                    or prev_b == UInt8(ord(">"))
                ):
                    p += 1
                    continue
                return True
        p += 1
    return False


def _is_fn_decl_start(bytes: Span[UInt8, _], p: Int, end: Int) -> Bool:
    """Return True for `fn name...` / `def name...`, False for `fn(...)` / `fn[...](...)` / `def(...)` / `def[...](...)` type expressions.
    """
    var kw_len: Int
    if _starts_with_kw(bytes, p, end, "fn"):
        kw_len = 2
    elif _starts_with_kw(bytes, p, end, "def"):
        kw_len = 3
    else:
        return False
    var q = p + kw_len
    while q < end and (
        bytes[q] == UInt8(ord(" ")) or bytes[q] == UInt8(ord("\t"))
    ):
        q += 1
    if q < end and bytes[q] == UInt8(ord("(")):
        return False
    if q < end and bytes[q] == UInt8(ord("[")):
        # Generic function-type expression: `fn[T: AnyType](T) -> T` / `def[...](...)`.
        # upstream: Mojo/lib/MojoParser/ParserExprs.cpp:1432
        var depth = 0
        var r = q
        while r < end:
            var c = bytes[r]
            if c == UInt8(ord("#")):
                while r < end and bytes[r] != UInt8(ord("\n")):
                    r += 1
                continue
            if c == UInt8(ord('"')) or c == UInt8(ord("'")):
                var qc = c
                if r + 2 < end and bytes[r + 1] == qc and bytes[r + 2] == qc:
                    r += 3
                    while r < end:
                        if bytes[r] == UInt8(ord("\\")) and r + 1 < end:
                            r += 2
                            continue
                        if (
                            r + 2 < end
                            and bytes[r] == qc
                            and bytes[r + 1] == qc
                            and bytes[r + 2] == qc
                        ):
                            r += 3
                            break
                        r += 1
                else:
                    r += 1
                    while r < end:
                        if bytes[r] == UInt8(ord("\\")) and r + 1 < end:
                            r += 2
                            continue
                        if bytes[r] == qc:
                            r += 1
                            break
                        r += 1
                continue
            if c == UInt8(ord("[")):
                depth += 1
            elif c == UInt8(ord("]")):
                depth -= 1
                if depth == 0:
                    r += 1
                    break
            r += 1
        if depth == 0:
            while r < end and (
                bytes[r] == UInt8(ord(" ")) or bytes[r] == UInt8(ord("\t"))
            ):
                r += 1
            if r < end and bytes[r] == UInt8(ord("(")):
                return False
    return True


def _ends_with_kw_at(
    bytes: Span[UInt8, _], start: Int, last_end: Int, kw: StaticString
) -> Bool:
    var kb = kw.as_bytes()
    var kl = len(kb)
    var ks = last_end - kl
    if ks < start:
        return False
    if ks > start:
        var pb = bytes[ks - 1]
        if (
            (pb >= UInt8(ord("a")) and pb <= UInt8(ord("z")))
            or (pb >= UInt8(ord("A")) and pb <= UInt8(ord("Z")))
            or (pb >= UInt8(ord("0")) and pb <= UInt8(ord("9")))
            or pb == UInt8(ord("_"))
        ):
            return False
    for i in range(kl):
        if bytes[ks + i] != kb[i]:
            return False
    return True


def _line_ends_with_continuation_op(
    bytes: Span[UInt8, _], start: Int, end: Int, flags: UInt16
) -> Bool:
    """Return True if a logical line ends with an incomplete operator or unclosed delimiter.
    """
    if (flags & _FLAG_DELIM_IMBALANCE) != 0:
        return True
    var last_end = -1
    var p = start
    var in_quote: UInt8 = 0
    var triple = False
    while p < end:
        var b = bytes[p]
        if in_quote != 0:
            if b == UInt8(ord("\\")) and p + 1 < end:
                p += 2
                last_end = p
                continue
            if triple:
                if (
                    p + 2 < end
                    and bytes[p] == in_quote
                    and bytes[p + 1] == in_quote
                    and bytes[p + 2] == in_quote
                ):
                    in_quote = 0
                    triple = False
                    p += 3
                    last_end = p
                    continue
                p += 1
                last_end = p
                continue
            if b == in_quote:
                in_quote = 0
            p += 1
            last_end = p
            continue
        if b == UInt8(ord("#")):
            while (
                p < end
                and bytes[p] != UInt8(ord("\n"))
                and bytes[p] != UInt8(ord("\r"))
            ):
                p += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            in_quote = b
            if p + 2 < end and bytes[p + 1] == b and bytes[p + 2] == b:
                triple = True
                p += 3
            else:
                triple = False
                p += 1
            last_end = p
            continue
        if (
            b == UInt8(ord(" "))
            or b == UInt8(ord("\t"))
            or b == UInt8(ord("\r"))
            or b == UInt8(ord("\n"))
        ):
            p += 1
            continue
        p += 1
        last_end = p
    if last_end <= start:
        return False
    var c = bytes[last_end - 1]
    if (
        c == UInt8(ord("+"))
        or c == UInt8(ord("-"))
        or c == UInt8(ord("*"))
        or c == UInt8(ord("/"))
        or c == UInt8(ord("%"))
        or c == UInt8(ord("|"))
        or c == UInt8(ord("&"))
        or c == UInt8(ord("^"))
        or c == UInt8(ord("~"))
        or c == UInt8(ord(","))
        or c == UInt8(ord("."))
        or c == UInt8(ord("\\"))
        or c == UInt8(ord("<"))
        or c == UInt8(ord(">"))
    ):
        return True
    if c == UInt8(ord("=")) and last_end - 2 >= start:
        var pb = bytes[last_end - 2]
        if (
            pb == UInt8(ord("="))
            or pb == UInt8(ord("!"))
            or pb == UInt8(ord("<"))
            or pb == UInt8(ord(">"))
        ):
            return True
    return (
        _ends_with_kw_at(bytes, start, last_end, "and")
        or _ends_with_kw_at(bytes, start, last_end, "or")
        or _ends_with_kw_at(bytes, start, last_end, "in")
        or _ends_with_kw_at(bytes, start, last_end, "is")
        or _ends_with_kw_at(bytes, start, last_end, "not")
        or _ends_with_kw_at(bytes, start, last_end, "if")
        or _ends_with_kw_at(bytes, start, last_end, "else")
    )


def _is_return_expr_continuation_line(
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    kind: UInt8,
    hdr_kind: UInt8,
    has_block_colon: Bool,
) -> Bool:
    """Return True iff the line can serve as an over-indented operand line for a bare `return`.

    # upstream: Mojo/lib/MojoParser/ParserStmts.cpp:1462-1470
    # upstream: Mojo/lib/MojoParser/ParserBase.h:202-215
    """
    if kind != LINE_CODE or has_block_colon:
        return False
    if hdr_kind != HDR_NONE and hdr_kind != HDR_DECL_FUNC:
        return False
    var p = _line_first_code_pos(bytes, start, end)
    if p >= end:
        return False
    if bytes[p] == UInt8(ord("@")):
        return False
    if (
        _starts_with_kw(bytes, p, end, "return")
        or _starts_with_kw(bytes, p, end, "raise")
        or _starts_with_kw(bytes, p, end, "break")
        or _starts_with_kw(bytes, p, end, "continue")
        or _starts_with_kw(bytes, p, end, "pass")
        or _starts_with_kw(bytes, p, end, "assert")
        or _starts_with_kw(bytes, p, end, "del")
        or _starts_with_kw(bytes, p, end, "import")
        or _starts_with_kw(bytes, p, end, "from")
        or _starts_with_kw(bytes, p, end, "yield")
        or _starts_with_kw(bytes, p, end, "guard")
        or _starts_with_kw(bytes, p, end, "__guard")
        or _starts_with_kw(bytes, p, end, "if")
        or _starts_with_kw(bytes, p, end, "elif")
        or _starts_with_kw(bytes, p, end, "else")
        or _starts_with_kw(bytes, p, end, "for")
        or _starts_with_kw(bytes, p, end, "while")
        or _starts_with_kw(bytes, p, end, "with")
        or _starts_with_kw(bytes, p, end, "try")
        or _starts_with_kw(bytes, p, end, "except")
        or _starts_with_kw(bytes, p, end, "finally")
        or _starts_with_kw(bytes, p, end, "match")
        or _starts_with_kw(bytes, p, end, "__match")
        or _starts_with_kw(bytes, p, end, "case")
        or _is_fn_decl_start(bytes, p, end)
        or _starts_with_kw(bytes, p, end, "struct")
        or _starts_with_kw(bytes, p, end, "trait")
        or _starts_with_kw(bytes, p, end, "enum")
        or _starts_with_kw(bytes, p, end, "union")
        or _starts_with_kw(bytes, p, end, "extension")
        or _starts_with_kw(bytes, p, end, "__extension")
        or _starts_with_kw(bytes, p, end, "alias")
        or _starts_with_kw(bytes, p, end, "comptime")
        or _starts_with_kw(bytes, p, end, "var")
        or _starts_with_kw(bytes, p, end, "let")
        or _starts_with_kw(bytes, p, end, "async")
        or _starts_with_kw(bytes, p, end, "__async")
    ):
        return False
    if _has_top_level_assign_or_semi(bytes, p, end):
        return False
    return True


def _build_skipped_block(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    body_indent: Int16,
    flags: UInt16,
) -> GreenHandle:
    var kids = List[GreenHandle]()
    if end > start:
        kids.append(
            arena.intern_token_bytes(
                SyntaxKind.TOK_SKIPPED_BODY, flags, bytes[start:end]
            )
        )
    return arena.intern_node(SyntaxKind.BLOCK, body_indent, kids, flags)


# ---------------------------------------------------------------------------
# Recursive CST parser supporting FULL / LAZY_DECL / TOP_SKIP
# ---------------------------------------------------------------------------


def _parse_block_contents(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    block_kind: SyntaxKind,
    block_indent: Int16,
    mode: UInt8,
    mut diags: List[SyntaxDiagnostic],
    max_expr_nesting_depth: Int = MAX_EXPR_NEST_DEPTH,
    parent_hdr_kind: UInt8 = HDR_NONE,
) -> GreenHandle:
    var out_end = end
    return _parse_block_contents_bounded(
        arena,
        bytes,
        start,
        end,
        block_kind,
        block_indent,
        mode,
        diags,
        max_expr_nesting_depth,
        parent_hdr_kind,
        -1,
        out_end,
    )


def _parse_block_contents_bounded(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    block_kind: SyntaxKind,
    block_indent: Int16,
    mode: UInt8,
    mut diags: List[SyntaxDiagnostic],
    max_expr_nesting_depth: Int,
    parent_hdr_kind: UInt8,
    parent_indent: Int,
    mut out_end: Int,
) -> GreenHandle:
    var eff_max = _effective_max_expr_depth(max_expr_nesting_depth)
    var children = List[GreenHandle]()
    var pos = start
    var cur_min_indent = Int(block_indent)
    var exited_early = False
    var has_pending_line = False
    var pending_line = LineInfo(
        start, start, LINE_BLANK, 0, False, HDR_NONE, False, False, 0
    )

    while pos < end:
        var line: LineInfo
        if has_pending_line and pending_line.start == pos:
            line = pending_line.copy()
            has_pending_line = False
        else:
            has_pending_line = False
            line = scan_logical_line(bytes, pos, end)
        if line.kind == LINE_BLANK or line.kind == LINE_COMMENT:
            var t_start = line.start
            var t_end = line.end
            var t_flags = line.flags
            var t_ind = line.indent_cols
            var last_in_blk_end = line.end if (
                line.kind == LINE_COMMENT and line.indent_cols >= cur_min_indent
            ) else -1
            var last_in_blk_flags = t_flags
            pos = line.end
            var hit_code = False
            var code_line = line.copy()
            while pos < end:
                var nxt = scan_logical_line(bytes, pos, end)
                if nxt.kind == LINE_BLANK or nxt.kind == LINE_COMMENT:
                    t_end = nxt.end
                    t_flags |= nxt.flags
                    if (
                        nxt.kind == LINE_COMMENT
                        and nxt.indent_cols >= cur_min_indent
                    ):
                        last_in_blk_end = nxt.end
                        last_in_blk_flags = t_flags
                    pos = nxt.end
                else:
                    hit_code = True
                    code_line = nxt.copy()
                    break
            if parent_indent >= 0:
                if not hit_code or code_line.indent_cols <= parent_indent:
                    if last_in_blk_end > t_start:
                        children.append(
                            _build_trivia_group(
                                arena,
                                bytes,
                                t_start,
                                last_in_blk_end,
                                Int16(t_ind),
                                last_in_blk_flags,
                                diags,
                            )
                        )
                        out_end = last_in_blk_end
                    else:
                        out_end = t_start
                    exited_early = True
                    break
                pending_line = code_line.copy()
                has_pending_line = True
            elif hit_code:
                pending_line = code_line.copy()
                has_pending_line = True
            children.append(
                _build_trivia_group(
                    arena, bytes, t_start, t_end, Int16(t_ind), t_flags, diags
                )
            )
            continue

        if parent_indent >= 0:
            if line.indent_cols <= parent_indent:
                out_end = pos
                exited_early = True
                break
            if line.indent_cols < cur_min_indent:
                var _bad_s = _line_first_code_pos(bytes, line.start, line.end)
                diags.append(
                    SyntaxDiagnostic(
                        "E-PARSE-INDENT",
                        (
                            "statement indentation must match the rest of the"
                            " block; adjust to align"
                        ),
                        UInt32(_bad_s),
                        UInt32(min(line.end, _bad_s + 1)),
                        0,
                        0,
                    )
                )
                cur_min_indent = line.indent_cols

        var dec_spans = List[Tuple[Int, Int, Int, UInt16]]()
        var hdr_indent = line.indent_cols
        var hdr_flags = line.flags
        var cur = line.copy()

        if cur.is_decorator:
            dec_spans.append((cur.start, cur.end, cur.indent_cols, cur.flags))
            var p = cur.end
            var dec_ok = False
            var cand_line = cur.copy()
            var dec_flags = cur.flags
            while p < end:
                var nxt = scan_logical_line(bytes, p, end)
                if nxt.kind == LINE_BLANK or nxt.kind == LINE_COMMENT:
                    dec_spans.append(
                        (nxt.start, nxt.end, -(nxt.indent_cols + 1), nxt.flags)
                    )
                    dec_flags |= nxt.flags
                    p = nxt.end
                    continue
                if nxt.indent_cols == hdr_indent and nxt.is_decorator:
                    dec_spans.append(
                        (nxt.start, nxt.end, nxt.indent_cols, nxt.flags)
                    )
                    dec_flags |= nxt.flags
                    p = nxt.end
                    continue
                if nxt.indent_cols == hdr_indent and _is_decl_with_decorators(
                    nxt.header_kind
                ):
                    dec_flags |= nxt.flags
                    cand_line = nxt.copy()
                    dec_ok = True
                    break
                break
            if dec_ok:
                hdr_flags = dec_flags
                cur = cand_line.copy()
            else:
                # Standalone decorator (e.g. `@parameter` before `for`/`if`).
                children.append(
                    _build_decorator_node(
                        arena,
                        bytes,
                        cur.start,
                        cur.end,
                        Int16(cur.indent_cols),
                        cur.flags,
                        mode,
                        diags,
                        eff_max,
                    )
                )
                pos = cur.end
                continue

        var eff_hdr_kind = cur.header_kind
        var hdr_end = cur.end
        var hdr_has_block_colon = cur.has_block_colon
        var hdr_has_inline_suite = cur.has_inline_suite
        if eff_hdr_kind == HDR_NONE:
            var fp = _line_first_code_pos(bytes, cur.start, cur.end)
            if _starts_with_kw(bytes, fp, cur.end, "__mlir_region"):
                var mt = _scan_header_line_tail(bytes, cur.start, cur.end)
                eff_hdr_kind = HDR_COMPOUND
                hdr_has_block_colon = mt[0]
                hdr_has_inline_suite = mt[1]

        if eff_hdr_kind != HDR_NONE:
            if (
                (
                    _is_decl_with_param_lists(eff_hdr_kind)
                    and not (hdr_has_block_colon or hdr_has_inline_suite)
                )
                or eff_hdr_kind == HDR_DECL_COMPTIME
                or eff_hdr_kind == HDR_DECL_ALIAS
            ):
                var tail = _scan_header_line_tail(bytes, cur.start, hdr_end)
                var has_d0_eq = tail[2]
                var last_sig = tail[3]
                var prev_ends_arrow = tail[4]
                var cont_pos = hdr_end
                var cont_flags = hdr_flags
                var saw_cont = False
                while cont_pos < end:
                    if _is_decl_with_param_lists(eff_hdr_kind) and (
                        hdr_has_block_colon or hdr_has_inline_suite
                    ):
                        break
                    if (
                        eff_hdr_kind == HDR_DECL_COMPTIME
                        or eff_hdr_kind == HDR_DECL_ALIAS
                    ) and has_d0_eq:
                        break
                    var p2 = cont_pos
                    var pending_flags = cont_flags
                    var matched = False
                    while p2 < end:
                        var nxt = scan_logical_line(bytes, p2, end)
                        if nxt.kind == LINE_BLANK or nxt.kind == LINE_COMMENT:
                            pending_flags |= nxt.flags
                            p2 = nxt.end
                            continue
                        if _is_decl_header_continuation(
                            bytes,
                            nxt.start,
                            nxt.end,
                            nxt.indent_cols,
                            hdr_indent,
                            eff_hdr_kind,
                            last_sig,
                            has_d0_eq,
                            prev_ends_arrow,
                        ):
                            pending_flags |= nxt.flags
                            hdr_end = nxt.end
                            cont_pos = nxt.end
                            cont_flags = pending_flags
                            saw_cont = True
                            var nt = _scan_header_line_tail(
                                bytes, nxt.start, nxt.end
                            )
                            if _is_decl_with_param_lists(eff_hdr_kind):
                                hdr_has_block_colon = nt[0]
                                hdr_has_inline_suite = nt[1]
                            if nt[2]:
                                has_d0_eq = True
                            if nt[3] != 0:
                                last_sig = nt[3]
                            prev_ends_arrow = nt[4]
                            matched = True
                        break
                    if not matched:
                        break
                if saw_cont:
                    hdr_flags = cont_flags

            # upstream: Mojo/lib/MojoParser/ParserStmts.cpp:6005-6015
            var suppress_missing_colon = False
            if parent_hdr_kind == HDR_DECL_TRAIT and (
                eff_hdr_kind == HDR_DECL_STRUCT
                or eff_hdr_kind == HDR_DECL_ENUM
                or eff_hdr_kind == HDR_DECL_UNION
            ):
                var n_kind_str = String(
                    "union"
                ) if eff_hdr_kind == HDR_DECL_UNION else (
                    String("enum") if eff_hdr_kind
                    == HDR_DECL_ENUM else String("struct")
                )
                var kw_pos = _line_first_code_pos(bytes, cur.start, cur.end)
                diags.append(
                    SyntaxDiagnostic(
                        "E-PARSE-NESTED-IN-TRAIT",
                        String(
                            "nested ",
                            n_kind_str,
                            " in a trait not supported here",
                        ),
                        UInt32(kw_pos),
                        UInt32(kw_pos + n_kind_str.byte_length()),
                        0,
                        0,
                    )
                )
                suppress_missing_colon = True
            elif (
                parent_hdr_kind == HDR_DECL_STRUCT
                or parent_hdr_kind == HDR_DECL_ENUM
                or parent_hdr_kind == HDR_DECL_UNION
                or parent_hdr_kind == HDR_DECL_FUNC
            ) and (
                eff_hdr_kind == HDR_DECL_ENUM or eff_hdr_kind == HDR_DECL_UNION
            ):
                var n_kind_str = String(
                    "union"
                ) if eff_hdr_kind == HDR_DECL_UNION else String("enum")
                var kw_pos = _line_first_code_pos(bytes, cur.start, cur.end)
                var n_msg = String(
                    n_kind_str, " inside a function not supported here"
                ) if parent_hdr_kind == HDR_DECL_FUNC else String(
                    "nested ", n_kind_str, " not supported here"
                )
                diags.append(
                    SyntaxDiagnostic(
                        "E-PARSE-NESTED-TYPE",
                        n_msg,
                        UInt32(kw_pos),
                        UInt32(kw_pos + n_kind_str.byte_length()),
                        0,
                        0,
                    )
                )
                suppress_missing_colon = True

            # upstream: Mojo/lib/MojoParser/ParserExprs.cpp:716
            # Diagnose stray `else <expr>:` (e.g. dedented `else "":` after `where`).
            if eff_hdr_kind == HDR_COMPOUND:
                var ep = _line_first_code_pos(bytes, cur.start, cur.end)
                if _starts_with_kw(bytes, ep, cur.end, "else"):
                    var ap = ep + 4
                    while ap < cur.end:
                        var ab = bytes[ap]
                        if (
                            ab == UInt8(ord(" "))
                            or ab == UInt8(ord("\t"))
                            or ab == UInt8(ord("\r"))
                            or ab == UInt8(ord("\n"))
                        ):
                            ap += 1
                            continue
                        if ab == UInt8(ord("#")):
                            while (
                                ap < cur.end
                                and bytes[ap] != UInt8(ord("\n"))
                                and bytes[ap] != UInt8(ord("\r"))
                            ):
                                ap += 1
                            continue
                        break
                    if ap < cur.end and bytes[ap] != UInt8(ord(":")):
                        diags.append(
                            SyntaxDiagnostic(
                                "E-PARSE-UNEXPECTED-TOKEN",
                                "unexpected token in expression",
                                UInt32(ep),
                                UInt32(ep + 4),
                                0,
                                0,
                            )
                        )

            # upstream: Mojo/lib/MojoParser/ParserStmts.cpp
            if hdr_has_inline_suite:
                var _cp_d = -1
                var _pd_d = 0
                var _bd_d = 0
                var _cd_d = 0
                var _i_d = cur.start
                while _i_d < hdr_end:
                    var _b_d = bytes[_i_d]
                    if _b_d == UInt8(ord("#")):
                        while (
                            _i_d < hdr_end
                            and bytes[_i_d] != UInt8(ord("\n"))
                            and bytes[_i_d] != UInt8(ord("\r"))
                        ):
                            _i_d += 1
                        continue
                    if _b_d == UInt8(ord('"')) or _b_d == UInt8(ord("'")):
                        var _q_d = _b_d
                        var _tri_d = (
                            _i_d + 2 < hdr_end
                            and bytes[_i_d + 1] == _q_d
                            and bytes[_i_d + 2] == _q_d
                        )
                        _i_d += 3 if _tri_d else 1
                        while _i_d < hdr_end:
                            if (
                                bytes[_i_d] == UInt8(ord("\\"))
                                and _i_d + 1 < hdr_end
                            ):
                                _i_d += 2
                                continue
                            if _tri_d:
                                if (
                                    _i_d + 2 < hdr_end
                                    and bytes[_i_d] == _q_d
                                    and bytes[_i_d + 1] == _q_d
                                    and bytes[_i_d + 2] == _q_d
                                ):
                                    _i_d += 3
                                    break
                            elif bytes[_i_d] == _q_d:
                                _i_d += 1
                                break
                            _i_d += 1
                        continue
                    if _b_d == UInt8(ord("`")):
                        _i_d += 1
                        while (
                            _i_d < hdr_end
                            and bytes[_i_d] != UInt8(ord("`"))
                            and bytes[_i_d] != UInt8(ord("\n"))
                            and bytes[_i_d] != UInt8(ord("\r"))
                        ):
                            _i_d += 1
                        if _i_d < hdr_end and bytes[_i_d] == UInt8(ord("`")):
                            _i_d += 1
                        continue
                    if _b_d == UInt8(ord("(")):
                        _pd_d += 1
                    elif _b_d == UInt8(ord(")")) and _pd_d > 0:
                        _pd_d -= 1
                    elif _b_d == UInt8(ord("[")):
                        _bd_d += 1
                    elif _b_d == UInt8(ord("]")) and _bd_d > 0:
                        _bd_d -= 1
                    elif _b_d == UInt8(ord("{")):
                        _cd_d += 1
                    elif _b_d == UInt8(ord("}")) and _cd_d > 0:
                        _cd_d -= 1
                    elif (
                        _b_d == UInt8(ord(":"))
                        and _pd_d == 0
                        and _bd_d == 0
                        and _cd_d == 0
                    ):
                        _cp_d = _i_d
                        break
                    _i_d += 1
                if _cp_d >= 0:
                    var _af_d = _line_first_code_pos(bytes, _cp_d + 1, hdr_end)
                    if _starts_with_kw(bytes, _af_d, hdr_end, "def"):
                        diags.append(
                            SyntaxDiagnostic(
                                "E-PARSE-INLINE-DEF",
                                "'def' statement must be on its own line",
                                UInt32(_af_d),
                                UInt32(_af_d + 3),
                                0,
                                0,
                            )
                        )

            var node_kind = _hdr_to_node_kind(eff_hdr_kind)
            var item_kids = List[GreenHandle]()
            item_kids.append(
                _build_header_node(
                    arena,
                    bytes,
                    dec_spans,
                    cur.start,
                    hdr_end,
                    Int16(hdr_indent),
                    hdr_flags,
                    eff_hdr_kind,
                    hdr_has_block_colon or hdr_has_inline_suite,
                    mode,
                    diags,
                    eff_max,
                    suppress_missing_colon,
                )
            )
            pos = hdr_end

            if hdr_has_block_colon:
                var peek = peek_next_code_indent(bytes, pos, end)
                if peek[0] and peek[1] > hdr_indent:
                    var body_indent = peek[1]
                    var should_skip = mode == PARSE_TOP_SKIP or (
                        mode == PARSE_LAZY_DECL
                        and cur.header_kind == HDR_DECL_FUNC
                    )
                    if should_skip:
                        var sk = skip_indented_body(
                            bytes, pos, end, body_indent
                        )
                        var body_end = sk[0]
                        if body_end > pos:
                            item_kids.append(
                                _build_skipped_block(
                                    arena,
                                    bytes,
                                    pos,
                                    body_end,
                                    Int16(body_indent),
                                    sk[1],
                                )
                            )
                            pos = body_end
                    else:
                        var body_end = pos
                        var blk = _parse_block_contents_bounded(
                            arena,
                            bytes,
                            pos,
                            end,
                            SyntaxKind.BLOCK,
                            Int16(body_indent),
                            mode,
                            diags,
                            eff_max,
                            eff_hdr_kind,
                            hdr_indent,
                            body_end,
                        )
                        if body_end > pos:
                            item_kids.append(blk)
                            pos = body_end

            children.append(
                arena.intern_node(node_kind, Int16(hdr_indent), item_kids)
            )
            continue

        var stmt_end = cur.end
        var stmt_flags = cur.flags
        if _is_bare_return_line(bytes, cur.start, cur.end):
            var p2 = cur.end
            var pending_flags = stmt_flags
            while p2 < end:
                var nxt = scan_logical_line(bytes, p2, end)
                if nxt.kind == LINE_BLANK or nxt.kind == LINE_COMMENT:
                    pending_flags |= nxt.flags
                    p2 = nxt.end
                    continue
                if (
                    nxt.indent_cols > cur.indent_cols
                    and not nxt.is_decorator
                    and not nxt.has_inline_suite
                    and _is_return_expr_continuation_line(
                        bytes,
                        nxt.start,
                        nxt.end,
                        nxt.kind,
                        nxt.header_kind,
                        nxt.has_block_colon,
                    )
                ):
                    stmt_end = nxt.end
                    stmt_flags = pending_flags | nxt.flags
                    pending_flags = stmt_flags
                    p2 = nxt.end
                    if _line_ends_with_continuation_op(
                        bytes, nxt.start, nxt.end, nxt.flags
                    ):
                        continue
                break
        if block_indent == 0 and eff_hdr_kind == HDR_NONE:
            var _fp_p = _line_first_code_pos(bytes, cur.start, cur.end)
            if _fp_p < cur.end and bytes[_fp_p] == UInt8(ord("%")):
                var _ap_p = _fp_p + 1
                while _ap_p < cur.end and (
                    bytes[_ap_p] == UInt8(ord(" "))
                    or bytes[_ap_p] == UInt8(ord("\t"))
                    or bytes[_ap_p] == UInt8(ord("\r"))
                    or bytes[_ap_p] == UInt8(ord("\n"))
                ):
                    _ap_p += 1
                if _ap_p >= cur.end or bytes[_ap_p] == UInt8(ord("#")):
                    diags.append(
                        SyntaxDiagnostic(
                            "E-PARSE-UNEXPECTED-TOKEN",
                            "unexpected token in expression",
                            UInt32(_fp_p),
                            UInt32(_fp_p + 1),
                            0,
                            0,
                        )
                    )
                    break
        children.append(
            _build_stmt_node(
                arena,
                bytes,
                cur.start,
                stmt_end,
                Int16(cur.indent_cols),
                stmt_flags,
                mode,
                diags,
                eff_max,
            )
        )
        pos = stmt_end

    if not exited_early:
        out_end = pos
    return arena.intern_node(block_kind, block_indent, children)


def parse_into_arena(
    source: String,
    mut arena: GreenArena,
    mode: UInt8,
    mut diags: List[SyntaxDiagnostic],
    max_expr_nesting_depth: Int = MAX_EXPR_NEST_DEPTH,
) -> GreenHandle:
    if mode == PARSE_STRUCTURED:
        return parse_structured_into_arena(
            source,
            arena,
            diags,
            _effective_max_expr_depth(max_expr_nesting_depth),
        )
    var bs = source.as_bytes()
    return _parse_block_contents(
        arena,
        bs,
        0,
        len(bs),
        SyntaxKind.MODULE,
        0,
        mode,
        diags,
        _effective_max_expr_depth(max_expr_nesting_depth),
    )


def parse_source(
    source: String,
    mode: UInt8 = PARSE_FULL,
    max_expr_nesting_depth: Int = MAX_EXPR_NEST_DEPTH,
) -> GreenTree:
    """Parse `source` into an immutable, lossless `GreenTree` in the requested mode.
    """
    var arena = GreenArena()
    var diags = List[SyntaxDiagnostic]()
    var root = parse_into_arena(
        source, arena, mode, diags, max_expr_nesting_depth
    )
    return GreenTree(arena^, root, mode, diags^)


# ---------------------------------------------------------------------------
# Incremental indentation-block reparse with all 6 block-isolation invariants
# ---------------------------------------------------------------------------


@fieldwise_init
struct _PathFrame(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var node: GreenHandle
    var child_idx: Int
    var abs_offset: UInt32


struct InPlaceIncrementalResult(Copyable, Movable):
    var root: GreenHandle
    var did_fallback: Bool
    var escalated: Bool
    var reparsed_bytes: Int
    var reason: String

    def __init__(
        out self,
        root: GreenHandle,
        did_fallback: Bool,
        escalated: Bool,
        reparsed_bytes: Int,
        var reason: String,
    ):
        self.root = root
        self.did_fallback = did_fallback
        self.escalated = escalated
        self.reparsed_bytes = reparsed_bytes
        self.reason = reason^

    def __init__(out self, *, copy: Self):
        self.root = copy.root
        self.did_fallback = copy.did_fallback
        self.escalated = copy.escalated
        self.reparsed_bytes = copy.reparsed_bytes
        self.reason = copy.reason


struct IncrementalResult(Copyable, Movable):
    var tree: GreenTree
    var did_fallback: Bool
    var escalated: Bool
    var reparsed_bytes: Int
    var reason: String

    def __init__(
        out self,
        var tree: GreenTree,
        did_fallback: Bool,
        escalated: Bool,
        reparsed_bytes: Int,
        var reason: String,
    ):
        self.tree = tree^
        self.did_fallback = did_fallback
        self.escalated = escalated
        self.reparsed_bytes = reparsed_bytes
        self.reason = reason^

    def __init__(out self, *, copy: Self):
        self.tree = copy.tree.copy()
        self.did_fallback = copy.did_fallback
        self.escalated = copy.escalated
        self.reparsed_bytes = copy.reparsed_bytes
        self.reason = copy.reason


def _build_edited_source(
    old_source: String, edit_start: Int, edit_end: Int, replacement: String
) -> String:
    var old_bs = old_source.as_bytes()
    var rep_bs = replacement.as_bytes()
    var old_len = len(old_bs)
    var s = edit_start
    if s < 0:
        s = 0
    elif s > old_len:
        s = old_len
    var e = edit_end
    if e < s:
        e = s
    elif e > old_len:
        e = old_len
    var out = List[UInt8](capacity=old_len - (e - s) + len(rep_bs))
    for i in range(s):
        out.append(old_bs[i])
    for i in range(len(rep_bs)):
        out.append(rep_bs[i])
    for i in range(e, old_len):
        out.append(old_bs[i])
    return String(unsafe_from_utf8=out)


def _apply_local_edit(
    arena: GreenArena,
    old_block: GreenHandle,
    local_start: Int,
    local_end: Int,
    replacement: String,
) -> String:
    var old_text = arena.render(old_block)
    return _build_edited_source(old_text, local_start, local_end, replacement)


comptime _FLAG_UNRECOVERABLE_LEX_ERROR: UInt16 = (
    FLAG_UNCLOSED_STR
    | FLAG_UNCLOSED_TRIPLE
    | FLAG_UNCLOSED_BACKTICK
    | FLAG_MISMATCH_DELIM
)
comptime _FLAG_DELIM_IMBALANCE: UInt16 = (
    FLAG_UNCLOSED_DELIM | FLAG_COL0_RECOVERY
)
comptime _DECL_STARTER_LOOKAHEAD_BYTES: Int = 64


@always_inline
def _is_eol_byte(b: UInt8) -> Bool:
    return b == UInt8(ord("\n")) or b == UInt8(ord("\r"))


def _has_col0_code_in_logical_line(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Bool:
    """Return True if any continuation physical line starts at col 0 with non-comment code.
    """
    var p = start
    var at_line_start = False
    var in_quote: UInt8 = 0
    var is_triple = False
    var is_raw = False
    var is_interp = False

    while p < end:
        var b = bytes[p]
        if in_quote != 0:
            if is_interp and b == UInt8(ord("{")):
                # Conservatively fall back for interpolated expressions inside unclosed delimiters.
                return True
            if b == UInt8(ord("\\")):
                if is_raw:
                    if p + 1 < end and (
                        bytes[p + 1] == in_quote
                        or bytes[p + 1] == UInt8(ord("\\"))
                    ):
                        p += 2
                    elif (
                        not is_triple
                        and p + 1 < end
                        and _is_eol_byte(bytes[p + 1])
                    ):
                        var adv = 2 if (
                            bytes[p + 1] == UInt8(ord("\r"))
                            and p + 2 < end
                            and bytes[p + 2] == UInt8(ord("\n"))
                        ) else 1
                        p += 1 + adv
                    else:
                        p += 1
                else:
                    if p + 1 < end and _is_eol_byte(bytes[p + 1]):
                        var adv = 2 if (
                            bytes[p + 1] == UInt8(ord("\r"))
                            and p + 2 < end
                            and bytes[p + 2] == UInt8(ord("\n"))
                        ) else 1
                        p += 1 + adv
                    elif p + 1 < end:
                        p += 2
                    else:
                        p += 1
                continue
            if is_triple:
                if (
                    p + 2 < end
                    and bytes[p] == in_quote
                    and bytes[p + 1] == in_quote
                    and bytes[p + 2] == in_quote
                ):
                    in_quote = 0
                    is_triple = False
                    is_raw = False
                    is_interp = False
                    p += 3
                    continue
                p += 1
                continue
            if b == in_quote:
                in_quote = 0
                is_raw = False
                is_interp = False
            p += 1
            continue

        if b == UInt8(ord("\n")):
            at_line_start = True
            p += 1
            continue
        if b == UInt8(ord("\r")):
            at_line_start = True
            if p + 1 < end and bytes[p + 1] == UInt8(ord("\n")):
                p += 2
            else:
                p += 1
            continue
        if at_line_start:
            if b == UInt8(ord(" ")) or b == UInt8(ord("\t")):
                at_line_start = False
                p += 1
                continue
            if b == UInt8(ord("#")):
                at_line_start = False
                while p < end and not _is_eol_byte(bytes[p]):
                    p += 1
                continue
            return True
        if b == UInt8(ord("#")):
            while p < end and not _is_eol_byte(bytes[p]):
                p += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            var raw_here = False
            var interp_here = False
            if p > start:
                var prev = bytes[p - 1]
                if (prev == UInt8(ord("r")) or prev == UInt8(ord("R"))) and (
                    p == start + 1 or not _is_ident_byte(bytes[p - 2])
                ):
                    raw_here = True
                elif (
                    prev == UInt8(ord("f"))
                    or prev == UInt8(ord("F"))
                    or prev == UInt8(ord("t"))
                    or prev == UInt8(ord("T"))
                ) and (p == start + 1 or not _is_ident_byte(bytes[p - 2])):
                    interp_here = True
                if p > start + 1 and (
                    p == start + 2 or not _is_ident_byte(bytes[p - 3])
                ):
                    var p2 = bytes[p - 2]
                    if (p2 == UInt8(ord("r")) or p2 == UInt8(ord("R"))) and (
                        prev == UInt8(ord("b"))
                        or prev == UInt8(ord("B"))
                        or prev == UInt8(ord("f"))
                        or prev == UInt8(ord("F"))
                        or prev == UInt8(ord("t"))
                        or prev == UInt8(ord("T"))
                    ):
                        raw_here = True
                        if (
                            prev == UInt8(ord("f"))
                            or prev == UInt8(ord("F"))
                            or prev == UInt8(ord("t"))
                            or prev == UInt8(ord("T"))
                        ):
                            interp_here = True
                    elif (
                        p2 == UInt8(ord("f"))
                        or p2 == UInt8(ord("F"))
                        or p2 == UInt8(ord("t"))
                        or p2 == UInt8(ord("T"))
                    ) and (prev == UInt8(ord("r")) or prev == UInt8(ord("R"))):
                        raw_here = True
                        interp_here = True
            in_quote = b
            is_raw = raw_here
            is_interp = interp_here
            if p + 2 < end and bytes[p + 1] == b and bytes[p + 2] == b:
                is_triple = True
                p += 3
            else:
                is_triple = False
                p += 1
            continue
        p += 1
    return False


def _validate_region_text(
    bytes: Span[UInt8, _],
    expected_indent: Int,
    allow_unbalanced: Bool,
    allow_trailing_trivia: Bool,
) -> Tuple[Bool, UInt16, Bool, String]:
    """Validate block-isolation invariants, optionally allowing contained unbalanced delimiters.

    Returns `(ok, combined_flags, saw_unbalanced, reason)`. Matches `skip_indented_body`
    flag accumulation by deferring blank-line flags until a subsequent in-block line.
    """
    var end = len(bytes)
    if end == 0:
        return (False, 0, False, "empty_block")
    var p = 0
    var saw_code = False
    var first_code_indent = -1
    var last_kind = LINE_BLANK
    var last_has_block_colon = False
    var flags: UInt16 = 0
    var pending_blank_flags: UInt16 = 0
    var saw_unbalanced = False
    var in_trailing_trivia = False

    while p < end:
        var line = scan_logical_line(bytes, p, end)
        if (line.flags & _FLAG_UNRECOVERABLE_LEX_ERROR) != 0:
            return (
                False,
                flags | line.flags,
                saw_unbalanced,
                "lex_or_bracket_crossing",
            )
        if (line.flags & _FLAG_DELIM_IMBALANCE) != 0:
            if not allow_unbalanced:
                return (
                    False,
                    flags | line.flags,
                    saw_unbalanced,
                    "lex_or_bracket_crossing",
                )
            if (
                line.flags & FLAG_COL0_RECOVERY
            ) != 0 or _has_col0_code_in_logical_line(
                bytes, line.start, line.end
            ):
                return (
                    False,
                    flags | line.flags,
                    True,
                    "col0_line_in_unclosed",
                )
            saw_unbalanced = True
        if (line.flags & FLAG_TRAILING_CONTINUATION) != 0:
            return (
                False,
                flags | line.flags,
                saw_unbalanced,
                "trailing_continuation",
            )
        if line.kind == LINE_BLANK:
            pending_blank_flags |= line.flags
            last_kind = LINE_BLANK
            p = line.end
            continue
        if line.indent_cols < expected_indent:
            if (
                allow_trailing_trivia
                and line.kind == LINE_COMMENT
                and not saw_unbalanced
            ):
                in_trailing_trivia = True
                last_kind = LINE_COMMENT
                p = line.end
                continue
            return (
                False,
                flags | line.flags,
                saw_unbalanced,
                "dedent_below_block",
            )
        if in_trailing_trivia:
            if line.kind == LINE_COMMENT:
                last_kind = LINE_COMMENT
                p = line.end
                continue
            return (
                False,
                flags | line.flags,
                saw_unbalanced,
                "dedent_below_block",
            )
        if (line.flags & FLAG_MIXED_INDENT) != 0:
            return (False, flags | line.flags, saw_unbalanced, "mixed_indent")
        flags |= pending_blank_flags | line.flags
        pending_blank_flags = 0
        if line.kind == LINE_CODE:
            if not saw_code:
                saw_code = True
                first_code_indent = line.indent_cols
            last_kind = LINE_CODE
            last_has_block_colon = line.has_block_colon
        else:
            last_kind = LINE_COMMENT
            last_has_block_colon = False
        p = line.end

    if not saw_code:
        return (False, flags, saw_unbalanced, "no_code_lines")
    if first_code_indent != expected_indent:
        return (False, flags, saw_unbalanced, "first_line_indent_changed")
    if not allow_trailing_trivia and last_kind == LINE_BLANK:
        return (False, flags, saw_unbalanced, "trailing_blank_line")
    if saw_unbalanced:
        # `scan_logical_line` sets FLAG_EOF_NO_NL whenever an unclosed delimiter
        # reaches the end of the slice, even if the slice ends in a line break.
        if not _is_eol_byte(bytes[end - 1]):
            return (False, flags, saw_unbalanced, "missing_trailing_newline")
    elif (flags & FLAG_EOF_NO_NL) != 0 or (
        pending_blank_flags & FLAG_EOF_NO_NL
    ) != 0:
        return (False, flags, saw_unbalanced, "missing_trailing_newline")
    if last_has_block_colon:
        return (False, flags, saw_unbalanced, "trailing_block_colon")
    return (True, flags, saw_unbalanced, "ok")


def _validate_block_text(
    bytes: Span[UInt8, _],
    expected_indent: Int,
) -> Tuple[Bool, UInt16, String]:
    """Validate all 6 block-isolation invariants plus trailing-colon safety.

    Returns `(ok, combined_flags, reason)`. Matches `skip_indented_body` flag
    accumulation by deferring blank-line flags until a subsequent in-block line.
    """
    var v = _validate_region_text(bytes, expected_indent, False, False)
    return (v[0], v[1], v[3])


def _collect_block_candidates(
    arena: GreenArena,
    root: GreenHandle,
    edit_start: Int,
    edit_end: Int,
    mut path: List[_PathFrame],
    mut block_candidates: List[Int],
    mut leaf_cur: GreenHandle,
    mut leaf_off: UInt32,
):
    var cur = root
    var cur_off: UInt32 = 0

    while cur.is_node():
        var found_child = -1
        var child_off = cur_off
        var n = arena.node_child_count(cur)
        for i in range(n):
            var ch = arena.node_child_at(cur, i)
            var tlen = arena.child_text_len(ch)
            var c_start = Int(child_off)
            var c_end = c_start + Int(tlen)
            if ch.is_node() and c_start <= edit_start and edit_end <= c_end:
                var is_block_start_ins = (
                    edit_start == edit_end
                    and edit_start == c_start
                    and arena.child_kind(ch) == SyntaxKind.BLOCK
                )
                if (
                    edit_start == edit_end
                    and not is_block_start_ins
                    and (edit_start == c_start or edit_start == c_end)
                ):
                    child_off += tlen
                    continue
                found_child = i
                break
            child_off += tlen
        if found_child < 0:
            break
        path.append(_PathFrame(cur, found_child, cur_off))
        cur = arena.node_child_at(cur, found_child)
        cur_off = child_off

    leaf_cur = cur
    leaf_off = cur_off
    if cur.is_node() and arena.child_kind(cur) == SyntaxKind.BLOCK:
        block_candidates.append(-1)
    var p_idx = len(path) - 1
    while p_idx >= 0:
        if arena.child_kind(path[p_idx].node) == SyntaxKind.BLOCK:
            block_candidates.append(p_idx)
        p_idx -= 1


def _splice_path(
    mut arena: GreenArena,
    path: List[_PathFrame],
    depth: Int,
    new_child: GreenHandle,
) -> GreenHandle:
    var cur = new_child
    var d = depth
    while d >= 0:
        var frame = path[d]
        var n = arena.node_child_count(frame.node)
        var new_kids = List[GreenHandle](capacity=n)
        for i in range(n):
            if i == frame.child_idx:
                new_kids.append(cur)
            else:
                new_kids.append(arena.node_child_at(frame.node, i))
        cur = arena.intern_node(
            arena.child_kind(frame.node),
            arena.node_indent_cols(frame.node),
            new_kids,
        )
        d -= 1
    return cur


def _build_trailing_trivia_node(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    mut diags: List[SyntaxDiagnostic],
) -> GreenHandle:
    var first = scan_logical_line(bytes, start, end)
    var t_ind = first.indent_cols
    var t_flags = first.flags
    var pos = first.end
    while pos < end:
        var nxt = scan_logical_line(bytes, pos, end)
        t_flags |= nxt.flags
        pos = nxt.end
    return _build_trivia_group(
        arena, bytes, start, end, Int16(t_ind), t_flags, diags
    )


def _splice_module_region(
    mut arena: GreenArena,
    mod_node: GreenHandle,
    decl_idx: Int,
    end_child_idx: Int,
    new_blk: GreenHandle,
    trailing_trivia: Optional[GreenHandle],
) -> GreenHandle:
    var decl_node = arena.node_child_at(mod_node, decl_idx)
    var nd = arena.node_child_count(decl_node)
    var new_decl_kids = List[GreenHandle](capacity=nd)
    for i in range(nd - 1):
        new_decl_kids.append(arena.node_child_at(decl_node, i))
    new_decl_kids.append(new_blk)
    var new_decl = arena.intern_node(
        arena.child_kind(decl_node),
        arena.node_indent_cols(decl_node),
        new_decl_kids,
    )

    var nm = arena.node_child_count(mod_node)
    var extra = 2 if trailing_trivia else 1
    var new_mod_kids = List[GreenHandle](
        capacity=nm - (end_child_idx - decl_idx) + extra
    )
    for i in range(decl_idx):
        new_mod_kids.append(arena.node_child_at(mod_node, i))
    new_mod_kids.append(new_decl)
    if case .some(tr) = trailing_trivia:
        new_mod_kids.append(tr)
    for i in range(end_child_idx, nm):
        new_mod_kids.append(arena.node_child_at(mod_node, i))
    return arena.intern_node(
        arena.child_kind(mod_node),
        arena.node_indent_cols(mod_node),
        new_mod_kids,
    )


def _splice_diagnostics(
    old_diags: List[SyntaxDiagnostic],
    new_blk_diags: List[SyntaxDiagnostic],
    old_blk_start: Int,
    old_region_end: Int,
    delta_bytes: Int,
) -> List[SyntaxDiagnostic]:
    """Splice diagnostics for a replaced `[old_blk_start, old_region_end)` range.

    `parse_source` passes `base_line = 0` per node, so `SyntaxDiagnostic.line` and
    `col` are already node-relative; only byte offsets shift by `old_blk_start` /
    `delta_bytes` to match `parse_source(full_src, mode)` byte-for-byte.
    """
    var out = List[SyntaxDiagnostic](
        capacity=len(old_diags) + len(new_blk_diags)
    )
    var inserted = False
    for i in range(len(old_diags)):
        ref d = old_diags[i]
        if Int(d.end_byte) <= old_blk_start:
            out.append(d.copy())
        elif Int(d.end_byte) > old_region_end:
            if not inserted:
                for j in range(len(new_blk_diags)):
                    ref nd = new_blk_diags[j]
                    out.append(
                        SyntaxDiagnostic(
                            nd.code,
                            nd.message,
                            nd.start_byte + UInt32(old_blk_start),
                            nd.end_byte + UInt32(old_blk_start),
                            nd.line,
                            nd.col,
                        )
                    )
                inserted = True
            out.append(
                SyntaxDiagnostic(
                    d.code,
                    d.message,
                    UInt32(Int(d.start_byte) + delta_bytes),
                    UInt32(Int(d.end_byte) + delta_bytes),
                    d.line,
                    d.col,
                )
            )
    if not inserted:
        for j in range(len(new_blk_diags)):
            ref nd = new_blk_diags[j]
            out.append(
                SyntaxDiagnostic(
                    nd.code,
                    nd.message,
                    nd.start_byte + UInt32(old_blk_start),
                    nd.end_byte + UInt32(old_blk_start),
                    nd.line,
                    nd.col,
                )
            )
    return out^


struct _CandidateInfo(Copyable, Movable):
    var found: Bool
    var escalated: Bool
    var splice_depth: Int
    var validated_flags: UInt16
    var is_region_splice: Bool
    var mod_decl_idx: Int
    var mod_end_child_idx: Int
    var old_blk_start: Int
    var old_region_end: Int
    var new_region_src: String
    var reason: String

    def __init__(
        out self,
        found: Bool,
        escalated: Bool,
        splice_depth: Int,
        validated_flags: UInt16,
        is_region_splice: Bool,
        mod_decl_idx: Int,
        mod_end_child_idx: Int,
        old_blk_start: Int,
        old_region_end: Int,
        var new_region_src: String,
        var reason: String,
    ):
        self.found = found
        self.escalated = escalated
        self.splice_depth = splice_depth
        self.validated_flags = validated_flags
        self.is_region_splice = is_region_splice
        self.mod_decl_idx = mod_decl_idx
        self.mod_end_child_idx = mod_end_child_idx
        self.old_blk_start = old_blk_start
        self.old_region_end = old_region_end
        self.new_region_src = new_region_src^
        self.reason = reason^


def _find_valid_candidate(
    arena: GreenArena,
    old_root: GreenHandle,
    old_source: String,
    edit_start: Int,
    edit_end: Int,
    replacement: String,
    mut path: List[_PathFrame],
) -> _CandidateInfo:
    """Validate candidate enclosing blocks without mutating `arena`."""
    var candidates = List[Int]()
    var leaf_cur = old_root
    var leaf_off: UInt32 = 0
    _collect_block_candidates(
        arena,
        old_root,
        edit_start,
        edit_end,
        path,
        candidates,
        leaf_cur,
        leaf_off,
    )

    var old_bs = old_source.as_bytes()
    var old_total = len(old_bs)
    var root_len_ok = old_total == Int(arena.child_text_len(old_root))

    var last_reason = String("no_enclosing_block")
    for ci in range(len(candidates)):
        var slot = candidates[ci]
        var cand_node: GreenHandle
        var cand_off: UInt32
        var splice_depth: Int
        if slot == -1:
            cand_node = leaf_cur
            cand_off = leaf_off
            splice_depth = len(path) - 1
        else:
            cand_node = path[slot].node
            cand_off = path[slot].abs_offset
            splice_depth = slot - 1

        if splice_depth < 0:
            continue

        var exp_ind = Int(arena.node_indent_cols(cand_node))
        var old_blk_start = Int(cand_off)
        var old_blk_len = Int(arena.child_text_len(cand_node))
        var old_blk_end = old_blk_start + old_blk_len

        # Contained unbalanced-delimiter recovery is sound for indented
        # top-level `DECL_FUNC` bodies and type-member `DECL_FUNC` bodies
        # followed by EOF or a matching declaration starter.
        var can_unbalanced = False
        var mod_decl_idx = -1
        var mod_end_child_idx = -1
        var old_region_end = old_blk_end
        if root_len_ok and exp_ind > 0 and splice_depth >= 1:
            var parent_frame = path[splice_depth]
            var gp_frame = path[splice_depth - 1]
            var parent_node = parent_frame.node
            var gp_node = gp_frame.node
            var gp_kind = arena.child_kind(gp_node)
            var is_top_fn = gp_kind == SyntaxKind.MODULE
            var is_member_fn = False
            var ggp_idx = splice_depth - 2
            if not is_top_fn and gp_kind == SyntaxKind.BLOCK and ggp_idx >= 0:
                var ggp_kind = arena.child_kind(path[ggp_idx].node)
                is_member_fn = (
                    ggp_kind == SyntaxKind.DECL_STRUCT
                    or ggp_kind == SyntaxKind.DECL_TRAIT
                    or ggp_kind == SyntaxKind.DECL_ENUM
                    or ggp_kind == SyntaxKind.DECL_UNION
                    or ggp_kind == SyntaxKind.DECL_EXTENSION
                )
            if (
                arena.child_kind(parent_node) == SyntaxKind.DECL_FUNC
                and (is_top_fn or is_member_fn)
                and parent_frame.child_idx
                == arena.node_child_count(parent_node) - 1
            ):
                mod_decl_idx = gp_frame.child_idx
                var n_mod_kids = arena.node_child_count(gp_node)
                mod_end_child_idx = mod_decl_idx + 1
                if (
                    mod_end_child_idx < n_mod_kids
                    and arena.child_kind(
                        arena.node_child_at(gp_node, mod_end_child_idx)
                    )
                    == SyntaxKind.TRIVIA_GROUP
                ):
                    old_region_end += Int(
                        arena.child_text_len(
                            arena.node_child_at(gp_node, mod_end_child_idx)
                        )
                    )
                    mod_end_child_idx += 1
                if old_region_end <= old_total:
                    if mod_end_child_idx == n_mod_kids:
                        if (
                            old_region_end == old_total
                            or is_col0_top_level_decl_starter(
                                old_bs, old_region_end, old_total
                            )
                        ):
                            can_unbalanced = True
                    elif is_top_fn:
                        if is_col0_top_level_decl_starter(
                            old_bs, old_region_end, old_total
                        ):
                            can_unbalanced = True
                    else:
                        var q_ind = scan_indent(
                            old_bs, old_region_end, old_total
                        )
                        var method_indent = Int(
                            arena.node_indent_cols(parent_node)
                        )
                        if (
                            q_ind[0] < old_total
                            and q_ind[1] <= method_indent
                            and _is_method_recovery_starter(
                                old_bs, q_ind[0], old_total
                            )
                        ):
                            can_unbalanced = True

        var cand_flags = arena.child_flags(cand_node)
        if (cand_flags & _FLAG_UNRECOVERABLE_LEX_ERROR) != 0:
            last_reason = "old_block_has_lex_error"
            continue
        if (cand_flags & FLAG_MIXED_INDENT) != 0:
            last_reason = "old_block_mixed_indent"
            continue
        var old_had_unclosed = (cand_flags & _FLAG_DELIM_IMBALANCE) != 0
        if old_had_unclosed:
            if not can_unbalanced:
                last_reason = "old_block_has_lex_error"
                continue
            if old_blk_len == 0 or not _is_eol_byte(old_bs[old_blk_end - 1]):
                last_reason = "old_block_no_trailing_nl"
                continue
        elif (cand_flags & FLAG_EOF_NO_NL) != 0:
            last_reason = "old_block_no_trailing_nl"
            continue

        var local_start = edit_start - old_blk_start
        var local_end = edit_end - old_blk_start
        if local_start < 0 or local_end > old_blk_len:
            last_reason = "edit_at_block_boundary"
            continue

        var new_blk_src = _apply_local_edit(
            arena, cand_node, local_start, local_end, replacement
        )
        if not old_had_unclosed:
            var v = _validate_block_text(new_blk_src.as_bytes(), exp_ind)
            if v[0]:
                return _CandidateInfo(
                    True,
                    ci > 0,
                    splice_depth,
                    v[1],
                    False,
                    -1,
                    -1,
                    old_blk_start,
                    old_blk_end,
                    new_blk_src^,
                    "ok_escalated" if ci > 0 else "ok_block_splice",
                )
            if (
                not can_unbalanced
                or (v[1] & _FLAG_DELIM_IMBALANCE) == 0
                or (v[1] & _FLAG_UNRECOVERABLE_LEX_ERROR) != 0
            ):
                last_reason = v[2]
                continue

        # Region path: include optional trailing MODULE TRIVIA_GROUP so
        # col-0 recovery absorbing/releasing trailing blank or comment lines
        # matches full `parse_source` byte-for-byte.
        var new_region_src: String
        if old_region_end > old_blk_end:
            var nb = new_blk_src.as_bytes()
            var out_bs = List[UInt8](
                capacity=len(nb) + (old_region_end - old_blk_end)
            )
            for bi in range(len(nb)):
                out_bs.append(nb[bi])
            for bi in range(old_blk_end, old_region_end):
                out_bs.append(old_bs[bi])
            new_region_src = String(unsafe_from_utf8=out_bs)
        else:
            new_region_src = new_blk_src^

        var rv = _validate_region_text(
            new_region_src.as_bytes(),
            exp_ind,
            True,
            old_had_unclosed,
        )
        if not rv[0]:
            last_reason = rv[3]
            continue
        return _CandidateInfo(
            True,
            ci > 0,
            splice_depth,
            rv[1],
            True,
            mod_decl_idx,
            mod_end_child_idx,
            old_blk_start,
            old_region_end,
            new_region_src^,
            "ok_unbalanced_escalated" if ci
            > 0 else "ok_unbalanced_block_splice",
        )

    return _CandidateInfo(
        False,
        False,
        -1,
        0,
        False,
        -1,
        -1,
        0,
        0,
        String(""),
        last_reason^,
    )


def _block_is_single_skip(arena: GreenArena, blk: GreenHandle) -> Bool:
    return (
        arena.node_child_count(blk) == 1
        and arena.node_child_at(blk, 0).is_token()
        and arena.child_kind(arena.node_child_at(blk, 0))
        == SyntaxKind.TOK_SKIPPED_BODY
    )


@always_inline
def _node_kind_to_hdr_kind(k: SyntaxKind) -> UInt8:
    if k == SyntaxKind.DECL_FUNC:
        return HDR_DECL_FUNC
    if k == SyntaxKind.DECL_STRUCT:
        return HDR_DECL_STRUCT
    if k == SyntaxKind.DECL_TRAIT:
        return HDR_DECL_TRAIT
    if k == SyntaxKind.DECL_ENUM:
        return HDR_DECL_ENUM
    if k == SyntaxKind.DECL_UNION:
        return HDR_DECL_UNION
    if k == SyntaxKind.DECL_EXTENSION:
        return HDR_DECL_EXTENSION
    return HDR_NONE


def _apply_candidate_in_arena(
    mut arena: GreenArena,
    old_source: String,
    path: List[_PathFrame],
    cand: _CandidateInfo,
    mode: UInt8,
    mut blk_diags: List[SyntaxDiagnostic],
) -> Tuple[Bool, GreenHandle]:
    var splice_depth = cand.splice_depth
    var cand_node = arena.node_child_at(
        path[splice_depth].node, path[splice_depth].child_idx
    )
    var exp_ind = arena.node_indent_cols(cand_node)
    var is_skip = _block_is_single_skip(arena, cand_node) and (
        mode == PARSE_LAZY_DECL or mode == PARSE_TOP_SKIP
    )

    if not cand.is_region_splice:
        var new_blk_bs = cand.new_region_src.as_bytes()
        var new_blk: GreenHandle
        if is_skip:
            new_blk = _build_skipped_block(
                arena,
                new_blk_bs,
                0,
                len(new_blk_bs),
                exp_ind,
                cand.validated_flags,
            )
        elif mode == PARSE_STRUCTURED:
            var parent_hdr_kind = _node_kind_to_hdr_kind(
                arena.child_kind(path[splice_depth].node)
            )
            new_blk = parse_structured_block(
                arena,
                new_blk_bs,
                0,
                len(new_blk_bs),
                SyntaxKind.BLOCK,
                exp_ind,
                blk_diags,
                MAX_EXPR_NEST_DEPTH,
                parent_hdr_kind,
            )
        else:
            new_blk = _parse_block_contents(
                arena,
                new_blk_bs,
                0,
                len(new_blk_bs),
                SyntaxKind.BLOCK,
                exp_ind,
                mode,
                blk_diags,
            )
        return (True, _splice_path(arena, path, splice_depth, new_blk))

    var new_reg_bs = cand.new_region_src.as_bytes()
    var reg_len = len(new_reg_bs)
    var old_bs = old_source.as_bytes()
    var look_end = cand.old_region_end + _DECL_STARTER_LOOKAHEAD_BYTES
    if look_end > len(old_bs):
        look_end = len(old_bs)
    var look_len = look_end - cand.old_region_end

    var combined = List[UInt8](capacity=reg_len + look_len)
    for i in range(reg_len):
        combined.append(new_reg_bs[i])
    for i in range(cand.old_region_end, look_end):
        combined.append(old_bs[i])

    var rel_body_end: Int
    var new_blk: GreenHandle
    if is_skip:
        var sk = skip_indented_body(combined, 0, len(combined), Int(exp_ind))
        rel_body_end = sk[0]
        var skip_flags = sk[1]
        if rel_body_end <= 0 or rel_body_end > reg_len:
            return (False, GreenHandle.INVALID)
        new_blk = _build_skipped_block(
            arena, combined, 0, rel_body_end, exp_ind, skip_flags
        )
    elif mode == PARSE_STRUCTURED:
        var parent_node = path[splice_depth].node
        var parent_indent = Int(arena.node_indent_cols(parent_node))
        var parent_hdr_kind = _node_kind_to_hdr_kind(
            arena.child_kind(parent_node)
        )
        rel_body_end = 0
        new_blk = parse_structured_block_bounded(
            arena,
            combined,
            0,
            len(combined),
            SyntaxKind.BLOCK,
            exp_ind,
            blk_diags,
            MAX_EXPR_NEST_DEPTH,
            parent_hdr_kind,
            parent_indent,
            rel_body_end,
        )
        if rel_body_end <= 0 or rel_body_end > reg_len:
            return (False, GreenHandle.INVALID)
    else:
        var parent_indent = Int(arena.node_indent_cols(path[splice_depth].node))
        rel_body_end = 0
        new_blk = _parse_block_contents_bounded(
            arena,
            combined,
            0,
            len(combined),
            SyntaxKind.BLOCK,
            exp_ind,
            mode,
            blk_diags,
            MAX_EXPR_NEST_DEPTH,
            HDR_DECL_FUNC,
            parent_indent,
            rel_body_end,
        )
        if rel_body_end <= 0 or rel_body_end > reg_len:
            return (False, GreenHandle.INVALID)

    var trailing_trivia: Optional[GreenHandle] = None
    if rel_body_end < reg_len:
        if mode == PARSE_STRUCTURED:
            trailing_trivia = build_structured_trailing_trivia(
                arena, new_reg_bs, rel_body_end, reg_len, blk_diags
            )
        else:
            trailing_trivia = _build_trailing_trivia_node(
                arena, new_reg_bs, rel_body_end, reg_len, blk_diags
            )

    var container_node = path[splice_depth - 1].node
    var new_container = _splice_module_region(
        arena,
        container_node,
        cand.mod_decl_idx,
        cand.mod_end_child_idx,
        new_blk,
        trailing_trivia,
    )
    var new_root = new_container if splice_depth - 1 == 0 else _splice_path(
        arena, path, splice_depth - 2, new_container
    )
    return (True, new_root)


def reparse_edit_in_place(
    mut arena: GreenArena,
    old_root: GreenHandle,
    old_source: String,
    edit_start: Int,
    edit_end: Int,
    replacement: String,
    mode: UInt8 = PARSE_FULL,
) -> InPlaceIncrementalResult:
    """Zero-copy O(block) incremental reparse appending only new nodes into `arena`.
    """
    var total_len = Int(arena.child_text_len(old_root))
    var diags = List[SyntaxDiagnostic]()
    if edit_start < 0 or edit_end < edit_start or edit_end > total_len:
        var full_src = _build_edited_source(
            old_source, edit_start, edit_end, replacement
        )
        var root = parse_into_arena(full_src, arena, mode, diags)
        return InPlaceIncrementalResult(
            root, True, False, full_src.byte_length(), "out_of_bounds"
        )

    var path = List[_PathFrame]()
    var cand = _find_valid_candidate(
        arena, old_root, old_source, edit_start, edit_end, replacement, path
    )
    if not cand.found:
        var full_src = _build_edited_source(
            old_source, edit_start, edit_end, replacement
        )
        var root = parse_into_arena(full_src, arena, mode, diags)
        return InPlaceIncrementalResult(
            root, True, False, full_src.byte_length(), cand.reason
        )

    var applied = _apply_candidate_in_arena(
        arena, old_source, path, cand, mode, diags
    )
    if not applied[0]:
        var full_src = _build_edited_source(
            old_source, edit_start, edit_end, replacement
        )
        var root = parse_into_arena(full_src, arena, mode, diags)
        return InPlaceIncrementalResult(
            root, True, False, full_src.byte_length(), "region_boundary_changed"
        )
    return InPlaceIncrementalResult(
        applied[1],
        False,
        cand.escalated,
        cand.new_region_src.byte_length(),
        cand.reason,
    )


def reparse_edit(
    old_tree: GreenTree,
    old_source: String,
    edit_start: Int,
    edit_end: Int,
    replacement: String,
) -> IncrementalResult:
    """Immutable incremental reparse returning a new `GreenTree` without mutating `old_tree`.
    """
    var mode = old_tree.mode
    var total_len = Int(old_tree.text_len())
    if edit_start < 0 or edit_end < edit_start or edit_end > total_len:
        var full_src = _build_edited_source(
            old_source, edit_start, edit_end, replacement
        )
        return IncrementalResult(
            parse_source(full_src, mode),
            True,
            False,
            full_src.byte_length(),
            "out_of_bounds",
        )

    var path = List[_PathFrame]()
    var cand = _find_valid_candidate(
        old_tree.arena[],
        old_tree.root,
        old_source,
        edit_start,
        edit_end,
        replacement,
        path,
    )
    if not cand.found:
        # Fallback builds a brand new arena so stale nodes are reclaimed immediately.
        var full_src = _build_edited_source(
            old_source, edit_start, edit_end, replacement
        )
        return IncrementalResult(
            parse_source(full_src, mode),
            True,
            False,
            full_src.byte_length(),
            cand.reason,
        )

    var new_arena = GreenArena.fork_overlay(old_tree.arena)
    var blk_diags = List[SyntaxDiagnostic]()
    var applied = _apply_candidate_in_arena(
        new_arena, old_source, path, cand, mode, blk_diags
    )
    if not applied[0]:
        var full_src = _build_edited_source(
            old_source, edit_start, edit_end, replacement
        )
        return IncrementalResult(
            parse_source(full_src, mode),
            True,
            False,
            full_src.byte_length(),
            "region_boundary_changed",
        )

    var new_reg_len = cand.new_region_src.byte_length()
    var old_reg_len = cand.old_region_end - cand.old_blk_start
    var delta_bytes = new_reg_len - old_reg_len
    var merged_diags = _splice_diagnostics(
        old_tree.diagnostics[],
        blk_diags,
        cand.old_blk_start,
        cand.old_region_end,
        delta_bytes,
    )
    return IncrementalResult(
        GreenTree(new_arena^, applied[1], mode, merged_diags^),
        False,
        cand.escalated,
        new_reg_len,
        cand.reason,
    )
