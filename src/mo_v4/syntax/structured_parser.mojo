"""Full structured lossless Green/Red CST parser for `PARSE_STRUCTURED` mode.

Shares `GreenArena`, `lexer.mojo`, and `SyntaxKind` with `parser.mojo` while
leaving `PARSE_FULL`, `PARSE_LAZY_DECL`, and `PARSE_TOP_SKIP` untouched.

Design invariants:
- Byte-exact lossless round-trip (`render_bytes_eq(tree, src) == True`) on all
  valid and malformed inputs: every leaf token from `tokenize_range` is emitted
  exactly once in source order; only synthetic zero-length `MISSING` tokens may
  be inserted for error recovery.
- Preserves the top-level / type-body `DECL_*` / `IMPORT_STMT` / `COMPOUND_STMT`
  -> `HEADER` + `BLOCK` shape and direct `HEADER` markers (`DECORATOR`,
  `PARAM_LIST`, `KW_ASYNC`, `KW_RAISES`, `KW_WHERE`, `COLON`, `EQUAL`, `DOT`)
  so `item_tree.mojo` and existing `ast_views.mojo` views keep working.
- Raw-string, interpolated `f`/`t`-string, triple-quoted, and backtick-safe
  header-tail and bare-`return` continuation scanners reusing `.lexer` helpers.
- Explicit recursion-depth guard emitting `E_EXPR_TOO_DEEP` (`FLAG_HAS_ERROR`)
  with iterative flat recovery so deeply nested inputs never overflow the stack
  and never lose bytes.
"""

from std.collections import List
from std.memory import MutPointer, Pointer

from .green import GreenArena, GreenHandle, GreenTree, SyntaxDiagnostic
from .lexer import (
    BracketStack,
    LineInfo,
    _consume_eol,
    _detect_str_prefix,
    _is_eol,
    _is_ident_cont,
    _is_ident_start,
    _is_quote,
    _match_kw_at,
    _skip_backtick,
    _skip_interp_str,
    _skip_plain_str,
    peek_next_code_indent,
    scan_logical_line,
    tokenize_range,
)
from .syntax_kind import (
    FLAG_HAS_ERROR,
    FLAG_IS_MISSING,
    FLAG_TRAILING_CONTINUATION,
    FLAG_UNCLOSED_DELIM,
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
    PARSE_STRUCTURED,
    SyntaxKind,
)

comptime MAX_STRUCTURED_EXPR_DEPTH: Int = 1000
comptime MAX_STRUCTURED_BLOCK_DEPTH: Int = 256
comptime _S_EXPR_TOO_DEEP_CODE: StaticString = "E_EXPR_TOO_DEEP"
comptime _S_EXPR_TOO_DEEP_MSG: StaticString = (
    "expression is nested too deeply; split it into smaller expressions"
)

# Pratt binding powers (matching Python / Mojo precedence)
comptime _BP_MIN: Int = 0
comptime _BP_WALRUS: Int = 10
comptime _BP_LAMBDA: Int = 15
comptime _BP_TERNARY: Int = 20
comptime _BP_OR: Int = 30
comptime _BP_AND: Int = 40
comptime _BP_NOT: Int = 50
comptime _BP_CMP: Int = 60
comptime _BP_BITOR: Int = 70
comptime _BP_BITXOR: Int = 80
comptime _BP_BITAND: Int = 90
comptime _BP_SHIFT: Int = 100
comptime _BP_ADD: Int = 110
comptime _BP_MUL: Int = 120
comptime _BP_UNARY: Int = 130
comptime _BP_POWER: Int = 140
comptime _BP_AWAIT: Int = 150
comptime _BP_POSTFIX: Int = 160


@always_inline
def _eff_max_depth(max_expr_nesting_depth: Int) -> Int:
    if max_expr_nesting_depth <= 0:
        return MAX_STRUCTURED_EXPR_DEPTH
    return max_expr_nesting_depth


@always_inline
def _is_ws_or_eol(b: UInt8) -> Bool:
    return (
        b == UInt8(ord(" "))
        or b == UInt8(ord("\t"))
        or b == UInt8(ord("\r"))
        or b == UInt8(ord("\n"))
    )


@always_inline
def _is_non_nl_trivia(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.TOK_WS
        or k == SyntaxKind.TOK_CONTINUATION
        or k == SyntaxKind.TOK_COMMENT
    )


@always_inline
def _is_aug_assign(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.PLUS_EQ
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
def _is_simple_cmp_op(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.EQ_EQ
        or k == SyntaxKind.NEQ
        or k == SyntaxKind.NEQ_DIAMOND
        or k == SyntaxKind.LESS
        or k == SyntaxKind.LEQ
        or k == SyntaxKind.GREATER
        or k == SyntaxKind.GEQ
        or k == SyntaxKind.KW_IN
        or k == SyntaxKind.KW_IS
    )


@always_inline
def _is_binary_only_op(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.STAR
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
        or _is_simple_cmp_op(k)
        or k == SyntaxKind.KW_AND
        or k == SyntaxKind.KW_OR
    )


@always_inline
def _is_transfer_terminator(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.TOK_EOF
        or k == SyntaxKind.R_PAREN
        or k == SyntaxKind.R_BRACKET
        or k == SyntaxKind.R_BRACE
        or k == SyntaxKind.COMMA
        or k == SyntaxKind.SEMI
        or k == SyntaxKind.COLON
        or k == SyntaxKind.EQUAL
        or k == SyntaxKind.COLON_EQ
        or k == SyntaxKind.ARROW
        or _is_aug_assign(k)
        or _is_binary_only_op(k)
        or k == SyntaxKind.KW_IF
        or k == SyntaxKind.KW_ELSE
        or k == SyntaxKind.KW_FOR
        or k == SyntaxKind.KW_AS
        or k == SyntaxKind.KW_WHERE
        or k == SyntaxKind.KW_RAISES
        or k == SyntaxKind.KW_MATCH
        or k == SyntaxKind.KW_NOT
    )


@always_inline
def _is_param_convention_kw(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.KW_MUT
        or k == SyntaxKind.KW_READ
        or k == SyntaxKind.KW_OUT
        or k == SyntaxKind.KW_VAR
        or k == SyntaxKind.KW_DEINIT
        or k == SyntaxKind.KW_OWNED
        or k == SyntaxKind.KW_BORROWED
        or k == SyntaxKind.KW_INOUT
        or k == SyntaxKind.KW_IMM
        or k == SyntaxKind.KW_REF
    )


@always_inline
def _is_pattern_binding_kw(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.KW_REF
        or k == SyntaxKind.KW_MUT
        or k == SyntaxKind.KW_VAR
        or k == SyntaxKind.KW_READ
        or k == SyntaxKind.KW_IMM
    )


@always_inline
def _is_intrinsic_kw(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.KW_TYPE_OF
        or k == SyntaxKind.KW_ORIGIN_OF
        or k == SyntaxKind.KW_CONFORMS_TO
        or k == SyntaxKind.KW_GENERATOR_TYPE
        or k == SyntaxKind.KW_GET_ADDRESS_AS_UNINIT_LVALUE
        or k == SyntaxKind.KW_GET_MVALUE_AS_LITREF
        or k == SyntaxKind.KW_GET_LITREF_AS_MVALUE
        or k == SyntaxKind.KW_GET_ADDRESS_AS_OWNED_VALUE
        or k == SyntaxKind.KW_FUNCTIONS_IN_MODULE
        or k == SyntaxKind.KW_GET_CURRENT_FUNCTION_NAME
        or k == SyntaxKind.KW_STRUCT_FIELD_REF
        or k == SyntaxKind.KW_IS_RUN_IN_COMPTIME_INTERPRETER
        or k == SyntaxKind.KW___MATCH
    )


@always_inline
def _is_mlir_intrinsic_name(arena: GreenArena, tok: GreenHandle) -> Bool:
    if not tok.is_token() or arena.child_kind(tok) != SyntaxKind.TOK_IDENT:
        return False
    var txt = arena.token_text(tok)
    return txt == "__mlir_op" or txt == "__mlir_type" or txt == "__mlir_attr"


@always_inline
def _is_effect_kw_ident(arena: GreenArena, tok: GreenHandle) -> Bool:
    if not tok.is_token() or arena.child_kind(tok) != SyntaxKind.TOK_IDENT:
        return False
    var txt = arena.token_text(tok)
    return txt == "capturing" or txt == "__accesses" or txt == "abi"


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
def _is_type_decl_hdr(hdr_kind: UInt8) -> Bool:
    return (
        hdr_kind == HDR_DECL_STRUCT
        or hdr_kind == HDR_DECL_TRAIT
        or hdr_kind == HDR_DECL_ENUM
        or hdr_kind == HDR_DECL_UNION
        or hdr_kind == HDR_DECL_EXTENSION
    )


@always_inline
def _is_decl_with_decorators(hdr_kind: UInt8) -> Bool:
    return _is_decl_with_param_lists(hdr_kind)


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
def _matching_close(k: SyntaxKind) -> SyntaxKind:
    if k == SyntaxKind.L_PAREN:
        return SyntaxKind.R_PAREN
    if k == SyntaxKind.L_BRACKET:
        return SyntaxKind.R_BRACKET
    return SyntaxKind.R_BRACE


@always_inline
def _is_stmt_expr_terminator(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.TOK_EOF
        or k == SyntaxKind.SEMI
        or k == SyntaxKind.R_PAREN
        or k == SyntaxKind.R_BRACKET
        or k == SyntaxKind.R_BRACE
        or k == SyntaxKind.COLON
        or k == SyntaxKind.COMMA
        or k == SyntaxKind.EQUAL
        or _is_aug_assign(k)
    )


@always_inline
def _is_expr_or_tuple_stop(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.TOK_EOF
        or k == SyntaxKind.SEMI
        or k == SyntaxKind.R_PAREN
        or k == SyntaxKind.R_BRACKET
        or k == SyntaxKind.R_BRACE
        or k == SyntaxKind.COLON
        or k == SyntaxKind.EQUAL
        or _is_aug_assign(k)
    )


# ---------------------------------------------------------------------------
# Raw / interp / triple / backtick-safe byte scanners
# ---------------------------------------------------------------------------


def _line_first_code_pos_safe(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Int:
    var p = start
    while p < end:
        var b = bytes[p]
        if _is_ws_or_eol(b):
            p += 1
            continue
        if b == UInt8(ord("#")):
            while p < end and not _is_eol(bytes[p]):
                p += 1
            continue
        if b == UInt8(ord("\\")) and p + 1 < end and _is_eol(bytes[p + 1]):
            p = _consume_eol(bytes, p + 1, end)
            continue
        break
    return p


def _skip_quoted_or_backtick_safe(
    bytes: Span[UInt8, _], mut pos: Int, end: Int
) -> Bool:
    """If `bytes[pos:]` starts a string (plain/raw/bytes/f/t/triple) or backtick, advance past it.
    """
    var b = bytes[pos]
    if b == UInt8(ord("`")):
        _ = _skip_backtick(bytes, pos, end)
        return True
    if _is_quote(b) or _is_ident_start(b):
        var pfx = _detect_str_prefix(bytes, pos, end)
        if pfx.matched:
            pos += pfx.prefix_len + (3 if pfx.is_triple else 1)
            if pfx.is_interp():
                _ = _skip_interp_str(
                    bytes, pos, end, pfx.quote, pfx.is_triple, pfx.is_raw, 0
                )
            else:
                _ = _skip_plain_str(
                    bytes, pos, end, pfx.quote, pfx.is_triple, pfx.is_raw
                )
            return True
    return False


def _scan_header_line_tail_safe(
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    allow_eq_after_colon: Bool = False,
) -> Tuple[Bool, Bool, Bool, UInt8, Bool]:
    """Return `(has_block_colon, has_inline_suite, has_d0_eq, last_sig_byte, prev_ends_arrow)`.

    Safe around raw strings (`r"\\\\"`), `f`/`t`-strings, triple quotes, and backticks.
    """
    var bstack = BracketStack()
    var saw_d0_colon = False
    var saw_tok_after_colon = False
    var has_d0_eq = False
    var last_sig: UInt8 = 0
    var prev_sig: UInt8 = 0
    var pos = start

    while pos < end:
        var b = bytes[pos]
        if _is_ws_or_eol(b):
            pos += 1
            continue
        if b == UInt8(ord("\\")) and pos + 1 < end and _is_eol(bytes[pos + 1]):
            pos = _consume_eol(bytes, pos + 1, end)
            continue
        if b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("`")) or _is_quote(b) or _is_ident_start(b):
            if _skip_quoted_or_backtick_safe(bytes, pos, end):
                prev_sig = last_sig
                last_sig = UInt8(ord("a"))
                if saw_d0_colon:
                    saw_tok_after_colon = True
                continue
            pos += 1
            while pos < end and _is_ident_cont(bytes[pos]):
                pos += 1
            prev_sig = last_sig
            last_sig = UInt8(ord("a"))
            if saw_d0_colon:
                saw_tok_after_colon = True
            continue
        if b == UInt8(ord("(")) or b == UInt8(ord("[")) or b == UInt8(ord("{")):
            bstack.push(b)
            prev_sig = last_sig
            last_sig = b
            if saw_d0_colon:
                saw_tok_after_colon = True
            pos += 1
            continue
        if b == UInt8(ord(")")) or b == UInt8(ord("]")) or b == UInt8(ord("}")):
            if not bstack.is_empty():
                _ = bstack.pop()
            prev_sig = last_sig
            last_sig = b
            if saw_d0_colon:
                saw_tok_after_colon = True
            pos += 1
            continue
        if b == UInt8(ord(":")):
            if pos + 1 < end and bytes[pos + 1] == UInt8(ord("=")):
                pos += 2
                prev_sig = UInt8(ord(":"))
                last_sig = UInt8(ord("="))
                if saw_d0_colon:
                    saw_tok_after_colon = True
                continue
            if bstack.is_empty() and not saw_d0_colon:
                saw_d0_colon = True
                prev_sig = last_sig
                last_sig = b
                pos += 1
                continue
            prev_sig = last_sig
            last_sig = b
            if saw_d0_colon:
                saw_tok_after_colon = True
            pos += 1
            continue
        if b == UInt8(ord("=")):
            if bstack.is_empty() and (not saw_d0_colon or allow_eq_after_colon):
                var prev_is_cmp = (
                    last_sig == UInt8(ord("="))
                    or last_sig == UInt8(ord("!"))
                    or last_sig == UInt8(ord("<"))
                    or last_sig == UInt8(ord(">"))
                )
                var next_is_eq = (
                    pos + 1 < end and bytes[pos + 1] == UInt8(ord("="))
                )
                if not prev_is_cmp and not next_is_eq:
                    has_d0_eq = True
                elif next_is_eq:
                    pos += 2
                    prev_sig = UInt8(ord("="))
                    last_sig = UInt8(ord("="))
                    if saw_d0_colon:
                        saw_tok_after_colon = True
                    continue
            prev_sig = last_sig
            last_sig = b
            if saw_d0_colon:
                saw_tok_after_colon = True
            pos += 1
            continue
        prev_sig = last_sig
        last_sig = b
        if saw_d0_colon:
            saw_tok_after_colon = True
        pos += 1

    var has_block_colon = (
        saw_d0_colon and not saw_tok_after_colon and last_sig == UInt8(ord(":"))
    )
    var has_inline_suite = saw_d0_colon and saw_tok_after_colon
    var prev_ends_arrow = prev_sig == UInt8(ord("-")) and last_sig == UInt8(
        ord(">")
    )
    return (
        has_block_colon,
        has_inline_suite,
        has_d0_eq,
        last_sig,
        prev_ends_arrow,
    )


def _find_top_level_colon_safe(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Int:
    var bstack = BracketStack()
    var pos = start
    while pos < end:
        var b = bytes[pos]
        if b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("`")) or _is_quote(b) or _is_ident_start(b):
            if _skip_quoted_or_backtick_safe(bytes, pos, end):
                continue
            pos += 1
            while pos < end and _is_ident_cont(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("(")) or b == UInt8(ord("[")) or b == UInt8(ord("{")):
            bstack.push(b)
        elif (
            b == UInt8(ord(")")) or b == UInt8(ord("]")) or b == UInt8(ord("}"))
        ):
            if not bstack.is_empty():
                _ = bstack.pop()
        elif b == UInt8(ord(":")) and bstack.is_empty():
            if pos + 1 < end and bytes[pos + 1] == UInt8(ord("=")):
                pos += 2
                continue
            return pos
        pos += 1
    return -1


def _has_top_level_assign_or_semi_safe(
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    stop_on_colon: Bool = True,
) -> Bool:
    var bstack = BracketStack()
    var pos = start
    while pos < end:
        var b = bytes[pos]
        if b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("`")) or _is_quote(b) or _is_ident_start(b):
            if _skip_quoted_or_backtick_safe(bytes, pos, end):
                continue
            pos += 1
            while pos < end and _is_ident_cont(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("(")) or b == UInt8(ord("[")) or b == UInt8(ord("{")):
            bstack.push(b)
            pos += 1
            continue
        if b == UInt8(ord(")")) or b == UInt8(ord("]")) or b == UInt8(ord("}")):
            if not bstack.is_empty():
                _ = bstack.pop()
            pos += 1
            continue
        if bstack.is_empty():
            if b == UInt8(ord(";")):
                return True
            if b == UInt8(ord(":")):
                if pos + 1 < end and bytes[pos + 1] == UInt8(ord("=")):
                    pos += 2
                    continue
                if stop_on_colon:
                    return True
            if b == UInt8(ord("=")):
                var prev_b: UInt8 = bytes[pos - 1] if pos > start else 0
                var next_b: UInt8 = bytes[pos + 1] if pos + 1 < end else 0
                if (
                    prev_b != UInt8(ord("="))
                    and prev_b != UInt8(ord("!"))
                    and prev_b != UInt8(ord("<"))
                    and prev_b != UInt8(ord(">"))
                    and prev_b != UInt8(ord(":"))
                    and next_b != UInt8(ord("="))
                ):
                    return True
                if next_b == UInt8(ord("=")):
                    pos += 2
                    continue
        pos += 1
    return False


def _has_top_level_semi_safe(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Bool:
    """Return True if `bytes[start:end]` contains a top-level `;` outside
    strings, backticks, comments, and brackets.
    """
    var bstack = BracketStack()
    var pos = start
    while pos < end:
        var b = bytes[pos]
        if b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("`")) or _is_quote(b) or _is_ident_start(b):
            if _skip_quoted_or_backtick_safe(bytes, pos, end):
                continue
            pos += 1
            while pos < end and _is_ident_cont(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("(")) or b == UInt8(ord("[")) or b == UInt8(ord("{")):
            bstack.push(b)
            pos += 1
            continue
        if b == UInt8(ord(")")) or b == UInt8(ord("]")) or b == UInt8(ord("}")):
            if not bstack.is_empty():
                _ = bstack.pop()
            pos += 1
            continue
        if bstack.is_empty() and b == UInt8(ord(";")):
            return True
        pos += 1
    return False


def _ends_with_kw_at_safe(
    bytes: Span[UInt8, _], start: Int, last_end: Int, kw: StaticString
) -> Bool:
    var kbs = kw.as_bytes()
    var klen = len(kbs)
    if last_end - start < klen:
        return False
    var ks = last_end - klen
    if ks > start and _is_ident_cont(bytes[ks - 1]):
        return False
    for i in range(klen):
        if bytes[ks + i] != kbs[i]:
            return False
    return True


def _line_ends_with_kw_safe(
    bytes: Span[UInt8, _], start: Int, end: Int, kw: StaticString
) -> Bool:
    var last_start = -1
    var last_end = -1
    var last_is_word = False
    var pos = start
    while pos < end:
        var b = bytes[pos]
        if _is_ws_or_eol(b):
            pos += 1
            continue
        if b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("\\")) and pos + 1 < end and _is_eol(bytes[pos + 1]):
            pos = _consume_eol(bytes, pos + 1, end)
            continue
        if b == UInt8(ord("`")) or _is_quote(b) or _is_ident_start(b):
            var s0 = pos
            if _skip_quoted_or_backtick_safe(bytes, pos, end):
                last_start = s0
                last_end = pos
                last_is_word = False
                continue
            pos += 1
            while pos < end and _is_ident_cont(bytes[pos]):
                pos += 1
            last_start = s0
            last_end = pos
            last_is_word = True
            continue
        last_start = pos
        last_end = pos + 1
        last_is_word = False
        pos += 1
    if last_start < 0 or not last_is_word:
        return False
    return _ends_with_kw_at_safe(bytes, start, last_end, kw)


def _line_ends_with_where_cont_op_safe(
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    include_rhs_kws: Bool = False,
) -> Bool:
    """Return True if the logical line ends with `and`, `or`, `not`, or a
    trailing comparison/binary operator (excluding single `=`, `:=`, `+=`, etc.).
    When `include_rhs_kws` is True, also accept trailing `in`, `is`, `if`, and
    `else` for `comptime`/`alias` RHS continuations.
    """
    var last_start = -1
    var last_end = -1
    var last_is_word = False
    var last_is_op = False
    var last_is_receiver = False
    var saw_ws_since_last = False
    var pos = start
    while pos < end:
        var b = bytes[pos]
        if _is_ws_or_eol(b):
            saw_ws_since_last = True
            pos += 1
            continue
        if b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            saw_ws_since_last = True
            continue
        if b == UInt8(ord("\\")) and pos + 1 < end and _is_eol(bytes[pos + 1]):
            pos = _consume_eol(bytes, pos + 1, end)
            saw_ws_since_last = True
            continue
        var saw_ws_before_last = saw_ws_since_last
        var prev_is_receiver = last_is_receiver
        saw_ws_since_last = False
        if b == UInt8(ord("`")) or _is_quote(b) or _is_ident_start(b):
            var s0 = pos
            if _skip_quoted_or_backtick_safe(bytes, pos, end):
                last_start = s0
                last_end = pos
                last_is_word = False
                last_is_op = False
                last_is_receiver = True
                continue
            pos += 1
            while pos < end and _is_ident_cont(bytes[pos]):
                pos += 1
            last_start = s0
            last_end = pos
            last_is_word = True
            last_is_op = False
            last_is_receiver = True
            continue
        last_start = pos
        last_is_word = False
        last_is_op = False
        if (
            b == UInt8(ord("="))
            and pos + 1 < end
            and bytes[pos + 1] == UInt8(ord("="))
        ):
            pos += 2
            last_end = pos
            last_is_op = True
            last_is_receiver = False
            continue
        if (
            (
                b == UInt8(ord("!"))
                or b == UInt8(ord("<"))
                or b == UInt8(ord(">"))
            )
            and pos + 1 < end
            and bytes[pos + 1] == UInt8(ord("="))
        ):
            pos += 2
            last_end = pos
            last_is_op = True
            last_is_receiver = False
            continue
        if (
            (
                b == UInt8(ord(":"))
                or b == UInt8(ord("+"))
                or b == UInt8(ord("-"))
                or b == UInt8(ord("*"))
                or b == UInt8(ord("/"))
                or b == UInt8(ord("%"))
                or b == UInt8(ord("&"))
                or b == UInt8(ord("|"))
                or b == UInt8(ord("^"))
                or b == UInt8(ord("@"))
            )
            and pos + 1 < end
            and bytes[pos + 1] == UInt8(ord("="))
        ):
            pos += 2
            last_end = pos
            last_is_op = False
            last_is_receiver = False
            continue
        if (
            (
                b == UInt8(ord("<"))
                or b == UInt8(ord(">"))
                or b == UInt8(ord("/"))
                or b == UInt8(ord("*"))
            )
            and pos + 1 < end
            and bytes[pos + 1] == b
        ):
            if pos + 2 < end and bytes[pos + 2] == UInt8(ord("=")):
                pos += 3
                last_end = pos
                last_is_op = False
                last_is_receiver = False
                continue
            pos += 2
            last_end = pos
            last_is_op = True
            last_is_receiver = False
            continue
        if (
            b == UInt8(ord("<"))
            or b == UInt8(ord(">"))
            or b == UInt8(ord("&"))
            or b == UInt8(ord("|"))
            or b == UInt8(ord("+"))
            or b == UInt8(ord("-"))
            or b == UInt8(ord("*"))
            or b == UInt8(ord("/"))
            or b == UInt8(ord("%"))
        ):
            pos += 1
            last_end = pos
            last_is_op = True
            last_is_receiver = False
            continue
        if b == UInt8(ord("^")):
            pos += 1
            last_end = pos
            last_is_op = not (prev_is_receiver and not saw_ws_before_last)
            last_is_receiver = False
            continue
        last_end = pos + 1
        last_is_receiver = (
            (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
            or b == UInt8(ord(")"))
            or b == UInt8(ord("]"))
            or b == UInt8(ord("}"))
        )
        pos += 1
    if last_start < 0:
        return False
    if last_is_op:
        return True
    if not last_is_word:
        return False
    if (
        _ends_with_kw_at_safe(bytes, start, last_end, "and")
        or _ends_with_kw_at_safe(bytes, start, last_end, "or")
        or _ends_with_kw_at_safe(bytes, start, last_end, "not")
    ):
        return True
    if include_rhs_kws:
        return (
            _ends_with_kw_at_safe(bytes, start, last_end, "in")
            or _ends_with_kw_at_safe(bytes, start, last_end, "is")
            or _ends_with_kw_at_safe(bytes, start, last_end, "if")
            or _ends_with_kw_at_safe(bytes, start, last_end, "else")
        )
    return False


def _line_starts_with_where_cont_op_safe(
    bytes: Span[UInt8, _], p: Int, end: Int
) -> Bool:
    """Return True if `bytes[p:end]` starts with a comparison or binary operator
    valid as a leading `where`-clause continuation (excluding single `=`, `:=`,
    augmented assigns, `->`, `===`, `====`, and other invalid triple ops).
    """
    if p >= end:
        return False
    var b = bytes[p]
    var b1: UInt8 = bytes[p + 1] if p + 1 < end else 0
    var b2: UInt8 = bytes[p + 2] if p + 2 < end else 0
    if b == UInt8(ord("=")):
        return b1 == UInt8(ord("=")) and b2 != UInt8(ord("="))
    if b == UInt8(ord("!")):
        return b1 == UInt8(ord("=")) and b2 != UInt8(ord("="))
    if b == UInt8(ord("<")) or b == UInt8(ord(">")):
        if b1 == UInt8(ord("=")):
            return b2 != UInt8(ord("="))
        if b1 == b:
            return b2 != UInt8(ord("=")) and b2 != b
        return True
    if b == UInt8(ord("*")) or b == UInt8(ord("/")):
        if b1 == UInt8(ord("=")):
            return False
        if b1 == b:
            return b2 != UInt8(ord("=")) and b2 != b
        return True
    if b == UInt8(ord("-")):
        return b1 != UInt8(ord("=")) and b1 != UInt8(ord(">"))
    if (
        b == UInt8(ord("+"))
        or b == UInt8(ord("%"))
        or b == UInt8(ord("&"))
        or b == UInt8(ord("|"))
        or b == UInt8(ord("^"))
    ):
        return b1 != UInt8(ord("="))
    return False


def _skip_balanced_parens_safe(
    bytes: Span[UInt8, _], lp: Int, end: Int
) -> Int:
    """Given `bytes[lp] == '('`, return index after the matching `)`, or -1."""
    if lp >= end or bytes[lp] != UInt8(ord("(")):
        return -1
    var depth = 1
    var pos = lp + 1
    while pos < end:
        var b = bytes[pos]
        if b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("`")) or _is_quote(b) or _is_ident_start(b):
            if _skip_quoted_or_backtick_safe(bytes, pos, end):
                continue
            pos += 1
            while pos < end and _is_ident_cont(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("(")):
            depth += 1
        elif b == UInt8(ord(")")):
            depth -= 1
            if depth == 0:
                return pos + 1
        pos += 1
    return -1


def _is_non_where_clause_start_safe(
    bytes: Span[UInt8, _], p: Int, end: Int
) -> Bool:
    if p >= end:
        return False
    if (
        p + 1 < end
        and bytes[p] == UInt8(ord("-"))
        and bytes[p + 1] == UInt8(ord(">"))
    ):
        return True
    if _match_kw_at(bytes, p, end, "raises") or _match_kw_at(
        bytes, p, end, "capturing"
    ):
        return True
    if _match_kw_at(bytes, p, end, "__accesses"):
        var ap = _line_first_code_pos_safe(bytes, p + 10, end)
        return ap < end and bytes[ap] == UInt8(ord("("))
    if _match_kw_at(bytes, p, end, "abi"):
        var ap = _line_first_code_pos_safe(bytes, p + 3, end)
        if ap < end and bytes[ap] == UInt8(ord("(")):
            var cp = _skip_balanced_parens_safe(bytes, ap, end)
            if cp < 0:
                return True
            var after = _line_first_code_pos_safe(bytes, cp, end)
            if after >= end:
                return True
            var ab = bytes[after]
            if (
                ab == UInt8(ord(":"))
                or (
                    ab == UInt8(ord("-"))
                    and after + 1 < end
                    and bytes[after + 1] == UInt8(ord(">"))
                )
                or _match_kw_at(bytes, after, end, "raises")
                or _match_kw_at(bytes, after, end, "capturing")
                or _match_kw_at(bytes, after, end, "__accesses")
                or _match_kw_at(bytes, after, end, "where")
            ):
                return True
            if (
                _line_starts_with_where_cont_op_safe(bytes, after, end)
                or _match_kw_at(bytes, after, end, "and")
                or _match_kw_at(bytes, after, end, "or")
                or _match_kw_at(bytes, after, end, "in")
                or _match_kw_at(bytes, after, end, "is")
                or _match_kw_at(bytes, after, end, "if")
                or _match_kw_at(bytes, after, end, "not")
                or ab == UInt8(ord("."))
                or ab == UInt8(ord("["))
                or ab == UInt8(ord("("))
            ):
                return False
            return True
    return False


def _line_ends_with_single_eq_safe(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Bool:
    var last_pos = -1
    var last_is_eq = False
    var pos = start
    while pos < end:
        var b = bytes[pos]
        if _is_ws_or_eol(b):
            pos += 1
            continue
        if b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("\\")) and pos + 1 < end and _is_eol(bytes[pos + 1]):
            pos = _consume_eol(bytes, pos + 1, end)
            continue
        if b == UInt8(ord("`")) or _is_quote(b) or _is_ident_start(b):
            if _skip_quoted_or_backtick_safe(bytes, pos, end):
                last_pos = pos
                last_is_eq = False
                continue
            pos += 1
            while pos < end and _is_ident_cont(bytes[pos]):
                pos += 1
            last_pos = pos - 1
            last_is_eq = False
            continue
        last_pos = pos
        last_is_eq = b == UInt8(ord("="))
        pos += 1
    if last_pos < 0 or not last_is_eq:
        return False
    if last_pos > start:
        var prev_b = bytes[last_pos - 1]
        if (
            prev_b == UInt8(ord("="))
            or prev_b == UInt8(ord("!"))
            or prev_b == UInt8(ord("<"))
            or prev_b == UInt8(ord(">"))
            or prev_b == UInt8(ord(":"))
            or prev_b == UInt8(ord("+"))
            or prev_b == UInt8(ord("-"))
            or prev_b == UInt8(ord("*"))
            or prev_b == UInt8(ord("/"))
            or prev_b == UInt8(ord("%"))
            or prev_b == UInt8(ord("&"))
            or prev_b == UInt8(ord("|"))
            or prev_b == UInt8(ord("^"))
            or prev_b == UInt8(ord("@"))
        ):
            return False
    return True


def _has_top_level_where_safe(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Bool:
    var bstack = BracketStack()
    var pos = start
    while pos < end:
        var b = bytes[pos]
        if _is_ws_or_eol(b):
            pos += 1
            continue
        if b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("\\")) and pos + 1 < end and _is_eol(bytes[pos + 1]):
            pos = _consume_eol(bytes, pos + 1, end)
            continue
        if b == UInt8(ord("`")) or _is_quote(b) or _is_ident_start(b):
            var s0 = pos
            if _skip_quoted_or_backtick_safe(bytes, pos, end):
                continue
            pos += 1
            while pos < end and _is_ident_cont(bytes[pos]):
                pos += 1
            if bstack.is_empty() and _ends_with_kw_at_safe(
                bytes, s0, pos, "where"
            ) and pos - s0 == 5:
                return True
            continue
        if b == UInt8(ord("(")) or b == UInt8(ord("[")) or b == UInt8(ord("{")):
            bstack.push(b)
        elif (
            b == UInt8(ord(")")) or b == UInt8(ord("]")) or b == UInt8(ord("}"))
        ):
            if not bstack.is_empty():
                _ = bstack.pop()
        pos += 1
    return False


def _line_ends_with_continuation_op_safe(
    bytes: Span[UInt8, _], start: Int, end: Int, flags: UInt16
) -> Bool:
    if (flags & FLAG_TRAILING_CONTINUATION) != 0:
        return True
    var last_start = -1
    var last_end = -1
    var prev_is_receiver = False
    var last_is_receiver = False
    var saw_ws_since_last = False
    var saw_ws_before_last = False
    var pos = start
    while pos < end:
        var b = bytes[pos]
        if _is_ws_or_eol(b):
            saw_ws_since_last = True
            pos += 1
            continue
        if b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            saw_ws_since_last = True
            continue
        if b == UInt8(ord("\\")) and pos + 1 < end and _is_eol(bytes[pos + 1]):
            pos = _consume_eol(bytes, pos + 1, end)
            saw_ws_since_last = True
            continue
        saw_ws_before_last = saw_ws_since_last
        prev_is_receiver = last_is_receiver
        saw_ws_since_last = False
        if b == UInt8(ord("`")) or _is_quote(b) or _is_ident_start(b):
            var s0 = pos
            if _skip_quoted_or_backtick_safe(bytes, pos, end):
                last_start = s0
                last_end = pos
                last_is_receiver = True
                continue
            pos += 1
            while pos < end and _is_ident_cont(bytes[pos]):
                pos += 1
            last_start = s0
            last_end = pos
            last_is_receiver = True
            continue
        last_start = pos
        last_end = pos + 1
        last_is_receiver = (
            (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
            or b == UInt8(ord(")"))
            or b == UInt8(ord("]"))
            or b == UInt8(ord("}"))
        )
        pos += 1
    if last_start < 0:
        return False
    var lb = bytes[last_end - 1]
    if lb == UInt8(ord("^")):
        if prev_is_receiver and not saw_ws_before_last:
            return False
        return True
    if (
        lb == UInt8(ord("+"))
        or lb == UInt8(ord("-"))
        or lb == UInt8(ord("*"))
        or lb == UInt8(ord("/"))
        or lb == UInt8(ord("%"))
        or lb == UInt8(ord("@"))
        or lb == UInt8(ord("&"))
        or lb == UInt8(ord("|"))
        or lb == UInt8(ord("~"))
        or lb == UInt8(ord("<"))
        or lb == UInt8(ord(">"))
        or lb == UInt8(ord("="))
        or lb == UInt8(ord(","))
        or lb == UInt8(ord("("))
        or lb == UInt8(ord("["))
        or lb == UInt8(ord("{"))
        or lb == UInt8(ord("\\"))
    ):
        return True
    return (
        _ends_with_kw_at_safe(bytes, start, last_end, "and")
        or _ends_with_kw_at_safe(bytes, start, last_end, "or")
        or _ends_with_kw_at_safe(bytes, start, last_end, "in")
        or _ends_with_kw_at_safe(bytes, start, last_end, "is")
        or _ends_with_kw_at_safe(bytes, start, last_end, "not")
        or _ends_with_kw_at_safe(bytes, start, last_end, "if")
        or _ends_with_kw_at_safe(bytes, start, last_end, "else")
    )


def _is_fn_decl_start_safe(bytes: Span[UInt8, _], pos: Int, end: Int) -> Bool:
    var kw_len: Int
    if _match_kw_at(bytes, pos, end, "def"):
        kw_len = 3
    elif _match_kw_at(bytes, pos, end, "fn"):
        kw_len = 2
    else:
        return False
    var p = _line_first_code_pos_safe(bytes, pos + kw_len, end)
    if p >= end:
        return True
    var b = bytes[p]
    return b != UInt8(ord("(")) and b != UInt8(ord("["))


def _is_bare_return_line_safe(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Bool:
    var p = _line_first_code_pos_safe(bytes, start, end)
    if not _match_kw_at(bytes, p, end, "return"):
        return False
    p += 6
    while p < end:
        var b = bytes[p]
        if _is_ws_or_eol(b):
            p += 1
            continue
        if b == UInt8(ord("#")):
            while p < end and not _is_eol(bytes[p]):
                p += 1
            continue
        if b == UInt8(ord("\\")) and p + 1 < end and _is_eol(bytes[p + 1]):
            p = _consume_eol(bytes, p + 1, end)
            continue
        return False
    return True


def _is_stmt_or_decl_starter_safe(
    bytes: Span[UInt8, _], p: Int, end: Int
) -> Bool:
    if p >= end or bytes[p] == UInt8(ord("@")):
        return True
    return (
        _match_kw_at(bytes, p, end, "return")
        or _match_kw_at(bytes, p, end, "raise")
        or _match_kw_at(bytes, p, end, "break")
        or _match_kw_at(bytes, p, end, "continue")
        or _match_kw_at(bytes, p, end, "pass")
        or _match_kw_at(bytes, p, end, "assert")
        or _match_kw_at(bytes, p, end, "del")
        or _match_kw_at(bytes, p, end, "import")
        or _match_kw_at(bytes, p, end, "from")
        or _match_kw_at(bytes, p, end, "yield")
        or _match_kw_at(bytes, p, end, "guard")
        or _match_kw_at(bytes, p, end, "__guard")
        or _match_kw_at(bytes, p, end, "if")
        or _match_kw_at(bytes, p, end, "elif")
        or _match_kw_at(bytes, p, end, "else")
        or _match_kw_at(bytes, p, end, "for")
        or _match_kw_at(bytes, p, end, "while")
        or _match_kw_at(bytes, p, end, "with")
        or _match_kw_at(bytes, p, end, "try")
        or _match_kw_at(bytes, p, end, "except")
        or _match_kw_at(bytes, p, end, "finally")
        or _match_kw_at(bytes, p, end, "match")
        or _match_kw_at(bytes, p, end, "__match")
        or _match_kw_at(bytes, p, end, "case")
        or _is_fn_decl_start_safe(bytes, p, end)
        or _match_kw_at(bytes, p, end, "struct")
        or _match_kw_at(bytes, p, end, "trait")
        or _match_kw_at(bytes, p, end, "enum")
        or _match_kw_at(bytes, p, end, "__enum")
        or _match_kw_at(bytes, p, end, "union")
        or _match_kw_at(bytes, p, end, "__union")
        or _match_kw_at(bytes, p, end, "__extension")
        or _match_kw_at(bytes, p, end, "alias")
        or _match_kw_at(bytes, p, end, "comptime")
        or _match_kw_at(bytes, p, end, "var")
        or _match_kw_at(bytes, p, end, "async")
        or _match_kw_at(bytes, p, end, "__async")
        or _match_kw_at(bytes, p, end, "__mlir_region")
    )


def _is_return_expr_continuation_line_safe(
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    kind: UInt8,
    hdr_kind: UInt8,
    has_block_colon: Bool,
) -> Bool:
    if kind != LINE_CODE or has_block_colon:
        return False
    if hdr_kind != HDR_NONE and hdr_kind != HDR_DECL_FUNC:
        return False
    var p = _line_first_code_pos_safe(bytes, start, end)
    if _is_stmt_or_decl_starter_safe(bytes, p, end):
        return False
    if _has_top_level_assign_or_semi_safe(bytes, p, end):
        return False
    return True


def _is_simple_stmt_starter_safe(
    bytes: Span[UInt8, _], p: Int, end: Int
) -> Bool:
    if p >= end:
        return False
    return (
        _match_kw_at(bytes, p, end, "var")
        or _match_kw_at(bytes, p, end, "comptime")
        or _match_kw_at(bytes, p, end, "alias")
        or _match_kw_at(bytes, p, end, "pass")
        or _match_kw_at(bytes, p, end, "return")
        or _match_kw_at(bytes, p, end, "raise")
        or _match_kw_at(bytes, p, end, "break")
        or _match_kw_at(bytes, p, end, "continue")
        or _match_kw_at(bytes, p, end, "assert")
        or _match_kw_at(bytes, p, end, "del")
        or _match_kw_at(bytes, p, end, "yield")
        or _match_kw_at(bytes, p, end, "import")
        or _match_kw_at(bytes, p, end, "from")
    )


def _is_valid_where_colon_line_safe(
    bytes: Span[UInt8, _], p: Int, end: Int
) -> Bool:
    """Validate an indented header-closing `:` line (standalone or inline suite).

    Rejects `:=`, `::`, `: :`, `: =`, and bare assignment-style lines such as
    `: Int = 5`, while allowing inline simple suites such as `: var x = 1`,
    `: pass; pass`, and `: pass; var y = 2`.
    """
    if p >= end or bytes[p] != UInt8(ord(":")):
        return False
    if p + 1 < end and bytes[p + 1] == UInt8(ord("=")):
        return False
    var ap = _line_first_code_pos_safe(bytes, p + 1, end)
    if ap >= end:
        return True
    if bytes[ap] == UInt8(ord(":")) or bytes[ap] == UInt8(ord("=")):
        return False
    if _is_simple_stmt_starter_safe(bytes, ap, end):
        return True
    return not _is_stmt_or_decl_starter_safe(
        bytes, ap, end
    ) and not _has_top_level_assign_or_semi_safe(bytes, ap, end, True)


def _delta_top_level_if_else_safe(
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    start_after_eq: Bool,
) -> Int:
    """Return net top-level `if` (+1) minus `else` (-1) count outside strings,
    backticks, comments, and brackets. When `start_after_eq` is True, begin
    counting only after the first top-level single `=`.
    """
    var bstack = BracketStack()
    var counting = not start_after_eq
    var delta = 0
    var pos = start
    while pos < end:
        var b = bytes[pos]
        if _is_ws_or_eol(b):
            pos += 1
            continue
        if b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("\\")) and pos + 1 < end and _is_eol(bytes[pos + 1]):
            pos = _consume_eol(bytes, pos + 1, end)
            continue
        if b == UInt8(ord("`")) or _is_quote(b) or _is_ident_start(b):
            var s0 = pos
            if _skip_quoted_or_backtick_safe(bytes, pos, end):
                continue
            pos += 1
            while pos < end and _is_ident_cont(bytes[pos]):
                pos += 1
            if counting and bstack.is_empty():
                if pos - s0 == 2 and _ends_with_kw_at_safe(
                    bytes, s0, pos, "if"
                ):
                    delta += 1
                elif pos - s0 == 4 and _ends_with_kw_at_safe(
                    bytes, s0, pos, "else"
                ):
                    delta -= 1
            continue
        if b == UInt8(ord("(")) or b == UInt8(ord("[")) or b == UInt8(ord("{")):
            bstack.push(b)
            pos += 1
            continue
        if b == UInt8(ord(")")) or b == UInt8(ord("]")) or b == UInt8(ord("}")):
            if not bstack.is_empty():
                _ = bstack.pop()
            pos += 1
            continue
        if not counting and bstack.is_empty() and b == UInt8(ord("=")):
            var prev_b: UInt8 = bytes[pos - 1] if pos > start else 0
            var next_b: UInt8 = bytes[pos + 1] if pos + 1 < end else 0
            if next_b == UInt8(ord("=")):
                pos += 2
                continue
            if (
                prev_b != UInt8(ord("="))
                and prev_b != UInt8(ord("!"))
                and prev_b != UInt8(ord("<"))
                and prev_b != UInt8(ord(">"))
                and prev_b != UInt8(ord(":"))
                and prev_b != UInt8(ord("+"))
                and prev_b != UInt8(ord("-"))
                and prev_b != UInt8(ord("*"))
                and prev_b != UInt8(ord("/"))
                and prev_b != UInt8(ord("%"))
                and prev_b != UInt8(ord("&"))
                and prev_b != UInt8(ord("|"))
                and prev_b != UInt8(ord("^"))
                and prev_b != UInt8(ord("@"))
            ):
                counting = True
        pos += 1
    return delta


def _is_structured_header_continuation(
    bytes: Span[UInt8, _],
    nxt_start: Int,
    nxt_end: Int,
    nxt_indent: Int,
    hdr_indent: Int,
    hdr_kind: UInt8,
    last_sig_byte: UInt8,
    has_d0_eq: Bool,
    prev_ends_arrow: Bool,
    prev_ends_where: Bool = False,
    prev_ends_raises: Bool = False,
    in_where: Bool = False,
    prev_ends_bool_op: Bool = False,
    prev_ends_eq: Bool = False,
    prev_ends_rhs_op: Bool = False,
    in_rhs_if: Bool = False,
) -> Bool:
    var p = _line_first_code_pos_safe(bytes, nxt_start, nxt_end)
    if p >= nxt_end:
        return False
    if hdr_kind == HDR_DECL_COMPTIME or hdr_kind == HDR_DECL_ALIAS:
        if has_d0_eq:
            if nxt_indent <= hdr_indent:
                return False
            if _has_top_level_assign_or_semi_safe(bytes, p, nxt_end, False):
                return False
            var starts_rhs_if_else = (
                _match_kw_at(bytes, p, nxt_end, "if")
                or (in_rhs_if and _match_kw_at(bytes, p, nxt_end, "else"))
            ) and _find_top_level_colon_safe(bytes, p, nxt_end) < 0
            if starts_rhs_if_else:
                return True
            if _is_stmt_or_decl_starter_safe(bytes, p, nxt_end):
                return False
            var starts_not_in = False
            if _match_kw_at(bytes, p, nxt_end, "not"):
                var np2 = _line_first_code_pos_safe(bytes, p + 3, nxt_end)
                starts_not_in = _match_kw_at(bytes, np2, nxt_end, "in")
            var starts_rhs_lead_op = (
                _match_kw_at(bytes, p, nxt_end, "and")
                or _match_kw_at(bytes, p, nxt_end, "or")
                or _match_kw_at(bytes, p, nxt_end, "in")
                or _match_kw_at(bytes, p, nxt_end, "is")
                or starts_not_in
                or _line_starts_with_where_cont_op_safe(bytes, p, nxt_end)
            )
            return prev_ends_eq or prev_ends_rhs_op or starts_rhs_lead_op
        if _match_kw_at(bytes, p, nxt_end, "where"):
            return True
        if (
            nxt_indent > hdr_indent
            and not _is_stmt_or_decl_starter_safe(bytes, p, nxt_end)
            and not _has_top_level_semi_safe(bytes, p, nxt_end)
        ):
            var starts_single_eq = bytes[p] == UInt8(ord("=")) and (
                p + 1 >= nxt_end or bytes[p + 1] != UInt8(ord("="))
            )
            var starts_bool_cont = _match_kw_at(
                bytes, p, nxt_end, "and"
            ) or _match_kw_at(bytes, p, nxt_end, "or")
            var starts_where_op = _line_starts_with_where_cont_op_safe(
                bytes, p, nxt_end
            )
            if (
                prev_ends_where
                or (in_where and prev_ends_bool_op)
                or (in_where and last_sig_byte == UInt8(ord(",")))
                or (
                    in_where
                    and (
                        starts_single_eq
                        or starts_bool_cont
                        or starts_where_op
                    )
                )
            ):
                return True
        return False
    if _match_kw_at(bytes, p, nxt_end, "where"):
        return True
    if nxt_indent >= hdr_indent and not _has_top_level_assign_or_semi_safe(
        bytes, p, nxt_end, False
    ):
        if _match_kw_at(bytes, p, nxt_end, "capturing"):
            return True
        if _match_kw_at(bytes, p, nxt_end, "__accesses"):
            var ap = _line_first_code_pos_safe(bytes, p + 10, nxt_end)
            if ap < nxt_end and bytes[ap] == UInt8(ord("(")):
                return True
        if _match_kw_at(bytes, p, nxt_end, "abi"):
            var ap = _line_first_code_pos_safe(bytes, p + 3, nxt_end)
            if ap < nxt_end and bytes[ap] == UInt8(ord("(")):
                return True
    if nxt_indent > hdr_indent:
        if (
            prev_ends_arrow
            and not _is_stmt_or_decl_starter_safe(bytes, p, nxt_end)
            and not _has_top_level_assign_or_semi_safe(bytes, p, nxt_end, False)
        ):
            return True
        if bytes[p] == UInt8(ord(":")):
            return (
                in_where or prev_ends_raises
            ) and _is_valid_where_colon_line_safe(bytes, p, nxt_end)
        var starts_bool_cont = _match_kw_at(
            bytes, p, nxt_end, "and"
        ) or _match_kw_at(bytes, p, nxt_end, "or")
        var starts_where_op = _line_starts_with_where_cont_op_safe(
            bytes, p, nxt_end
        )
        if (
            (
                prev_ends_where
                or (
                    prev_ends_raises
                    and not starts_bool_cont
                    and not starts_where_op
                )
                or (
                    in_where
                    and (
                        prev_ends_bool_op
                        or last_sig_byte == UInt8(ord(","))
                        or starts_bool_cont
                        or starts_where_op
                    )
                )
            )
            and not _is_stmt_or_decl_starter_safe(bytes, p, nxt_end)
            and not _has_top_level_assign_or_semi_safe(
                bytes, p, nxt_end, False
            )
        ):
            return True
        if bytes[p] == UInt8(ord("(")) and last_sig_byte == UInt8(ord("]")):
            return True
        if (
            p + 1 < nxt_end
            and bytes[p] == UInt8(ord("-"))
            and bytes[p + 1] == UInt8(ord(">"))
        ):
            return True
        if _match_kw_at(bytes, p, nxt_end, "raises"):
            return True
    return False


# ---------------------------------------------------------------------------
# Token cursor & lossless structured recursive-descent + Pratt parser
# ---------------------------------------------------------------------------


struct _SParser(Movable):
    var tokens: List[GreenHandle]
    var scratch: List[GreenHandle]
    var pos: Int
    var end_idx: Int
    var cur_offset: UInt32
    var cur_line: UInt32
    var depth: Int
    var max_depth: Int
    var too_deep_emitted: Bool
    var delim_depth: Int
    var unconsumed_eq_pos: Int

    def __init__(
        out self,
        var tokens: List[GreenHandle],
        base_offset: UInt32,
        base_line: UInt32,
        max_depth: Int,
    ):
        self.end_idx = len(tokens)
        self.tokens = tokens^
        self.scratch = List[GreenHandle](capacity=64)
        self.pos = 0
        self.cur_offset = base_offset
        self.cur_line = base_line
        self.depth = 0
        self.max_depth = max_depth
        self.too_deep_emitted = False
        self.delim_depth = 0
        self.unconsumed_eq_pos = -1

    @always_inline
    def at_end(self) -> Bool:
        return self.pos >= self.end_idx

    def peek_sig(self, arena: GreenArena, skip: Int = 0) -> Int:
        var i = self.pos
        var rem = skip
        while i < self.end_idx:
            var k = arena.child_kind(self.tokens[i])
            if not k.is_trivia():
                if rem == 0:
                    return i
                rem -= 1
            i += 1
        return self.end_idx

    def peek_sig_after(
        self, arena: GreenArena, from_idx: Int, skip: Int = 0
    ) -> Int:
        var i = from_idx
        var rem = skip
        while i < self.end_idx:
            var k = arena.child_kind(self.tokens[i])
            if not k.is_trivia():
                if rem == 0:
                    return i
                rem -= 1
            i += 1
        return self.end_idx

    def peek_sig_no_nl(self, arena: GreenArena, from_idx: Int) -> Int:
        var i = from_idx
        while i < self.end_idx:
            var k = arena.child_kind(self.tokens[i])
            if k == SyntaxKind.TOK_NEWLINE:
                return self.end_idx
            if not _is_non_nl_trivia(k):
                return i
            i += 1
        return self.end_idx

    @always_inline
    def kind_at(self, arena: GreenArena, idx: Int) -> SyntaxKind:
        if idx >= self.end_idx:
            return SyntaxKind.TOK_EOF
        return arena.child_kind(self.tokens[idx])

    @always_inline
    def peek_sig_kind(self, arena: GreenArena, skip: Int = 0) -> SyntaxKind:
        return self.kind_at(arena, self.peek_sig(arena, skip))

    def has_trivia_between(self, from_idx: Int, to_idx: Int) -> Bool:
        return to_idx > from_idx

    def has_nl_between(
        self, arena: GreenArena, from_idx: Int, to_idx: Int
    ) -> Bool:
        var i = from_idx
        while i < to_idx and i < self.end_idx:
            var k = arena.child_kind(self.tokens[i])
            if k == SyntaxKind.TOK_NEWLINE or k == SyntaxKind.TOK_CONTINUATION:
                return True
            i += 1
        return False

    def consume_one(
        mut self, arena: GreenArena, mut out: List[GreenHandle]
    ) -> GreenHandle:
        var h = self.tokens[self.pos]
        self.pos += 1
        self.cur_offset += arena.child_text_len(h)
        self.cur_line += arena.child_nl_count(h)
        out.append(h)
        return h

    def emit_trivia(mut self, arena: GreenArena, mut out: List[GreenHandle]):
        while self.pos < self.end_idx:
            var k = arena.child_kind(self.tokens[self.pos])
            if not k.is_trivia():
                break
            _ = self.consume_one(arena, out)

    def emit_trivia_until(
        mut self, arena: GreenArena, target: Int, mut out: List[GreenHandle]
    ):
        while self.pos < target and self.pos < self.end_idx:
            _ = self.consume_one(arena, out)

    def consume_sig(
        mut self, arena: GreenArena, mut out: List[GreenHandle]
    ) -> GreenHandle:
        self.emit_trivia(arena, out)
        return self.consume_one(arena, out)

    @staticmethod
    @inline(.never)
    def _intern(
        mut arena: GreenArena,
        kind: SyntaxKind,
        indent_cols: Int16,
        kids: Span[GreenHandle, _],
        extra_flags: UInt16 = 0,
    ) -> GreenHandle:
        return arena.intern_node(kind, indent_cols, kids, extra_flags)

    @always_inline
    def _mark(self) -> Int:
        return len(self.scratch)

    @always_inline
    def _push(mut self, h: GreenHandle):
        self.scratch.append(h)

    @inline(.never)
    def _consume_s(mut self, arena: GreenArena) -> GreenHandle:
        var h = self.tokens[self.pos]
        self.pos += 1
        self.cur_offset += arena.child_text_len(h)
        self.cur_line += arena.child_nl_count(h)
        self.scratch.append(h)
        return h

    @inline(.never)
    def _emit_trivia_s(mut self, arena: GreenArena):
        while self.pos < self.end_idx:
            var k = arena.child_kind(self.tokens[self.pos])
            if not k.is_trivia():
                break
            _ = self._consume_s(arena)

    @inline(.never)
    def _emit_trivia_until_s(mut self, arena: GreenArena, target: Int):
        while self.pos < target and self.pos < self.end_idx:
            _ = self._consume_s(arena)

    @inline(.never)
    def _finish(
        mut self,
        mut arena: GreenArena,
        kind: SyntaxKind,
        mark: Int,
        extra_flags: UInt16 = 0,
    ) -> GreenHandle:
        var res = arena.intern_node(
            kind, 0, self.scratch[mark:], extra_flags
        )
        self.scratch.resize(mark, GreenHandle.INVALID)
        return res

    @inline(.never)
    def _finish_close_s(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        close_k: SyntaxKind,
        err_code: StaticString,
        err_msg: StaticString,
    ) -> UInt16:
        while True:
            var u = self.peek_sig(arena, 0)
            if u >= self.end_idx or self.kind_at(arena, u) == close_k:
                break
            self._emit_trivia_until_s(arena, u)
            _ = self._consume_s(arena)
        var sig = self.peek_sig(arena, 0)
        if self.kind_at(arena, sig) == close_k:
            self._emit_trivia_until_s(arena, sig)
            _ = self._consume_s(arena)
            return 0
        self._emit_trivia_s(arena)
        self.scratch.append(self.emit_missing(arena, diags, err_code, err_msg))
        return FLAG_UNCLOSED_DELIM | FLAG_IS_MISSING | FLAG_HAS_ERROR

    @inline(.never)
    def emit_missing(
        self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        code: StaticString,
        msg: StaticString,
    ) -> GreenHandle:
        diags.append(
            SyntaxDiagnostic(
                String(code),
                String(msg),
                self.cur_offset,
                self.cur_offset,
                self.cur_line,
                0,
            )
        )
        return arena.intern_empty_token(
            SyntaxKind.MISSING, FLAG_IS_MISSING | FLAG_HAS_ERROR
        )

    @inline(.never)
    def _emit_expr_too_deep(mut self, mut diags: List[SyntaxDiagnostic]):
        if not self.too_deep_emitted:
            self.too_deep_emitted = True
            diags.append(
                SyntaxDiagnostic(
                    String(_S_EXPR_TOO_DEEP_CODE),
                    String(_S_EXPR_TOO_DEEP_MSG),
                    self.cur_offset,
                    self.cur_offset,
                    self.cur_line,
                    0,
                )
            )

    @inline(.never)
    def consume_flat_error_span(mut self, mut arena: GreenArena) -> GreenHandle:
        """Iteratively consume tokens up to the enclosing delimiter close into `ERROR_NODE`."""
        var kids = List[GreenHandle]()
        var bdepth = 0
        while self.pos < self.end_idx:
            var k = arena.child_kind(self.tokens[self.pos])
            if k.is_open_delim():
                bdepth += 1
            elif k.is_close_delim():
                if bdepth == 0:
                    break
                bdepth -= 1
            _ = self.consume_one(arena, kids)
        return Self._intern(arena, SyntaxKind.ERROR_NODE, 0, kids, FLAG_HAS_ERROR)

    def _is_expr_starter_kind(self, k: SyntaxKind) -> Bool:
        return (
            k == SyntaxKind.TOK_IDENT
            or k == SyntaxKind.TOK_BACKTICK
            or k.is_literal()
            or k == SyntaxKind.L_PAREN
            or k == SyntaxKind.L_BRACKET
            or k == SyntaxKind.L_BRACE
            or k == SyntaxKind.KW_TRUE
            or k == SyntaxKind.KW_FALSE
            or k == SyntaxKind.KW_NONE
            or k == SyntaxKind.KW_SELF_TYPE
            or k == SyntaxKind.KW_UNDERSCORE
            or k == SyntaxKind.KW_NOT
            or k == SyntaxKind.KW_AWAIT
            or k == SyntaxKind.KW_LAMBDA
            or k == SyntaxKind.KW_FN
            or k == SyntaxKind.KW_DEF
            or k == SyntaxKind.KW_REF
            or _is_intrinsic_kw(k)
        )

    def is_postfix_transfer(self, arena: GreenArena, caret_idx: Int) -> Bool:
        var ws_before = self.has_trivia_between(self.pos, caret_idx)
        var after_idx = self.peek_sig_after(arena, caret_idx + 1, 0)
        var after_k = self.kind_at(arena, after_idx)
        var ws_after = self.has_trivia_between(caret_idx + 1, after_idx)
        var nl_after = self.has_nl_between(arena, caret_idx + 1, after_idx)

        if _is_transfer_terminator(after_k):
            return True
        if after_k == SyntaxKind.DOT:
            if not ws_before and not ws_after:
                return True
            return False
        if (
            after_k == SyntaxKind.PLUS
            or after_k == SyntaxKind.MINUS
            or after_k == SyntaxKind.TILDE
        ):
            if not ws_before and (ws_after or nl_after):
                return True
            return False
        if nl_after and not ws_before:
            return True
        if self._is_expr_starter_kind(after_k):
            return False
        return not ws_before

    def has_top_level_comp_for(self, arena: GreenArena, from_idx: Int) -> Bool:
        var i = from_idx
        var bdepth = 0
        var lambda_depth = 0
        while i < self.end_idx:
            var k = arena.child_kind(self.tokens[i])
            if k.is_trivia():
                i += 1
                continue
            if k.is_open_delim():
                bdepth += 1
            elif k.is_close_delim():
                if bdepth == 0:
                    return False
                bdepth -= 1
            elif bdepth == 0:
                if k == SyntaxKind.KW_LAMBDA:
                    lambda_depth += 1
                elif k == SyntaxKind.COLON:
                    if lambda_depth > 0:
                        lambda_depth -= 1
                elif k == SyntaxKind.COMMA or k == SyntaxKind.SEMI:
                    if lambda_depth == 0:
                        return False
                elif k == SyntaxKind.KW_FOR:
                    if lambda_depth == 0:
                        return True
                elif k == SyntaxKind.KW_ASYNC:
                    if lambda_depth == 0:
                        var nxt = self.peek_sig_after(arena, i + 1, 0)
                        if self.kind_at(arena, nxt) == SyntaxKind.KW_FOR:
                            return True
            i += 1
        return False

    def has_top_level_colon_in_item(
        self, arena: GreenArena, from_idx: Int
    ) -> Bool:
        var i = from_idx
        var bdepth = 0
        var lambda_depth = 0
        while i < self.end_idx:
            var k = arena.child_kind(self.tokens[i])
            if k.is_trivia():
                i += 1
                continue
            if k.is_open_delim():
                bdepth += 1
            elif k.is_close_delim():
                if bdepth == 0:
                    return False
                bdepth -= 1
            elif bdepth == 0:
                if k == SyntaxKind.KW_LAMBDA:
                    lambda_depth += 1
                elif (
                    k == SyntaxKind.COMMA
                    or k == SyntaxKind.SEMI
                    or k == SyntaxKind.KW_FOR
                ):
                    if lambda_depth == 0:
                        return False
                elif k == SyntaxKind.COLON:
                    if lambda_depth > 0:
                        lambda_depth -= 1
                    else:
                        return True
            i += 1
        return False

    def has_top_level_comma_in_delim(
        self, arena: GreenArena, from_idx: Int
    ) -> Bool:
        var i = from_idx
        var bdepth = 0
        while i < self.end_idx:
            var k = arena.child_kind(self.tokens[i])
            if k.is_trivia():
                i += 1
                continue
            if k.is_open_delim():
                bdepth += 1
            elif k.is_close_delim():
                if bdepth == 0:
                    return False
                bdepth -= 1
            elif bdepth == 0 and k == SyntaxKind.COMMA:
                return True
            i += 1
        return False

    def is_fn_type_start(self, arena: GreenArena, idx: Int) -> Bool:
        var k = self.kind_at(arena, idx)
        if k != SyntaxKind.KW_FN and k != SyntaxKind.KW_DEF:
            return False
        var nxt = self.peek_sig_after(arena, idx + 1, 0)
        var nk = self.kind_at(arena, nxt)
        return nk == SyntaxKind.L_PAREN or nk == SyntaxKind.L_BRACKET

    # -----------------------------------------------------------------------
    # Expressions (Pratt parser)
    # -----------------------------------------------------------------------

    def parse_expr_bp(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        min_bp: Int,
    ) -> GreenHandle:
        return _p_expr_bp(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags), min_bp
        )

    def _consume_binary_rhs(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        lhs: GreenHandle,
        op_idx: Int,
        rhs_bp: Int,
    ) -> GreenHandle:
        return _p_consume_binary_rhs(
            Pointer(to=self),
            Pointer(to=arena),
            Pointer(to=diags),
            lhs,
            op_idx,
            rhs_bp,
        )

    def _parse_compare_chain(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        lhs: GreenHandle,
    ) -> GreenHandle:
        return _p_compare_chain(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags), lhs
        )

    def _parse_bool_chain(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        lhs: GreenHandle,
        op_k: SyntaxKind,
        rhs_bp: Int,
    ) -> GreenHandle:
        return _p_bool_chain(
            Pointer(to=self),
            Pointer(to=arena),
            Pointer(to=diags),
            lhs,
            op_k,
            rhs_bp,
        )

    def _parse_prefix(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_prefix(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_mlir_expr(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_mlir_expr(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_ref_type_expr(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_ref_type_expr(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_lambda(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_lambda(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_fn_type_expr(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_fn_type_expr(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _finish_close_delim(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        close_k: SyntaxKind,
        err_code: StaticString,
        err_msg: StaticString,
        mut kids: List[GreenHandle],
    ) -> UInt16:
        var sig = self.peek_sig(arena, 0)
        if self.kind_at(arena, sig) == close_k:
            self.emit_trivia_until(arena, sig, kids)
            _ = self.consume_one(arena, kids)
            return 0
        # Consume trailing trivia before inserting synthetic MISSING close delim.
        self.emit_trivia(arena, kids)
        kids.append(self.emit_missing(arena, diags, err_code, err_msg))
        return FLAG_UNCLOSED_DELIM | FLAG_IS_MISSING | FLAG_HAS_ERROR

    @inline(.never)
    def _parse_paren_or_tuple_or_gen(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_paren(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _consume_unexpected_in_delim(
        mut self,
        arena: GreenArena,
        close_k: SyntaxKind,
        mut kids: List[GreenHandle],
    ):
        while True:
            var sig = self.peek_sig(arena, 0)
            if sig >= self.end_idx:
                break
            var sk = self.kind_at(arena, sig)
            if sk == close_k:
                break
            self.emit_trivia_until(arena, sig, kids)
            _ = self.consume_one(arena, kids)

    def _parse_list_or_comp(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_list_or_comp(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_dict_item(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_dict_item(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_brace_or_comp(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_brace_or_comp(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_arg_list(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_arg_list(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_subscript_item(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_subscript_item(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_subscript_list(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_subscript_list(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    # -----------------------------------------------------------------------
    # Declaration headers: params, conformances, return, raises, where, effects, imports
    # -----------------------------------------------------------------------

    def _parse_param_item(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_param_item(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_param_list(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_param_list(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_trait_composition(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_trait_composition(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_where_clause(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_where_clause(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_conformance_list(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_conformance_list(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_return_clause(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_return_clause(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_effect_clause(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_effect_clause(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_import_header(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        mut kids: List[GreenHandle],
    ):
        """Parse `import` / `from ... import ...` preserving `item_tree` direct tokens."""
        var sig = self.peek_sig(arena, 0)
        if sig >= self.end_idx:
            return
        self.emit_trivia_until(arena, sig, kids)
        var kw_k = self.kind_at(arena, sig)
        _ = self.consume_one(arena, kids)

        if kw_k == SyntaxKind.KW_FROM:
            # Keep leading DOTs and module path tokens direct children of HEADER
            # so `item_tree.mojo` and `ImportStmt.is_relative()` match PARSE_FULL.
            while True:
                sig = self.peek_sig(arena, 0)
                if sig >= self.end_idx:
                    return
                var sk = self.kind_at(arena, sig)
                if sk == SyntaxKind.KW_IMPORT:
                    self.emit_trivia_until(arena, sig, kids)
                    _ = self.consume_one(arena, kids)
                    break
                if sk == SyntaxKind.SEMI:
                    break
                self.emit_trivia_until(arena, sig, kids)
                _ = self.consume_one(arena, kids)

            # Parse imported bindings list into `IMPORT_CLAUSE`
            sig = self.peek_sig(arena, 0)
            if sig < self.end_idx and self.kind_at(arena, sig) != SyntaxKind.SEMI:
                self.emit_trivia_until(arena, sig, kids)
                kids.append(self._parse_import_clause(arena, diags))
        else:
            # Plain `import a.b [as c], d.e`: keep first path tokens direct in HEADER
            # for `item_tree.mojo` compatibility.
            while True:
                sig = self.peek_sig(arena, 0)
                if sig >= self.end_idx or self.kind_at(arena, sig) == SyntaxKind.SEMI:
                    break
                self.emit_trivia_until(arena, sig, kids)
                _ = self.consume_one(arena, kids)

        # Optional semicolon-separated trailing statements on same line
        self._consume_trailing_semi_stmts(arena, diags, kids)

    def _parse_import_clause(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        var kids = List[GreenHandle]()
        var sig = self.peek_sig(arena, 0)
        var has_paren = self.kind_at(arena, sig) == SyntaxKind.L_PAREN
        if has_paren:
            self.delim_depth += 1
            _ = self.consume_one(arena, kids)

        while True:
            sig = self.peek_sig(arena, 0)
            if sig >= self.end_idx:
                break
            var sk = self.kind_at(arena, sig)
            if has_paren and sk == SyntaxKind.R_PAREN:
                break
            if not has_paren and sk == SyntaxKind.SEMI:
                break
            if sk == SyntaxKind.COMMA:
                self.emit_trivia_until(arena, sig, kids)
                _ = self.consume_one(arena, kids)
                continue
            self.emit_trivia_until(arena, sig, kids)
            var ikids = List[GreenHandle]()
            if sk == SyntaxKind.STAR:
                _ = self.consume_one(arena, ikids)
            else:
                _ = self.consume_one(arena, ikids)
                while True:
                    var ds = self.peek_sig(arena, 0)
                    if self.kind_at(arena, ds) != SyntaxKind.DOT:
                        break
                    self.emit_trivia_until(arena, ds, ikids)
                    _ = self.consume_one(arena, ikids)
                    var ns = self.peek_sig(arena, 0)
                    if self.kind_at(arena, ns).is_ident_like():
                        self.emit_trivia_until(arena, ns, ikids)
                        _ = self.consume_one(arena, ikids)
                var as_sig = self.peek_sig(arena, 0)
                if self.kind_at(arena, as_sig) == SyntaxKind.KW_AS:
                    self.emit_trivia_until(arena, as_sig, ikids)
                    _ = self.consume_one(arena, ikids)
                    var nm = self.peek_sig(arena, 0)
                    if nm < self.end_idx and self.kind_at(arena, nm).is_ident_like():
                        self.emit_trivia_until(arena, nm, ikids)
                        _ = self.consume_one(arena, ikids)
                    else:
                        ikids.append(
                            self.emit_missing(
                                arena,
                                diags,
                                "E-PARSE-EXPECTED-IDENT",
                                "expected alias name after 'as'",
                            )
                        )
            kids.append(Self._intern(arena, SyntaxKind.IMPORT_ITEM, 0, ikids))

        var fl: UInt16 = 0
        if has_paren:
            self._consume_unexpected_in_delim(arena, SyntaxKind.R_PAREN, kids)
            fl = self._finish_close_delim(
                arena,
                diags,
                SyntaxKind.R_PAREN,
                "E-PARSE-UNCLOSED-DELIM",
                "unclosed '(' in import statement",
                kids,
            )
            self.delim_depth -= 1
        return Self._intern(arena, SyntaxKind.IMPORT_CLAUSE, 0, kids, fl)

    def _parse_decl_header_body(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        hdr_kind: UInt8,
        has_colon_or_inline: Bool,
        suppress_missing_colon: Bool,
        mut kids: List[GreenHandle],
    ):
        var sig = self.peek_sig(arena, 0)
        if sig >= self.end_idx:
            return
        self.emit_trivia_until(arena, sig, kids)

        # Optional `async` / `__async`
        if self.kind_at(arena, sig) == SyntaxKind.KW_ASYNC:
            _ = self.consume_one(arena, kids)
            sig = self.peek_sig(arena, 0)
            if sig >= self.end_idx:
                return
            self.emit_trivia_until(arena, sig, kids)

        # Decl keyword (`def`, `fn`, `struct`, `trait`, `enum`, `union`, `__extension`)
        _ = self.consume_one(arena, kids)

        # Decl name (keep direct child of HEADER for `ast_views` and `item_tree`)
        sig = self.peek_sig(arena, 0)
        var sk = self.kind_at(arena, sig)
        if sk.is_ident_like() or sk == SyntaxKind.KW_SELF_TYPE:
            self.emit_trivia_until(arena, sig, kids)
            _ = self.consume_one(arena, kids)
            # Extension dotted target `Foo.Bar`
            if hdr_kind == HDR_DECL_EXTENSION:
                while True:
                    var ds = self.peek_sig(arena, 0)
                    if self.kind_at(arena, ds) != SyntaxKind.DOT:
                        break
                    self.emit_trivia_until(arena, ds, kids)
                    _ = self.consume_one(arena, kids)
                    var ns = self.peek_sig(arena, 0)
                    if self.kind_at(arena, ns).is_ident_like():
                        self.emit_trivia_until(arena, ns, kids)
                        _ = self.consume_one(arena, kids)

        var lists_seen = 0
        var is_type_decl = _is_type_decl_hdr(hdr_kind)
        while True:
            sig = self.peek_sig(arena, 0)
            if sig >= self.end_idx:
                break
            sk = self.kind_at(arena, sig)
            if sk == SyntaxKind.COLON:
                self.emit_trivia_until(arena, sig, kids)
                _ = self.consume_one(arena, kids)
                self._parse_optional_inline_suite(arena, diags, kids)
                return
            if sk == SyntaxKind.L_BRACKET and lists_seen < 3:
                self.emit_trivia_until(arena, sig, kids)
                kids.append(self._parse_param_list(arena, diags))
                lists_seen += 1
                continue
            if sk == SyntaxKind.L_PAREN and lists_seen < 3:
                self.emit_trivia_until(arena, sig, kids)
                if is_type_decl:
                    kids.append(self._parse_conformance_list(arena, diags))
                else:
                    kids.append(self._parse_param_list(arena, diags))
                lists_seen += 1
                continue
            if sk == SyntaxKind.KW_RAISES:
                self.emit_trivia_until(arena, sig, kids)
                _ = self.consume_one(arena, kids)
                var rs = self.peek_sig(arena, 0)
                var rk = self.kind_at(arena, rs)
                if (
                    rs < self.end_idx
                    and rk != SyntaxKind.ARROW
                    and rk != SyntaxKind.KW_WHERE
                    and rk != SyntaxKind.COLON
                    and not _is_effect_kw_ident(arena, self.tokens[rs])
                ):
                    self.emit_trivia_until(arena, rs, kids)
                    var rkids = List[GreenHandle]()
                    rkids.append(self.parse_expr_bp(arena, diags, _BP_MIN))
                    kids.append(
                        Self._intern(arena, SyntaxKind.RAISES_CLAUSE, 0, rkids)
                    )
                continue
            if sk == SyntaxKind.ARROW:
                self.emit_trivia_until(arena, sig, kids)
                kids.append(self._parse_return_clause(arena, diags))
                continue
            if sk == SyntaxKind.KW_WHERE:
                self.emit_trivia_until(arena, sig, kids)
                _ = self.consume_one(arena, kids)
                var ws = self.peek_sig(arena, 0)
                if ws < self.end_idx and self.kind_at(arena, ws) != SyntaxKind.COLON:
                    self.emit_trivia_until(arena, ws, kids)
                    kids.append(self._parse_where_clause(arena, diags))
                continue
            if _is_effect_kw_ident(arena, self.tokens[sig]):
                self.emit_trivia_until(arena, sig, kids)
                kids.append(self._parse_effect_clause(arena, diags))
                continue
            # Recovery: preserve any unexpected tokens before `:` verbatim.
            self.emit_trivia_until(arena, sig, kids)
            if (
                sk == SyntaxKind.EQUAL
                and hdr_kind != HDR_DECL_COMPTIME
                and hdr_kind != HDR_DECL_ALIAS
            ):
                var eq_start = self.cur_offset
                var dup_diag = (
                    len(diags) > 0
                    and diags[len(diags) - 1].start_byte == eq_start
                )
                if not dup_diag:
                    var eq_end = eq_start + arena.child_text_len(
                        self.tokens[sig]
                    )
                    diags.append(
                        SyntaxDiagnostic(
                            "E-PARSE-UNEXPECTED-TOKEN",
                            "unexpected '=' in declaration header",
                            eq_start,
                            eq_end,
                            self.cur_line,
                            0,
                        )
                    )
            _ = self.consume_one(arena, kids)

        if not has_colon_or_inline and not suppress_missing_colon:
            self.emit_trivia(arena, kids)
            kids.append(
                self.emit_missing(
                    arena,
                    diags,
                    "E-PARSE-EXPECTED-COLON",
                    "expected ':' at end of header",
                )
            )

    def _parse_var_like_header(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        mut kids: List[GreenHandle],
        consume_trailing_semis: Bool = True,
    ):
        """Parse `var` / `comptime` / `alias` keeping `name`, `:`, `=` direct in HEADER."""
        var sig = self.peek_sig(arena, 0)
        if sig >= self.end_idx:
            return
        self.emit_trivia_until(arena, sig, kids)
        _ = self.consume_one(arena, kids)

        # Target name(s) (keep single ident direct in HEADER for `VarDef`/`ComptimeDef`/`AliasDef`)
        sig = self.peek_sig(arena, 0)
        var sk = self.kind_at(arena, sig)
        if sig < self.end_idx and sk != SyntaxKind.COLON and sk != SyntaxKind.EQUAL and sk != SyntaxKind.SEMI:
            self.emit_trivia_until(arena, sig, kids)
            if sk.is_ident_like():
                _ = self.consume_one(arena, kids)
                # Handle tuple/comma binding targets (`var a, b = 1, 2`)
                while True:
                    var cs = self.peek_sig(arena, 0)
                    if self.kind_at(arena, cs) != SyntaxKind.COMMA:
                        break
                    self.emit_trivia_until(arena, cs, kids)
                    _ = self.consume_one(arena, kids)
                    var ns = self.peek_sig(arena, 0)
                    if ns < self.end_idx and self.kind_at(arena, ns) != SyntaxKind.EQUAL and self.kind_at(arena, ns) != SyntaxKind.COLON and self.kind_at(arena, ns) != SyntaxKind.SEMI:
                        self.emit_trivia_until(arena, ns, kids)
                        kids.append(self.parse_expr_bp(arena, diags, _BP_MIN))
            else:
                kids.append(self.parse_expr_bp(arena, diags, _BP_MIN))

        # Optional `[params]` on parameterized `comptime Foo[T: Copyable] = ...`
        sig = self.peek_sig(arena, 0)
        if self.kind_at(arena, sig) == SyntaxKind.L_BRACKET:
            self.emit_trivia_until(arena, sig, kids)
            kids.append(self._parse_param_list(arena, diags))

        # Optional `where` clause before `=`
        sig = self.peek_sig(arena, 0)
        if self.kind_at(arena, sig) == SyntaxKind.KW_WHERE:
            self.emit_trivia_until(arena, sig, kids)
            _ = self.consume_one(arena, kids)
            var ws = self.peek_sig(arena, 0)
            if ws < self.end_idx and self.kind_at(arena, ws) != SyntaxKind.EQUAL and self.kind_at(arena, ws) != SyntaxKind.SEMI:
                self.emit_trivia_until(arena, ws, kids)
                kids.append(self._parse_where_clause(arena, diags))

        # Optional `: Type` (keep `COLON` direct in HEADER!)
        sig = self.peek_sig(arena, 0)
        if self.kind_at(arena, sig) == SyntaxKind.COLON:
            self.emit_trivia_until(arena, sig, kids)
            _ = self.consume_one(arena, kids)
            var ts = self.peek_sig(arena, 0)
            if ts < self.end_idx and self.kind_at(arena, ts) != SyntaxKind.EQUAL and self.kind_at(arena, ts) != SyntaxKind.SEMI:
                self.emit_trivia_until(arena, ts, kids)
                kids.append(self.parse_expr_bp(arena, diags, _BP_MIN))
            else:
                kids.append(
                    self.emit_missing(
                        arena,
                        diags,
                        "E-PARSE-EXPECTED-TYPE",
                        "expected type after ':'",
                    )
                )

        # Optional `= value` (keep `EQUAL` direct in HEADER!)
        sig = self.peek_sig(arena, 0)
        if self.kind_at(arena, sig) == SyntaxKind.EQUAL:
            self.emit_trivia_until(arena, sig, kids)
            _ = self.consume_one(arena, kids)
            var vs = self.peek_sig(arena, 0)
            if vs < self.end_idx and self.kind_at(arena, vs) != SyntaxKind.SEMI:
                self.emit_trivia_until(arena, vs, kids)
                kids.append(self._parse_expr_or_tuple(arena, diags))
            else:
                kids.append(
                    self.emit_missing(
                        arena,
                        diags,
                        "E-PARSE-EXPECTED-EXPR",
                        "expected initializer after '='",
                    )
                )

        if consume_trailing_semis:
            self._consume_trailing_semi_stmts(arena, diags, kids)

    def _consume_trailing_semi_stmts(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        mut kids: List[GreenHandle],
    ):
        while True:
            var sig = self.peek_sig(arena, 0)
            if sig >= self.end_idx:
                break
            if self.kind_at(arena, sig) == SyntaxKind.SEMI:
                self.emit_trivia_until(arena, sig, kids)
                _ = self.consume_one(arena, kids)
                var ns = self.peek_sig(arena, 0)
                if ns < self.end_idx and self.kind_at(arena, ns) != SyntaxKind.SEMI:
                    self.emit_trivia_until(arena, ns, kids)
                    kids.append(self._parse_simple_stmt(arena, diags))
                continue
            self.emit_trivia_until(arena, sig, kids)
            _ = self.consume_one(arena, kids)

    # -----------------------------------------------------------------------
    # Compound headers & patterns
    # -----------------------------------------------------------------------

    def _parse_pattern(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_pattern(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_pattern_or(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_pattern_or(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_pattern_atom(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_pattern_atom(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_pattern_group(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        return _p_pattern_group(
            Pointer(to=self), Pointer(to=arena), Pointer(to=diags)
        )

    def _parse_cond_item(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        var sig = self.peek_sig(arena, 0)
        if self.kind_at(arena, sig) == SyntaxKind.KW_CASE:
            var ckids = List[GreenHandle]()
            _ = self.consume_one(arena, ckids)
            var ps = self.peek_sig(arena, 0)
            if ps < self.end_idx and self.kind_at(arena, ps) != SyntaxKind.EQUAL and self.kind_at(arena, ps) != SyntaxKind.COLON:
                self.emit_trivia_until(arena, ps, ckids)
                var pkids = List[GreenHandle]()
                pkids.append(self._parse_pattern(arena, diags))
                ckids.append(
                    Self._intern(arena, SyntaxKind.CASE_PATTERN, 0, pkids)
                )
            var eq = self.peek_sig(arena, 0)
            if self.kind_at(arena, eq) == SyntaxKind.EQUAL:
                self.emit_trivia_until(arena, eq, ckids)
                _ = self.consume_one(arena, ckids)
                var es = self.peek_sig(arena, 0)
                if es < self.end_idx and self.kind_at(arena, es) != SyntaxKind.SEMI and self.kind_at(arena, es) != SyntaxKind.COLON and self.kind_at(arena, es) != SyntaxKind.KW_ELSE:
                    self.emit_trivia_until(arena, es, ckids)
                    ckids.append(self.parse_expr_bp(arena, diags, _BP_MIN))
                else:
                    ckids.append(
                        self.emit_missing(
                            arena,
                            diags,
                            "E-PARSE-EXPECTED-EXPR",
                            "expected expression after '=' in case condition",
                        )
                    )
            self.unconsumed_eq_pos = -1
            return Self._intern(arena, SyntaxKind.CASE_BINDING, 0, ckids)
        var res = self.parse_expr_bp(arena, diags, _BP_MIN)
        self.unconsumed_eq_pos = -1
        return res

    def _parse_cond_chain(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        stop_on_else: Bool,
    ) -> GreenHandle:
        var first = self._parse_cond_item(arena, diags)
        var sig = self.peek_sig(arena, 0)
        if self.kind_at(arena, sig) != SyntaxKind.SEMI:
            return first
        var kids = List[GreenHandle]()
        kids.append(first)
        while True:
            sig = self.peek_sig(arena, 0)
            if self.kind_at(arena, sig) != SyntaxKind.SEMI:
                break
            self.emit_trivia_until(arena, sig, kids)
            _ = self.consume_one(arena, kids)
            var ns = self.peek_sig(arena, 0)
            var nk = self.kind_at(arena, ns)
            if (
                ns >= self.end_idx
                or nk == SyntaxKind.COLON
                or (stop_on_else and nk == SyntaxKind.KW_ELSE)
            ):
                break
            self.emit_trivia_until(arena, ns, kids)
            kids.append(self._parse_cond_item(arena, diags))
        return Self._intern(arena, SyntaxKind.COND_CHAIN, 0, kids)

    def _parse_optional_inline_suite(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        mut out: List[GreenHandle],
    ):
        var sig = self.peek_sig(arena, 0)
        if sig >= self.end_idx:
            return
        self.emit_trivia_until(arena, sig, out)
        var skids = List[GreenHandle]()
        skids.append(self._parse_simple_stmt_list(arena, diags))
        out.append(Self._intern(arena, SyntaxKind.INLINE_SUITE, 0, skids))

    def _parse_compound_header(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        parent_hdr_kind: UInt8,
        has_colon_or_inline: Bool,
        mut out: List[GreenHandle],
    ):
        var sig = self.peek_sig(arena, 0)
        if sig >= self.end_idx:
            return
        self.emit_trivia_until(arena, sig, out)
        var sk = self.kind_at(arena, sig)

        # Enum / union variant `case Name[(payload)]`: keep `KW_CASE` and `Name`/`CALL_EXPR`
        # direct children of `HEADER` so `item_tree.mojo` and `EnumDef.variants()` match!
        if sk == SyntaxKind.KW_CASE and (
            parent_hdr_kind == HDR_DECL_ENUM
            or parent_hdr_kind == HDR_DECL_UNION
        ):
            _ = self.consume_one(arena, out)
            var vs = self.peek_sig(arena, 0)
            if vs < self.end_idx and self.kind_at(arena, vs) != SyntaxKind.COLON:
                self.emit_trivia_until(arena, vs, out)
                out.append(self.parse_expr_bp(arena, diags, _BP_MIN))
            var cs = self.peek_sig(arena, 0)
            if self.kind_at(arena, cs) == SyntaxKind.COLON:
                self.emit_trivia_until(arena, cs, out)
                _ = self.consume_one(arena, out)
                self._parse_optional_inline_suite(arena, diags, out)
            return

        var ckids = List[GreenHandle]()
        var clause_kind = SyntaxKind.IF_STMT

        if sk == SyntaxKind.KW_COMPTIME:
            _ = self.consume_one(arena, ckids)
            var nxt = self.peek_sig(arena, 0)
            var nk = self.kind_at(arena, nxt)
            if nk == SyntaxKind.KW_IF:
                clause_kind = SyntaxKind.COMPTIME_IF_STMT
                self.emit_trivia_until(arena, nxt, ckids)
                _ = self.consume_one(arena, ckids)
                var cs = self.peek_sig(arena, 0)
                if cs < self.end_idx and self.kind_at(arena, cs) != SyntaxKind.COLON:
                    self.emit_trivia_until(arena, cs, ckids)
                    ckids.append(self._parse_cond_chain(arena, diags, False))
            elif nk == SyntaxKind.KW_FOR:
                clause_kind = SyntaxKind.COMPTIME_FOR_STMT
                self.emit_trivia_until(arena, nxt, ckids)
                self._parse_for_body(arena, diags, ckids)
            elif nk == SyntaxKind.KW_GUARD:
                clause_kind = SyntaxKind.GUARD_STMT
                self.emit_trivia_until(arena, nxt, ckids)
                self._parse_guard_body(arena, diags, ckids)
        elif sk == SyntaxKind.KW_ASYNC:
            _ = self.consume_one(arena, ckids)
            var nxt = self.peek_sig(arena, 0)
            var nk = self.kind_at(arena, nxt)
            if nk == SyntaxKind.KW_FOR:
                clause_kind = SyntaxKind.FOR_STMT
                self.emit_trivia_until(arena, nxt, ckids)
                self._parse_for_body(arena, diags, ckids)
            elif nk == SyntaxKind.KW_WITH:
                clause_kind = SyntaxKind.WITH_STMT
                self.emit_trivia_until(arena, nxt, ckids)
                self._parse_with_body(arena, diags, ckids)
        elif sk == SyntaxKind.KW_IF or sk == SyntaxKind.KW_ELIF:
            clause_kind = (
                SyntaxKind.IF_STMT
                if sk == SyntaxKind.KW_IF
                else SyntaxKind.ELIF_STMT
            )
            _ = self.consume_one(arena, ckids)
            var cs = self.peek_sig(arena, 0)
            if cs < self.end_idx and self.kind_at(arena, cs) != SyntaxKind.COLON:
                self.emit_trivia_until(arena, cs, ckids)
                ckids.append(self._parse_cond_chain(arena, diags, False))
        elif sk == SyntaxKind.KW_ELSE:
            clause_kind = SyntaxKind.ELSE_STMT
            _ = self.consume_one(arena, ckids)
        elif sk == SyntaxKind.KW_WHILE:
            clause_kind = SyntaxKind.WHILE_STMT
            _ = self.consume_one(arena, ckids)
            var cs = self.peek_sig(arena, 0)
            if cs < self.end_idx and self.kind_at(arena, cs) != SyntaxKind.COLON:
                self.emit_trivia_until(arena, cs, ckids)
                ckids.append(self._parse_cond_chain(arena, diags, False))
        elif sk == SyntaxKind.KW_FOR:
            clause_kind = SyntaxKind.FOR_STMT
            self._parse_for_body(arena, diags, ckids)
        elif sk == SyntaxKind.KW_WITH:
            clause_kind = SyntaxKind.WITH_STMT
            self._parse_with_body(arena, diags, ckids)
        elif sk == SyntaxKind.KW_TRY:
            clause_kind = SyntaxKind.TRY_STMT
            _ = self.consume_one(arena, ckids)
        elif sk == SyntaxKind.KW_EXCEPT:
            clause_kind = SyntaxKind.EXCEPT_STMT
            _ = self.consume_one(arena, ckids)
            var es = self.peek_sig(arena, 0)
            if es < self.end_idx and self.kind_at(arena, es) != SyntaxKind.COLON:
                self.emit_trivia_until(arena, es, ckids)
                if self.kind_at(arena, es) != SyntaxKind.KW_AS:
                    ckids.append(self.parse_expr_bp(arena, diags, _BP_MIN))
                var as_sig = self.peek_sig(arena, 0)
                if self.kind_at(arena, as_sig) == SyntaxKind.KW_AS:
                    self.emit_trivia_until(arena, as_sig, ckids)
                    _ = self.consume_one(arena, ckids)
                    var nm = self.peek_sig(arena, 0)
                    if nm < self.end_idx and self.kind_at(arena, nm) != SyntaxKind.COLON:
                        self.emit_trivia_until(arena, nm, ckids)
                        _ = self.consume_one(arena, ckids)
        elif sk == SyntaxKind.KW_FINALLY:
            clause_kind = SyntaxKind.FINALLY_STMT
            _ = self.consume_one(arena, ckids)
        elif sk == SyntaxKind.KW_MATCH or sk == SyntaxKind.KW___MATCH:
            clause_kind = SyntaxKind.MATCH_STMT
            _ = self.consume_one(arena, ckids)
            var ms = self.peek_sig(arena, 0)
            if ms < self.end_idx and self.kind_at(arena, ms) != SyntaxKind.COLON:
                self.emit_trivia_until(arena, ms, ckids)
                ckids.append(self._parse_expr_or_tuple(arena, diags))
        elif sk == SyntaxKind.KW_CASE:
            clause_kind = SyntaxKind.CASE_STMT
            _ = self.consume_one(arena, ckids)
            var ps = self.peek_sig(arena, 0)
            if ps < self.end_idx and self.kind_at(arena, ps) != SyntaxKind.COLON:
                self.emit_trivia_until(arena, ps, ckids)
                var pkids = List[GreenHandle]()
                pkids.append(self._parse_pattern(arena, diags))
                ckids.append(
                    Self._intern(arena, SyntaxKind.CASE_PATTERN, 0, pkids)
                )
            var gs = self.peek_sig(arena, 0)
            if self.kind_at(arena, gs) == SyntaxKind.KW_IF:
                self.emit_trivia_until(arena, gs, ckids)
                _ = self.consume_one(arena, ckids)
                var ge = self.peek_sig(arena, 0)
                if ge < self.end_idx and self.kind_at(arena, ge) != SyntaxKind.COLON:
                    self.emit_trivia_until(arena, ge, ckids)
                    ckids.append(self.parse_expr_bp(arena, diags, _BP_MIN))
        elif sk == SyntaxKind.KW_GUARD:
            clause_kind = SyntaxKind.GUARD_STMT
            self._parse_guard_body(arena, diags, ckids)
        elif sk == SyntaxKind.KW_MLIR_REGION:
            clause_kind = SyntaxKind.MLIR_REGION_STMT
            _ = self.consume_one(arena, ckids)
            while True:
                var rs = self.peek_sig(arena, 0)
                if rs >= self.end_idx or self.kind_at(arena, rs) == SyntaxKind.COLON:
                    break
                self.emit_trivia_until(arena, rs, ckids)
                _ = self.consume_one(arena, ckids)

        # Preserve any unexpected tokens before `:` verbatim.
        while True:
            var ts = self.peek_sig(arena, 0)
            if ts >= self.end_idx or self.kind_at(arena, ts) == SyntaxKind.COLON:
                break
            self.emit_trivia_until(arena, ts, ckids)
            _ = self.consume_one(arena, ckids)

        var col_sig = self.peek_sig(arena, 0)
        if self.kind_at(arena, col_sig) == SyntaxKind.COLON:
            self.emit_trivia_until(arena, col_sig, ckids)
            _ = self.consume_one(arena, ckids)
            out.append(Self._intern(arena, clause_kind, 0, ckids))
            self._parse_optional_inline_suite(arena, diags, out)
        else:
            if not has_colon_or_inline:
                self.emit_trivia(arena, ckids)
                ckids.append(
                    self.emit_missing(
                        arena,
                        diags,
                        "E-PARSE-EXPECTED-COLON",
                        "expected ':' at end of header",
                    )
                )
            out.append(Self._intern(arena, clause_kind, 0, ckids))

    def _parse_for_body(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        mut ckids: List[GreenHandle],
    ):
        _ = self.consume_one(arena, ckids)
        while True:
            var ts = self.peek_sig(arena, 0)
            var tk = self.kind_at(arena, ts)
            if (
                ts >= self.end_idx
                or tk == SyntaxKind.KW_IN
                or tk == SyntaxKind.COLON
            ):
                break
            if tk == SyntaxKind.COMMA:
                self.emit_trivia_until(arena, ts, ckids)
                _ = self.consume_one(arena, ckids)
                continue
            self.emit_trivia_until(arena, ts, ckids)
            var before = self.pos
            ckids.append(self.parse_expr_bp(arena, diags, _BP_BITOR))
            if self.pos < self.end_idx and (
                self.pos == before or self.pos == self.unconsumed_eq_pos
            ):
                self.unconsumed_eq_pos = -1
                _ = self.consume_one(arena, ckids)
        var in_sig = self.peek_sig(arena, 0)
        if self.kind_at(arena, in_sig) == SyntaxKind.KW_IN:
            self.emit_trivia_until(arena, in_sig, ckids)
            _ = self.consume_one(arena, ckids)
            var isig = self.peek_sig(arena, 0)
            if isig < self.end_idx and self.kind_at(arena, isig) != SyntaxKind.COLON:
                self.emit_trivia_until(arena, isig, ckids)
                ckids.append(self._parse_expr_or_tuple(arena, diags))

    def _parse_with_body(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        mut ckids: List[GreenHandle],
    ):
        _ = self.consume_one(arena, ckids)
        while True:
            var ws = self.peek_sig(arena, 0)
            if ws >= self.end_idx or self.kind_at(arena, ws) == SyntaxKind.COLON:
                break
            if self.kind_at(arena, ws) == SyntaxKind.COMMA:
                self.emit_trivia_until(arena, ws, ckids)
                _ = self.consume_one(arena, ckids)
                continue
            self.emit_trivia_until(arena, ws, ckids)
            var before = self.pos
            var ikids = List[GreenHandle]()
            ikids.append(self.parse_expr_bp(arena, diags, _BP_MIN))
            var as_sig = self.peek_sig(arena, 0)
            if self.kind_at(arena, as_sig) == SyntaxKind.KW_AS:
                self.emit_trivia_until(arena, as_sig, ikids)
                _ = self.consume_one(arena, ikids)
                var ts = self.peek_sig(arena, 0)
                if ts < self.end_idx and self.kind_at(arena, ts) != SyntaxKind.COMMA and self.kind_at(arena, ts) != SyntaxKind.COLON:
                    self.emit_trivia_until(arena, ts, ikids)
                    ikids.append(self.parse_expr_bp(arena, diags, _BP_MIN))
            ckids.append(Self._intern(arena, SyntaxKind.WITH_ITEM, 0, ikids))
            if self.pos < self.end_idx and (
                self.pos == before or self.pos == self.unconsumed_eq_pos
            ):
                self.unconsumed_eq_pos = -1
                _ = self.consume_one(arena, ckids)

    def _parse_guard_body(
        mut self,
        mut arena: GreenArena,
        mut diags: List[SyntaxDiagnostic],
        mut ckids: List[GreenHandle],
    ):
        _ = self.consume_one(arena, ckids)
        var cs = self.peek_sig(arena, 0)
        if cs < self.end_idx and self.kind_at(arena, cs) != SyntaxKind.KW_ELSE and self.kind_at(arena, cs) != SyntaxKind.COLON:
            self.emit_trivia_until(arena, cs, ckids)
            ckids.append(self._parse_cond_chain(arena, diags, True))
        var es = self.peek_sig(arena, 0)
        if self.kind_at(arena, es) == SyntaxKind.KW_ELSE:
            self.emit_trivia_until(arena, es, ckids)
            _ = self.consume_one(arena, ckids)

    # -----------------------------------------------------------------------
    # Simple statements
    # -----------------------------------------------------------------------

    def _parse_expr_or_tuple(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        var first = self.parse_expr_bp(arena, diags, _BP_MIN)
        var sig = self.peek_sig(arena, 0)
        if self.kind_at(arena, sig) != SyntaxKind.COMMA:
            return first
        var kids = List[GreenHandle]()
        kids.append(first)
        while True:
            sig = self.peek_sig(arena, 0)
            if self.kind_at(arena, sig) != SyntaxKind.COMMA:
                break
            self.emit_trivia_until(arena, sig, kids)
            _ = self.consume_one(arena, kids)
            var ns = self.peek_sig(arena, 0)
            if ns >= self.end_idx or _is_expr_or_tuple_stop(
                self.kind_at(arena, ns)
            ):
                break
            self.emit_trivia_until(arena, ns, kids)
            kids.append(self.parse_expr_bp(arena, diags, _BP_MIN))
        return Self._intern(arena, SyntaxKind.TUPLE_EXPR, 0, kids)

    def _parse_simple_stmt(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        var sig = self.peek_sig(arena, 0)
        if sig >= self.end_idx:
            return self.emit_missing(
                arena, diags, "E-PARSE-EXPECTED-STMT", "expected statement"
            )
        var sk = self.kind_at(arena, sig)

        if sk == SyntaxKind.KW_PASS:
            var kids = List[GreenHandle]()
            _ = self.consume_one(arena, kids)
            return Self._intern(arena, SyntaxKind.PASS_STMT, 0, kids)
        if sk == SyntaxKind.KW_BREAK:
            var kids = List[GreenHandle]()
            _ = self.consume_one(arena, kids)
            return Self._intern(arena, SyntaxKind.BREAK_STMT, 0, kids)
        if sk == SyntaxKind.KW_CONTINUE:
            var kids = List[GreenHandle]()
            _ = self.consume_one(arena, kids)
            return Self._intern(arena, SyntaxKind.CONTINUE_STMT, 0, kids)
        if sk == SyntaxKind.KW_RETURN:
            var kids = List[GreenHandle]()
            _ = self.consume_one(arena, kids)
            var ns = self.peek_sig(arena, 0)
            if ns < self.end_idx and self.kind_at(arena, ns) != SyntaxKind.SEMI:
                self.emit_trivia_until(arena, ns, kids)
                kids.append(self._parse_expr_or_tuple(arena, diags))
            return Self._intern(arena, SyntaxKind.RETURN_STMT, 0, kids)
        if sk == SyntaxKind.KW_YIELD:
            var kids = List[GreenHandle]()
            _ = self.consume_one(arena, kids)
            var ns = self.peek_sig(arena, 0)
            if ns < self.end_idx and self.kind_at(arena, ns) != SyntaxKind.SEMI:
                self.emit_trivia_until(arena, ns, kids)
                kids.append(self._parse_expr_or_tuple(arena, diags))
            return Self._intern(arena, SyntaxKind.YIELD_STMT, 0, kids)
        if sk == SyntaxKind.KW_RAISE:
            var kids = List[GreenHandle]()
            _ = self.consume_one(arena, kids)
            var ns = self.peek_sig(arena, 0)
            if ns < self.end_idx and self.kind_at(arena, ns) != SyntaxKind.SEMI:
                self.emit_trivia_until(arena, ns, kids)
                kids.append(self.parse_expr_bp(arena, diags, _BP_MIN))
                var fs = self.peek_sig(arena, 0)
                if self.kind_at(arena, fs) == SyntaxKind.KW_FROM:
                    self.emit_trivia_until(arena, fs, kids)
                    _ = self.consume_one(arena, kids)
                    var cs = self.peek_sig(arena, 0)
                    if cs < self.end_idx and self.kind_at(arena, cs) != SyntaxKind.SEMI:
                        self.emit_trivia_until(arena, cs, kids)
                        kids.append(self.parse_expr_bp(arena, diags, _BP_MIN))
            return Self._intern(arena, SyntaxKind.RAISE_STMT, 0, kids)
        if sk == SyntaxKind.KW_ASSERT:
            var kids = List[GreenHandle]()
            _ = self.consume_one(arena, kids)
            var ns = self.peek_sig(arena, 0)
            if ns < self.end_idx and self.kind_at(arena, ns) != SyntaxKind.SEMI:
                self.emit_trivia_until(arena, ns, kids)
                kids.append(self.parse_expr_bp(arena, diags, _BP_MIN))
                var cm = self.peek_sig(arena, 0)
                if self.kind_at(arena, cm) == SyntaxKind.COMMA:
                    self.emit_trivia_until(arena, cm, kids)
                    _ = self.consume_one(arena, kids)
                    var ms = self.peek_sig(arena, 0)
                    if ms < self.end_idx and self.kind_at(arena, ms) != SyntaxKind.SEMI:
                        self.emit_trivia_until(arena, ms, kids)
                        kids.append(self.parse_expr_bp(arena, diags, _BP_MIN))
            return Self._intern(arena, SyntaxKind.ASSERT_STMT, 0, kids)
        if sk == SyntaxKind.KW_DEL:
            var kids = List[GreenHandle]()
            _ = self.consume_one(arena, kids)
            var ns = self.peek_sig(arena, 0)
            if ns < self.end_idx and self.kind_at(arena, ns) != SyntaxKind.SEMI:
                self.emit_trivia_until(arena, ns, kids)
                kids.append(self._parse_expr_or_tuple(arena, diags))
            return Self._intern(arena, SyntaxKind.DEL_STMT, 0, kids)
        if sk == SyntaxKind.KW_GLOBAL or sk == SyntaxKind.KW_NONLOCAL:
            var kids = List[GreenHandle]()
            _ = self.consume_one(arena, kids)
            while True:
                var ns = self.peek_sig(arena, 0)
                if ns >= self.end_idx or self.kind_at(arena, ns) == SyntaxKind.SEMI:
                    break
                self.emit_trivia_until(arena, ns, kids)
                _ = self.consume_one(arena, kids)
            return Self._intern(arena, SyntaxKind.GLOBAL_STMT, 0, kids)

        # Inline `var` / `comptime` / `alias` appearing after `;` in a suite
        if (
            sk == SyntaxKind.KW_VAR
            or sk == SyntaxKind.KW_COMPTIME
            or sk == SyntaxKind.KW_ALIAS
        ):
            var dk = (
                SyntaxKind.DECL_VAR
                if sk == SyntaxKind.KW_VAR
                else (
                    SyntaxKind.DECL_COMPTIME
                    if sk == SyntaxKind.KW_COMPTIME
                    else SyntaxKind.DECL_ALIAS
                )
            )
            var hkids = List[GreenHandle]()
            self._parse_var_like_header(arena, diags, hkids, False)
            var hdr = Self._intern(arena, SyntaxKind.HEADER, 0, hkids)
            var dkids = List[GreenHandle]()
            dkids.append(hdr)
            return Self._intern(arena, dk, 0, dkids)

        # Expression, annotated assignment, augmented assignment, or chained assignment
        var lhs = self._parse_expr_or_tuple(arena, diags)
        var after = self.peek_sig(arena, 0)
        var ak = self.kind_at(arena, after)

        if ak == SyntaxKind.COLON:
            var kids = List[GreenHandle]()
            kids.append(lhs)
            self.emit_trivia_until(arena, after, kids)
            var akids = List[GreenHandle]()
            _ = self.consume_one(arena, akids)
            var ts = self.peek_sig(arena, 0)
            if ts < self.end_idx and self.kind_at(arena, ts) != SyntaxKind.EQUAL and self.kind_at(arena, ts) != SyntaxKind.SEMI:
                self.emit_trivia_until(arena, ts, akids)
                akids.append(self.parse_expr_bp(arena, diags, _BP_MIN))
            else:
                akids.append(
                    self.emit_missing(
                        arena,
                        diags,
                        "E-PARSE-EXPECTED-TYPE",
                        "expected type annotation after ':'",
                    )
                )
            kids.append(Self._intern(arena, SyntaxKind.TYPE_ANNOTATION, 0, akids))
            var eq = self.peek_sig(arena, 0)
            if self.kind_at(arena, eq) == SyntaxKind.EQUAL:
                self.emit_trivia_until(arena, eq, kids)
                _ = self.consume_one(arena, kids)
                var vs = self.peek_sig(arena, 0)
                if vs < self.end_idx and self.kind_at(arena, vs) != SyntaxKind.SEMI:
                    self.emit_trivia_until(arena, vs, kids)
                    kids.append(self._parse_expr_or_tuple(arena, diags))
                else:
                    kids.append(
                        self.emit_missing(
                            arena,
                            diags,
                            "E-PARSE-EXPECTED-EXPR",
                            "expected value after '='",
                        )
                    )
            return Self._intern(arena, SyntaxKind.ASSIGN_STMT, 0, kids)

        if _is_aug_assign(ak):
            var kids = List[GreenHandle]()
            kids.append(lhs)
            self.emit_trivia_until(arena, after, kids)
            _ = self.consume_one(arena, kids)
            var vs = self.peek_sig(arena, 0)
            if vs < self.end_idx and self.kind_at(arena, vs) != SyntaxKind.SEMI:
                self.emit_trivia_until(arena, vs, kids)
                kids.append(self._parse_expr_or_tuple(arena, diags))
            else:
                kids.append(
                    self.emit_missing(
                        arena,
                        diags,
                        "E-PARSE-EXPECTED-EXPR",
                        "expected value after augmented assignment operator",
                    )
                )
            return Self._intern(arena, SyntaxKind.AUG_ASSIGN_STMT, 0, kids)

        if ak == SyntaxKind.EQUAL and after != self.unconsumed_eq_pos:
            var kids = List[GreenHandle]()
            kids.append(lhs)
            while True:
                var eq = self.peek_sig(arena, 0)
                if (
                    self.kind_at(arena, eq) != SyntaxKind.EQUAL
                    or eq == self.unconsumed_eq_pos
                ):
                    if eq == self.unconsumed_eq_pos:
                        self.unconsumed_eq_pos = -1
                    break
                self.emit_trivia_until(arena, eq, kids)
                _ = self.consume_one(arena, kids)
                var vs = self.peek_sig(arena, 0)
                if vs < self.end_idx and self.kind_at(arena, vs) != SyntaxKind.SEMI:
                    self.emit_trivia_until(arena, vs, kids)
                    kids.append(self._parse_expr_or_tuple(arena, diags))
                else:
                    kids.append(
                        self.emit_missing(
                            arena,
                            diags,
                            "E-PARSE-EXPECTED-EXPR",
                            "expected value after '='",
                        )
                    )
            return Self._intern(arena, SyntaxKind.ASSIGN_STMT, 0, kids)

        if after == self.unconsumed_eq_pos:
            self.unconsumed_eq_pos = -1
        var ekids = List[GreenHandle]()
        ekids.append(lhs)
        return Self._intern(arena, SyntaxKind.EXPR_STMT, 0, ekids)

    def _parse_simple_stmt_list(
        mut self, mut arena: GreenArena, mut diags: List[SyntaxDiagnostic]
    ) -> GreenHandle:
        var first = self._parse_simple_stmt(arena, diags)
        var sig = self.peek_sig(arena, 0)
        if sig >= self.end_idx:
            return first
        var kids = List[GreenHandle]()
        kids.append(first)
        while True:
            sig = self.peek_sig(arena, 0)
            if sig >= self.end_idx:
                break
            if self.kind_at(arena, sig) == SyntaxKind.SEMI:
                self.emit_trivia_until(arena, sig, kids)
                _ = self.consume_one(arena, kids)
                var ns = self.peek_sig(arena, 0)
                if ns < self.end_idx and self.kind_at(arena, ns) != SyntaxKind.SEMI:
                    self.emit_trivia_until(arena, ns, kids)
                    kids.append(self._parse_simple_stmt(arena, diags))
                continue
            self.emit_trivia_until(arena, sig, kids)
            _ = self.consume_one(arena, kids)
        return Self._intern(arena, SyntaxKind.STMT_LIST, 0, kids)


# ---------------------------------------------------------------------------
# Node builders & recursive block parser
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Zero-copy MutPointer Pratt expression helpers (tiny stack frames)
# ---------------------------------------------------------------------------


@inline(.never)
def _p_peek_sig(
    p: MutPointer[_SParser, _], a: MutPointer[GreenArena, _], skip: Int = 0
) -> Int:
    var i = p[].pos
    var rem = skip
    while i < p[].end_idx:
        if not a[].child_kind(p[].tokens[i]).is_trivia():
            if rem == 0:
                return i
            rem -= 1
        i += 1
    return p[].end_idx


@always_inline
def _p_kind_at(
    p: MutPointer[_SParser, _], a: MutPointer[GreenArena, _], idx: Int
) -> SyntaxKind:
    if idx >= p[].end_idx:
        return SyntaxKind.TOK_EOF
    return a[].child_kind(p[].tokens[idx])


@inline(.never)
def _p_consume_s(
    p: MutPointer[_SParser, _], a: MutPointer[GreenArena, _]
) -> GreenHandle:
    var h = p[].tokens[p[].pos]
    p[].pos += 1
    p[].cur_offset += a[].child_text_len(h)
    p[].cur_line += a[].child_nl_count(h)
    p[].scratch.append(h)
    return h


@always_inline
def _p_consume_if_stalled(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    before: Int,
):
    if p[].pos < p[].end_idx and (
        p[].pos == before or p[].pos == p[].unconsumed_eq_pos
    ):
        p[].unconsumed_eq_pos = -1
        _ = _p_consume_s(p, a)


@inline(.never)
def _p_emit_trivia_until_s(
    p: MutPointer[_SParser, _], a: MutPointer[GreenArena, _], target: Int
):
    while p[].pos < target and p[].pos < p[].end_idx:
        _ = _p_consume_s(p, a)


@inline(.never)
def _p_emit_trivia_s(
    p: MutPointer[_SParser, _], a: MutPointer[GreenArena, _]
):
    while p[].pos < p[].end_idx:
        if not a[].child_kind(p[].tokens[p[].pos]).is_trivia():
            break
        _ = _p_consume_s(p, a)


@inline(.never)
def _p_finish(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    kind: SyntaxKind,
    mark: Int,
    extra_flags: UInt16 = 0,
) -> GreenHandle:
    var res = a[].intern_node(kind, 0, p[].scratch[mark:], extra_flags)
    p[].scratch.resize(mark, GreenHandle.INVALID)
    return res


@inline(.never)
def _p_emit_missing(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
    code: StaticString,
    msg: StaticString,
) -> GreenHandle:
    d[].append(
        SyntaxDiagnostic(
            String(code),
            String(msg),
            p[].cur_offset,
            p[].cur_offset,
            p[].cur_line,
            0,
        )
    )
    return a[].intern_empty_token(
        SyntaxKind.MISSING, FLAG_IS_MISSING | FLAG_HAS_ERROR
    )


@inline(.never)
def _p_finish_close_s(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
    close_k: SyntaxKind,
    err_code: StaticString,
    err_msg: StaticString,
) -> UInt16:
    while True:
        var u = _p_peek_sig(p, a, 0)
        if u >= p[].end_idx or _p_kind_at(p, a, u) == close_k:
            break
        _p_emit_trivia_until_s(p, a, u)
        _ = _p_consume_s(p, a)
    var sig = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, sig) == close_k:
        _p_emit_trivia_until_s(p, a, sig)
        _ = _p_consume_s(p, a)
        return 0
    _p_emit_trivia_s(p, a)
    p[].scratch.append(_p_emit_missing(p, a, d, err_code, err_msg))
    return FLAG_UNCLOSED_DELIM | FLAG_IS_MISSING | FLAG_HAS_ERROR


@inline(.never)
def _p_emit_expr_too_deep(
    p: MutPointer[_SParser, _], d: MutPointer[List[SyntaxDiagnostic], _]
):
    p[]._emit_expr_too_deep(d[])


@inline(.never)
def _p_consume_flat_err(
    p: MutPointer[_SParser, _], a: MutPointer[GreenArena, _]
) -> GreenHandle:
    return p[].consume_flat_error_span(a[])


@inline(.never)
def _p_consume_binary_rhs(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
    lhs: GreenHandle,
    op_idx: Int,
    rhs_bp: Int,
) -> GreenHandle:
    var mk = p[]._mark()
    p[]._push(lhs)
    _p_emit_trivia_until_s(p, a, op_idx)
    _ = _p_consume_s(p, a)
    var rhs_sig = _p_peek_sig(p, a, 0)
    if rhs_sig < p[].end_idx and not _is_stmt_expr_terminator(
        _p_kind_at(p, a, rhs_sig)
    ):
        _p_emit_trivia_until_s(p, a, rhs_sig)
        p[]._push(_p_expr_bp(p, a, d, rhs_bp))
    else:
        p[]._push(
            _p_emit_missing(
                p,
                a,
                d,
                "E-PARSE-EXPECTED-EXPR",
                "expected operand after operator",
            )
        )
    return _p_finish(p, a, SyntaxKind.BINARY_EXPR, mk)


@inline(.never)
def _p_compare_chain(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
    lhs: GreenHandle,
) -> GreenHandle:
    var mk = p[]._mark()
    p[]._push(lhs)
    while True:
        var sig = _p_peek_sig(p, a, 0)
        if sig >= p[].end_idx:
            break
        var k = a[].child_kind(p[].tokens[sig])
        if _is_simple_cmp_op(k):
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            if k == SyntaxKind.KW_IS:
                var nxt = _p_peek_sig(p, a, 0)
                if _p_kind_at(p, a, nxt) == SyntaxKind.KW_NOT:
                    _p_emit_trivia_until_s(p, a, nxt)
                    _ = _p_consume_s(p, a)
        elif k == SyntaxKind.KW_NOT:
            var nxt = p[].peek_sig_after(a[], sig + 1, 0)
            if _p_kind_at(p, a, nxt) != SyntaxKind.KW_IN:
                break
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            _p_emit_trivia_until_s(p, a, nxt)
            _ = _p_consume_s(p, a)
        else:
            break
        var rhs_sig = _p_peek_sig(p, a, 0)
        if rhs_sig < p[].end_idx and not _is_stmt_expr_terminator(
            _p_kind_at(p, a, rhs_sig)
        ):
            _p_emit_trivia_until_s(p, a, rhs_sig)
            p[]._push(_p_expr_bp(p, a, d, _BP_BITOR))
        else:
            p[]._push(
                _p_emit_missing(
                    p,
                    a,
                    d,
                    "E-PARSE-EXPECTED-EXPR",
                    "expected comparison operand",
                )
            )
    return _p_finish(p, a, SyntaxKind.COMPARE_EXPR, mk)


@inline(.never)
def _p_bool_chain(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
    lhs: GreenHandle,
    op_k: SyntaxKind,
    rhs_bp: Int,
) -> GreenHandle:
    var mk = p[]._mark()
    p[]._push(lhs)
    while True:
        var sig = _p_peek_sig(p, a, 0)
        if _p_kind_at(p, a, sig) != op_k:
            break
        _p_emit_trivia_until_s(p, a, sig)
        _ = _p_consume_s(p, a)
        var rhs_sig = _p_peek_sig(p, a, 0)
        if rhs_sig < p[].end_idx and not _is_stmt_expr_terminator(
            _p_kind_at(p, a, rhs_sig)
        ):
            _p_emit_trivia_until_s(p, a, rhs_sig)
            p[]._push(_p_expr_bp(p, a, d, rhs_bp))
        else:
            p[]._push(
                _p_emit_missing(
                    p,
                    a,
                    d,
                    "E-PARSE-EXPECTED-EXPR",
                    "expected operand after boolean operator",
                )
            )
    return _p_finish(p, a, SyntaxKind.BOOL_EXPR, mk)


@inline(.never)
def _p_ternary(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
    lhs: GreenHandle,
    sig: Int,
) -> GreenHandle:
    var mk = p[]._mark()
    p[]._push(lhs)
    _p_emit_trivia_until_s(p, a, sig)
    _ = _p_consume_s(p, a)
    var cond_sig = _p_peek_sig(p, a, 0)
    var missing_cond = False
    if cond_sig < p[].end_idx:
        _p_emit_trivia_until_s(p, a, cond_sig)
        p[]._push(_p_expr_bp(p, a, d, _BP_OR))
    else:
        missing_cond = True
        p[]._push(
            _p_emit_missing(
                p, a, d, "E-PARSE-EXPECTED-EXPR", "expected condition after 'if'"
            )
        )
    var else_sig = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, else_sig) == SyntaxKind.KW_ELSE:
        _p_emit_trivia_until_s(p, a, else_sig)
        _ = _p_consume_s(p, a)
        var rhs_sig = _p_peek_sig(p, a, 0)
        if rhs_sig < p[].end_idx:
            _p_emit_trivia_until_s(p, a, rhs_sig)
            p[]._push(_p_expr_bp(p, a, d, _BP_TERNARY))
        else:
            p[]._push(
                _p_emit_missing(
                    p,
                    a,
                    d,
                    "E-PARSE-EXPECTED-EXPR",
                    "expected expression after 'else'",
                )
            )
    elif not missing_cond:
        p[]._push(
            _p_emit_missing(
                p,
                a,
                d,
                "E-PARSE-EXPECTED-ELSE",
                "expected 'else' in conditional expression",
            )
        )
    return _p_finish(p, a, SyntaxKind.TERNARY_EXPR, mk)


@inline(.never)
def _p_walrus(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
    lhs: GreenHandle,
    sig: Int,
) -> GreenHandle:
    var mk = p[]._mark()
    p[]._push(lhs)
    _p_emit_trivia_until_s(p, a, sig)
    _ = _p_consume_s(p, a)
    var rhs_sig = _p_peek_sig(p, a, 0)
    if rhs_sig < p[].end_idx:
        _p_emit_trivia_until_s(p, a, rhs_sig)
        p[]._push(_p_expr_bp(p, a, d, _BP_WALRUS))
    else:
        p[]._push(
            _p_emit_missing(
                p,
                a,
                d,
                "E-PARSE-EXPECTED-EXPR",
                "expected expression after ':='",
            )
        )
    return _p_finish(p, a, SyntaxKind.WALRUS_EXPR, mk)


@inline(.never)
def _p_attr(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
    lhs: GreenHandle,
    sig: Int,
) -> GreenHandle:
    var mk = p[]._mark()
    p[]._push(lhs)
    _p_emit_trivia_until_s(p, a, sig)
    _ = _p_consume_s(p, a)
    var mem_idx = (
        _p_peek_sig(p, a, 0)
        if p[].delim_depth > 0
        else p[].peek_sig_no_nl(a[], p[].pos)
    )
    var mem_k = _p_kind_at(p, a, mem_idx)
    if mem_k.is_ident_like() or mem_k.is_keyword():
        _p_emit_trivia_until_s(p, a, mem_idx)
        _ = _p_consume_s(p, a)
        return _p_finish(p, a, SyntaxKind.ATTR_EXPR, mk)
    p[]._push(
        _p_emit_missing(
            p,
            a,
            d,
            "E-PARSE-EXPECTED-MEMBER",
            "expected attribute name after '.'",
        )
    )
    return _p_finish(
        p, a, SyntaxKind.ATTR_EXPR, mk, FLAG_IS_MISSING | FLAG_HAS_ERROR
    )


@inline(.never)
def _p_paren(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    p[].delim_depth += 1
    var mk = p[]._mark()
    _ = _p_consume_s(p, a)

    var first = _p_peek_sig(p, a, 0)
    if first >= p[].end_idx or _p_kind_at(p, a, first) == SyntaxKind.R_PAREN:
        var fl = _p_finish_close_s(
            p,
            a,
            d,
            SyntaxKind.R_PAREN,
            "E-PARSE-UNCLOSED-DELIM",
            "unclosed '('",
        )
        p[].delim_depth -= 1
        return _p_finish(p, a, SyntaxKind.TUPLE_EXPR, mk, fl)

    if p[].has_top_level_comp_for(a[], first):
        var res = _p_paren_gen_comp_s(p, a, d, first, mk)
        p[].delim_depth -= 1
        return res

    var saw_comma = False
    while True:
        var sig = _p_peek_sig(p, a, 0)
        if sig >= p[].end_idx or _p_kind_at(p, a, sig) == SyntaxKind.R_PAREN:
            break
        if _p_kind_at(p, a, sig) == SyntaxKind.COMMA:
            saw_comma = True
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            continue
        var sk = _p_kind_at(p, a, sig)
        if sk == SyntaxKind.R_BRACKET or sk == SyntaxKind.R_BRACE:
            break
        _p_emit_trivia_until_s(p, a, sig)
        var before = p[].pos
        p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
        _p_consume_if_stalled(p, a, before)

    var fl = _p_finish_close_s(
        p,
        a,
        d,
        SyntaxKind.R_PAREN,
        "E-PARSE-UNCLOSED-DELIM",
        "unclosed '('",
    )
    p[].delim_depth -= 1
    var nk = SyntaxKind.TUPLE_EXPR if saw_comma else SyntaxKind.PAREN_EXPR
    return _p_finish(p, a, nk, mk, fl)


@inline(.never)
def _p_comp_clauses(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
):
    while True:
        var sig = _p_peek_sig(p, a, 0)
        var sk = _p_kind_at(p, a, sig)
        var is_async = False
        if sk == SyntaxKind.KW_ASYNC:
            var nxt = p[].peek_sig_after(a[], sig + 1, 0)
            if _p_kind_at(p, a, nxt) != SyntaxKind.KW_FOR:
                break
            is_async = True
        elif sk != SyntaxKind.KW_FOR:
            break

        _p_emit_trivia_until_s(p, a, sig)
        var cmk = p[]._mark()
        if is_async:
            _ = _p_consume_s(p, a)
            var fsig = _p_peek_sig(p, a, 0)
            _p_emit_trivia_until_s(p, a, fsig)
        _ = _p_consume_s(p, a)

        while True:
            var ts = _p_peek_sig(p, a, 0)
            var tk = _p_kind_at(p, a, ts)
            if (
                ts >= p[].end_idx
                or tk == SyntaxKind.KW_IN
                or tk == SyntaxKind.R_PAREN
                or tk == SyntaxKind.R_BRACKET
                or tk == SyntaxKind.R_BRACE
            ):
                break
            if tk == SyntaxKind.COMMA:
                _p_emit_trivia_until_s(p, a, ts)
                _ = _p_consume_s(p, a)
                continue
            _p_emit_trivia_until_s(p, a, ts)
            var before = p[].pos
            p[]._push(_p_expr_bp(p, a, d, _BP_BITOR))
            _p_consume_if_stalled(p, a, before)

        var in_sig = _p_peek_sig(p, a, 0)
        if _p_kind_at(p, a, in_sig) == SyntaxKind.KW_IN:
            _p_emit_trivia_until_s(p, a, in_sig)
            _ = _p_consume_s(p, a)
            var isig = _p_peek_sig(p, a, 0)
            if isig < p[].end_idx and not _is_stmt_expr_terminator(
                _p_kind_at(p, a, isig)
            ):
                _p_emit_trivia_until_s(p, a, isig)
                p[]._push(_p_expr_bp(p, a, d, _BP_OR))
            else:
                p[]._push(
                    _p_emit_missing(
                        p,
                        a,
                        d,
                        "E-PARSE-EXPECTED-EXPR",
                        "expected iterable expression after 'in'",
                    )
                )
        else:
            p[]._push(
                _p_emit_missing(
                    p,
                    a,
                    d,
                    "E-PARSE-EXPECTED-IN",
                    "expected 'in' in comprehension clause",
                )
            )

        while True:
            var if_sig = _p_peek_sig(p, a, 0)
            if _p_kind_at(p, a, if_sig) != SyntaxKind.KW_IF:
                break
            _p_emit_trivia_until_s(p, a, if_sig)
            _ = _p_consume_s(p, a)
            var fsig = _p_peek_sig(p, a, 0)
            if fsig < p[].end_idx and not _is_stmt_expr_terminator(
                _p_kind_at(p, a, fsig)
            ):
                _p_emit_trivia_until_s(p, a, fsig)
                p[]._push(_p_expr_bp(p, a, d, _BP_OR))
            else:
                p[]._push(
                    _p_emit_missing(
                        p,
                        a,
                        d,
                        "E-PARSE-EXPECTED-EXPR",
                        "expected filter expression after 'if'",
                    )
                )

        p[]._push(_p_finish(p, a, SyntaxKind.COMP_CLAUSE, cmk))


@inline(.never)
def _p_paren_gen_comp_s(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
    first: Int,
    mk: Int,
) -> GreenHandle:
    _p_emit_trivia_until_s(p, a, first)
    p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
    _p_comp_clauses(p, a, d)
    var fl = _p_finish_close_s(
        p,
        a,
        d,
        SyntaxKind.R_PAREN,
        "E-PARSE-UNCLOSED-DELIM",
        "unclosed '(' in generator expression",
    )
    return _p_finish(p, a, SyntaxKind.GEN_EXPR, mk, fl)


@inline(.never)
def _p_list_or_comp(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    p[].delim_depth += 1
    var mk = p[]._mark()
    _ = _p_consume_s(p, a)

    var first = _p_peek_sig(p, a, 0)
    if (
        first >= p[].end_idx
        or _p_kind_at(p, a, first) == SyntaxKind.R_BRACKET
    ):
        var fl = _p_finish_close_s(
            p,
            a,
            d,
            SyntaxKind.R_BRACKET,
            "E-PARSE-UNCLOSED-DELIM",
            "unclosed '['",
        )
        p[].delim_depth -= 1
        return _p_finish(p, a, SyntaxKind.LIST_EXPR, mk, fl)

    if p[].has_top_level_comp_for(a[], first):
        _p_emit_trivia_until_s(p, a, first)
        p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
        _p_comp_clauses(p, a, d)
        var fl = _p_finish_close_s(
            p,
            a,
            d,
            SyntaxKind.R_BRACKET,
            "E-PARSE-UNCLOSED-DELIM",
            "unclosed '[' in list comprehension",
        )
        p[].delim_depth -= 1
        return _p_finish(p, a, SyntaxKind.LIST_COMP, mk, fl)

    while True:
        var sig = _p_peek_sig(p, a, 0)
        var sk = _p_kind_at(p, a, sig)
        if sig >= p[].end_idx or sk == SyntaxKind.R_BRACKET:
            break
        if sk == SyntaxKind.COMMA:
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            continue
        if sk == SyntaxKind.R_PAREN or sk == SyntaxKind.R_BRACE:
            break
        _p_emit_trivia_until_s(p, a, sig)
        var before = p[].pos
        p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
        _p_consume_if_stalled(p, a, before)

    var fl = _p_finish_close_s(
        p,
        a,
        d,
        SyntaxKind.R_BRACKET,
        "E-PARSE-UNCLOSED-DELIM",
        "unclosed '['",
    )
    p[].delim_depth -= 1
    return _p_finish(p, a, SyntaxKind.LIST_EXPR, mk, fl)


@inline(.never)
def _p_dict_item(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    var mk = p[]._mark()
    var sig = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, sig) == SyntaxKind.STAR_STAR:
        _p_emit_trivia_until_s(p, a, sig)
        _ = _p_consume_s(p, a)
        var vsig = _p_peek_sig(p, a, 0)
        if vsig < p[].end_idx and not _is_stmt_expr_terminator(
            _p_kind_at(p, a, vsig)
        ):
            _p_emit_trivia_until_s(p, a, vsig)
            p[]._push(_p_expr_bp(p, a, d, _BP_OR))
        else:
            p[]._push(
                _p_emit_missing(
                    p,
                    a,
                    d,
                    "E-PARSE-EXPECTED-EXPR",
                    "expected mapping after '**'",
                )
            )
        return _p_finish(p, a, SyntaxKind.DICT_ITEM, mk)

    p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
    var csig = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, csig) == SyntaxKind.COLON:
        _p_emit_trivia_until_s(p, a, csig)
        _ = _p_consume_s(p, a)
        var vsig = _p_peek_sig(p, a, 0)
        if vsig < p[].end_idx and not _is_stmt_expr_terminator(
            _p_kind_at(p, a, vsig)
        ):
            _p_emit_trivia_until_s(p, a, vsig)
            p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
        else:
            p[]._push(
                _p_emit_missing(
                    p,
                    a,
                    d,
                    "E-PARSE-EXPECTED-EXPR",
                    "expected value after ':' in dict item",
                )
            )
    return _p_finish(p, a, SyntaxKind.DICT_ITEM, mk)


@inline(.never)
def _p_brace_or_comp(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    p[].delim_depth += 1
    var mk = p[]._mark()
    _ = _p_consume_s(p, a)

    var first = _p_peek_sig(p, a, 0)
    if first >= p[].end_idx or _p_kind_at(p, a, first) == SyntaxKind.R_BRACE:
        var fl = _p_finish_close_s(
            p,
            a,
            d,
            SyntaxKind.R_BRACE,
            "E-PARSE-UNCLOSED-DELIM",
            "unclosed '{'",
        )
        p[].delim_depth -= 1
        return _p_finish(p, a, SyntaxKind.DICT_EXPR, mk, fl)

    var is_dict = (
        p[].has_top_level_colon_in_item(a[], first)
        or _p_kind_at(p, a, first) == SyntaxKind.STAR_STAR
    )
    var is_comp = p[].has_top_level_comp_for(a[], first)

    if is_comp:
        _p_emit_trivia_until_s(p, a, first)
        if is_dict:
            p[]._push(_p_dict_item(p, a, d))
        else:
            p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
        _p_comp_clauses(p, a, d)
        var fl = _p_finish_close_s(
            p,
            a,
            d,
            SyntaxKind.R_BRACE,
            "E-PARSE-UNCLOSED-DELIM",
            "unclosed '{' in comprehension",
        )
        p[].delim_depth -= 1
        var nk = SyntaxKind.DICT_COMP if is_dict else SyntaxKind.SET_COMP
        return _p_finish(p, a, nk, mk, fl)

    while True:
        var sig = _p_peek_sig(p, a, 0)
        var sk = _p_kind_at(p, a, sig)
        if sig >= p[].end_idx or sk == SyntaxKind.R_BRACE:
            break
        if sk == SyntaxKind.COMMA:
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            continue
        if sk == SyntaxKind.R_PAREN or sk == SyntaxKind.R_BRACKET:
            break
        _p_emit_trivia_until_s(p, a, sig)
        var before = p[].pos
        if (
            is_dict
            or sk == SyntaxKind.STAR_STAR
            or p[].has_top_level_colon_in_item(a[], sig)
        ):
            is_dict = True
            p[]._push(_p_dict_item(p, a, d))
        else:
            p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
        _p_consume_if_stalled(p, a, before)

    var fl = _p_finish_close_s(
        p,
        a,
        d,
        SyntaxKind.R_BRACE,
        "E-PARSE-UNCLOSED-DELIM",
        "unclosed '{'",
    )
    p[].delim_depth -= 1
    var nk = SyntaxKind.DICT_EXPR if is_dict else SyntaxKind.SET_EXPR
    return _p_finish(p, a, nk, mk, fl)


@inline(.never)
def _p_arg_list(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    p[].delim_depth += 1
    var mk = p[]._mark()
    _ = _p_consume_s(p, a)

    while True:
        var sig = _p_peek_sig(p, a, 0)
        var sk = _p_kind_at(p, a, sig)
        if sig >= p[].end_idx or sk == SyntaxKind.R_PAREN:
            break
        if sk == SyntaxKind.COMMA:
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            continue
        if sk == SyntaxKind.R_BRACKET or sk == SyntaxKind.R_BRACE:
            break
        _p_emit_trivia_until_s(p, a, sig)
        var before = p[].pos
        var nxt = p[].peek_sig_after(a[], sig + 1, 0)
        if sk.is_ident_like() and _p_kind_at(p, a, nxt) == SyntaxKind.EQUAL:
            var kmk = p[]._mark()
            _ = _p_consume_s(p, a)
            _p_emit_trivia_until_s(p, a, nxt)
            _ = _p_consume_s(p, a)
            var vsig = _p_peek_sig(p, a, 0)
            if vsig < p[].end_idx and not _is_stmt_expr_terminator(
                _p_kind_at(p, a, vsig)
            ):
                _p_emit_trivia_until_s(p, a, vsig)
                p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
            else:
                p[]._push(
                    _p_emit_missing(
                        p,
                        a,
                        d,
                        "E-PARSE-EXPECTED-EXPR",
                        "expected value after '=' in keyword argument",
                    )
                )
            p[]._push(_p_finish(p, a, SyntaxKind.KEYWORD_ARG, kmk))
        elif p[].has_top_level_comp_for(a[], sig):
            var gmk = p[]._mark()
            p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
            _p_comp_clauses(p, a, d)
            p[]._push(_p_finish(p, a, SyntaxKind.GEN_EXPR, gmk))
        else:
            p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
        _p_consume_if_stalled(p, a, before)

    var fl = _p_finish_close_s(
        p,
        a,
        d,
        SyntaxKind.R_PAREN,
        "E-PARSE-UNCLOSED-CALL",
        "unclosed call argument list",
    )
    p[].delim_depth -= 1
    return _p_finish(p, a, SyntaxKind.ARG_LIST, mk, fl)


@inline(.never)
def _p_subscript_slice(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
    sig: Int,
) -> GreenHandle:
    var mk = p[]._mark()
    if _p_kind_at(p, a, sig) != SyntaxKind.COLON:
        p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
    var c1 = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, c1) == SyntaxKind.COLON:
        _p_emit_trivia_until_s(p, a, c1)
        _ = _p_consume_s(p, a)
        var s2 = _p_peek_sig(p, a, 0)
        var k2 = _p_kind_at(p, a, s2)
        if (
            s2 < p[].end_idx
            and k2 != SyntaxKind.COLON
            and k2 != SyntaxKind.COMMA
            and k2 != SyntaxKind.R_BRACKET
            and k2 != SyntaxKind.R_PAREN
            and k2 != SyntaxKind.R_BRACE
        ):
            _p_emit_trivia_until_s(p, a, s2)
            p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
        var c2 = _p_peek_sig(p, a, 0)
        if _p_kind_at(p, a, c2) == SyntaxKind.COLON:
            _p_emit_trivia_until_s(p, a, c2)
            _ = _p_consume_s(p, a)
            var s3 = _p_peek_sig(p, a, 0)
            var k3 = _p_kind_at(p, a, s3)
            if (
                s3 < p[].end_idx
                and k3 != SyntaxKind.COMMA
                and k3 != SyntaxKind.R_BRACKET
                and k3 != SyntaxKind.R_PAREN
                and k3 != SyntaxKind.R_BRACE
            ):
                _p_emit_trivia_until_s(p, a, s3)
                p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
    return _p_finish(p, a, SyntaxKind.SLICE_EXPR, mk)


@inline(.never)
def _p_subscript_item(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    var sig = _p_peek_sig(p, a, 0)
    var sk = _p_kind_at(p, a, sig)
    var nxt = p[].peek_sig_after(a[], sig + 1, 0)
    if sk.is_ident_like() and _p_kind_at(p, a, nxt) == SyntaxKind.EQUAL:
        var kmk = p[]._mark()
        _ = _p_consume_s(p, a)
        _p_emit_trivia_until_s(p, a, nxt)
        _ = _p_consume_s(p, a)
        var vsig = _p_peek_sig(p, a, 0)
        var vk = _p_kind_at(p, a, vsig)
        if vsig < p[].end_idx and vk == SyntaxKind.COLON:
            _p_emit_trivia_until_s(p, a, vsig)
            p[]._push(_p_subscript_slice(p, a, d, vsig))
        elif vsig < p[].end_idx and not _is_stmt_expr_terminator(vk):
            _p_emit_trivia_until_s(p, a, vsig)
            if p[].has_top_level_colon_in_item(a[], vsig):
                p[]._push(_p_subscript_slice(p, a, d, vsig))
            else:
                p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
        else:
            p[]._push(
                _p_emit_missing(
                    p,
                    a,
                    d,
                    "E-PARSE-EXPECTED-EXPR",
                    "expected value after '=' in keyword argument",
                )
            )
        return _p_finish(p, a, SyntaxKind.KEYWORD_ARG, kmk)
    if not p[].has_top_level_colon_in_item(a[], sig):
        return _p_expr_bp(p, a, d, _BP_MIN)
    return _p_subscript_slice(p, a, d, sig)


@inline(.never)
def _p_subscript_list(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    p[].delim_depth += 1
    var mk = p[]._mark()
    _ = _p_consume_s(p, a)

    while True:
        var sig = _p_peek_sig(p, a, 0)
        var sk = _p_kind_at(p, a, sig)
        if sig >= p[].end_idx or sk == SyntaxKind.R_BRACKET:
            break
        if sk == SyntaxKind.COMMA:
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            continue
        if sk == SyntaxKind.R_PAREN or sk == SyntaxKind.R_BRACE:
            break
        _p_emit_trivia_until_s(p, a, sig)
        var before = p[].pos
        p[]._push(_p_subscript_item(p, a, d))
        _p_consume_if_stalled(p, a, before)

    var fl = _p_finish_close_s(
        p,
        a,
        d,
        SyntaxKind.R_BRACKET,
        "E-PARSE-UNCLOSED-SUBSCRIPT",
        "unclosed subscript list",
    )
    p[].delim_depth -= 1
    return _p_finish(p, a, SyntaxKind.SUBSCRIPT_LIST, mk, fl)


@inline(.never)
def _p_mlir_expr(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    var mk = p[]._mark()
    _ = _p_consume_s(p, a)
    while True:
        var sig = _p_peek_sig(p, a, 0)
        var sk = _p_kind_at(p, a, sig)
        if sk == SyntaxKind.DOT:
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            var mem = (
                _p_peek_sig(p, a, 0)
                if p[].delim_depth > 0
                else p[].peek_sig_no_nl(a[], p[].pos)
            )
            var mk_k = _p_kind_at(p, a, mem)
            if mk_k.is_ident_like() or mk_k.is_keyword():
                _p_emit_trivia_until_s(p, a, mem)
                _ = _p_consume_s(p, a)
            else:
                p[]._push(
                    _p_emit_missing(
                        p,
                        a,
                        d,
                        "E-PARSE-EXPECTED-MEMBER",
                        "expected MLIR op/type name after '.'",
                    )
                )
                break
        elif sk == SyntaxKind.L_BRACKET:
            _p_emit_trivia_until_s(p, a, sig)
            p[]._push(_p_subscript_list(p, a, d))
        elif sk == SyntaxKind.L_PAREN:
            _p_emit_trivia_until_s(p, a, sig)
            p[]._push(_p_arg_list(p, a, d))
        else:
            break
    return _p_finish(p, a, SyntaxKind.MLIR_EXPR, mk)


@inline(.never)
def _p_ref_type_expr(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    var mk = p[]._mark()
    _ = _p_consume_s(p, a)
    var bsig = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, bsig) == SyntaxKind.L_BRACKET:
        _p_emit_trivia_until_s(p, a, bsig)
        p[]._push(_p_subscript_list(p, a, d))
    var tsig = _p_peek_sig(p, a, 0)
    var tk = _p_kind_at(p, a, tsig)
    if (
        tsig < p[].end_idx
        and p[]._is_expr_starter_kind(tk)
        and not _is_stmt_expr_terminator(tk)
    ):
        _p_emit_trivia_until_s(p, a, tsig)
        p[]._push(_p_expr_bp(p, a, d, _BP_OR))
    return _p_finish(p, a, SyntaxKind.REF_TYPE_EXPR, mk)


@inline(.never)
def _p_lambda_param_item(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    var mk = p[]._mark()
    var sig = _p_peek_sig(p, a, 0)
    var sk = _p_kind_at(p, a, sig)

    if sk == SyntaxKind.SLASH or sk == SyntaxKind.SLASH_SLASH:
        _ = _p_consume_s(p, a)
        return _p_finish(p, a, SyntaxKind.PARAM_ITEM, mk)
    if sk == SyntaxKind.STAR:
        var nxt = p[].peek_sig_after(a[], sig + 1, 0)
        var nk = _p_kind_at(p, a, nxt)
        _ = _p_consume_s(p, a)
        if (
            nk == SyntaxKind.COMMA
            or nk == SyntaxKind.COLON
            or nk == SyntaxKind.R_PAREN
            or nk == SyntaxKind.R_BRACKET
            or nk == SyntaxKind.R_BRACE
            or nk == SyntaxKind.SEMI
            or nk == SyntaxKind.TOK_EOF
        ):
            return _p_finish(p, a, SyntaxKind.PARAM_ITEM, mk)
    elif sk == SyntaxKind.STAR_STAR:
        _ = _p_consume_s(p, a)

    sig = _p_peek_sig(p, a, 0)
    sk = _p_kind_at(p, a, sig)
    if _is_param_convention_kw(sk):
        var nxt = p[].peek_sig_after(a[], sig + 1, 0)
        var nk = _p_kind_at(p, a, nxt)
        if sk == SyntaxKind.KW_REF and nk == SyntaxKind.L_BRACKET:
            _p_emit_trivia_until_s(p, a, sig)
            var rmk = p[]._mark()
            _ = _p_consume_s(p, a)
            var bsig = _p_peek_sig(p, a, 0)
            _p_emit_trivia_until_s(p, a, bsig)
            p[]._push(_p_subscript_list(p, a, d))
            p[]._push(_p_finish(p, a, SyntaxKind.REF_TYPE_EXPR, rmk))
        elif (
            nk != SyntaxKind.COLON
            and nk != SyntaxKind.EQUAL
            and nk != SyntaxKind.COMMA
            and nk != SyntaxKind.R_PAREN
            and nk != SyntaxKind.R_BRACKET
            and nk != SyntaxKind.R_BRACE
            and nk != SyntaxKind.SEMI
            and nk != SyntaxKind.TOK_EOF
        ):
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)

    sig = _p_peek_sig(p, a, 0)
    sk = _p_kind_at(p, a, sig)
    if (
        sig < p[].end_idx
        and sk != SyntaxKind.COLON
        and sk != SyntaxKind.EQUAL
        and sk != SyntaxKind.COMMA
        and sk != SyntaxKind.R_PAREN
        and sk != SyntaxKind.R_BRACKET
        and sk != SyntaxKind.R_BRACE
        and sk != SyntaxKind.SEMI
    ):
        _p_emit_trivia_until_s(p, a, sig)
        if sk.is_ident_like() or sk == SyntaxKind.KW_UNDERSCORE:
            _ = _p_consume_s(p, a)
        else:
            p[]._push(_p_expr_bp(p, a, d, _BP_MIN))

    sig = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, sig) == SyntaxKind.EQUAL:
        _p_emit_trivia_until_s(p, a, sig)
        _ = _p_consume_s(p, a)
        var dsig = _p_peek_sig(p, a, 0)
        var dk = _p_kind_at(p, a, dsig)
        if (
            dsig < p[].end_idx
            and dk != SyntaxKind.COLON
            and dk != SyntaxKind.COMMA
            and dk != SyntaxKind.R_PAREN
            and dk != SyntaxKind.R_BRACKET
            and dk != SyntaxKind.R_BRACE
            and dk != SyntaxKind.SEMI
        ):
            _p_emit_trivia_until_s(p, a, dsig)
            p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
        else:
            p[]._push(
                _p_emit_missing(
                    p,
                    a,
                    d,
                    "E-PARSE-EXPECTED-EXPR",
                    "expected default value after '='",
                )
            )

    return _p_finish(p, a, SyntaxKind.PARAM_ITEM, mk)


@inline(.never)
def _p_lambda(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    var mk = p[]._mark()
    _ = _p_consume_s(p, a)
    while True:
        var sig = _p_peek_sig(p, a, 0)
        if sig >= p[].end_idx:
            break
        var sk = _p_kind_at(p, a, sig)
        if sk == SyntaxKind.COLON:
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            var body_sig = _p_peek_sig(p, a, 0)
            if body_sig < p[].end_idx and not _is_stmt_expr_terminator(
                _p_kind_at(p, a, body_sig)
            ):
                _p_emit_trivia_until_s(p, a, body_sig)
                p[]._push(_p_expr_bp(p, a, d, _BP_LAMBDA))
            else:
                p[]._push(
                    _p_emit_missing(
                        p,
                        a,
                        d,
                        "E-PARSE-EXPECTED-EXPR",
                        "expected body expression after ':' in lambda",
                    )
                )
            break
        if (
            sk == SyntaxKind.R_PAREN
            or sk == SyntaxKind.R_BRACKET
            or sk == SyntaxKind.R_BRACE
            or sk == SyntaxKind.SEMI
        ):
            break
        if sk == SyntaxKind.COMMA:
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            continue
        _p_emit_trivia_until_s(p, a, sig)
        var before = p[].pos
        p[]._push(_p_lambda_param_item(p, a, d))
        _p_consume_if_stalled(p, a, before)
    return _p_finish(p, a, SyntaxKind.LAMBDA_EXPR, mk)


@inline(.never)
def _p_param_item(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    var mk = p[]._mark()
    var sig = _p_peek_sig(p, a, 0)
    var sk = _p_kind_at(p, a, sig)

    if sk == SyntaxKind.SLASH_SLASH or sk == SyntaxKind.SLASH:
        _ = _p_consume_s(p, a)
        return _p_finish(p, a, SyntaxKind.PARAM_ITEM, mk)
    if sk == SyntaxKind.STAR:
        var nxt = p[].peek_sig_after(a[], sig + 1, 0)
        var nk = _p_kind_at(p, a, nxt)
        _ = _p_consume_s(p, a)
        if (
            nk == SyntaxKind.COMMA
            or nk == SyntaxKind.R_PAREN
            or nk == SyntaxKind.R_BRACKET
            or nk == SyntaxKind.TOK_EOF
        ):
            return _p_finish(p, a, SyntaxKind.PARAM_ITEM, mk)
    elif sk == SyntaxKind.STAR_STAR:
        _ = _p_consume_s(p, a)

    sig = _p_peek_sig(p, a, 0)
    sk = _p_kind_at(p, a, sig)
    if _is_param_convention_kw(sk):
        var nxt = p[].peek_sig_after(a[], sig + 1, 0)
        var nk = _p_kind_at(p, a, nxt)
        if sk == SyntaxKind.KW_REF and nk == SyntaxKind.L_BRACKET:
            _p_emit_trivia_until_s(p, a, sig)
            var rmk = p[]._mark()
            _ = _p_consume_s(p, a)
            var bsig = _p_peek_sig(p, a, 0)
            _p_emit_trivia_until_s(p, a, bsig)
            p[]._push(_p_subscript_list(p, a, d))
            p[]._push(_p_finish(p, a, SyntaxKind.REF_TYPE_EXPR, rmk))
        elif (
            nk != SyntaxKind.COLON
            and nk != SyntaxKind.EQUAL
            and nk != SyntaxKind.COMMA
            and nk != SyntaxKind.R_PAREN
            and nk != SyntaxKind.R_BRACKET
            and nk != SyntaxKind.TOK_EOF
        ):
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)

    sig = _p_peek_sig(p, a, 0)
    sk = _p_kind_at(p, a, sig)
    if (
        sig < p[].end_idx
        and sk != SyntaxKind.COMMA
        and sk != SyntaxKind.R_PAREN
        and sk != SyntaxKind.R_BRACKET
        and sk != SyntaxKind.COLON
        and sk != SyntaxKind.EQUAL
    ):
        _p_emit_trivia_until_s(p, a, sig)
        p[]._push(_p_expr_bp(p, a, d, _BP_MIN))

    sig = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, sig) == SyntaxKind.COLON:
        _p_emit_trivia_until_s(p, a, sig)
        var amk = p[]._mark()
        _ = _p_consume_s(p, a)
        var tsig = _p_peek_sig(p, a, 0)
        var tk = _p_kind_at(p, a, tsig)
        if (
            tsig < p[].end_idx
            and tk != SyntaxKind.EQUAL
            and tk != SyntaxKind.COMMA
            and tk != SyntaxKind.R_PAREN
            and tk != SyntaxKind.R_BRACKET
        ):
            _p_emit_trivia_until_s(p, a, tsig)
            p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
        else:
            p[]._push(
                _p_emit_missing(
                    p,
                    a,
                    d,
                    "E-PARSE-EXPECTED-TYPE",
                    "expected type annotation after ':'",
                )
            )
        p[]._push(_p_finish(p, a, SyntaxKind.TYPE_ANNOTATION, amk))

    sig = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, sig) == SyntaxKind.EQUAL:
        _p_emit_trivia_until_s(p, a, sig)
        _ = _p_consume_s(p, a)
        var dsig = _p_peek_sig(p, a, 0)
        var dk = _p_kind_at(p, a, dsig)
        if (
            dsig < p[].end_idx
            and dk != SyntaxKind.COMMA
            and dk != SyntaxKind.R_PAREN
            and dk != SyntaxKind.R_BRACKET
        ):
            _p_emit_trivia_until_s(p, a, dsig)
            p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
        else:
            p[]._push(
                _p_emit_missing(
                    p,
                    a,
                    d,
                    "E-PARSE-EXPECTED-EXPR",
                    "expected default value after '='",
                )
            )

    return _p_finish(p, a, SyntaxKind.PARAM_ITEM, mk)


@inline(.never)
def _p_param_list(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    p[].delim_depth += 1
    var mk = p[]._mark()
    var open_tok = _p_consume_s(p, a)
    var close_k = _matching_close(a[].child_kind(open_tok))

    while True:
        var sig = _p_peek_sig(p, a, 0)
        var sk = _p_kind_at(p, a, sig)
        if sig >= p[].end_idx or sk == close_k:
            break
        if sk == SyntaxKind.COMMA:
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            continue
        if sk.is_close_delim():
            break
        _p_emit_trivia_until_s(p, a, sig)
        var before = p[].pos
        p[]._push(_p_param_item(p, a, d))
        _p_consume_if_stalled(p, a, before)

    var fl = _p_finish_close_s(
        p,
        a,
        d,
        close_k,
        "E-PARSE-UNCLOSED-DELIM",
        "unclosed parameter list delimiter",
    )
    p[].delim_depth -= 1
    return _p_finish(p, a, SyntaxKind.PARAM_LIST, mk, fl)


@inline(.never)
def _p_trait_composition(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    var first = _p_expr_bp(p, a, d, _BP_BITAND + 1)
    var sig = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, sig) != SyntaxKind.AMP:
        return first
    var mk = p[]._mark()
    p[]._push(first)
    while True:
        sig = _p_peek_sig(p, a, 0)
        if _p_kind_at(p, a, sig) != SyntaxKind.AMP:
            break
        _p_emit_trivia_until_s(p, a, sig)
        _ = _p_consume_s(p, a)
        var nxt = _p_peek_sig(p, a, 0)
        if nxt < p[].end_idx and not _is_stmt_expr_terminator(
            _p_kind_at(p, a, nxt)
        ):
            _p_emit_trivia_until_s(p, a, nxt)
            p[]._push(_p_expr_bp(p, a, d, _BP_BITAND + 1))
        else:
            p[]._push(
                _p_emit_missing(
                    p,
                    a,
                    d,
                    "E-PARSE-EXPECTED-TYPE",
                    "expected trait after '&'",
                )
            )
    return _p_finish(p, a, SyntaxKind.TRAIT_COMPOSITION, mk)


def _is_where_effect_stop_at(
    p: MutPointer[_SParser, _], a: MutPointer[GreenArena, _], sig: Int
) -> Bool:
    if not _is_effect_kw_ident(a[], p[].tokens[sig]):
        return False
    if a[].token_text(p[].tokens[sig]) != "abi":
        return True
    var lp = sig + 1
    while lp < p[].end_idx and a[].child_kind(p[].tokens[lp]).is_trivia():
        lp += 1
    if lp >= p[].end_idx or _p_kind_at(p, a, lp) != SyntaxKind.L_PAREN:
        return True
    var depth = 1
    var i = lp + 1
    while i < p[].end_idx:
        var ik = _p_kind_at(p, a, i)
        if ik == SyntaxKind.L_PAREN:
            depth += 1
        elif ik == SyntaxKind.R_PAREN:
            depth -= 1
            if depth == 0:
                break
        i += 1
    if depth != 0:
        return True
    var after = i + 1
    while after < p[].end_idx and a[].child_kind(p[].tokens[after]).is_trivia():
        after += 1
    if after >= p[].end_idx:
        return True
    var ak = _p_kind_at(p, a, after)
    return (
        ak == SyntaxKind.COLON
        or ak == SyntaxKind.ARROW
        or ak == SyntaxKind.KW_RAISES
        or ak == SyntaxKind.KW_WHERE
        or ak == SyntaxKind.R_PAREN
        or ak == SyntaxKind.R_BRACKET
        or ak == SyntaxKind.EQUAL
        or ak == SyntaxKind.SEMI
        or _is_effect_kw_ident(a[], p[].tokens[after])
    )


@inline(.never)
def _p_where_clause(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    var mk = p[]._mark()
    while True:
        var sig = _p_peek_sig(p, a, 0)
        if sig >= p[].end_idx:
            break
        var sk = _p_kind_at(p, a, sig)
        if (
            sk == SyntaxKind.COLON
            or sk == SyntaxKind.R_PAREN
            or sk == SyntaxKind.R_BRACKET
            or sk == SyntaxKind.EQUAL
            or sk == SyntaxKind.SEMI
            or sk == SyntaxKind.ARROW
            or sk == SyntaxKind.KW_RAISES
            or _is_where_effect_stop_at(p, a, sig)
        ):
            break
        if sk == SyntaxKind.COMMA:
            if p[].delim_depth > 0:
                break
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            continue
        _p_emit_trivia_until_s(p, a, sig)
        var before = p[].pos
        var imk = p[]._mark()
        p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
        p[]._push(_p_finish(p, a, SyntaxKind.WHERE_ITEM, imk))
        _p_consume_if_stalled(p, a, before)
    return _p_finish(p, a, SyntaxKind.WHERE_CLAUSE, mk)


@inline(.never)
def _p_conformance_list(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    p[].delim_depth += 1
    var mk = p[]._mark()
    _ = _p_consume_s(p, a)

    while True:
        var sig = _p_peek_sig(p, a, 0)
        var sk = _p_kind_at(p, a, sig)
        if sig >= p[].end_idx or sk == SyntaxKind.R_PAREN:
            break
        if sk == SyntaxKind.COMMA:
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            continue
        if sk.is_close_delim():
            break
        _p_emit_trivia_until_s(p, a, sig)
        var before = p[].pos
        var cmk = p[]._mark()
        p[]._push(_p_trait_composition(p, a, d))
        var wsig = _p_peek_sig(p, a, 0)
        if _p_kind_at(p, a, wsig) == SyntaxKind.KW_WHERE:
            _p_emit_trivia_until_s(p, a, wsig)
            _ = _p_consume_s(p, a)
            var csig = _p_peek_sig(p, a, 0)
            var ck = _p_kind_at(p, a, csig)
            if (
                csig < p[].end_idx
                and ck != SyntaxKind.COMMA
                and ck != SyntaxKind.R_PAREN
            ):
                _p_emit_trivia_until_s(p, a, csig)
                p[]._push(_p_where_clause(p, a, d))
        p[]._push(_p_finish(p, a, SyntaxKind.CONFORMANCE_ITEM, cmk))
        _p_consume_if_stalled(p, a, before)

    var fl = _p_finish_close_s(
        p,
        a,
        d,
        SyntaxKind.R_PAREN,
        "E-PARSE-UNCLOSED-DELIM",
        "unclosed conformance list",
    )
    p[].delim_depth -= 1
    return _p_finish(p, a, SyntaxKind.CONFORMANCE_LIST, mk, fl)


@inline(.never)
def _p_return_clause(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    var mk = p[]._mark()
    _ = _p_consume_s(p, a)
    var tsig = _p_peek_sig(p, a, 0)
    var tk = _p_kind_at(p, a, tsig)
    if (
        tsig < p[].end_idx
        and tk != SyntaxKind.COLON
        and tk != SyntaxKind.KW_WHERE
        and tk != SyntaxKind.SEMI
        and tk != SyntaxKind.COMMA
        and tk != SyntaxKind.R_PAREN
        and tk != SyntaxKind.R_BRACKET
        and not _is_effect_kw_ident(a[], p[].tokens[tsig])
    ):
        _p_emit_trivia_until_s(p, a, tsig)
        p[]._push(_p_expr_bp(p, a, d, _BP_MIN))
    else:
        p[]._push(
            _p_emit_missing(
                p,
                a,
                d,
                "E-PARSE-EXPECTED-TYPE",
                "expected return type after '->'",
            )
        )
    return _p_finish(p, a, SyntaxKind.RETURN_CLAUSE, mk)


@inline(.never)
def _p_effect_clause(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    var mk = p[]._mark()
    _ = _p_consume_s(p, a)
    var sig = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, sig) == SyntaxKind.L_PAREN:
        _p_emit_trivia_until_s(p, a, sig)
        p[]._push(_p_arg_list(p, a, d))
    return _p_finish(p, a, SyntaxKind.EFFECT_CLAUSE, mk)


@inline(.never)
def _p_fn_type_expr(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    var mk = p[]._mark()
    _ = _p_consume_s(p, a)
    var sig = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, sig) == SyntaxKind.L_BRACKET:
        _p_emit_trivia_until_s(p, a, sig)
        p[]._push(_p_param_list(p, a, d))
        sig = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, sig) == SyntaxKind.L_PAREN:
        _p_emit_trivia_until_s(p, a, sig)
        p[]._push(_p_param_list(p, a, d))
    while True:
        sig = _p_peek_sig(p, a, 0)
        if sig >= p[].end_idx:
            break
        var sk = _p_kind_at(p, a, sig)
        if sk == SyntaxKind.KW_RAISES:
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            var rs = _p_peek_sig(p, a, 0)
            var rk = _p_kind_at(p, a, rs)
            if (
                rs < p[].end_idx
                and rk != SyntaxKind.ARROW
                and rk != SyntaxKind.COLON
                and rk != SyntaxKind.COMMA
                and rk != SyntaxKind.R_PAREN
                and rk != SyntaxKind.R_BRACKET
                and rk != SyntaxKind.SEMI
                and rk != SyntaxKind.EQUAL
                and not _is_effect_kw_ident(a[], p[].tokens[rs])
            ):
                _p_emit_trivia_until_s(p, a, rs)
                var rmk = p[]._mark()
                p[]._push(_p_expr_bp(p, a, d, _BP_OR))
                p[]._push(_p_finish(p, a, SyntaxKind.RAISES_CLAUSE, rmk))
        elif sk == SyntaxKind.ARROW:
            _p_emit_trivia_until_s(p, a, sig)
            p[]._push(_p_return_clause(p, a, d))
        elif _is_effect_kw_ident(a[], p[].tokens[sig]):
            _p_emit_trivia_until_s(p, a, sig)
            p[]._push(_p_effect_clause(p, a, d))
        else:
            break
    return _p_finish(p, a, SyntaxKind.FN_TYPE_EXPR, mk)


@inline(.never)
def _p_pattern_group(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    p[].delim_depth += 1
    var mk = p[]._mark()
    var open_tok = _p_consume_s(p, a)
    var open_k = a[].child_kind(open_tok)
    var close_k = _matching_close(open_k)
    var saw_comma = False
    while True:
        var sig = _p_peek_sig(p, a, 0)
        var sk = _p_kind_at(p, a, sig)
        if sig >= p[].end_idx or sk == close_k:
            break
        if sk == SyntaxKind.COMMA:
            saw_comma = True
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            continue
        if sk.is_close_delim():
            break
        _p_emit_trivia_until_s(p, a, sig)
        var before = p[].pos
        p[]._push(_p_pattern(p, a, d))
        _p_consume_if_stalled(p, a, before)
    var fl = _p_finish_close_s(
        p,
        a,
        d,
        close_k,
        "E-PARSE-UNCLOSED-DELIM",
        "unclosed pattern delimiter",
    )
    p[].delim_depth -= 1
    var nk = SyntaxKind.LIST_EXPR if open_k == SyntaxKind.L_BRACKET else (
        SyntaxKind.TUPLE_EXPR if saw_comma else SyntaxKind.PAREN_EXPR
    )
    return _p_finish(p, a, nk, mk, fl)


@inline(.never)
def _p_pattern_atom(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    var sig = _p_peek_sig(p, a, 0)
    if sig >= p[].end_idx:
        return _p_emit_missing(
            p, a, d, "E-PARSE-EXPECTED-EXPR", "expected pattern"
        )
    var sk = _p_kind_at(p, a, sig)
    if _is_pattern_binding_kw(sk):
        var nxt = p[].peek_sig_after(a[], sig + 1, 0)
        var nk = _p_kind_at(p, a, nxt)
        if nk.is_ident_like() or nk == SyntaxKind.KW_UNDERSCORE:
            var rmk = p[]._mark()
            _ = _p_consume_s(p, a)
            _p_emit_trivia_until_s(p, a, nxt)
            _ = _p_consume_s(p, a)
            return _p_finish(p, a, SyntaxKind.REF_BINDING_PATTERN, rmk)
    if sk == SyntaxKind.L_PAREN or sk == SyntaxKind.L_BRACKET:
        return _p_pattern_group(p, a, d)
    if sk == SyntaxKind.DOT or sk.is_ident_like():
        var head = _p_prefix(p, a, d, _BP_MIN)
        while True:
            var ds = _p_peek_sig(p, a, 0)
            if _p_kind_at(p, a, ds) != SyntaxKind.DOT:
                break
            var amk = p[]._mark()
            p[]._push(head)
            _p_emit_trivia_until_s(p, a, ds)
            _ = _p_consume_s(p, a)
            var ms = _p_peek_sig(p, a, 0)
            var mk_k = _p_kind_at(p, a, ms)
            if mk_k.is_ident_like() or mk_k.is_keyword():
                _p_emit_trivia_until_s(p, a, ms)
                _ = _p_consume_s(p, a)
                head = _p_finish(p, a, SyntaxKind.ATTR_EXPR, amk)
            else:
                p[]._push(
                    _p_emit_missing(
                        p,
                        a,
                        d,
                        "E-PARSE-EXPECTED-MEMBER",
                        "expected attribute name after '.'",
                    )
                )
                head = _p_finish(
                    p,
                    a,
                    SyntaxKind.ATTR_EXPR,
                    amk,
                    FLAG_IS_MISSING | FLAG_HAS_ERROR,
                )
                break
        var ps = _p_peek_sig(p, a, 0)
        if _p_kind_at(p, a, ps) == SyntaxKind.L_PAREN:
            var cmk = p[]._mark()
            p[]._push(head)
            _p_emit_trivia_until_s(p, a, ps)
            p[]._push(_p_pattern_group(p, a, d))
            return _p_finish(p, a, SyntaxKind.CALL_EXPR, cmk)
        return head
    return _p_expr_bp(p, a, d, _BP_BITAND)


@inline(.never)
def _p_pattern_or(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    var first = _p_pattern_atom(p, a, d)
    var sig = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, sig) != SyntaxKind.PIPE:
        return first
    var mk = p[]._mark()
    p[]._push(first)
    while True:
        sig = _p_peek_sig(p, a, 0)
        if _p_kind_at(p, a, sig) != SyntaxKind.PIPE:
            break
        _p_emit_trivia_until_s(p, a, sig)
        _ = _p_consume_s(p, a)
        var ns = _p_peek_sig(p, a, 0)
        if ns < p[].end_idx and not _is_stmt_expr_terminator(
            _p_kind_at(p, a, ns)
        ):
            _p_emit_trivia_until_s(p, a, ns)
            p[]._push(_p_pattern_atom(p, a, d))
        else:
            p[]._push(
                _p_emit_missing(
                    p,
                    a,
                    d,
                    "E-PARSE-EXPECTED-EXPR",
                    "expected pattern after '|'",
                )
            )
    return _p_finish(p, a, SyntaxKind.OR_PATTERN, mk)


@inline(.never)
def _p_pattern(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
) -> GreenHandle:
    p[].depth += 1
    if p[].depth >= p[].max_depth:
        _p_emit_expr_too_deep(p, d)
        var err = _p_consume_flat_err(p, a)
        p[].depth -= 1
        return err
    var pat = _p_pattern_or(p, a, d)
    var as_sig = _p_peek_sig(p, a, 0)
    if _p_kind_at(p, a, as_sig) == SyntaxKind.KW_AS:
        var amk = p[]._mark()
        p[]._push(pat)
        _p_emit_trivia_until_s(p, a, as_sig)
        _ = _p_consume_s(p, a)
        var nm = _p_peek_sig(p, a, 0)
        if nm < p[].end_idx and _p_kind_at(p, a, nm).is_ident_like():
            _p_emit_trivia_until_s(p, a, nm)
            _ = _p_consume_s(p, a)
        else:
            p[]._push(
                _p_emit_missing(
                    p,
                    a,
                    d,
                    "E-PARSE-EXPECTED-IDENT",
                    "expected pattern alias name after 'as'",
                )
            )
        pat = _p_finish(p, a, SyntaxKind.AS_PATTERN, amk)
    p[].depth -= 1
    return pat


@inline(.never)
def _p_prefix_cold(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
    tok: GreenHandle,
    k: SyntaxKind,
    min_bp: Int,
) -> GreenHandle:
    if (
        k == SyntaxKind.PLUS
        or k == SyntaxKind.MINUS
        or k == SyntaxKind.TILDE
        or k == SyntaxKind.KW_NOT
        or k == SyntaxKind.KW_AWAIT
        or k == SyntaxKind.STAR
        or k == SyntaxKind.STAR_STAR
    ):
        var mk = p[]._mark()
        _ = _p_consume_s(p, a)
        var bp = _BP_UNARY
        var nk = SyntaxKind.UNARY_EXPR
        if k == SyntaxKind.KW_NOT:
            bp = _BP_NOT
        elif k == SyntaxKind.KW_AWAIT:
            bp = _BP_AWAIT
        elif k == SyntaxKind.STAR or k == SyntaxKind.STAR_STAR:
            bp = min_bp if min_bp > _BP_TERNARY else _BP_TERNARY
            nk = SyntaxKind.STARRED_EXPR
        var nxt = _p_peek_sig(p, a, 0)
        if nxt < p[].end_idx and not _is_stmt_expr_terminator(
            _p_kind_at(p, a, nxt)
        ):
            _p_emit_trivia_until_s(p, a, nxt)
            p[]._push(_p_expr_bp(p, a, d, bp))
        else:
            p[]._push(
                _p_emit_missing(
                    p,
                    a,
                    d,
                    "E-PARSE-EXPECTED-EXPR",
                    "expected operand after prefix operator",
                )
            )
        return _p_finish(p, a, nk, mk)
    if k == SyntaxKind.KW_LAMBDA:
        return _p_lambda(p, a, d)
    if p[].is_fn_type_start(a[], p[].pos):
        return _p_fn_type_expr(p, a, d)
    if k == SyntaxKind.KW_REF:
        var nxt = p[].peek_sig_after(a[], p[].pos + 1, 0)
        if _p_kind_at(p, a, nxt) == SyntaxKind.L_BRACKET:
            return _p_ref_type_expr(p, a, d)
    if k == SyntaxKind.DOT:
        var mk = p[]._mark()
        _ = _p_consume_s(p, a)
        var mem_idx = (
            _p_peek_sig(p, a, 0)
            if p[].delim_depth > 0
            else p[].peek_sig_no_nl(a[], p[].pos)
        )
        var mem_k = _p_kind_at(p, a, mem_idx)
        if mem_k.is_ident_like() or mem_k.is_keyword():
            _p_emit_trivia_until_s(p, a, mem_idx)
            _ = _p_consume_s(p, a)
            return _p_finish(p, a, SyntaxKind.DOT_ENUM_EXPR, mk)
        p[]._push(
            _p_emit_missing(
                p,
                a,
                d,
                "E-PARSE-EXPECTED-MEMBER",
                "expected attribute name after '.'",
            )
        )
        return _p_finish(
            p, a, SyntaxKind.ATTR_EXPR, mk, FLAG_IS_MISSING | FLAG_HAS_ERROR
        )
    if k == SyntaxKind.L_BRACKET:
        return _p_list_or_comp(p, a, d)
    if k == SyntaxKind.L_BRACE:
        return _p_brace_or_comp(p, a, d)
    if k.is_string_literal():
        var nxt = p[].peek_sig_after(a[], p[].pos + 1, 0)
        if _p_kind_at(p, a, nxt).is_string_literal():
            var mk = p[]._mark()
            _ = _p_consume_s(p, a)
            while True:
                var ns = _p_peek_sig(p, a, 0)
                if not _p_kind_at(p, a, ns).is_string_literal():
                    break
                _p_emit_trivia_until_s(p, a, ns)
                _ = _p_consume_s(p, a)
            return _p_finish(p, a, SyntaxKind.IMPLICIT_STRING_CONCAT, mk)
        var h = p[].tokens[p[].pos]
        p[].pos += 1
        p[].cur_offset += a[].child_text_len(h)
        p[].cur_line += a[].child_nl_count(h)
        return h
    if _is_intrinsic_kw(k):
        var nxt = p[].peek_sig_after(a[], p[].pos + 1, 0)
        var nk = _p_kind_at(p, a, nxt)
        if nk == SyntaxKind.L_PAREN or nk == SyntaxKind.L_BRACKET:
            var mk = p[]._mark()
            _ = _p_consume_s(p, a)
            while True:
                var ns = _p_peek_sig(p, a, 0)
                var nsk = _p_kind_at(p, a, ns)
                if nsk == SyntaxKind.L_BRACKET:
                    _p_emit_trivia_until_s(p, a, ns)
                    p[]._push(_p_subscript_list(p, a, d))
                elif nsk == SyntaxKind.L_PAREN:
                    _p_emit_trivia_until_s(p, a, ns)
                    p[]._push(_p_arg_list(p, a, d))
                else:
                    break
            return _p_finish(p, a, SyntaxKind.INTRINSIC_EXPR, mk)
    if _is_mlir_intrinsic_name(a[], tok):
        var nxt = p[].peek_sig_after(a[], p[].pos + 1, 0)
        var nk = _p_kind_at(p, a, nxt)
        if (
            nk == SyntaxKind.DOT
            or nk == SyntaxKind.L_BRACKET
            or nk == SyntaxKind.L_PAREN
        ):
            return _p_mlir_expr(p, a, d)
    if k == SyntaxKind.EQUAL:
        p[].unconsumed_eq_pos = p[].pos
        return _p_emit_missing(
            p,
            a,
            d,
            "E-PARSE-EXPECTED-EXPR",
            "unexpected '=' in expression",
        )
    var h = p[].tokens[p[].pos]
    p[].pos += 1
    p[].cur_offset += a[].child_text_len(h)
    p[].cur_line += a[].child_nl_count(h)
    return h


@inline(.never)
def _p_prefix(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
    min_bp: Int = _BP_MIN,
) -> GreenHandle:
    if p[].pos >= p[].end_idx:
        return _p_emit_missing(
            p, a, d, "E-PARSE-EXPECTED-EXPR", "expected expression"
        )
    var tok = p[].tokens[p[].pos]
    var k = a[].child_kind(tok)
    if k == SyntaxKind.L_PAREN:
        return _p_paren(p, a, d)
    if (
        k == SyntaxKind.TOK_IDENT
        or k == SyntaxKind.TOK_INT
        or k == SyntaxKind.TOK_FLOAT
        or k == SyntaxKind.TOK_BACKTICK
    ) and not _is_mlir_intrinsic_name(a[], tok):
        p[].pos += 1
        p[].cur_offset += a[].child_text_len(tok)
        p[].cur_line += a[].child_nl_count(tok)
        return tok
    return _p_prefix_cold(p, a, d, tok, k, min_bp)


@inline(.never)
def _p_expr_bp(
    p: MutPointer[_SParser, _],
    a: MutPointer[GreenArena, _],
    d: MutPointer[List[SyntaxDiagnostic], _],
    min_bp: Int,
) -> GreenHandle:
    p[].depth += 1
    if p[].depth >= p[].max_depth:
        _p_emit_expr_too_deep(p, d)
        var err = _p_consume_flat_err(p, a)
        p[].depth -= 1
        return err

    var lhs = _p_prefix(p, a, d, min_bp)

    while True:
        var sig = _p_peek_sig(p, a, 0)
        if sig >= p[].end_idx:
            break
        var k = a[].child_kind(p[].tokens[sig])

        if k == SyntaxKind.CARET and p[].is_postfix_transfer(a[], sig):
            if _BP_POSTFIX < min_bp:
                break
            var mk = p[]._mark()
            p[]._push(lhs)
            _p_emit_trivia_until_s(p, a, sig)
            _ = _p_consume_s(p, a)
            lhs = _p_finish(p, a, SyntaxKind.TRANSFER_EXPR, mk)
            continue

        if k == SyntaxKind.DOT:
            if _BP_POSTFIX < min_bp:
                break
            lhs = _p_attr(p, a, d, lhs, sig)
            continue

        if k == SyntaxKind.L_PAREN:
            if _BP_POSTFIX < min_bp:
                break
            var mk = p[]._mark()
            p[]._push(lhs)
            _p_emit_trivia_until_s(p, a, sig)
            p[]._push(_p_arg_list(p, a, d))
            lhs = _p_finish(p, a, SyntaxKind.CALL_EXPR, mk)
            continue

        if k == SyntaxKind.L_BRACKET:
            if _BP_POSTFIX < min_bp:
                break
            var mk = p[]._mark()
            p[]._push(lhs)
            _p_emit_trivia_until_s(p, a, sig)
            p[]._push(_p_subscript_list(p, a, d))
            lhs = _p_finish(p, a, SyntaxKind.SUBSCRIPT_EXPR, mk)
            continue

        if k == SyntaxKind.STAR_STAR:
            if _BP_POWER + 1 < min_bp:
                break
            lhs = _p_consume_binary_rhs(p, a, d, lhs, sig, _BP_POWER)
            continue

        if (
            k == SyntaxKind.STAR
            or k == SyntaxKind.AT
            or k == SyntaxKind.SLASH
            or k == SyntaxKind.SLASH_SLASH
            or k == SyntaxKind.PERCENT
        ):
            if _BP_MUL < min_bp:
                break
            lhs = _p_consume_binary_rhs(p, a, d, lhs, sig, _BP_MUL + 1)
            continue

        if k == SyntaxKind.PLUS or k == SyntaxKind.MINUS:
            if _BP_ADD < min_bp:
                break
            lhs = _p_consume_binary_rhs(p, a, d, lhs, sig, _BP_ADD + 1)
            continue

        if k == SyntaxKind.LSHIFT or k == SyntaxKind.RSHIFT:
            if _BP_SHIFT < min_bp:
                break
            lhs = _p_consume_binary_rhs(p, a, d, lhs, sig, _BP_SHIFT + 1)
            continue

        if k == SyntaxKind.AMP:
            if _BP_BITAND < min_bp:
                break
            lhs = _p_consume_binary_rhs(p, a, d, lhs, sig, _BP_BITAND + 1)
            continue
        if k == SyntaxKind.CARET:
            if _BP_BITXOR < min_bp:
                break
            lhs = _p_consume_binary_rhs(p, a, d, lhs, sig, _BP_BITXOR + 1)
            continue
        if k == SyntaxKind.PIPE:
            if _BP_BITOR < min_bp:
                break
            lhs = _p_consume_binary_rhs(p, a, d, lhs, sig, _BP_BITOR + 1)
            continue

        var is_not_in = False
        if k == SyntaxKind.KW_NOT:
            var nxt_k = _p_kind_at(p, a, p[].peek_sig_after(a[], sig + 1, 0))
            if nxt_k == SyntaxKind.KW_IN:
                is_not_in = True
        if _is_simple_cmp_op(k) or is_not_in:
            if _BP_CMP < min_bp:
                break
            lhs = _p_compare_chain(p, a, d, lhs)
            continue

        if k == SyntaxKind.KW_AND:
            if _BP_AND < min_bp:
                break
            lhs = _p_bool_chain(p, a, d, lhs, SyntaxKind.KW_AND, _BP_AND + 1)
            continue
        if k == SyntaxKind.KW_OR:
            if _BP_OR < min_bp:
                break
            lhs = _p_bool_chain(p, a, d, lhs, SyntaxKind.KW_OR, _BP_OR + 1)
            continue

        if k == SyntaxKind.KW_IF:
            if _BP_TERNARY < min_bp:
                break
            lhs = _p_ternary(p, a, d, lhs, sig)
            continue

        if k == SyntaxKind.COLON_EQ:
            if _BP_WALRUS < min_bp:
                break
            lhs = _p_walrus(p, a, d, lhs, sig)
            continue

        break

    p[].depth -= 1
    return lhs


def _s_build_trivia_group(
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


def _s_build_decorator_node(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    indent_cols: Int16,
    flags: UInt16,
    mut diags: List[SyntaxDiagnostic],
    max_depth: Int,
) -> GreenHandle:
    var raw = List[GreenHandle]()
    tokenize_range(arena, bytes, start, end, raw, diags, 0, True)
    var p = _SParser(raw^, UInt32(start), 0, max_depth)
    var kids = List[GreenHandle]()
    p.emit_trivia(arena, kids)
    var at_sig = p.peek_sig(arena, 0)
    if p.kind_at(arena, at_sig) == SyntaxKind.AT:
        _ = p.consume_one(arena, kids)
        var es = p.peek_sig(arena, 0)
        if es < p.end_idx:
            p.emit_trivia_until(arena, es, kids)
            kids.append(p.parse_expr_bp(arena, diags, _BP_MIN))
    while not p.at_end():
        _ = p.consume_one(arena, kids)
    return arena.intern_node(SyntaxKind.DECORATOR, indent_cols, kids, flags)


def _s_build_header_node(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    dec_spans: List[Tuple[Int, Int, Int, UInt16]],
    decl_start: Int,
    decl_end: Int,
    hdr_indent: Int16,
    hdr_flags: UInt16,
    hdr_kind: UInt8,
    parent_hdr_kind: UInt8,
    has_colon_or_inline: Bool,
    suppress_missing_colon: Bool,
    mut diags: List[SyntaxDiagnostic],
    max_depth: Int,
) -> GreenHandle:
    var kids = List[GreenHandle]()
    for di in range(len(dec_spans)):
        var sp = dec_spans[di]
        if sp[2] < 0:
            kids.append(
                _s_build_trivia_group(
                    arena, bytes, sp[0], sp[1], Int16(-sp[2] - 1), sp[3], diags
                )
            )
        else:
            kids.append(
                _s_build_decorator_node(
                    arena,
                    bytes,
                    sp[0],
                    sp[1],
                    Int16(sp[2]),
                    sp[3],
                    diags,
                    max_depth,
                )
            )

    var raw = List[GreenHandle]()
    tokenize_range(arena, bytes, decl_start, decl_end, raw, diags, 0, True)
    var p = _SParser(raw^, UInt32(decl_start), 0, max_depth)
    if _is_decl_with_param_lists(hdr_kind):
        p._parse_decl_header_body(
            arena,
            diags,
            hdr_kind,
            has_colon_or_inline,
            suppress_missing_colon,
            kids,
        )
    elif hdr_kind == HDR_IMPORT:
        p._parse_import_header(arena, diags, kids)
    elif (
        hdr_kind == HDR_DECL_VAR
        or hdr_kind == HDR_DECL_COMPTIME
        or hdr_kind == HDR_DECL_ALIAS
    ):
        p._parse_var_like_header(arena, diags, kids)
    elif hdr_kind == HDR_COMPOUND:
        p._parse_compound_header(
            arena, diags, parent_hdr_kind, has_colon_or_inline, kids
        )
    while not p.at_end():
        _ = p.consume_one(arena, kids)
    return arena.intern_node(SyntaxKind.HEADER, hdr_indent, kids, hdr_flags)


def _s_build_stmt_node(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    indent_cols: Int16,
    flags: UInt16,
    mut diags: List[SyntaxDiagnostic],
    max_depth: Int,
) -> GreenHandle:
    var raw = List[GreenHandle]()
    tokenize_range(arena, bytes, start, end, raw, diags, 0, True)
    var p = _SParser(raw^, UInt32(start), 0, max_depth)
    var kids = List[GreenHandle]()
    p.emit_trivia(arena, kids)
    if not p.at_end():
        kids.append(p._parse_simple_stmt_list(arena, diags))
    while not p.at_end():
        _ = p.consume_one(arena, kids)
    return arena.intern_node(SyntaxKind.STMT_LINE, indent_cols, kids, flags)


def parse_structured_block(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    block_kind: SyntaxKind,
    block_indent: Int16,
    mut diags: List[SyntaxDiagnostic],
    max_expr_nesting_depth: Int = MAX_STRUCTURED_EXPR_DEPTH,
    parent_hdr_kind: UInt8 = HDR_NONE,
) -> GreenHandle:
    """Parse `[start, end)` into a structured `block_kind` node (`MODULE` or `BLOCK`)."""
    var out_end = end
    return parse_structured_block_bounded(
        arena,
        bytes,
        start,
        end,
        block_kind,
        block_indent,
        diags,
        max_expr_nesting_depth,
        parent_hdr_kind,
        -1,
        out_end,
    )


@inline(.never)
def _emit_expr_too_deep_block(
    mut diags: List[SyntaxDiagnostic], start: Int
):
    for di in range(len(diags)):
        if diags[di].code == String(_S_EXPR_TOO_DEEP_CODE):
            return
    diags.append(
        SyntaxDiagnostic(
            String(_S_EXPR_TOO_DEEP_CODE),
            String(_S_EXPR_TOO_DEEP_MSG),
            UInt32(start),
            UInt32(start),
            0,
            0,
        )
    )


@inline(.never)
def _s_recover_deep_block(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    block_kind: SyntaxKind,
    block_indent: Int16,
    mut diags: List[SyntaxDiagnostic],
    parent_indent: Int,
    mut out_end: Int,
) -> GreenHandle:
    var cur_min_indent = Int(block_indent)
    var rec_pos = start
    var flat_end = start
    var last_in_blk_end = -1
    var saw_trivia_run = False
    var tr_start = start
    var hit_dedent = False
    while rec_pos < end:
        var line = scan_logical_line(bytes, rec_pos, end)
        if line.kind == LINE_BLANK or line.kind == LINE_COMMENT:
            if not saw_trivia_run:
                saw_trivia_run = True
                tr_start = line.start
            if (
                line.kind == LINE_COMMENT
                and line.indent_cols >= cur_min_indent
            ):
                last_in_blk_end = line.end
            rec_pos = line.end
            continue
        if parent_indent >= 0 and line.indent_cols <= parent_indent:
            if saw_trivia_run:
                flat_end = (
                    last_in_blk_end
                    if last_in_blk_end > tr_start
                    else tr_start
                )
            else:
                flat_end = line.start
            hit_dedent = True
            break
        saw_trivia_run = False
        last_in_blk_end = -1
        flat_end = line.end
        rec_pos = line.end
    if not hit_dedent and saw_trivia_run:
        if parent_indent >= 0:
            flat_end = (
                last_in_blk_end if last_in_blk_end > tr_start else tr_start
            )
        else:
            flat_end = rec_pos
    var children = List[GreenHandle]()
    if flat_end > start:
        var err_kids = List[GreenHandle]()
        tokenize_range(arena, bytes, start, flat_end, err_kids, diags, 0, False)
        children.append(
            arena.intern_node(
                SyntaxKind.ERROR_NODE, block_indent, err_kids, FLAG_HAS_ERROR
            )
        )
    out_end = flat_end
    return arena.intern_node(block_kind, block_indent, children, FLAG_HAS_ERROR)


def parse_structured_block_bounded(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    block_kind: SyntaxKind,
    block_indent: Int16,
    mut diags: List[SyntaxDiagnostic],
    max_expr_nesting_depth: Int,
    parent_hdr_kind: UInt8,
    parent_indent: Int,
    mut out_end: Int,
    block_depth: Int = 0,
) -> GreenHandle:
    """Parse one indentation block in `PARSE_STRUCTURED` mode, reporting `out_end`."""
    var eff_max = _eff_max_depth(max_expr_nesting_depth)
    var eff_block_max = (
        eff_max
        if eff_max < MAX_STRUCTURED_BLOCK_DEPTH
        else MAX_STRUCTURED_BLOCK_DEPTH
    )
    var cur_depth = block_depth
    if cur_depth >= eff_block_max:
        _emit_expr_too_deep_block(diags, start)
        return _s_recover_deep_block(
            arena,
            bytes,
            start,
            end,
            block_kind,
            block_indent,
            diags,
            parent_indent,
            out_end,
        )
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
                            _s_build_trivia_group(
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
                _s_build_trivia_group(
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
                var bad_s = _line_first_code_pos_safe(
                    bytes, line.start, line.end
                )
                diags.append(
                    SyntaxDiagnostic(
                        "E-PARSE-INDENT",
                        (
                            "statement indentation must match the rest of the"
                            " block; adjust to align"
                        ),
                        UInt32(bad_s),
                        UInt32(min(line.end, bad_s + 1)),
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
                children.append(
                    _s_build_decorator_node(
                        arena,
                        bytes,
                        cur.start,
                        cur.end,
                        Int16(cur.indent_cols),
                        cur.flags,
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
            var fp = _line_first_code_pos_safe(bytes, cur.start, cur.end)
            if _match_kw_at(bytes, fp, cur.end, "__mlir_region"):
                var mt = _scan_header_line_tail_safe(bytes, cur.start, cur.end)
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
                var is_alias_like = (
                    eff_hdr_kind == HDR_DECL_COMPTIME
                    or eff_hdr_kind == HDR_DECL_ALIAS
                )
                var tail = _scan_header_line_tail_safe(
                    bytes, cur.start, hdr_end, is_alias_like
                )
                var has_d0_eq = tail[2]
                var last_sig = tail[3]
                var prev_ends_arrow = tail[4]
                var prev_ends_where = _line_ends_with_kw_safe(
                    bytes, cur.start, hdr_end, "where"
                )
                var prev_ends_raises = _line_ends_with_kw_safe(
                    bytes, cur.start, hdr_end, "raises"
                )
                var in_where = _has_top_level_where_safe(
                    bytes, cur.start, hdr_end
                ) and (
                    is_alias_like
                    or (not prev_ends_arrow and not prev_ends_raises)
                )
                var line0_ends_where_op = (
                    _line_ends_with_where_cont_op_safe(
                        bytes,
                        cur.start,
                        hdr_end,
                        is_alias_like and has_d0_eq,
                    )
                    if (in_where and not has_d0_eq)
                    or (is_alias_like and has_d0_eq)
                    else False
                )
                var prev_ends_bool_op = (
                    in_where and not has_d0_eq and line0_ends_where_op
                )
                var prev_ends_rhs_op = (
                    is_alias_like and has_d0_eq and line0_ends_where_op
                )
                var prev_ends_eq = (
                    is_alias_like
                    and _line_ends_with_single_eq_safe(
                        bytes, cur.start, hdr_end
                    )
                )
                var rhs_if_depth = (
                    _delta_top_level_if_else_safe(
                        bytes, cur.start, hdr_end, True
                    )
                    if (is_alias_like and has_d0_eq)
                    else 0
                )
                if rhs_if_depth < 0:
                    rhs_if_depth = 0
                var cont_pos = hdr_end
                var cont_flags = hdr_flags
                var saw_cont = False
                while cont_pos < end:
                    if _is_decl_with_param_lists(eff_hdr_kind) and (
                        hdr_has_block_colon or hdr_has_inline_suite
                    ):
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
                        if _is_structured_header_continuation(
                            bytes,
                            nxt.start,
                            nxt.end,
                            nxt.indent_cols,
                            hdr_indent,
                            eff_hdr_kind,
                            last_sig,
                            has_d0_eq,
                            prev_ends_arrow,
                            prev_ends_where,
                            prev_ends_raises,
                            in_where,
                            prev_ends_bool_op,
                            prev_ends_eq,
                            prev_ends_rhs_op,
                            rhs_if_depth > 0,
                        ):
                            pending_flags |= nxt.flags
                            hdr_end = nxt.end
                            cont_pos = nxt.end
                            cont_flags = pending_flags
                            saw_cont = True
                            var nt = _scan_header_line_tail_safe(
                                bytes, nxt.start, nxt.end, is_alias_like
                            )
                            if _is_decl_with_param_lists(eff_hdr_kind):
                                hdr_has_block_colon = nt[0]
                                hdr_has_inline_suite = nt[1]
                            var had_d0_eq = has_d0_eq
                            if nt[2]:
                                has_d0_eq = True
                            if is_alias_like and has_d0_eq:
                                rhs_if_depth += _delta_top_level_if_else_safe(
                                    bytes, nxt.start, nxt.end, not had_d0_eq
                                )
                                if rhs_if_depth < 0:
                                    rhs_if_depth = 0
                            if nt[3] != 0:
                                last_sig = nt[3]
                            prev_ends_arrow = nt[4]
                            prev_ends_where = _line_ends_with_kw_safe(
                                bytes, nxt.start, nxt.end, "where"
                            )
                            prev_ends_raises = _line_ends_with_kw_safe(
                                bytes, nxt.start, nxt.end, "raises"
                            )
                            var next_ends_where_op = (
                                _line_ends_with_where_cont_op_safe(
                                    bytes,
                                    nxt.start,
                                    nxt.end,
                                    is_alias_like and has_d0_eq,
                                )
                            )
                            var np = _line_first_code_pos_safe(
                                bytes, nxt.start, nxt.end
                            )
                            if not is_alias_like and (
                                hdr_has_block_colon
                                or hdr_has_inline_suite
                                or prev_ends_arrow
                                or prev_ends_raises
                            ):
                                in_where = False
                            elif _has_top_level_where_safe(
                                bytes, nxt.start, nxt.end
                            ):
                                in_where = True
                            elif is_alias_like:
                                if has_d0_eq:
                                    in_where = False
                            elif _is_non_where_clause_start_safe(
                                bytes, np, nxt.end
                            ):
                                in_where = False
                            prev_ends_bool_op = (
                                in_where
                                and not has_d0_eq
                                and next_ends_where_op
                            )
                            prev_ends_rhs_op = (
                                is_alias_like
                                and has_d0_eq
                                and next_ends_where_op
                            )
                            prev_ends_eq = (
                                is_alias_like
                                and _line_ends_with_single_eq_safe(
                                    bytes, nxt.start, nxt.end
                                )
                            )
                            matched = True
                        break
                    if not matched:
                        break
                if saw_cont:
                    hdr_flags = cont_flags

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
                var kw_pos = _line_first_code_pos_safe(
                    bytes, cur.start, cur.end
                )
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
                var kw_pos = _line_first_code_pos_safe(
                    bytes, cur.start, cur.end
                )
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

            if eff_hdr_kind == HDR_COMPOUND:
                var ep = _line_first_code_pos_safe(bytes, cur.start, cur.end)
                if _match_kw_at(bytes, ep, cur.end, "else"):
                    var ap = _line_first_code_pos_safe(bytes, ep + 4, cur.end)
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

            if hdr_has_inline_suite:
                var cp = _find_top_level_colon_safe(bytes, cur.start, hdr_end)
                if cp >= 0:
                    var af = _line_first_code_pos_safe(bytes, cp + 1, hdr_end)
                    if _match_kw_at(bytes, af, hdr_end, "def"):
                        diags.append(
                            SyntaxDiagnostic(
                                "E-PARSE-INLINE-DEF",
                                "'def' statement must be on its own line",
                                UInt32(af),
                                UInt32(af + 3),
                                0,
                                0,
                            )
                        )

            var node_kind = _hdr_to_node_kind(eff_hdr_kind)
            var item_kids = List[GreenHandle]()
            item_kids.append(
                _s_build_header_node(
                    arena,
                    bytes,
                    dec_spans,
                    cur.start,
                    hdr_end,
                    Int16(hdr_indent),
                    hdr_flags,
                    eff_hdr_kind,
                    parent_hdr_kind,
                    hdr_has_block_colon or hdr_has_inline_suite,
                    suppress_missing_colon,
                    diags,
                    eff_max,
                )
            )
            pos = hdr_end

            if hdr_has_block_colon:
                var peek = peek_next_code_indent(bytes, pos, end)
                if peek[0] and peek[1] > hdr_indent:
                    var body_indent = peek[1]
                    var body_end = pos
                    var blk = parse_structured_block_bounded(
                        arena,
                        bytes,
                        pos,
                        end,
                        SyntaxKind.BLOCK,
                        Int16(body_indent),
                        diags,
                        eff_max,
                        eff_hdr_kind,
                        hdr_indent,
                        body_end,
                        block_depth + 1,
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
        if _is_bare_return_line_safe(bytes, cur.start, cur.end):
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
                    and _is_return_expr_continuation_line_safe(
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
                    if _line_ends_with_continuation_op_safe(
                        bytes, nxt.start, nxt.end, nxt.flags
                    ):
                        continue
                break

        if block_indent == 0 and eff_hdr_kind == HDR_NONE:
            var fp_p = _line_first_code_pos_safe(bytes, cur.start, cur.end)
            if fp_p < cur.end and bytes[fp_p] == UInt8(ord("%")):
                var ap_p = _line_first_code_pos_safe(bytes, fp_p + 1, cur.end)
                if ap_p >= cur.end:
                    diags.append(
                        SyntaxDiagnostic(
                            "E-PARSE-UNEXPECTED-TOKEN",
                            "unexpected token in expression",
                            UInt32(fp_p),
                            UInt32(fp_p + 1),
                            0,
                            0,
                        )
                    )
                    stmt_flags |= FLAG_HAS_ERROR

        children.append(
            _s_build_stmt_node(
                arena,
                bytes,
                cur.start,
                stmt_end,
                Int16(cur.indent_cols),
                stmt_flags,
                diags,
                eff_max,
            )
        )
        pos = stmt_end

    if not exited_early:
        out_end = pos
    return arena.intern_node(block_kind, block_indent, children)


def build_structured_trailing_trivia(
    mut arena: GreenArena,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    mut diags: List[SyntaxDiagnostic],
) -> GreenHandle:
    """Build trailing `TRIVIA_GROUP` slice for incremental region splice."""
    var first = scan_logical_line(bytes, start, end)
    var t_ind = first.indent_cols
    var t_flags = first.flags
    var pos = first.end
    while pos < end:
        var nxt = scan_logical_line(bytes, pos, end)
        t_flags |= nxt.flags
        pos = nxt.end
    return _s_build_trivia_group(
        arena, bytes, start, end, Int16(t_ind), t_flags, diags
    )


def parse_structured_into_arena(
    source: String,
    mut arena: GreenArena,
    mut diags: List[SyntaxDiagnostic],
    max_expr_nesting_depth: Int = MAX_STRUCTURED_EXPR_DEPTH,
) -> GreenHandle:
    """Parse `source` into `arena` as a full structured lossless CST."""
    var bs = source.as_bytes()
    return parse_structured_block(
        arena,
        bs,
        0,
        len(bs),
        SyntaxKind.MODULE,
        0,
        diags,
        max_expr_nesting_depth,
    )
