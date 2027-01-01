"""Lossless CST -> Doc IR lowering and CST-scoped range formatting for `mo_v4.fmt`."""

from std.collections import List, Optional

from mo_v4.base import CancelToken
from mo_v4.syntax import (
    GreenArena,
    GreenHandle,
    GreenTree,
    PARSE_STRUCTURED,
    SyntaxKind,
    parse_source,
)

from .comments import (
    FMT_DIR_OFF,
    FMT_DIR_ON,
    collect_trivia_lines,
    comment_directive,
    extract_line_trailing_comment,
    find_directive_byte_in_trivia,
    is_fmt_off_comment,
    is_fmt_on_comment,
    node_first_inline_fmt_dir,
    node_has_fmt_off_or_on,
    node_has_interior_comment,
    node_has_trailing_fmt_skip,
    trivia_group_has_directive,
    trim_comment_text,
)
from .doc import (
    DOC_BEST_FITTING,
    DOC_CONCAT,
    DOC_DEDENT,
    DOC_EMPTY_LINE,
    DOC_FILL,
    DOC_FLAG_SHOULD_BREAK,
    DOC_GROUP,
    DOC_HARD_LINE,
    DOC_IF_BREAK,
    DOC_INDENT,
    DOC_NONE,
    DOC_RAW_VERBATIM,
    DOC_SOFT_LINE_OR_SPACE,
    DOC_SPACE,
    DOC_TEXT,
    DocBuilder,
)
from .options import (
    FMT_ERR_CANCELLED,
    FMT_ERR_SAFETY,
    FMT_ERR_SYNTAX,
    FormatOptions,
    FormatResult,
)
from .printer import print_doc
from .safety import ends_with_ambiguous_escape, verify_format_safety

# Block item classifications for blank-line parity with `mojo format` (`mblack`)
comptime _ITEM_NONE: UInt8 = 0
comptime _ITEM_TRIVIA: UInt8 = 1
comptime _ITEM_IMPORT: UInt8 = 2
comptime _ITEM_SIMPLE_DECL: UInt8 = 3
comptime _ITEM_COMPOUND_DECL: UInt8 = 4
comptime _ITEM_STMT: UInt8 = 5
comptime _ITEM_CLAUSE: UInt8 = 6

# Delimited list formatting styles
comptime _LIST_CALL_OR_SEQ: UInt8 = 0
comptime _LIST_PARAM: UInt8 = 1
comptime _LIST_SUBSCRIPT: UInt8 = 2
comptime _LIST_CONFORMANCE: UInt8 = 3
comptime _LIST_TUPLE_PAREN: UInt8 = 4
comptime _LIST_TUPLE_BARE: UInt8 = 5
comptime _LIST_IMPORT: UInt8 = 6
comptime _LIST_GROUP_PAREN: UInt8 = 7

# Iterative lowering frame kinds (prevents C-stack overflow on deep nesting)
comptime _FK_DISPATCH: UInt8 = 0
comptime _FK_DELIM_LIST: UInt8 = 1
comptime _FK_PAREN: UInt8 = 2
comptime _FK_NO_SPACE_CHAIN: UInt8 = 3
comptime _FK_BINARY: UInt8 = 4
comptime _FK_UNARY: UInt8 = 5
comptime _FK_DICT_ITEM: UInt8 = 6
comptime _FK_KEYWORD_ARG: UInt8 = 7
comptime _FK_TERNARY: UInt8 = 8
comptime _FK_LAMBDA: UInt8 = 9
comptime _FK_SPACED_SEQ: UInt8 = 10
comptime _FK_SPACED_GROUP: UInt8 = 11
comptime _FK_COMP_EXPR: UInt8 = 12
comptime _FK_INLINE_CMTS: UInt8 = 13
comptime _FK_DELIM_DIR_LIST: UInt8 = 14

# Op codes for iterative `_FK_INLINE_CMTS` lowering
comptime _IL_OP_HARD_LINE: UInt8 = 0
comptime _IL_OP_SPACE: UInt8 = 1
comptime _IL_OP_TEXT: UInt8 = 2
comptime _IL_OP_CHILD: UInt8 = 3
comptime _IL_OP_CONT_END: UInt8 = 4


# ---------------------------------------------------------------------------
# String quote normalization (safe around raw, triple, f/t, bytes, docstrings)
# ---------------------------------------------------------------------------


@always_inline
def _is_quote_byte(b: UInt8) -> Bool:
    return b == UInt8(ord("'")) or b == UInt8(ord('"'))


@always_inline
def _is_eol_byte(b: UInt8) -> Bool:
    return b == UInt8(ord("\n")) or b == UInt8(ord("\r"))


def _parse_str_prefix_and_quote(
    bs: Span[UInt8, _]
) -> Tuple[Int, UInt8, Int, Bool, Bool, Bool]:
    """Return `(prefix_len, quote_byte, delim_len, is_raw, is_interp, ok)`."""
    var n = len(bs)
    var p = 0
    var is_raw = False
    var is_interp = False
    while p < n:
        var c = bs[p]
        if _is_quote_byte(c):
            break
        if c == UInt8(ord("r")) or c == UInt8(ord("R")):
            is_raw = True
        elif (
            c == UInt8(ord("f"))
            or c == UInt8(ord("F"))
            or c == UInt8(ord("t"))
            or c == UInt8(ord("T"))
        ):
            is_interp = True
        p += 1
    if p >= n:
        return (0, UInt8(ord('"')), 1, is_raw, is_interp, False)
    var q = bs[p]
    var dlen = 1
    if p + 2 < n and bs[p + 1] == q and bs[p + 2] == q:
        dlen = 3
    if n < p + dlen * 2:
        return (p, q, dlen, is_raw, is_interp, False)
    # Verify closing delimiter matches
    for i in range(dlen):
        if bs[n - 1 - i] != q:
            return (p, q, dlen, is_raw, is_interp, False)
    return (p, q, dlen, is_raw, is_interp, True)


def normalize_string_token(raw: StringSpan[_], quote_style: String) -> String:
    """Safely normalize string literal quotes according to `quote_style`."""
    if quote_style == "preserve":
        return String(raw)
    var target_q = (
        UInt8(ord("'")) if quote_style == "single" else UInt8(ord('"'))
    )
    var bs = raw.as_bytes()
    var info = _parse_str_prefix_and_quote(bs)
    var p = info[0]
    var orig_q = info[1]
    var dlen = info[2]
    var is_raw = info[3]
    var is_interp = info[4]
    var ok = info[5]
    if not ok or orig_q == target_q:
        return String(raw)

    var n = len(bs)
    var body_start = p + dlen
    var body_end = n - dlen

    # Preserve interpolated f/t strings with `{...}` expressions so nested quotes are safe.
    if is_interp:
        for i in range(body_start, body_end):
            if bs[i] == UInt8(ord("{")):
                return String(raw)

    if dlen == 3:
        # Triple-quoted string/docstring: keep verbatim if raw with trailing `\`,
        # ends with `target_q`, or contains `target_q * 3` inside body.
        if body_end > body_start and bs[body_end - 1] == target_q:
            return String(raw)
        if body_end > body_start and bs[body_end - 1] == UInt8(ord("\\")):
            return String(raw)
        var run = 0
        for i in range(body_start, body_end):
            var c = bs[i]
            if c == target_q:
                run += 1
                if run >= 3:
                    return String(raw)
            else:
                run = 0
            # Avoid rewriting backslash-escaped original triple quotes in non-raw mode
            if c == UInt8(ord("\\")) and i + 1 < body_end and bs[i + 1] == orig_q:
                return String(raw)
        var out = List[UInt8](capacity=n)
        for i in range(p):
            out.append(bs[i])
        for _ in range(3):
            out.append(target_q)
        for i in range(body_start, body_end):
            out.append(bs[i])
        for _ in range(3):
            out.append(target_q)
        return String(unsafe_from_utf8=out)

    # Single-line quote literal
    if is_raw:
        # Never flip raw strings containing target quote, escaped original quote,
        # or trailing odd backslash count.
        var bs_run = 0
        for i in range(body_start, body_end):
            var c = bs[i]
            if c == target_q:
                return String(raw)
            if c == UInt8(ord("\\")):
                bs_run += 1
            else:
                if c == orig_q and (bs_run & 1) == 1:
                    return String(raw)
                bs_run = 0
        if (bs_run & 1) == 1:
            return String(raw)
        var out = List[UInt8](capacity=n)
        for i in range(p):
            out.append(bs[i])
        out.append(target_q)
        for i in range(body_start, body_end):
            out.append(bs[i])
        out.append(target_q)
        return String(unsafe_from_utf8=out)

    # Standard / bytes string: keep original quote if body contains target quote
    # (matches Black / `mojo format`: `'he"llo'` stays single-quoted in double mode).
    for i in range(body_start, body_end):
        if bs[i] == target_q:
            return String(raw)

    var out = List[UInt8](capacity=n)
    for i in range(p):
        out.append(bs[i])
    out.append(target_q)
    var i = body_start
    while i < body_end:
        var c = bs[i]
        if c == UInt8(ord("\\")) and i + 1 < body_end:
            var nxt = bs[i + 1]
            if nxt == orig_q:
                out.append(orig_q)
                i += 2
                continue
            out.append(c)
            out.append(nxt)
            i += 2
            continue
        out.append(c)
        i += 1
    out.append(target_q)
    return String(unsafe_from_utf8=out)


def _try_merge_implicit_strings(
    arena: GreenArena,
    parts: List[GreenHandle],
    opts: FormatOptions,
) -> Optional[String]:
    """Merge adjacent same-prefix plain single-line string literals (matching `mojo format`)."""
    if len(parts) < 2:
        return None
    var ref_prefix = String("")
    var merged = List[UInt8]()
    for i in range(len(parts)):
        var tok = parts[i]
        if not tok.is_token() or not arena.child_kind(tok).is_string_literal():
            return None
        var bs = arena.token_bytes_span(tok)
        var info = _parse_str_prefix_and_quote(bs)
        if not info[5] or info[2] != 1 or info[4]:
            # Skip triple or interpolated f/t strings
            return None
        if arena.child_nl_count(tok) > 0:
            return None
        var norm = normalize_string_token(
            StringSpan(unsafe_from_utf8=bs), opts.quote_style
        )
        var nbs = norm.as_bytes()
        var ninfo = _parse_str_prefix_and_quote(nbs)
        if not ninfo[5] or ninfo[2] != 1:
            return None
        var pref = String(StringSpan(unsafe_from_utf8=nbs[0 : ninfo[0]]))
        if i == 0:
            ref_prefix = pref
            if ninfo[3]:
                return None
            # Only merge plain "" or "b" strings with identical quote char
            if pref != "" and pref != "b" and pref != "B":
                return None
            for k in range(ninfo[0]):
                merged.append(nbs[k])
            merged.append(ninfo[1])
        else:
            if pref != ref_prefix or ninfo[1] != merged[ref_prefix.byte_length()]:
                return None
        if i + 1 < len(parts):
            if ends_with_ambiguous_escape(nbs[ninfo[0] + 1 : len(nbs) - 1]):
                return None
        var bstart = ninfo[0] + 1
        var bend = len(nbs) - 1
        for k in range(bstart, bend):
            merged.append(nbs[k])
    if len(merged) == 0:
        return None
    var qbyte = merged[ref_prefix.byte_length()]
    merged.append(qbyte)
    return String(unsafe_from_utf8=merged)


# ---------------------------------------------------------------------------
# Node classification & spacing predicates
# ---------------------------------------------------------------------------



@always_inline
def _is_simple_slice_atom(arena: GreenArena, h: GreenHandle) -> Bool:
    """Return True if a slice bound is simple enough to omit spaces around `:`."""
    if h.is_token():
        var k = arena.child_kind(h)
        return (
            k == SyntaxKind.TOK_IDENT
            or k == SyntaxKind.TOK_BACKTICK
            or k == SyntaxKind.TOK_INT
            or k == SyntaxKind.TOK_FLOAT
            or k.is_string_literal()
            or k == SyntaxKind.KW_NONE
            or k == SyntaxKind.KW_TRUE
            or k == SyntaxKind.KW_FALSE
        )
    var nk = arena.child_kind(h)
    if nk == SyntaxKind.UNARY_EXPR:
        var n = arena.node_child_count(h)
        var non_triv = 0
        var last = GreenHandle.INVALID
        var op_k = SyntaxKind.TOK_EOF
        for i in range(n):
            var ch = arena.node_child_at(h, i)
            var ck = arena.child_kind(ch)
            if ck.is_trivia():
                continue
            if non_triv == 0:
                op_k = ck
            last = ch
            non_triv += 1
        if non_triv == 2 and (op_k == SyntaxKind.MINUS or op_k == SyntaxKind.PLUS):
            return last.is_token() and (
                arena.child_kind(last) == SyntaxKind.TOK_INT
                or arena.child_kind(last) == SyntaxKind.TOK_FLOAT
                or arena.child_kind(last) == SyntaxKind.TOK_IDENT
            )
    if nk == SyntaxKind.TRANSFER_EXPR:
        return True
    return False


def _compound_clause_kind(arena: GreenArena, node: GreenHandle) -> SyntaxKind:
    if arena.child_kind(node) != SyntaxKind.COMPOUND_STMT:
        return arena.child_kind(node)
    for i in range(arena.node_child_count(node)):
        var ch = arena.node_child_at(node, i)
        if arena.child_kind(ch) == SyntaxKind.HEADER:
            for j in range(arena.node_child_count(ch)):
                var hch = arena.node_child_at(ch, j)
                var hk = arena.child_kind(hch)
                if not hk.is_trivia() and hk != SyntaxKind.TRIVIA_GROUP:
                    return hk
    return SyntaxKind.COMPOUND_STMT


@always_inline
def _is_continuation_clause(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.ELIF_STMT
        or k == SyntaxKind.ELSE_STMT
        or k == SyntaxKind.EXCEPT_STMT
        or k == SyntaxKind.FINALLY_STMT
        or k == SyntaxKind.CASE_STMT
    )


def _classify_block_item(arena: GreenArena, node: GreenHandle) -> UInt8:
    var k = arena.child_kind(node)
    if k == SyntaxKind.TRIVIA_GROUP:
        return _ITEM_TRIVIA
    if k == SyntaxKind.IMPORT_STMT:
        return _ITEM_IMPORT
    if (
        k == SyntaxKind.DECL_COMPTIME
        or k == SyntaxKind.DECL_ALIAS
        or k == SyntaxKind.DECL_VAR
    ):
        return _ITEM_SIMPLE_DECL
    if (
        k == SyntaxKind.DECL_FUNC
        or k == SyntaxKind.DECL_STRUCT
        or k == SyntaxKind.DECL_TRAIT
        or k == SyntaxKind.DECL_ENUM
        or k == SyntaxKind.DECL_UNION
        or k == SyntaxKind.DECL_EXTENSION
    ):
        return _ITEM_COMPOUND_DECL
    if k == SyntaxKind.COMPOUND_STMT:
        var ck = _compound_clause_kind(arena, node)
        if _is_continuation_clause(ck):
            return _ITEM_CLAUSE
        return _ITEM_STMT
    return _ITEM_STMT


def _is_bare_trailing_comma_tuple(arena: GreenArena, node: GreenHandle) -> Bool:
    if arena.child_kind(node) != SyntaxKind.TUPLE_EXPR:
        return False
    var first_tk = SyntaxKind.TOK_EOF
    var last_tk = SyntaxKind.TOK_EOF
    for tj in range(arena.node_child_count(node)):
        var tch = arena.node_child_at(node, tj)
        var tek = arena.child_kind(tch)
        if (
            tek.is_trivia()
            or tek == SyntaxKind.TRIVIA_GROUP
            or tek == SyntaxKind.MISSING
            or tek == SyntaxKind.TOK_EOF
        ):
            continue
        if first_tk == SyntaxKind.TOK_EOF:
            first_tk = tek
        last_tk = tek
    return first_tk != SyntaxKind.L_PAREN and last_tk == SyntaxKind.COMMA


def _is_bare_tuple_decl(arena: GreenArena, node: GreenHandle) -> Bool:
    """Return True if `node` is a `DECL_COMPTIME`/`DECL_ALIAS` ending in a bare trailing-comma tuple."""
    var nk = arena.child_kind(node)
    if nk != SyntaxKind.DECL_COMPTIME and nk != SyntaxKind.DECL_ALIAS:
        return False
    for i in range(arena.node_child_count(node)):
        var sub = arena.node_child_at(node, i)
        if arena.child_kind(sub) == SyntaxKind.HEADER:
            var last_sig = GreenHandle.INVALID
            for j in range(arena.node_child_count(sub)):
                var ch = arena.node_child_at(sub, j)
                var ck = arena.child_kind(ch)
                if (
                    ck.is_trivia()
                    or ck == SyntaxKind.TRIVIA_GROUP
                    or ck == SyntaxKind.MISSING
                    or ck == SyntaxKind.TOK_EOF
                ):
                    continue
                last_sig = ch
            return last_sig.is_valid() and _is_bare_trailing_comma_tuple(
                arena, last_sig
            )
    return False


def _is_str_cont_return_stmt(arena: GreenArena, node: GreenHandle) -> Bool:
    """Return True if `node` is a `return`/`yield` `STMT_LINE` ending in a string literal."""
    if arena.child_kind(node) != SyntaxKind.STMT_LINE:
        return False
    for i in range(arena.node_child_count(node)):
        var ch = arena.node_child_at(node, i)
        var k = arena.child_kind(ch)
        if k.is_trivia() or k == SyntaxKind.TRIVIA_GROUP:
            continue
        if k == SyntaxKind.RETURN_STMT or k == SyntaxKind.YIELD_STMT:
            var last_sig = GreenHandle.INVALID
            for j in range(arena.node_child_count(ch)):
                var ech = arena.node_child_at(ch, j)
                var ek = arena.child_kind(ech)
                if (
                    ek.is_trivia()
                    or ek == SyntaxKind.TRIVIA_GROUP
                    or ek == SyntaxKind.MISSING
                    or ek == SyntaxKind.TOK_EOF
                ):
                    continue
                last_sig = ech
            if last_sig.is_valid():
                var lk = arena.child_kind(last_sig)
                return lk.is_string_literal() or lk == SyntaxKind.IMPLICIT_STRING_CONCAT
        return False
    return False


def _str_cont_return_last_indent(arena: GreenArena, node: GreenHandle) -> Int:
    """Return leading indent column (8-col tab stops) of the continuation string line in a `return`/`yield` `STMT_LINE`, or -1."""
    if arena.child_kind(node) != SyntaxKind.STMT_LINE:
        return -1
    for i in range(arena.node_child_count(node)):
        var ch = arena.node_child_at(node, i)
        var k = arena.child_kind(ch)
        if k.is_trivia() or k == SyntaxKind.TRIVIA_GROUP:
            continue
        if k == SyntaxKind.RETURN_STMT or k == SyntaxKind.YIELD_STMT:
            var at_ls = True
            var cur_ind = 0
            var saw_nl = False
            var last_str_ind = -1
            for j in range(arena.node_child_count(ch)):
                var ech = arena.node_child_at(ch, j)
                var ek = arena.child_kind(ech)
                if ek == SyntaxKind.TOK_NEWLINE:
                    saw_nl = True
                    at_ls = True
                    cur_ind = 0
                    continue
                if ek == SyntaxKind.TOK_WS:
                    if at_ls:
                        var wbs = arena.token_bytes_span(ech)
                        for wi in range(len(wbs)):
                            if wbs[wi] == UInt8(ord("\t")):
                                cur_ind = (cur_ind // 8 + 1) * 8
                            else:
                                cur_ind += 1
                    continue
                if ek.is_trivia() or ek == SyntaxKind.TRIVIA_GROUP:
                    at_ls = False
                    continue
                if ek == SyntaxKind.MISSING or ek == SyntaxKind.TOK_EOF:
                    continue
                if saw_nl and at_ls and (
                    ek.is_string_literal()
                    or ek == SyntaxKind.IMPLICIT_STRING_CONCAT
                ):
                    last_str_ind = cur_ind
                at_ls = False
            return last_str_ind
        return -1
    return -1


def _str_cont_comment_indents(
    c_col: Int,
    cont_stack: List[Int],
    cont_rank_levels: List[Int],
    next_is_cont: Bool,
    next_cont_ind: Int,
) -> Int:
    """Compute extra indent levels for a bare-`return` continuation comment matching `safety.mojo` `pw_lo`/`pw_hi`."""
    var n = len(cont_stack)
    if n == 0:
        return 1 if next_is_cont else 0
    if c_col >= cont_stack[n - 1]:
        return _str_cont_rank_of(cont_rank_levels, cont_stack[n - 1])
    var k = 0
    while k < n and cont_stack[k] <= c_col:
        k += 1
    if (
        next_is_cont
        and next_cont_ind >= cont_stack[k]
        and (k == 0 or c_col > cont_stack[k - 1])
    ):
        return _str_cont_rank_of(cont_rank_levels, cont_stack[k])
    if k > 0:
        return _str_cont_rank_of(cont_rank_levels, cont_stack[k - 1])
    return 0


def _collect_str_cont_ranks(
    arena: GreenArena,
    block_node: GreenHandle,
    start_idx: Int,
    last_idx: Int,
    ret_ind: Int,
    first_s_ind: Int,
) -> List[Int]:
    """Collect sorted distinct indent columns of a bare-`return` string continuation chain."""
    var ranks = List[Int]()
    if first_s_ind > ret_ind:
        ranks.append(first_s_ind)
    var scan = start_idx + 1
    while scan <= last_idx:
        var ch = arena.node_child_at(block_node, scan)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TRIVIA_GROUP:
            scan += 1
            continue
        if ck == SyntaxKind.STMT_LINE and _is_string_expr_stmt_line(arena, ch):
            var ni = Int(arena.node_indent_cols(ch))
            if ni > ret_ind:
                var found = False
                for ri in range(len(ranks)):
                    if ranks[ri] == ni:
                        found = True
                        break
                    if ni < ranks[ri]:
                        ranks.insert(ri, ni)
                        found = True
                        break
                if not found:
                    ranks.append(ni)
                scan += 1
                continue
        break
    return ranks^


def _str_cont_rank_of(ranks: List[Int], ind: Int) -> Int:
    for i in range(len(ranks)):
        if ranks[i] == ind:
            return i + 1
    return 1


def _find_str_cont_chain_end(
    arena: GreenArena,
    block_node: GreenHandle,
    root_idx: Int,
    last_idx: Int,
    ret_ind: Int,
) -> Int:
    """Return index of the last continuation string `STMT_LINE` belonging to
    the bare-`return`/`yield` chain starting at `root_idx`."""
    var end_idx = root_idx
    var scan = root_idx + 1
    while scan <= last_idx:
        var sub = arena.node_child_at(block_node, scan)
        var sk = arena.child_kind(sub)
        if sk == SyntaxKind.TRIVIA_GROUP:
            scan += 1
            continue
        if sk == SyntaxKind.STMT_LINE and _is_string_expr_stmt_line(arena, sub):
            if Int(arena.node_indent_cols(sub)) > ret_ind:
                end_idx = scan
                scan += 1
                continue
        break
    return end_idx


def _str_cont_chain_has_skip(
    arena: GreenArena,
    block_node: GreenHandle,
    root_idx: Int,
    end_idx: Int,
) -> Bool:
    """Return True if any statement node in `[root_idx, end_idx]` carries `# fmt: skip`."""
    for k in range(root_idx, end_idx + 1):
        var sub = arena.node_child_at(block_node, k)
        if arena.child_kind(sub) != SyntaxKind.TRIVIA_GROUP:
            if node_has_trailing_fmt_skip(arena, sub):
                return True
    return False


def _trailing_cont_comments_end(
    arena: GreenArena,
    trivia_node: GreenHandle,
    trivia_start: Int,
    ret_ind: Int,
) -> Tuple[Int, Int]:
    """Return `(end_byte, count)` of leading comment lines in `trivia_node`
    indented strictly past `ret_ind` (8-col tab stops) before any `# fmt: off`/`on`."""
    var stack = List[GreenHandle](capacity=16)
    stack.append(trivia_node)
    var cur_byte = trivia_start
    var at_ls = True
    var line_col = 0
    var pending_cmt_eol = False
    var last_end = trivia_start
    var count = 0
    while len(stack) > 0:
        var cur = stack.pop()
        if cur.is_token():
            var tk = arena.child_kind(cur)
            var tlen = Int(arena.child_text_len(cur))
            if tk == SyntaxKind.TOK_WS:
                if pending_cmt_eol:
                    last_end = cur_byte + tlen
                elif at_ls:
                    var wbs = arena.token_bytes_span(cur)
                    for wi in range(len(wbs)):
                        if wbs[wi] == UInt8(ord("\t")):
                            line_col = (line_col // 8 + 1) * 8
                        else:
                            line_col += 1
            elif tk == SyntaxKind.TOK_COMMENT:
                var d = comment_directive(arena, cur)
                if d == FMT_DIR_OFF or d == FMT_DIR_ON or line_col <= ret_ind:
                    break
                count += 1
                last_end = cur_byte + tlen
                pending_cmt_eol = True
                at_ls = False
            elif tk == SyntaxKind.TOK_NEWLINE:
                if pending_cmt_eol:
                    last_end = cur_byte + tlen
                    pending_cmt_eol = False
                line_col = 0
                at_ls = True
            cur_byte += tlen
            continue
        var clen = arena.node_child_count(cur)
        for ci in range(clen - 1, -1, -1):
            stack.append(arena.node_child_at(cur, ci))
    return (last_end, count)


def _is_string_expr_stmt_line(arena: GreenArena, node: GreenHandle) -> Bool:
    """Return True if `node` is a `STMT_LINE` containing an `EXPR_STMT` starting with a string literal."""
    if arena.child_kind(node) != SyntaxKind.STMT_LINE:
        return False
    for i in range(arena.node_child_count(node)):
        var ch = arena.node_child_at(node, i)
        var k = arena.child_kind(ch)
        if k.is_trivia() or k == SyntaxKind.TRIVIA_GROUP:
            continue
        if k == SyntaxKind.EXPR_STMT:
            for j in range(arena.node_child_count(ch)):
                var ech = arena.node_child_at(ch, j)
                var ek = arena.child_kind(ech)
                if ek.is_trivia() or ek == SyntaxKind.TRIVIA_GROUP:
                    continue
                return ek.is_string_literal() or ek == SyntaxKind.IMPLICIT_STRING_CONCAT
        return False
    return False


def _collect_trivia_line_indents_rec(
    arena: GreenArena,
    node: GreenHandle,
    tab_size: Int,
    mut cur_ind: Int,
    mut at_line_start: Bool,
    mut out: List[Int],
):
    if not node.is_node():
        return
    var tw = tab_size if tab_size > 0 else 4
    for i in range(arena.node_child_count(node)):
        var ch = arena.node_child_at(node, i)
        var k = arena.child_kind(ch)
        if k == SyntaxKind.TOK_WS:
            if at_line_start:
                var wbs = arena.token_bytes_span(ch)
                for wi in range(len(wbs)):
                    if wbs[wi] == UInt8(ord("\t")):
                        cur_ind = (cur_ind // tw + 1) * tw
                    else:
                        cur_ind += 1
        elif k == SyntaxKind.TOK_COMMENT:
            out.append(cur_ind)
            at_line_start = False
        elif k == SyntaxKind.TOK_NEWLINE:
            cur_ind = 0
            at_line_start = True
        elif k == SyntaxKind.TRIVIA_GROUP:
            _collect_trivia_line_indents_rec(
                arena, ch, tab_size, cur_ind, at_line_start, out
            )


def _collect_trivia_line_indents(
    arena: GreenArena, node: GreenHandle, tab_size: Int
) -> List[Int]:
    """Return the column indent of each `TOK_COMMENT` emitted by `collect_trivia_lines`."""
    var out = List[Int]()
    var cur_ind = 0
    var at_line_start = True
    _collect_trivia_line_indents_rec(
        arena, node, tab_size, cur_ind, at_line_start, out
    )
    return out^


def _is_bare_yield_stmt_line(arena: GreenArena, node: GreenHandle) -> Bool:
    """Return True if `node` is a bare `yield`/`return`, `return`/`yield` with a
    newline after the keyword, or a `return`/`yield` ending in a bare trailing-comma tuple.
    """
    if arena.child_kind(node) != SyntaxKind.STMT_LINE:
        return False
    for i in range(arena.node_child_count(node)):
        var ch = arena.node_child_at(node, i)
        var k = arena.child_kind(ch)
        if k.is_trivia() or k == SyntaxKind.TRIVIA_GROUP:
            continue
        if k == SyntaxKind.YIELD_STMT or k == SyntaxKind.RETURN_STMT:
            var sigs = 0
            var saw_kw = False
            var saw_nl_after_kw = False
            var last_sig = GreenHandle.INVALID
            for j in range(arena.node_child_count(ch)):
                var ech = arena.node_child_at(ch, j)
                var ek = arena.child_kind(ech)
                if ek == SyntaxKind.TOK_NEWLINE:
                    if saw_kw:
                        saw_nl_after_kw = True
                    continue
                if ek.is_trivia() or ek == SyntaxKind.TRIVIA_GROUP or ek == SyntaxKind.MISSING or ek == SyntaxKind.TOK_EOF:
                    continue
                if ek == SyntaxKind.KW_YIELD or ek == SyntaxKind.KW_RETURN:
                    saw_kw = True
                else:
                    last_sig = ech
                sigs += 1
            if not saw_kw:
                return False
            if (k == SyntaxKind.YIELD_STMT or k == SyntaxKind.RETURN_STMT) and sigs == 1:
                return True
            if saw_nl_after_kw:
                return True
            if last_sig.is_valid() and _is_bare_trailing_comma_tuple(arena, last_sig):
                return True
            return False
        return False
    return False


def _is_comptime_match_decl(arena: GreenArena, node: GreenHandle) -> Bool:
    if arena.child_kind(node) != SyntaxKind.DECL_COMPTIME:
        return False
    for i in range(arena.node_child_count(node)):
        var sub = arena.node_child_at(node, i)
        if arena.child_kind(sub) == SyntaxKind.HEADER:
            for j in range(arena.node_child_count(sub)):
                if arena.child_kind(arena.node_child_at(sub, j)) == SyntaxKind.KW_MATCH:
                    return True
    return False


def _is_docstring_stmt(arena: GreenArena, node: GreenHandle) -> Bool:
    if arena.child_kind(node) != SyntaxKind.STMT_LINE:
        return False
    for i in range(arena.node_child_count(node)):
        var ch = arena.node_child_at(node, i)
        var k = arena.child_kind(ch)
        if k.is_trivia():
            continue
        if k == SyntaxKind.EXPR_STMT:
            for j in range(arena.node_child_count(ch)):
                var ech = arena.node_child_at(ch, j)
                var ek = arena.child_kind(ech)
                if ek.is_trivia():
                    continue
                return ek.is_string_literal()
        return False
    return False



def _has_syntax_flag_in_node(arena: GreenArena, node: GreenHandle) -> Bool:
    if not node.is_node():
        return False
    var n = arena.node_child_count(node)
    for i in range(n):
        var k = arena.child_kind(arena.node_child_at(node, i))
        if k == SyntaxKind.ERROR_NODE or k == SyntaxKind.MISSING_NODE:
            return True
    return False


def _slice_trim_trailing_eol(bytes: Span[UInt8, _], start: Int, end: Int) -> Tuple[Int, Int]:
    var e = end
    if e > start and bytes[e - 1] == UInt8(ord("\n")):
        e -= 1
        if e > start and bytes[e - 1] == UInt8(ord("\r")):
            e -= 1
    elif e > start and bytes[e - 1] == UInt8(ord("\r")):
        e -= 1
    return (start, e)


def _strip_leading_hws(bytes: Span[UInt8, _], start: Int, end: Int) -> Int:
    var s = start
    while s < end and (
        bytes[s] == UInt8(ord(" ")) or bytes[s] == UInt8(ord("\t"))
    ):
        s += 1
    return s


# ---------------------------------------------------------------------------
# Lossless token-run fallback (for ERROR_NODE / unknown shapes)
# ---------------------------------------------------------------------------


def _emit_token_text(
    arena: GreenArena,
    tok: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
) -> Int32:
    var k = arena.child_kind(tok)
    if k.is_string_literal():
        var bs = arena.token_bytes_span(tok)
        var span = StringSpan(unsafe_from_utf8=bs)
        if arena.child_nl_count(tok) > 0:
            var norm_ml = normalize_string_token(span, opts.quote_style)
            return doc.raw_verbatim(norm_ml)
        return doc.text(normalize_string_token(span, opts.quote_style))
    if k == SyntaxKind.TOK_COMMENT:
        return doc.text(trim_comment_text(arena, tok, opts.trim_trailing_whitespace))
    var bs = arena.token_bytes_span(tok)
    if arena.child_nl_count(tok) > 0:
        return doc.raw_verbatim_bytes(bs)
    return doc.text_bytes(bs)


def _collect_tokens_verbatim(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    mut parts: List[Int32],
):
    if node.is_token():
        var k = arena.child_kind(node)
        if k == SyntaxKind.MISSING or k == SyntaxKind.TOK_EOF:
            return
        if k == SyntaxKind.TOK_NEWLINE:
            parts.append(doc.hard_line())
        else:
            parts.append(_emit_token_text(arena, node, doc, opts))
        return
    for i in range(arena.node_child_count(node)):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
            continue
        if ch.is_token():
            if ck == SyntaxKind.TOK_NEWLINE:
                parts.append(doc.hard_line())
            else:
                parts.append(_emit_token_text(arena, ch, doc, opts))
        else:
            _collect_tokens_verbatim(arena, ch, doc, opts, cancel, parts)


def _lower_tokens_verbatim(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    strip_trailing_nl: Bool = False,
) -> Int32:
    """Emit every leaf token of `node` losslessly (used for error/unknown nodes)."""
    if node.is_token():
        var k = arena.child_kind(node)
        if k == SyntaxKind.MISSING or k == SyntaxKind.TOK_EOF:
            return doc.empty()
        if strip_trailing_nl and k == SyntaxKind.TOK_NEWLINE:
            return doc.empty()
        return _emit_token_text(arena, node, doc, opts)
    var parts = List[Int32]()
    _collect_tokens_verbatim(arena, node, doc, opts, cancel, parts)
    if strip_trailing_nl and len(parts) > 0:
        if doc.elems[Int(parts[len(parts) - 1])].kind == DOC_HARD_LINE:
            _ = parts.pop()
    return doc.concat(parts)


def _has_internal_unescaped_newline(
    arena: GreenArena, node: GreenHandle
) -> Bool:
    """Return True if `node` has a direct unescaped `TOK_NEWLINE` between code children."""
    var n = arena.node_child_count(node)
    var saw_code = False
    var saw_cont = False
    var saw_nl_after_code = False
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_WS or ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
            continue
        if ck == SyntaxKind.TOK_CONTINUATION:
            saw_cont = True
            continue
        if ck == SyntaxKind.TOK_NEWLINE:
            if saw_code and not saw_cont:
                saw_nl_after_code = True
            saw_cont = False
            continue
        saw_cont = False
        if ck == SyntaxKind.TOK_COMMENT or ck == SyntaxKind.TRIVIA_GROUP:
            continue
        if saw_nl_after_code:
            return True
        saw_code = True
    return False


def _is_empty_doc(doc: DocBuilder, id: Int32) -> Bool:
    if id == DOC_NONE:
        return True
    var el = doc.elems[Int(id)]
    if el.kind == DOC_TEXT and el.b == 0:
        return True
    if el.kind == DOC_CONCAT and el.b == 0:
        return True
    return False


# ---------------------------------------------------------------------------
# Delimited list extraction & lowering
# ---------------------------------------------------------------------------


@fieldwise_init
struct _ListEntry(Copyable, Movable):
    var handle: GreenHandle
    var has_comma: Bool
    var saw_nl_after: Bool
    var leading_comments: List[GreenHandle]
    var inline_comment: Optional[GreenHandle]

    def __init__(out self, *, copy: Self):
        self.handle = copy.handle
        self.has_comma = copy.has_comma
        self.saw_nl_after = copy.saw_nl_after
        self.leading_comments = copy.leading_comments.copy()
        self.inline_comment = copy.inline_comment


@fieldwise_init
struct _ListFrameState(Copyable, Movable):
    var open_str: String
    var close_str: String
    var style: UInt8
    var open_valid: Bool
    var close_valid: Bool
    var entries: List[_ListEntry]
    var pending_comments: List[GreenHandle]
    var open_inline: Optional[GreenHandle]
    var has_any_comment: Bool
    var has_dangling_close_comments: Bool
    var trailing_comma_present: Bool
    var total_commas: Int
    var delim_depth: Int
    var indent_bare_cont: Bool

    def __init__(out self, *, copy: Self):
        self.open_str = copy.open_str
        self.close_str = copy.close_str
        self.style = copy.style
        self.open_valid = copy.open_valid
        self.close_valid = copy.close_valid
        self.entries = copy.entries.copy()
        self.pending_comments = copy.pending_comments.copy()
        self.open_inline = copy.open_inline
        self.has_any_comment = copy.has_any_comment
        self.has_dangling_close_comments = copy.has_dangling_close_comments
        self.trailing_comma_present = copy.trailing_comma_present
        self.total_commas = copy.total_commas
        self.delim_depth = copy.delim_depth
        self.indent_bare_cont = copy.indent_bare_cont


@fieldwise_init
struct _LowerFrame(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var kind: UInt8
    var expanded: Bool
    var node: GreenHandle
    var out_slot: Int32
    var child_slot_base: Int32
    var child_count: Int32
    var delim_depth: Int32
    var aux_idx: Int32


@fieldwise_init
struct _CompFrameState(Copyable, Movable):
    var open_str: StaticString
    var close_str: StaticString
    var inner_depth: Int32
    var is_clause: List[Bool]

    def __init__(out self, *, copy: Self):
        self.open_str = copy.open_str
        self.close_str = copy.close_str
        self.inner_depth = copy.inner_depth
        self.is_clause = copy.is_clause.copy()


@fieldwise_init
struct _InlineOp(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var kind: UInt8
    var in_cont: Bool
    var idx: Int32


@fieldwise_init
struct _InlineFrameState(Copyable, Movable):
    var ops: List[_InlineOp]
    var texts: List[String]
    var indent_continuations: Bool

    def __init__(out self, *, copy: Self):
        self.ops = copy.ops.copy()
        self.texts = copy.texts.copy()
        self.indent_continuations = copy.indent_continuations


@fieldwise_init
struct _DelimDirLine(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var keep_raw: Bool
    var is_first_line: Bool
    var first_is_close: Bool
    var lines_done: Int32
    var raw_idx: Int32
    var op_start: Int32
    var op_end: Int32


@fieldwise_init
struct _DelimDirFrameState(Copyable, Movable):
    var lines: List[_DelimDirLine]
    var ops: List[_InlineOp]
    var texts: List[String]
    var raw_chunks: List[List[UInt8]]

    def __init__(out self, *, copy: Self):
        self.lines = copy.lines.copy()
        self.ops = copy.ops.copy()
        self.texts = copy.texts.copy()
        self.raw_chunks = copy.raw_chunks.copy()


def _extract_list_state(
    arena: GreenArena,
    node: GreenHandle,
    open_str: StaticString,
    close_str: StaticString,
    style: UInt8,
    delim_depth: Int,
    indent_bare_cont: Bool = True,
) -> _ListFrameState:
    var n = arena.node_child_count(node)
    var open_tok = GreenHandle.INVALID
    var close_tok = GreenHandle.INVALID
    var open_idx = -1
    var close_idx = n

    if style != _LIST_TUPLE_BARE:
        for i in range(n):
            var ch = arena.node_child_at(node, i)
            var ck = arena.child_kind(ch)
            if ck.is_open_delim():
                open_tok = ch
                open_idx = i
                break
        var j = n - 1
        while j > open_idx:
            var ch = arena.node_child_at(node, j)
            var ck = arena.child_kind(ch)
            if ck.is_close_delim():
                close_tok = ch
                close_idx = j
                break
            j -= 1

    var entries = List[_ListEntry]()
    var pending_comments = List[GreenHandle]()
    var open_inline: Optional[GreenHandle] = None
    var saw_nl_since_open = False
    var saw_nl_since_last_item = False
    var has_any_comment = False
    var total_commas = 0
    var trailing_comma_present = False
    var start_i = open_idx + 1 if open_idx >= 0 else 0

    for i in range(start_i, close_idx):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_WS or ck == SyntaxKind.TOK_CONTINUATION:
            continue
        if ck == SyntaxKind.TOK_NEWLINE:
            saw_nl_since_open = True
            saw_nl_since_last_item = True
            if len(entries) > 0:
                entries[len(entries) - 1].saw_nl_after = True
            continue
        if ck == SyntaxKind.TOK_COMMENT:
            has_any_comment = True
            if len(entries) == 0 and not saw_nl_since_open and not open_inline:
                open_inline = ch
            elif (
                len(entries) > 0
                and not saw_nl_since_last_item
                and not entries[len(entries) - 1].inline_comment
            ):
                entries[len(entries) - 1].inline_comment = ch
            else:
                pending_comments.append(ch)
            continue
        if ck == SyntaxKind.TRIVIA_GROUP:
            var tl = collect_trivia_lines(arena, ch)
            for ti in range(len(tl[0])):
                has_any_comment = True
                var tc = tl[0][ti].comment
                if (
                    ti == 0
                    and len(entries) == 0
                    and not saw_nl_since_open
                    and not open_inline
                ):
                    open_inline = tc
                elif (
                    ti == 0
                    and len(entries) > 0
                    and not saw_nl_since_last_item
                    and not entries[len(entries) - 1].inline_comment
                ):
                    entries[len(entries) - 1].inline_comment = tc
                else:
                    pending_comments.append(tc)
            saw_nl_since_open = True
            saw_nl_since_last_item = True
            if len(entries) > 0:
                entries[len(entries) - 1].saw_nl_after = True
            continue
        if ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
            continue
        if ck == SyntaxKind.COMMA:
            total_commas += 1
            if len(entries) > 0:
                entries[len(entries) - 1].has_comma = True
            trailing_comma_present = True
            continue
        entries.append(
            _ListEntry(ch, False, False, pending_comments.copy(), None)
        )
        pending_comments.clear()
        saw_nl_since_open = True
        saw_nl_since_last_item = False
        trailing_comma_present = False

    return _ListFrameState(
        String(open_str),
        String(close_str),
        style,
        open_tok.is_valid(),
        close_tok.is_valid(),
        entries^,
        pending_comments^,
        open_inline,
        has_any_comment,
        len(pending_comments) > 0,
        trailing_comma_present,
        total_commas,
        delim_depth,
        indent_bare_cont,
    )


def _assemble_empty_list(
    arena: GreenArena,
    st: _ListFrameState,
    mut doc: DocBuilder,
    opts: FormatOptions,
) -> Int32:
    var open_out = (
        doc.text(st.open_str)
        if st.style != _LIST_TUPLE_BARE and st.open_valid
        else doc.empty()
    )
    var close_out = (
        doc.text(st.close_str)
        if st.style != _LIST_TUPLE_BARE and st.close_valid
        else doc.empty()
    )
    if not st.has_any_comment:
        if st.trailing_comma_present and st.total_commas > 0:
            return doc.triple(open_out, doc.text(","), close_out)
        return doc.pair(open_out, close_out)
    var inner = List[Int32]()
    if st.open_inline:
        inner.append(
            doc.line_suffix(
                doc.text(
                    "  "
                    + trim_comment_text(
                        arena,
                        st.open_inline.value(),
                        opts.trim_trailing_whitespace,
                    )
                )
            )
        )
    inner.append(doc.hard_line())
    for ci in range(len(st.pending_comments)):
        inner.append(
            doc.text(
                trim_comment_text(
                    arena, st.pending_comments[ci], opts.trim_trailing_whitespace
                )
            )
        )
        if ci + 1 < len(st.pending_comments):
            inner.append(doc.hard_line())
    var out_parts = List[Int32]()
    out_parts.append(open_out)
    out_parts.append(doc.indent(doc.concat(inner)))
    out_parts.append(doc.hard_line())
    out_parts.append(close_out)
    return doc.group(doc.concat(out_parts), should_break=True)


def _no_space_between_non_comma_items(prev_k: SyntaxKind, next_k: SyntaxKind) -> Bool:
    if (
        next_k == SyntaxKind.COLON
        or next_k == SyntaxKind.DOT
        or next_k == SyntaxKind.PARAM_LIST
        or next_k == SyntaxKind.SUBSCRIPT_LIST
        or next_k == SyntaxKind.ARG_LIST
        or next_k == SyntaxKind.R_PAREN
        or next_k == SyntaxKind.R_BRACKET
        or next_k == SyntaxKind.R_BRACE
    ):
        return True
    if (
        prev_k == SyntaxKind.DOT
        or prev_k == SyntaxKind.L_PAREN
        or prev_k == SyntaxKind.L_BRACKET
        or prev_k == SyntaxKind.L_BRACE
        or prev_k == SyntaxKind.STAR
        or prev_k == SyntaxKind.STAR_STAR
    ):
        return True
    return False


def _assemble_list_from_slots(
    arena: GreenArena,
    st: _ListFrameState,
    results: List[Int32],
    slot_base: Int,
    mut doc: DocBuilder,
    opts: FormatOptions,
) -> Int32:
    var style = st.style
    var open_out = (
        doc.text(st.open_str)
        if style != _LIST_TUPLE_BARE and st.open_valid
        else doc.empty()
    )
    var close_out = (
        doc.text(st.close_str)
        if style != _LIST_TUPLE_BARE and st.close_valid
        else doc.empty()
    )

    var n_entries = len(st.entries)
    var has_non_comma_pair = False
    for idx in range(n_entries - 1):
        if not st.entries[idx].has_comma:
            has_non_comma_pair = True
            break

    var is_single_tuple = (
        (style == _LIST_TUPLE_PAREN or style == _LIST_TUPLE_BARE)
        and n_entries == 1
        and st.trailing_comma_present
    )
    var magic_break = (
        opts.magic_trailing_comma
        and st.trailing_comma_present
        and not is_single_tuple
        and style != _LIST_GROUP_PAREN
        and style != _LIST_TUPLE_BARE
        and not has_non_comma_pair
    )
    var force_break = (
        magic_break or st.has_any_comment or st.has_dangling_close_comments
    )
    var allow_break = style != _LIST_TUPLE_BARE or st.delim_depth > 0
    var sep_break = (
        doc.hard_line()
        if force_break
        else (doc.soft_line_or_space() if allow_break else doc.space())
    )
    var edge_break = (
        doc.hard_line()
        if force_break
        else (doc.soft_line() if style != _LIST_TUPLE_BARE else doc.empty())
    )

    # Never emit auto trailing commas on `PAREN_EXPR`, bare tuples, subscripts,
    # conformances, or non-comma-separated constructs (`raises {var x}`, `__accesses(...)`,
    # function types, conditional conformances, `lambda(...)`).
    var allow_auto_trailing_comma = (
        not has_non_comma_pair
        and (
            style == _LIST_CALL_OR_SEQ
            or style == _LIST_PARAM
            or style == _LIST_TUPLE_PAREN
            or style == _LIST_IMPORT
        )
    )

    var gid = doc.alloc_group_id()
    var inner_parts = List[Int32]()

    if st.open_inline:
        inner_parts.append(
            doc.line_suffix(
                doc.text(
                    "  "
                    + trim_comment_text(
                        arena,
                        st.open_inline.value(),
                        opts.trim_trailing_whitespace,
                    )
                )
            )
        )
    if style != _LIST_TUPLE_BARE:
        inner_parts.append(edge_break)

    # Match `mojo format` (`mblack`): hug multi-entry args/params/conformances/subscripts
    # onto a single indented line with no trailing comma before falling back to one-per-line.
    var can_hug = (
        not force_break
        and allow_break
        and not has_non_comma_pair
        and n_entries >= 2
        and (
            not st.trailing_comma_present
            or (style == _LIST_CONFORMANCE and not opts.magic_trailing_comma)
        )
        and (
            style == _LIST_PARAM
            or style == _LIST_CONFORMANCE
            or style == _LIST_SUBSCRIPT
            or (style == _LIST_CALL_OR_SEQ and st.open_str == "(")
        )
    )
    var hug_gid = doc.alloc_group_id() if can_hug else gid
    var tc_gid = hug_gid if can_hug else gid

    if can_hug:
        var hug_parts = List[Int32](capacity=n_entries * 3)
        for idx in range(n_entries):
            var ent = st.entries[idx].copy()
            hug_parts.append(results[slot_base + idx])
            var is_last = idx + 1 == n_entries
            if not is_last:
                hug_parts.append(doc.text(","))
                hug_parts.append(doc.soft_line_or_space())
            elif allow_auto_trailing_comma and not _has_syntax_flag_in_node(
                arena, ent.handle
            ):
                if (
                    style == _LIST_PARAM
                    and arena.child_kind(ent.handle) == SyntaxKind.PARAM_ITEM
                ):
                    hug_parts.append(
                        doc.if_break(doc.text(","), doc.empty(), tc_gid)
                    )
                elif style != _LIST_PARAM:
                    hug_parts.append(
                        doc.if_break(doc.text(","), doc.empty(), tc_gid)
                    )
        inner_parts.append(
            doc.group(
                doc.concat(hug_parts), should_break=False, explicit_id=hug_gid
            )
        )
        var all_parts = List[Int32]()
        all_parts.append(open_out)
        all_parts.append(doc.indent(doc.concat(inner_parts)))
        all_parts.append(edge_break)
        all_parts.append(close_out)
        return doc.group(
            doc.concat(all_parts), should_break=force_break, explicit_id=gid
        )

    for idx in range(n_entries):
        var ent = st.entries[idx].copy()
        for ci in range(len(ent.leading_comments)):
            inner_parts.append(
                doc.text(
                    trim_comment_text(
                        arena,
                        ent.leading_comments[ci],
                        opts.trim_trailing_whitespace,
                    )
                )
            )
            inner_parts.append(doc.hard_line())

        inner_parts.append(results[slot_base + idx])

        var is_last = idx + 1 == n_entries
        if not is_last:
            if ent.has_comma:
                inner_parts.append(doc.text(","))
                if ent.inline_comment:
                    inner_parts.append(
                        doc.line_suffix(
                            doc.text(
                                "  "
                                + trim_comment_text(
                                    arena,
                                    ent.inline_comment.value(),
                                    opts.trim_trailing_whitespace,
                                )
                            )
                        )
                    )
                    inner_parts.append(doc.hard_line())
                else:
                    inner_parts.append(sep_break)
            else:
                # Preserve non-comma adjacency without inserting bogus commas.
                if ent.inline_comment:
                    inner_parts.append(
                        doc.line_suffix(
                            doc.text(
                                "  "
                                + trim_comment_text(
                                    arena,
                                    ent.inline_comment.value(),
                                    opts.trim_trailing_whitespace,
                                )
                            )
                        )
                    )
                    inner_parts.append(doc.hard_line())
                elif ent.saw_nl_after and force_break:
                    inner_parts.append(doc.hard_line())
                elif len(st.entries[idx + 1].leading_comments) > 0:
                    inner_parts.append(doc.hard_line())
                else:
                    var pk = arena.child_kind(ent.handle)
                    var nk = arena.child_kind(st.entries[idx + 1].handle)
                    if not _no_space_between_non_comma_items(pk, nk):
                        inner_parts.append(doc.space())
        else:
            if is_single_tuple:
                inner_parts.append(doc.text(","))
            elif st.trailing_comma_present and style == _LIST_TUPLE_BARE:
                # Always preserve trailing comma on bare tuples (`comptime A = 1, 2,\n    3\n`).
                inner_parts.append(doc.text(","))
            elif st.trailing_comma_present and style == _LIST_SUBSCRIPT:
                # Always preserve trailing comma in subscripts (`d[a,]`, `Tuple[Int,]`).
                inner_parts.append(doc.text(","))
            elif st.trailing_comma_present and has_non_comma_pair:
                inner_parts.append(doc.text(","))
            elif magic_break or (
                st.trailing_comma_present
                and style == _LIST_CONFORMANCE
                and opts.magic_trailing_comma
            ):
                inner_parts.append(doc.text(","))
            elif (
                allow_auto_trailing_comma
                and not _has_syntax_flag_in_node(arena, ent.handle)
            ):
                if (
                    style == _LIST_PARAM
                    and arena.child_kind(ent.handle) == SyntaxKind.PARAM_ITEM
                    and (n_entries >= 2 or st.open_str == "(")
                ):
                    inner_parts.append(
                        doc.if_break(doc.text(","), doc.empty(), gid)
                    )
                elif style == _LIST_IMPORT or (
                    style != _LIST_PARAM and n_entries >= 2
                ):
                    inner_parts.append(
                        doc.if_break(doc.text(","), doc.empty(), gid)
                    )
            if ent.inline_comment:
                inner_parts.append(
                    doc.line_suffix(
                        doc.text(
                            "  "
                            + trim_comment_text(
                                arena,
                                ent.inline_comment.value(),
                                opts.trim_trailing_whitespace,
                            )
                        )
                    )
                )

    for ci in range(len(st.pending_comments)):
        inner_parts.append(doc.hard_line())
        inner_parts.append(
            doc.text(
                trim_comment_text(
                    arena, st.pending_comments[ci], opts.trim_trailing_whitespace
                )
            )
        )

    if style == _LIST_TUPLE_BARE:
        if (
            st.delim_depth == 0
            and st.indent_bare_cont
            and force_break
            and len(inner_parts) > 0
        ):
            var split_i = -1
            for pi in range(len(inner_parts)):
                if doc.elems[Int(inner_parts[pi])].kind == DOC_HARD_LINE:
                    split_i = pi
                    break
            if split_i > 0:
                var head_p = List[Int32]()
                var cont_p = List[Int32]()
                for pi in range(split_i):
                    head_p.append(inner_parts[pi])
                for pi in range(split_i, len(inner_parts)):
                    cont_p.append(inner_parts[pi])
                head_p.append(doc.indent(doc.concat(cont_p)))
                return doc.group(
                    doc.concat(head_p), should_break=force_break, explicit_id=gid
                )
        return doc.group(
            doc.concat(inner_parts), should_break=force_break, explicit_id=gid
        )

    var all_parts = List[Int32]()
    all_parts.append(open_out)
    all_parts.append(doc.indent(doc.concat(inner_parts)))
    all_parts.append(edge_break)
    all_parts.append(close_out)
    return doc.group(
        doc.concat(all_parts), should_break=force_break, explicit_id=gid
    )


def _append_raw_with_lead_ws(
    arena: GreenArena,
    node: GreenHandle,
    mut out: List[UInt8],
    mut at_ls: Bool,
    mut col: Int,
    mut ws_pending: Bool,
    mut ws_raw: List[UInt8],
    mut ws_had_tab: Bool,
    mut ws_had_sp: Bool,
    src_tw: Int,
    out_tw: Int,
    insert_spaces: Bool,
    preserve_mixed_tab_sp: Bool,
):
    var stack = List[GreenHandle](capacity=16)
    stack.append(node)
    while len(stack) > 0:
        var cur = stack.pop()
        if cur.is_token():
            var tk = arena.child_kind(cur)
            var tbs = arena.token_bytes_span(cur)
            if tk == SyntaxKind.TOK_WS and at_ls:
                ws_pending = True
                for wi in range(len(tbs)):
                    var b = tbs[wi]
                    if b == UInt8(ord("\t")):
                        col += src_tw - (col % src_tw)
                        ws_had_tab = True
                    else:
                        col += 1
                        ws_had_sp = True
                    if not insert_spaces:
                        ws_raw.append(b)
            else:
                if ws_pending and tk != SyntaxKind.TOK_NEWLINE:
                    if (
                        not insert_spaces
                        and preserve_mixed_tab_sp
                        and ws_had_tab
                        and ws_had_sp
                    ):
                        for wi in range(len(ws_raw)):
                            out.append(ws_raw[wi])
                    elif (
                        not insert_spaces
                        and not preserve_mixed_tab_sp
                        and ws_had_tab
                        and ws_had_sp
                        and out_tw > 0
                        and (col % out_tw) != 0
                    ):
                        for _ in range((col + out_tw - 1) // out_tw):
                            out.append(UInt8(ord("\t")))
                    else:
                        _emit_ws_cols(out, col, out_tw, insert_spaces)
                ws_pending = False
                ws_raw.clear()
                ws_had_tab = False
                ws_had_sp = False
                for wi in range(len(tbs)):
                    out.append(tbs[wi])
                if tk == SyntaxKind.TOK_NEWLINE or tk == SyntaxKind.TOK_CONTINUATION:
                    at_ls = True
                    col = 0
                else:
                    at_ls = False
            continue
        var clen = arena.node_child_count(cur)
        for ci in range(clen - 1, -1, -1):
            stack.append(arena.node_child_at(cur, ci))


def _has_mixed_leading_indent_node(arena: GreenArena, node: GreenHandle) -> Bool:
    """Detect mixed tab+space indentation at `delim_depth == 0`.

    Ignores leading whitespace on `delim_depth > 0` continuation lines and avoids
    flipping pure-tab code files to `src_tw=8` from a lone space-indented comment,
    while still returning True for space-code files with tab-indented comments
    (matching `safety.mojo` 8-column tab stops).
    """
    var code_has_sp = False
    var code_has_tab = False
    var cmt_has_sp = False
    var cmt_has_tab = False
    var line_sp = False
    var line_tab = False
    var at_ls = True
    var delim_depth = 0
    var stack = List[GreenHandle](capacity=16)
    stack.append(node)
    while len(stack) > 0:
        var cur = stack.pop()
        if cur.is_token():
            var tk = arena.child_kind(cur)
            if tk == SyntaxKind.TOK_NEWLINE:
                at_ls = True
                line_sp = False
                line_tab = False
            elif tk == SyntaxKind.TOK_WS and at_ls:
                if delim_depth == 0:
                    var tbs = arena.token_bytes_span(cur)
                    for wi in range(len(tbs)):
                        var b = tbs[wi]
                        if b == UInt8(ord("\t")):
                            line_tab = True
                        elif b == UInt8(ord(" ")):
                            line_sp = True
            elif tk != SyntaxKind.TOK_WS:
                if at_ls:
                    if delim_depth == 0:
                        if tk == SyntaxKind.TOK_COMMENT:
                            if line_sp:
                                cmt_has_sp = True
                            if line_tab:
                                cmt_has_tab = True
                        elif tk != SyntaxKind.MISSING and tk != SyntaxKind.TOK_EOF:
                            if line_sp:
                                code_has_sp = True
                            if line_tab:
                                code_has_tab = True
                        if code_has_sp and (code_has_tab or cmt_has_tab):
                            return True
                    at_ls = False
                if tk.is_open_delim():
                    delim_depth += 1
                elif tk.is_close_delim() and delim_depth > 0:
                    delim_depth -= 1
            continue
        var clen = arena.node_child_count(cur)
        for ci in range(clen - 1, -1, -1):
            stack.append(arena.node_child_at(cur, ci))
    if code_has_sp and (code_has_tab or cmt_has_tab):
        return True
    if not code_has_sp and not code_has_tab and cmt_has_sp and cmt_has_tab:
        return True
    return False


def _verbatim_space_fallback_unit(
    arena: GreenArena,
    root: GreenHandle,
    opts: FormatOptions,
    file_has_mixed: Bool,
) -> Int:
    """When `not opts.insert_spaces`, return a space indent unit to preserve if
    verbatim `# fmt: off`/`# fmt: skip` lines cannot be losslessly tabified at
    `opts.tab_size`, else return `0`."""
    var out_tw = opts.tab_size if opts.tab_size > 0 else 4
    var src_tw = 8 if file_has_mixed else out_tw
    var code_has_sp = False
    var code_has_tab = False
    var min_sp_code_ind = 0
    var saw_sp_verbatim = False
    var has_non_mult_sp_verbatim = False

    var fmt_off = False
    var at_ls = True
    var delim_depth = 0
    var line_col = 0
    var line_has_sp = False
    var line_has_tab = False
    var line_has_code = False
    var line_has_comment = False
    var line_delim_depth = 0
    var line_was_fmt_off = False
    var line_is_dir = False
    var line_in_skip = False
    var line_is_cont = False

    var nodes = List[GreenHandle](capacity=32)
    var skips = List[Bool](capacity=32)
    nodes.append(root)
    skips.append(False)

    while len(nodes) > 0:
        var cur = nodes.pop()
        var cur_skip = skips.pop()
        if cur.is_token():
            var tk = arena.child_kind(cur)
            if tk == SyntaxKind.TOK_NEWLINE or tk == SyntaxKind.TOK_CONTINUATION:
                var is_cont = tk == SyntaxKind.TOK_CONTINUATION
                if line_has_code and line_delim_depth == 0 and not line_is_cont:
                    if line_has_sp:
                        code_has_sp = True
                    if line_has_tab:
                        code_has_tab = True
                    if line_has_sp and not line_has_tab and line_col > 0:
                        if min_sp_code_ind == 0 or line_col < min_sp_code_ind:
                            min_sp_code_ind = line_col
                if (line_has_code or line_has_comment) and (
                    line_has_sp or line_has_tab
                ) and (line_in_skip or line_was_fmt_off or line_is_dir):
                    saw_sp_verbatim = True
                    if line_has_sp and (line_col % out_tw) != 0:
                        has_non_mult_sp_verbatim = True
                at_ls = True
                line_col = 0
                line_has_sp = False
                line_has_tab = False
                line_has_code = False
                line_has_comment = False
                if is_cont:
                    line_is_cont = True
                else:
                    line_is_cont = False
                    line_delim_depth = delim_depth
                    line_was_fmt_off = fmt_off
                    line_is_dir = False
                    line_in_skip = False
            elif tk == SyntaxKind.TOK_WS and at_ls:
                var tbs = arena.token_bytes_span(cur)
                for wi in range(len(tbs)):
                    var b = tbs[wi]
                    if b == UInt8(ord("\t")):
                        line_col += src_tw - (line_col % src_tw)
                        line_has_tab = True
                    else:
                        line_col += 1
                        line_has_sp = True
                if cur_skip:
                    line_in_skip = True
            elif tk == SyntaxKind.TOK_COMMENT:
                if at_ls:
                    line_delim_depth = delim_depth
                    at_ls = False
                line_has_comment = True
                if cur_skip:
                    line_in_skip = True
                var d = comment_directive(arena, cur)
                if d == FMT_DIR_OFF:
                    fmt_off = True
                    line_is_dir = True
                elif d == FMT_DIR_ON:
                    fmt_off = False
                    line_is_dir = True
            elif tk != SyntaxKind.TOK_WS and tk != SyntaxKind.MISSING and tk != SyntaxKind.TOK_EOF:
                if at_ls:
                    line_delim_depth = delim_depth
                    at_ls = False
                line_has_code = True
                if cur_skip:
                    line_in_skip = True
                if tk.is_open_delim():
                    delim_depth += 1
                elif tk.is_close_delim() and delim_depth > 0:
                    delim_depth -= 1
            continue
        var ck = arena.child_kind(cur)
        var check_skip = not cur_skip and (
            ck == SyntaxKind.MODULE or ck == SyntaxKind.BLOCK
        )
        var clen = arena.node_child_count(cur)
        var skip_flags = List[Bool]()
        if check_skip:
            var scan_i = 0
            while scan_i < clen:
                var sch = arena.node_child_at(cur, scan_i)
                if (
                    arena.child_kind(sch) == SyntaxKind.STMT_LINE
                    and _is_str_cont_return_stmt(arena, sch)
                ):
                    var s_ret_ind = Int(arena.node_indent_cols(sch))
                    var c_end = _find_str_cont_chain_end(
                        arena, cur, scan_i, clen - 1, s_ret_ind
                    )
                    if _str_cont_chain_has_skip(arena, cur, scan_i, c_end):
                        if len(skip_flags) == 0:
                            skip_flags.resize(clen, False)
                        for sk_i in range(scan_i, c_end + 1):
                            skip_flags[sk_i] = True
                        if c_end + 1 < clen:
                            var t_ch = arena.node_child_at(cur, c_end + 1)
                            if arena.child_kind(t_ch) == SyntaxKind.TRIVIA_GROUP:
                                var t_stk = List[GreenHandle](capacity=16)
                                t_stk.append(t_ch)
                                var t_ls = True
                                var t_col_8 = 0
                                var t_col_src = 0
                                var t_sp = False
                                while len(t_stk) > 0:
                                    var tc = t_stk.pop()
                                    if tc.is_token():
                                        var ttk = arena.child_kind(tc)
                                        if ttk == SyntaxKind.TOK_WS and t_ls:
                                            var tws = arena.token_bytes_span(tc)
                                            for wi in range(len(tws)):
                                                if tws[wi] == UInt8(ord("\t")):
                                                    t_col_8 = (t_col_8 // 8 + 1) * 8
                                                    t_col_src += src_tw - (t_col_src % src_tw)
                                                else:
                                                    t_col_8 += 1
                                                    t_col_src += 1
                                                    t_sp = True
                                        elif ttk == SyntaxKind.TOK_COMMENT:
                                            var td = comment_directive(arena, tc)
                                            if td == FMT_DIR_OFF or td == FMT_DIR_ON or t_col_8 <= s_ret_ind:
                                                break
                                            saw_sp_verbatim = True
                                            if t_sp and (t_col_src % out_tw) != 0:
                                                has_non_mult_sp_verbatim = True
                                            t_ls = False
                                        elif ttk == SyntaxKind.TOK_NEWLINE:
                                            t_ls = True
                                            t_col_8 = 0
                                            t_col_src = 0
                                            t_sp = False
                                        continue
                                    for tci in range(arena.node_child_count(tc) - 1, -1, -1):
                                        t_stk.append(arena.node_child_at(tc, tci))
                        scan_i = c_end + 1
                        continue
                scan_i += 1
        for ci in range(clen - 1, -1, -1):
            var ch = arena.node_child_at(cur, ci)
            var ch_skip = cur_skip
            if check_skip:
                if len(skip_flags) > 0 and skip_flags[ci]:
                    ch_skip = True
                elif ch.is_node():
                    var chk = arena.child_kind(ch)
                    if chk != SyntaxKind.TRIVIA_GROUP:
                        ch_skip = node_has_trailing_fmt_skip(arena, ch)
            nodes.append(ch)
            skips.append(ch_skip)

    if line_has_code and line_delim_depth == 0 and not line_is_cont:
        if line_has_sp:
            code_has_sp = True
        if line_has_tab:
            code_has_tab = True
        if line_has_sp and not line_has_tab and line_col > 0:
            if min_sp_code_ind == 0 or line_col < min_sp_code_ind:
                min_sp_code_ind = line_col
    if (line_has_code or line_has_comment) and (
        line_has_sp or line_has_tab
    ) and (line_in_skip or line_was_fmt_off or line_is_dir):
        saw_sp_verbatim = True
        if line_has_sp and (line_col % out_tw) != 0:
            has_non_mult_sp_verbatim = True

    if not saw_sp_verbatim:
        return 0
    if code_has_sp and not code_has_tab:
        if has_non_mult_sp_verbatim:
            return min_sp_code_ind if min_sp_code_ind > 0 else out_tw
        if min_sp_code_ind > 0 and min_sp_code_ind != out_tw:
            return min_sp_code_ind
    elif not code_has_sp and not code_has_tab and has_non_mult_sp_verbatim:
        return out_tw
    return 0


def _finish_delim_dir_line(
    arena: GreenArena,
    opts: FormatOptions,
    keep_raw: Bool,
    is_first_line: Bool,
    lines_done: Int,
    mut raw_line_parts: List[UInt8],
    mut cur_line_items: List[GreenHandle],
    mut lines: List[_DelimDirLine],
    mut ops: List[_InlineOp],
    mut texts: List[String],
    mut raw_chunks: List[List[UInt8]],
    mut children: List[GreenHandle],
):
    if keep_raw:
        var ridx: Int32 = -1
        if len(raw_line_parts) > 0:
            ridx = Int32(len(raw_chunks))
            raw_chunks.append(raw_line_parts.copy())
        raw_line_parts.clear()
        lines.append(
            _DelimDirLine(
                True, is_first_line, False, Int32(lines_done), ridx, 0, 0
            )
        )
        return
    raw_line_parts.clear()
    var op_start = Int32(len(ops))
    var prev_k = SyntaxKind.TOK_EOF
    var saw_ws = False
    var saw_code = False
    for li in range(len(cur_line_items)):
        var lh = cur_line_items[li]
        var lk = arena.child_kind(lh)
        if lk == SyntaxKind.TOK_WS or lk == SyntaxKind.TOK_CONTINUATION:
            if saw_code:
                saw_ws = True
            continue
        if lk == SyntaxKind.TOK_COMMENT:
            if saw_code:
                var sp_idx = Int32(len(texts))
                texts.append("  ")
                ops.append(_InlineOp(_IL_OP_TEXT, False, sp_idx))
            var t_idx = Int32(len(texts))
            texts.append(
                trim_comment_text(arena, lh, opts.trim_trailing_whitespace)
            )
            ops.append(_InlineOp(_IL_OP_TEXT, False, t_idx))
            saw_ws = False
            saw_code = True
            prev_k = lk
            continue
        if lk == SyntaxKind.COMMA:
            var c_idx = Int32(len(texts))
            texts.append(",")
            ops.append(_InlineOp(_IL_OP_TEXT, False, c_idx))
            saw_ws = False
            saw_code = True
            prev_k = lk
            continue
        if saw_code and (
            prev_k == SyntaxKind.COMMA
            or (
                saw_ws
                and not _no_space_between_non_comma_items(prev_k, lk)
            )
        ):
            ops.append(_InlineOp(_IL_OP_SPACE, False, 0))
        var ch_idx = Int32(len(children))
        children.append(lh)
        ops.append(_InlineOp(_IL_OP_CHILD, False, ch_idx))
        saw_ws = False
        saw_code = True
        prev_k = lk
    var op_end = Int32(len(ops))
    var first_is_close = (
        len(cur_line_items) > 0
        and arena.child_kind(cur_line_items[0]).is_close_delim()
    )
    lines.append(
        _DelimDirLine(
            False,
            is_first_line,
            first_is_close,
            Int32(lines_done),
            -1,
            op_start,
            op_end,
        )
    )


def _build_delim_dir_state(
    arena: GreenArena,
    node: GreenHandle,
    opts: FormatOptions,
) -> Tuple[_DelimDirFrameState, List[GreenHandle]]:
    """Pre-scan a delimited list containing `# fmt: off`/`# fmt: on` into flat iterative ops."""
    var lines = List[_DelimDirLine]()
    var ops = List[_InlineOp]()
    var texts = List[String]()
    var raw_chunks = List[List[UInt8]]()
    var children = List[GreenHandle]()
    var n = arena.node_child_count(node)
    var fmt_off = False
    var line_fmt_off = False
    var raw_line_parts = List[UInt8]()
    var raw_at_ls = True
    var raw_col = 0
    var raw_ws_pending = False
    var raw_ws_bytes = List[UInt8]()
    var raw_ws_had_tab = False
    var raw_ws_had_sp = False
    var list_has_mixed = _has_mixed_leading_indent_node(arena, node)
    var list_out_tw = opts.tab_size if opts.tab_size > 0 else 4
    var list_src_tw = 8 if list_has_mixed else list_out_tw
    var preserve_mixed_tab_sp = False
    var cur_line_dir: UInt8 = 0
    var cur_line_items = List[GreenHandle]()
    var is_first_line = True
    var lines_done = 0

    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_NEWLINE:
            var keep_raw = (
                fmt_off
                or cur_line_dir == FMT_DIR_OFF
                or cur_line_dir == FMT_DIR_ON
            )
            _finish_delim_dir_line(
                arena,
                opts,
                keep_raw,
                is_first_line,
                lines_done,
                raw_line_parts,
                cur_line_items,
                lines,
                ops,
                texts,
                raw_chunks,
                children,
            )
            if cur_line_dir == FMT_DIR_OFF:
                fmt_off = True
            elif cur_line_dir == FMT_DIR_ON:
                fmt_off = False
            line_fmt_off = fmt_off
            cur_line_dir = 0
            cur_line_items.clear()
            raw_at_ls = True
            raw_col = 0
            raw_ws_pending = False
            raw_ws_bytes.clear()
            raw_ws_had_tab = False
            raw_ws_had_sp = False
            is_first_line = False
            lines_done += 1
            continue
        if ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
            continue
        _append_raw_with_lead_ws(
            arena,
            ch,
            raw_line_parts,
            raw_at_ls,
            raw_col,
            raw_ws_pending,
            raw_ws_bytes,
            raw_ws_had_tab,
            raw_ws_had_sp,
            list_src_tw,
            list_out_tw,
            opts.insert_spaces,
            preserve_mixed_tab_sp,
        )
        if ck == SyntaxKind.TOK_COMMENT:
            var d = comment_directive(arena, ch)
            if d == FMT_DIR_OFF:
                cur_line_dir = FMT_DIR_OFF
                line_fmt_off = True
            elif d == FMT_DIR_ON:
                cur_line_dir = FMT_DIR_ON
                line_fmt_off = False
        elif ck == SyntaxKind.TRIVIA_GROUP:
            _update_fmt_off_state_rec(arena, ch, line_fmt_off)
            var last_d = _last_fmt_dir_in_node(arena, ch)
            if last_d == FMT_DIR_OFF:
                cur_line_dir = FMT_DIR_OFF
            elif last_d == FMT_DIR_ON:
                cur_line_dir = FMT_DIR_ON
        elif ch.is_node() and node_has_fmt_off_or_on(arena, ch):
            # Propagate net `# fmt: off`/`# fmt: on` state out of nested containers
            # without disabling formatting when an inner container balances off+on.
            var next_off = line_fmt_off
            _update_fmt_off_state_rec(arena, ch, next_off)
            if next_off != line_fmt_off:
                line_fmt_off = next_off
                cur_line_dir = FMT_DIR_OFF if next_off else FMT_DIR_ON
        if ck != SyntaxKind.TOK_WS or len(cur_line_items) > 0:
            cur_line_items.append(ch)

    if len(raw_line_parts) > 0 or len(cur_line_items) > 0:
        var keep_raw = (
            fmt_off
            or cur_line_dir == FMT_DIR_OFF
            or cur_line_dir == FMT_DIR_ON
        )
        _finish_delim_dir_line(
            arena,
            opts,
            keep_raw,
            is_first_line,
            lines_done,
            raw_line_parts,
            cur_line_items,
            lines,
            ops,
            texts,
            raw_chunks,
            children,
        )
    return (
        _DelimDirFrameState(lines^, ops^, texts^, raw_chunks^),
        children^,
    )


def _lower_delimited_list(
    arena: GreenArena,
    node: GreenHandle,
    open_str: StaticString,
    close_str: StaticString,
    style: UInt8,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    delim_depth: Int = 0,
) -> Int32:
    return _lower_node(arena, node, doc, opts, cancel, delim_depth)


# ---------------------------------------------------------------------------
# Expression lowering
# ---------------------------------------------------------------------------


def _collect_sig_and_comments(
    arena: GreenArena, node: GreenHandle
) -> Tuple[List[GreenHandle], List[GreenHandle]]:
    """Return `(non_trivia_children, interior_comments)` in source order."""
    var sigs = List[GreenHandle]()
    var cmts = List[GreenHandle]()
    for i in range(arena.node_child_count(node)):
        var ch = arena.node_child_at(node, i)
        var k = arena.child_kind(ch)
        if k == SyntaxKind.TOK_COMMENT:
            cmts.append(ch)
        elif k.is_trivia() or k == SyntaxKind.MISSING or k == SyntaxKind.TOK_EOF:
            continue
        elif k == SyntaxKind.TRIVIA_GROUP:
            var tl = collect_trivia_lines(arena, ch)
            for j in range(len(tl[0])):
                cmts.append(tl[0][j].comment)
        else:
            sigs.append(ch)
    return (sigs^, cmts^)


def _lower_inline_comments_suffix(
    arena: GreenArena,
    cmts: List[GreenHandle],
    base_doc: Int32,
    mut doc: DocBuilder,
    opts: FormatOptions,
) -> Int32:
    if len(cmts) == 0:
        return base_doc
    var parts = List[Int32]()
    parts.append(base_doc)
    for i in range(len(cmts)):
        parts.append(
            doc.line_suffix(
                doc.text(
                    "  "
                    + trim_comment_text(
                        arena, cmts[i], opts.trim_trailing_whitespace
                    )
                )
            )
        )
        if i + 1 < len(cmts):
            parts.append(doc.hard_line())
    return doc.concat(parts)


def _lower_binary_or_bool(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    delim_depth: Int = 0,
) -> Int32:
    var sc = _collect_sig_and_comments(arena, node)
    var sigs = sc[0].copy()
    var cmts = sc[1].copy()
    if len(sigs) == 0:
        return doc.empty()

    # Fast check: power operator `a**b` has no spaces.
    var is_single_power = (
        len(sigs) == 3 and arena.child_kind(sigs[1]) == SyntaxKind.STAR_STAR
    )
    if is_single_power and len(cmts) == 0:
        var lhs = _lower_node(arena, sigs[0], doc, opts, cancel, delim_depth)
        var rhs = _lower_node(arena, sigs[2], doc, opts, cancel, delim_depth)
        return doc.triple(lhs, doc.text("**"), rhs)

    if len(cmts) > 0:
        return _lower_inline_comments_preserving_lines(
            arena, node, doc, opts, cancel, delim_depth
        )

    # Never emit unparenthesized line breaks outside `()` / `[]` / `{}` —
    # Python/Mojo requires delimiters or `\` for multiline binary/bool/compare expressions.
    var parts = List[Int32]()
    parts.append(_lower_node(arena, sigs[0], doc, opts, cancel, delim_depth))
    var i = 1
    while i < len(sigs):
        var op_h = sigs[i]
        var op_k = arena.child_kind(op_h)
        var sep = doc.soft_line_or_space() if delim_depth > 0 else doc.space()
        if op_k == SyntaxKind.KW_NOT and i + 1 < len(sigs) and arena.child_kind(
            sigs[i + 1]
        ) == SyntaxKind.KW_IN:
            parts.append(sep)
            parts.append(doc.text("not in"))
            parts.append(doc.space())
            if i + 2 < len(sigs):
                parts.append(
                    _lower_node(arena, sigs[i + 2], doc, opts, cancel, delim_depth)
                )
                i += 3
                continue
            i += 2
            continue
        if op_k == SyntaxKind.KW_IS and i + 1 < len(sigs) and arena.child_kind(
            sigs[i + 1]
        ) == SyntaxKind.KW_NOT:
            parts.append(sep)
            parts.append(doc.text("is not"))
            parts.append(doc.space())
            if i + 2 < len(sigs):
                parts.append(
                    _lower_node(arena, sigs[i + 2], doc, opts, cancel, delim_depth)
                )
                i += 3
                continue
            i += 2
            continue
        var op_doc = _lower_node(arena, op_h, doc, opts, cancel, delim_depth)
        if i + 1 < len(sigs):
            parts.append(sep)
            parts.append(op_doc)
            parts.append(doc.space())
            parts.append(
                _lower_node(arena, sigs[i + 1], doc, opts, cancel, delim_depth)
            )
            i += 2
        else:
            parts.append(doc.space())
            parts.append(op_doc)
            i += 1
    return doc.group(doc.concat(parts))


def _lower_inline_comments_preserving_lines(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    delim_depth: Int = 0,
    indent_continuations: Bool = False,
) -> Int32:
    """Linear child walker preserving every embedded comment & newline accurately."""
    var first_parts = List[Int32]()
    var cont_parts = List[Int32]()
    var in_cont = False
    var n = arena.node_child_count(node)
    var need_space_before = False
    var prev_was_code = False
    var prev_kind = SyntaxKind.TOK_EOF
    var saw_any_out = False
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_WS or ck == SyntaxKind.TOK_CONTINUATION:
            need_space_before = prev_was_code
            continue
        if ck == SyntaxKind.TOK_NEWLINE:
            if saw_any_out:
                if indent_continuations:
                    in_cont = True
                    cont_parts.append(doc.hard_line())
                else:
                    first_parts.append(doc.hard_line())
            need_space_before = False
            prev_was_code = False
            continue
        if ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
            continue
        if ck == SyntaxKind.TRIVIA_GROUP:
            var tl = collect_trivia_lines(arena, ch)
            for j in range(len(tl[0])):
                var ctxt = trim_comment_text(
                    arena, tl[0][j].comment, opts.trim_trailing_whitespace
                )
                if prev_was_code:
                    if in_cont:
                        cont_parts.append(doc.text("  "))
                        cont_parts.append(doc.text(ctxt))
                    else:
                        first_parts.append(doc.text("  "))
                        first_parts.append(doc.text(ctxt))
                    prev_was_code = False
                else:
                    if in_cont:
                        cont_parts.append(doc.text(ctxt))
                    else:
                        first_parts.append(doc.text(ctxt))
                if indent_continuations:
                    in_cont = True
                    cont_parts.append(doc.hard_line())
                else:
                    first_parts.append(doc.hard_line())
                saw_any_out = True
            need_space_before = False
            continue
        if ck == SyntaxKind.TOK_COMMENT:
            var ctxt = trim_comment_text(arena, ch, opts.trim_trailing_whitespace)
            if in_cont:
                if prev_was_code:
                    cont_parts.append(doc.text("  "))
                cont_parts.append(doc.text(ctxt))
            else:
                if prev_was_code:
                    first_parts.append(doc.text("  "))
                first_parts.append(doc.text(ctxt))
            need_space_before = False
            prev_was_code = True
            saw_any_out = True
            continue
        var need_sp = (
            need_space_before
            and prev_kind != SyntaxKind.DOT
            and ck != SyntaxKind.COMMA
            and ck != SyntaxKind.COLON
            and ck != SyntaxKind.R_PAREN
            and ck != SyntaxKind.R_BRACKET
            and ck != SyntaxKind.R_BRACE
            and prev_kind != SyntaxKind.L_PAREN
            and prev_kind != SyntaxKind.L_BRACKET
            and prev_kind != SyntaxKind.L_BRACE
        )
        var node_doc = _lower_node(arena, ch, doc, opts, cancel, delim_depth)
        if in_cont:
            if need_sp:
                cont_parts.append(doc.space())
            cont_parts.append(node_doc)
        else:
            if need_sp:
                first_parts.append(doc.space())
            first_parts.append(node_doc)
        saw_any_out = True
        prev_was_code = True
        need_space_before = False
        prev_kind = ck
    if indent_continuations and len(cont_parts) > 0:
        first_parts.append(doc.indent(doc.concat(cont_parts)))
    return doc.group(doc.concat(first_parts), should_break=True)


def _lower_slice_expr(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
) -> Int32:
    var sc = _collect_sig_and_comments(arena, node)
    var sigs = sc[0].copy()
    var cmts = sc[1].copy()
    if len(cmts) > 0:
        return _lower_inline_comments_preserving_lines(
            arena, node, doc, opts, cancel
        )
    # Use spaces around `:` if any non-colon operand is a complex expression.
    var needs_spaces = False
    for i in range(len(sigs)):
        if arena.child_kind(sigs[i]) != SyntaxKind.COLON:
            if not _is_simple_slice_atom(arena, sigs[i]):
                needs_spaces = True
                break
    var parts = List[Int32]()
    for i in range(len(sigs)):
        var ch = sigs[i]
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.COLON:
            if needs_spaces and i > 0 and arena.child_kind(
                sigs[i - 1]
            ) != SyntaxKind.COLON:
                parts.append(doc.space())
            parts.append(doc.text(":"))
            if needs_spaces and i + 1 < len(sigs) and arena.child_kind(
                sigs[i + 1]
            ) != SyntaxKind.COLON:
                parts.append(doc.space())
        else:
            parts.append(_lower_node(arena, ch, doc, opts, cancel))
    return doc.concat(parts)


def _lower_ternary(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    delim_depth: Int = 0,
) -> Int32:
    var sc = _collect_sig_and_comments(arena, node)
    var sigs = sc[0].copy()
    var cmts = sc[1].copy()
    if len(cmts) > 0:
        return _lower_inline_comments_preserving_lines(
            arena, node, doc, opts, cancel, delim_depth
        )
    if len(sigs) < 5:
        return _lower_spaced_children(arena, sigs, doc, opts, cancel)
    var sep = doc.soft_line_or_space() if delim_depth > 0 else doc.space()
    var parts = List[Int32]()
    parts.append(_lower_node(arena, sigs[0], doc, opts, cancel, delim_depth))
    parts.append(sep)
    parts.append(_lower_node(arena, sigs[1], doc, opts, cancel, delim_depth))
    parts.append(doc.space())
    parts.append(_lower_node(arena, sigs[2], doc, opts, cancel, delim_depth))
    parts.append(sep)
    parts.append(_lower_node(arena, sigs[3], doc, opts, cancel, delim_depth))
    parts.append(doc.space())
    parts.append(_lower_node(arena, sigs[4], doc, opts, cancel, delim_depth))
    return doc.group(doc.concat(parts))


def _lower_spaced_children(
    arena: GreenArena,
    sigs: List[GreenHandle],
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
) -> Int32:
    var parts = List[Int32]()
    for i in range(len(sigs)):
        if i > 0:
            parts.append(doc.space())
        parts.append(_lower_node(arena, sigs[i], doc, opts, cancel))
    return doc.concat(parts)


def _lower_param_item(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
) -> Int32:
    var sc = _collect_sig_and_comments(arena, node)
    var sigs = sc[0].copy()
    var cmts = sc[1].copy()
    if len(cmts) > 0:
        return _lower_inline_comments_preserving_lines(
            arena, node, doc, opts, cancel
        )
    var has_type_ann = False
    for i in range(len(sigs)):
        if arena.child_kind(sigs[i]) == SyntaxKind.TYPE_ANNOTATION:
            has_type_ann = True
            break
    var parts = List[Int32]()
    for i in range(len(sigs)):
        var ch = sigs[i]
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TYPE_ANNOTATION:
            parts.append(_lower_node(arena, ch, doc, opts, cancel))
            continue
        if ck == SyntaxKind.EQUAL:
            if has_type_ann:
                parts.append(doc.space())
                parts.append(doc.text("="))
                parts.append(doc.space())
            else:
                parts.append(doc.text("="))
            continue
        if i > 0:
            var pk = arena.child_kind(sigs[i - 1])
            if (
                pk != SyntaxKind.STAR
                and pk != SyntaxKind.STAR_STAR
                and pk != SyntaxKind.EQUAL
            ):
                parts.append(doc.space())
            elif pk == SyntaxKind.EQUAL and has_type_ann:
                # Space already emitted after `=`
                pass
        parts.append(_lower_node(arena, ch, doc, opts, cancel))
    return doc.concat(parts)


def _lower_comp_expr(
    arena: GreenArena,
    node: GreenHandle,
    open_str: StaticString,
    close_str: StaticString,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    delim_depth: Int = 0,
) -> Int32:
    if node_has_interior_comment(arena, node):
        # Indent interior comprehension lines while keeping the closing delim aligned.
        var parts = List[Int32]()
        var cont = List[Int32]()
        var n = arena.node_child_count(node)
        var in_cont = False
        var need_sp = False
        var prev_code = False
        var prev_k = SyntaxKind.TOK_EOF
        for i in range(n):
            var ch = arena.node_child_at(node, i)
            var ck = arena.child_kind(ch)
            if ck == SyntaxKind.TOK_WS or ck == SyntaxKind.TOK_CONTINUATION:
                need_sp = prev_code
                continue
            if ck == SyntaxKind.TOK_NEWLINE:
                # Peek next non-ws token to keep closing delimiter unindented
                var next_is_close = False
                for j in range(i + 1, n):
                    var jk = arena.child_kind(arena.node_child_at(node, j))
                    if jk != SyntaxKind.TOK_WS:
                        next_is_close = jk.is_close_delim()
                        break
                if next_is_close:
                    in_cont = False
                    parts.append(doc.indent(doc.concat(cont)))
                    cont.clear()
                    parts.append(doc.hard_line())
                else:
                    in_cont = True
                    cont.append(doc.hard_line())
                need_sp = False
                prev_code = False
                continue
            if ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
                continue
            if ck == SyntaxKind.TOK_COMMENT:
                var ctxt = trim_comment_text(arena, ch, opts.trim_trailing_whitespace)
                if in_cont:
                    if prev_code:
                        cont.append(doc.text("  "))
                    cont.append(doc.text(ctxt))
                else:
                    if prev_code:
                        parts.append(doc.text("  "))
                    parts.append(doc.text(ctxt))
                need_sp = False
                prev_code = True
                continue
            var nd = _lower_node(arena, ch, doc, opts, cancel, delim_depth + 1)
            var emit_sp = (
                need_sp
                and prev_k != SyntaxKind.DOT
                and ck != SyntaxKind.COMMA
                and ck != SyntaxKind.COLON
                and not ck.is_close_delim()
                and not prev_k.is_open_delim()
            )
            if in_cont:
                if emit_sp:
                    cont.append(doc.space())
                cont.append(nd)
            else:
                if emit_sp:
                    parts.append(doc.space())
                parts.append(nd)
            need_sp = False
            prev_code = True
            prev_k = ck
        if len(cont) > 0:
            parts.append(doc.indent(doc.concat(cont)))
        return doc.group(doc.concat(parts), should_break=True)
    var sc = _collect_sig_and_comments(arena, node)
    var sigs = sc[0].copy()
    var inner = List[Int32]()
    inner.append(doc.soft_line())
    var inner_depth = delim_depth + 1 if open_str != "" else delim_depth
    var first_inner = True
    for i in range(len(sigs)):
        var ch = sigs[i]
        var ck = arena.child_kind(ch)
        if ck.is_open_delim() or ck.is_close_delim():
            continue
        if not first_inner:
            if ck == SyntaxKind.COMP_CLAUSE:
                inner.append(
                    doc.soft_line_or_space() if inner_depth > 0 else doc.space()
                )
            else:
                inner.append(doc.space())
        first_inner = False
        inner.append(_lower_node(arena, ch, doc, opts, cancel, inner_depth))
    var parts = List[Int32]()
    parts.append(doc.text(String(open_str)))
    parts.append(doc.indent(doc.concat(inner)))
    parts.append(doc.soft_line())
    parts.append(doc.text(String(close_str)))
    return doc.group(doc.concat(parts))


def _lower_comp_clause(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
) -> Int32:
    var sc = _collect_sig_and_comments(arena, node)
    var sigs = sc[0].copy()
    var cmts = sc[1].copy()
    if len(cmts) > 0:
        return _lower_inline_comments_preserving_lines(
            arena, node, doc, opts, cancel
        )
    var parts = List[Int32]()
    for i in range(len(sigs)):
        var ch = sigs[i]
        var ck = arena.child_kind(ch)
        if i > 0 and ck != SyntaxKind.COMMA:
            parts.append(doc.space())
        parts.append(_lower_node(arena, ch, doc, opts, cancel))
    return doc.concat(parts)


def _unwrap_single_param_sig(arena: GreenArena, h: GreenHandle) -> GreenHandle:
    if not h.is_node() or arena.child_kind(h) != SyntaxKind.PARAM_ITEM:
        return h
    var found = GreenHandle.INVALID
    var cnt = 0
    for i in range(arena.node_child_count(h)):
        var ch = arena.node_child_at(h, i)
        var ck = arena.child_kind(ch)
        if (
            ck.is_trivia()
            or ck == SyntaxKind.TRIVIA_GROUP
            or ck == SyntaxKind.MISSING
            or ck == SyntaxKind.TOK_EOF
        ):
            continue
        found = ch
        cnt += 1
        if cnt > 1:
            return h
    return found if cnt == 1 else h


def _is_lambda_type_base(arena: GreenArena, h: GreenHandle) -> Bool:
    var k = arena.child_kind(h)
    return (
        k == SyntaxKind.TOK_IDENT
        or k == SyntaxKind.TOK_BACKTICK
        or k == SyntaxKind.KW_SELF_TYPE
        or k == SyntaxKind.KW_NONE
        or k == SyntaxKind.KW_TYPE_OF
        or k == SyntaxKind.KW_ORIGIN_OF
        or k == SyntaxKind.ATTR_EXPR
        or k == SyntaxKind.SUBSCRIPT_EXPR
        or k == SyntaxKind.LIST_EXPR
        or k == SyntaxKind.R_BRACKET
        or k == SyntaxKind.R_PAREN
    )


def _starts_with_dot_or_bracket(arena: GreenArena, h: GreenHandle) -> Bool:
    """Return True if `h` is or starts on its leftmost spine with `.` or `[`."""
    var cur = h
    while True:
        var k = arena.child_kind(cur)
        if (
            k == SyntaxKind.DOT
            or k == SyntaxKind.DOT_ENUM_EXPR
            or k == SyntaxKind.L_BRACKET
            or k == SyntaxKind.LIST_EXPR
            or k == SyntaxKind.SUBSCRIPT_LIST
            or k == SyntaxKind.PARAM_LIST
        ):
            return True
        if (
            k == SyntaxKind.SUBSCRIPT_EXPR
            or k == SyntaxKind.ATTR_EXPR
            or k == SyntaxKind.PARAM_ITEM
            or k == SyntaxKind.CALL_EXPR
        ) and cur.is_node():
            var found = False
            for i in range(arena.node_child_count(cur)):
                var ch = arena.node_child_at(cur, i)
                var ck = arena.child_kind(ch)
                if (
                    ck.is_trivia()
                    or ck == SyntaxKind.TRIVIA_GROUP
                    or ck == SyntaxKind.MISSING
                    or ck == SyntaxKind.TOK_EOF
                ):
                    continue
                cur = ch
                found = True
                break
            if found:
                continue
        return False


def _lower_fn_type_expr(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
) -> Int32:
    var sc = _collect_sig_and_comments(arena, node)
    var sigs = sc[0].copy()
    var cmts = sc[1].copy()
    if len(cmts) > 0:
        return _lower_inline_comments_preserving_lines(
            arena, node, doc, opts, cancel
        )
    var parts = List[Int32]()
    for i in range(len(sigs)):
        var ch = sigs[i]
        var ck = arena.child_kind(ch)
        if i > 0 and ck != SyntaxKind.PARAM_LIST and ck != SyntaxKind.SUBSCRIPT_LIST:
            parts.append(doc.space())
        parts.append(_lower_node(arena, ch, doc, opts, cancel))
    return doc.concat(parts)


def _lower_no_space_chain(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    delim_depth: Int = 0,
) -> Int32:
    var sc = _collect_sig_and_comments(arena, node)
    var sigs = sc[0].copy()
    var cmts = sc[1].copy()
    if len(cmts) > 0:
        return _lower_inline_comments_preserving_lines(
            arena, node, doc, opts, cancel, delim_depth
        )
    var parts = List[Int32]()
    for i in range(len(sigs)):
        parts.append(_lower_node(arena, sigs[i], doc, opts, cancel, delim_depth))
    return doc.concat(parts)


def _lower_ref_type_expr(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    delim_depth: Int = 0,
) -> Int32:
    """Format `ref[origin] T` / `ref name` keeping `[` attached to `ref` and spacing before `T`."""
    var sc = _collect_sig_and_comments(arena, node)
    var sigs = sc[0].copy()
    var cmts = sc[1].copy()
    if len(cmts) > 0:
        return _lower_inline_comments_preserving_lines(
            arena, node, doc, opts, cancel, delim_depth
        )
    var parts = List[Int32]()
    for i in range(len(sigs)):
        var ch = sigs[i]
        var ck = arena.child_kind(ch)
        if i > 0:
            var pk = arena.child_kind(sigs[i - 1])
            if not (pk == SyntaxKind.KW_REF and ck == SyntaxKind.SUBSCRIPT_LIST):
                parts.append(doc.space())
        parts.append(_lower_node(arena, ch, doc, opts, cancel, delim_depth))
    return doc.concat(parts)


def _lower_dict_item(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
) -> Int32:
    var sc = _collect_sig_and_comments(arena, node)
    var sigs = sc[0].copy()
    var cmts = sc[1].copy()
    if len(cmts) > 0:
        return _lower_inline_comments_preserving_lines(
            arena, node, doc, opts, cancel
        )
    var parts = List[Int32]()
    for i in range(len(sigs)):
        var ch = sigs[i]
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.COLON:
            parts.append(doc.text(":"))
            if i + 1 < len(sigs):
                parts.append(doc.space())
            continue
        if ck == SyntaxKind.STAR_STAR:
            parts.append(doc.text("**"))
            continue
        if i > 0:
            var pk = arena.child_kind(sigs[i - 1])
            if pk != SyntaxKind.COLON and pk != SyntaxKind.STAR_STAR:
                parts.append(doc.space())
        parts.append(_lower_node(arena, ch, doc, opts, cancel))
    return doc.concat(parts)


def _lower_keyword_arg(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
) -> Int32:
    var sc = _collect_sig_and_comments(arena, node)
    var sigs = sc[0].copy()
    var cmts = sc[1].copy()
    if len(cmts) > 0:
        return _lower_inline_comments_preserving_lines(
            arena, node, doc, opts, cancel
        )
    var parts = List[Int32]()
    for i in range(len(sigs)):
        parts.append(_lower_node(arena, sigs[i], doc, opts, cancel))
    return doc.concat(parts)


def _lower_type_annotation(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
) -> Int32:
    var sc = _collect_sig_and_comments(arena, node)
    var sigs = sc[0].copy()
    var cmts = sc[1].copy()
    if len(cmts) > 0:
        return _lower_inline_comments_preserving_lines(
            arena, node, doc, opts, cancel
        )
    var parts = List[Int32]()
    for i in range(len(sigs)):
        var ch = sigs[i]
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.COLON:
            parts.append(doc.text(":"))
            if i + 1 < len(sigs):
                parts.append(doc.space())
        else:
            if i > 0 and arena.child_kind(sigs[i - 1]) != SyntaxKind.COLON:
                parts.append(doc.space())
            parts.append(_lower_node(arena, ch, doc, opts, cancel))
    return doc.concat(parts)


def _bare_return_comment_dedent(
    c_ind: Int,
    base_indent: Int,
    outer_indents: List[Int],
    extra_cont_indents: Int = 0,
) -> Int:
    if base_indent < 0 or c_ind > base_indent:
        return 0
    var dl = 1 + extra_cont_indents
    var od = _dedent_levels_for_comment(c_ind, base_indent, outer_indents)
    if od > 0:
        dl += od
    return dl


def _lower_bare_return_or_yield(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    base_indent: Int = -1,
    outer_indents: List[Int] = List[Int](),
    extra_cont_indents: Int = 0,
) -> Int32:
    """Preserve bare `return`/`yield` with over-indented continuation expression."""
    var head = List[Int32]()
    var cont = List[Int32]()
    var in_cont = False
    var n = arena.node_child_count(node)
    var need_sp = False
    var prev_code = False
    var prev_k = SyntaxKind.TOK_EOF
    var saw_any = False
    var cur_line_ind = 0
    var at_line_start = True
    var pending_nls = 0
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_WS:
            if at_line_start:
                var wbs = arena.token_bytes_span(ch)
                for wi in range(len(wbs)):
                    if wbs[wi] == UInt8(ord("\t")):
                        cur_line_ind = (cur_line_ind // 8 + 1) * 8
                    else:
                        cur_line_ind += 1
            need_sp = prev_code
            continue
        if ck == SyntaxKind.TOK_CONTINUATION:
            need_sp = prev_code
            at_line_start = False
            continue
        if ck == SyntaxKind.TOK_NEWLINE:
            if saw_any:
                in_cont = True
                pending_nls += 1
            need_sp = False
            prev_code = False
            cur_line_ind = 0
            at_line_start = True
            continue
        if ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
            continue
        if ck == SyntaxKind.TRIVIA_GROUP:
            var tl = collect_trivia_lines(arena, ch)
            var c_inds = _collect_trivia_line_indents(arena, ch, 8)
            for j in range(len(tl[0])):
                var item = tl[0][j].copy()
                var ctxt = trim_comment_text(
                    arena, item.comment, opts.trim_trailing_whitespace
                )
                if in_cont:
                    if prev_code:
                        cont.append(doc.text("  "))
                        cont.append(doc.text(ctxt))
                        pending_nls = 1
                    else:
                        for _ in range(item.blanks_before):
                            cont.append(doc.empty_line())
                        if pending_nls > 1:
                            for _ in range(pending_nls - 1):
                                cont.append(doc.empty_line())
                        var c_ind = c_inds[j] if j < len(c_inds) else 0
                        var dl = _bare_return_comment_dedent(
                            c_ind,
                            base_indent,
                            outer_indents,
                            extra_cont_indents,
                        )
                        if dl > 0:
                            cont.append(
                                _wrap_dedents(
                                    doc,
                                    doc.pair(doc.hard_line(), doc.text(ctxt)),
                                    dl,
                                )
                            )
                        else:
                            cont.append(doc.hard_line())
                            cont.append(doc.text(ctxt))
                        pending_nls = 1
                else:
                    if prev_code:
                        head.append(doc.text("  "))
                    head.append(doc.text(ctxt))
                    in_cont = True
                    pending_nls = 1
                prev_code = False
                saw_any = True
            if tl[1] > 0:
                pending_nls += tl[1]
            need_sp = False
            cur_line_ind = 0
            at_line_start = True
            continue
        if ck == SyntaxKind.TOK_COMMENT:
            var ctxt = trim_comment_text(arena, ch, opts.trim_trailing_whitespace)
            if in_cont:
                if prev_code:
                    cont.append(doc.text("  "))
                    cont.append(doc.text(ctxt))
                else:
                    if pending_nls > 1:
                        for _ in range(pending_nls - 1):
                            cont.append(doc.empty_line())
                    var dl = _bare_return_comment_dedent(
                        cur_line_ind,
                        base_indent,
                        outer_indents,
                        extra_cont_indents,
                    )
                    if dl > 0:
                        cont.append(
                            _wrap_dedents(
                                doc,
                                doc.pair(doc.hard_line(), doc.text(ctxt)),
                                dl,
                            )
                        )
                    else:
                        if pending_nls > 0:
                            cont.append(doc.hard_line())
                        cont.append(doc.text(ctxt))
                    pending_nls = 0
            else:
                if prev_code:
                    head.append(doc.text("  "))
                head.append(doc.text(ctxt))
            need_sp = False
            prev_code = True
            saw_any = True
            at_line_start = False
            continue
        if in_cont and pending_nls > 0:
            for _ in range(pending_nls - 1):
                cont.append(doc.empty_line())
            cont.append(doc.hard_line())
            pending_nls = 0
        var emit_sp = (
            need_sp
            and prev_k != SyntaxKind.DOT
            and ck != SyntaxKind.COMMA
            and ck != SyntaxKind.COLON
            and not ck.is_close_delim()
            and not prev_k.is_open_delim()
        )
        var nd = _lower_node(arena, ch, doc, opts, cancel, 0, not in_cont)
        if in_cont:
            if emit_sp:
                cont.append(doc.space())
            cont.append(nd)
        else:
            if emit_sp:
                head.append(doc.space())
            head.append(nd)
        prev_code = True
        need_sp = False
        prev_k = ck
        saw_any = True
        at_line_start = False
    if len(cont) > 0:
        head.append(
            _wrap_indents(doc, doc.concat(cont), 1 + extra_cont_indents)
        )
    return doc.group(doc.concat(head), should_break=True)


def _lower_unparen_import_clause(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
) -> Int32:
    """Wrap unparenthesized `from ... import a, b, c` in `(...)` only when line breaks."""
    var sc = _collect_sig_and_comments(arena, node)
    if len(sc[1]) > 0:
        return _lower_inline_comments_preserving_lines(
            arena, node, doc, opts, cancel, 0, True
        )
    var sigs = sc[0].copy()
    var items = List[GreenHandle]()
    var has_star = False
    for i in range(len(sigs)):
        var ck = arena.child_kind(sigs[i])
        if ck == SyntaxKind.COMMA:
            continue
        if ck == SyntaxKind.STAR:
            has_star = True
        elif ck == SyntaxKind.IMPORT_ITEM:
            for j in range(arena.node_child_count(sigs[i])):
                if arena.child_kind(arena.node_child_at(sigs[i], j)) == SyntaxKind.STAR:
                    has_star = True
                    break
        items.append(sigs[i])
    if len(items) == 0 or has_star:
        var parts = List[Int32]()
        for i in range(len(sigs)):
            var ck = arena.child_kind(sigs[i])
            if ck == SyntaxKind.COMMA:
                parts.append(doc.text(","))
                if i + 1 < len(sigs):
                    parts.append(doc.space())
            else:
                if i > 0 and arena.child_kind(sigs[i - 1]) != SyntaxKind.COMMA:
                    parts.append(doc.space())
                parts.append(_lower_node(arena, sigs[i], doc, opts, cancel))
        return doc.concat(parts)

    var gid = doc.alloc_group_id()
    var inner = List[Int32]()
    inner.append(doc.soft_line())
    for i in range(len(items)):
        inner.append(_lower_node(arena, items[i], doc, opts, cancel, 1))
        if i + 1 < len(items):
            inner.append(doc.text(","))
            inner.append(doc.soft_line_or_space())
        else:
            inner.append(doc.if_break(doc.text(","), doc.empty(), gid))
    var all_parts = List[Int32]()
    all_parts.append(doc.if_break(doc.text("("), doc.empty(), gid))
    all_parts.append(doc.indent(doc.concat(inner)))
    all_parts.append(doc.soft_line())
    all_parts.append(doc.if_break(doc.text(")"), doc.empty(), gid))
    return doc.group(doc.concat(all_parts), explicit_id=gid)


@inline(.never)
def _lower_node_other(
    arena: GreenArena,
    node: GreenHandle,
    k: SyntaxKind,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    delim_depth: Int,
    allow_expr_cont_indent: Bool = True,
) -> Int32:
    # Comprehensions
    if k == SyntaxKind.LIST_COMP:
        return _lower_comp_expr(arena, node, "[", "]", doc, opts, cancel, delim_depth)
    if k == SyntaxKind.DICT_COMP or k == SyntaxKind.SET_COMP:
        return _lower_comp_expr(arena, node, "{", "}", doc, opts, cancel, delim_depth)
    if k == SyntaxKind.GEN_EXPR:
        var has_p = False
        for i in range(arena.node_child_count(node)):
            var ck = arena.child_kind(arena.node_child_at(node, i))
            if not ck.is_trivia():
                has_p = ck == SyntaxKind.L_PAREN
                break
        if has_p:
            return _lower_comp_expr(arena, node, "(", ")", doc, opts, cancel, delim_depth)
        return _lower_comp_expr(arena, node, "", "", doc, opts, cancel, delim_depth)
    if k == SyntaxKind.COMP_CLAUSE:
        return _lower_comp_clause(arena, node, doc, opts, cancel)

    if k == SyntaxKind.REF_TYPE_EXPR:
        return _lower_ref_type_expr(arena, node, doc, opts, cancel, delim_depth)
    if k == SyntaxKind.SLICE_EXPR:
        return _lower_slice_expr(arena, node, doc, opts, cancel)
    if k == SyntaxKind.WALRUS_EXPR:
        var sc = _collect_sig_and_comments(arena, node)
        if len(sc[1]) > 0:
            return _lower_inline_comments_preserving_lines(
                arena, node, doc, opts, cancel, delim_depth
            )
        return _lower_spaced_children(arena, sc[0], doc, opts, cancel)
    if k == SyntaxKind.FN_TYPE_EXPR:
        return _lower_fn_type_expr(arena, node, doc, opts, cancel)
    if k == SyntaxKind.IMPLICIT_STRING_CONCAT:
        var sc = _collect_sig_and_comments(arena, node)
        var sigs = sc[0].copy()
        var cmts = sc[1].copy()
        if len(cmts) == 0:
            var merged = _try_merge_implicit_strings(arena, sigs, opts)
            if merged:
                return doc.text(merged.value())
            var parts = List[Int32]()
            var sep = doc.soft_line_or_space() if delim_depth > 0 else doc.space()
            for i in range(len(sigs)):
                if i > 0:
                    parts.append(sep)
                parts.append(
                    _lower_node(arena, sigs[i], doc, opts, cancel, delim_depth)
                )
            return doc.group(doc.concat(parts))
        return _lower_inline_comments_preserving_lines(
            arena, node, doc, opts, cancel, delim_depth, True
        )

    # Patterns
    if (
        k == SyntaxKind.OR_PATTERN
        or k == SyntaxKind.AS_PATTERN
        or k == SyntaxKind.REF_BINDING_PATTERN
        or k == SyntaxKind.CASE_PATTERN
    ):
        var sc = _collect_sig_and_comments(arena, node)
        if len(sc[1]) > 0:
            return _lower_inline_comments_preserving_lines(
                arena, node, doc, opts, cancel, delim_depth
            )
        return _lower_spaced_children(arena, sc[0], doc, opts, cancel)

    # Header clauses
    if k == SyntaxKind.PARAM_ITEM:
        return _lower_param_item(arena, node, doc, opts, cancel)
    if k == SyntaxKind.TYPE_ANNOTATION:
        return _lower_type_annotation(arena, node, doc, opts, cancel)
    if (
        k == SyntaxKind.TRAIT_COMPOSITION
        or k == SyntaxKind.RETURN_CLAUSE
        or k == SyntaxKind.RAISES_CLAUSE
    ):
        var sc = _collect_sig_and_comments(arena, node)
        if len(sc[1]) > 0 or (
            delim_depth == 0 and _has_internal_unescaped_newline(arena, node)
        ):
            return _lower_inline_comments_preserving_lines(
                arena,
                node,
                doc,
                opts,
                cancel,
                delim_depth,
                allow_expr_cont_indent,
            )
        return doc.group(_lower_spaced_children(arena, sc[0], doc, opts, cancel))
    if k == SyntaxKind.WHERE_CLAUSE or k == SyntaxKind.CONFORMANCE_ITEM:
        var sc = _collect_sig_and_comments(arena, node)
        if len(sc[1]) > 0 or (
            delim_depth == 0 and _has_internal_unescaped_newline(arena, node)
        ):
            return _lower_inline_comments_preserving_lines(
                arena,
                node,
                doc,
                opts,
                cancel,
                delim_depth,
                allow_expr_cont_indent,
            )
        var parts = List[Int32]()
        var sigs = sc[0].copy()
        var sep = doc.soft_line_or_space() if delim_depth > 0 else doc.space()
        for i in range(len(sigs)):
            var ck = arena.child_kind(sigs[i])
            if ck == SyntaxKind.COMMA:
                parts.append(doc.text(","))
                if i + 1 < len(sigs):
                    parts.append(sep)
            else:
                if i > 0 and arena.child_kind(sigs[i - 1]) != SyntaxKind.COMMA:
                    parts.append(doc.space())
                parts.append(
                    _lower_node(
                        arena,
                        sigs[i],
                        doc,
                        opts,
                        cancel,
                        delim_depth,
                        allow_expr_cont_indent,
                    )
                )
        return doc.group(doc.concat(parts))
    if k == SyntaxKind.WHERE_ITEM:
        var sc = _collect_sig_and_comments(arena, node)
        if len(sc[1]) > 0 or (
            delim_depth == 0 and _has_internal_unescaped_newline(arena, node)
        ):
            return _lower_inline_comments_preserving_lines(
                arena,
                node,
                doc,
                opts,
                cancel,
                delim_depth,
                allow_expr_cont_indent,
            )
        var parts = List[Int32]()
        var sigs = sc[0].copy()
        for i in range(len(sigs)):
            if i > 0:
                parts.append(doc.space())
            parts.append(
                _lower_node(
                    arena,
                    sigs[i],
                    doc,
                    opts,
                    cancel,
                    delim_depth,
                    allow_expr_cont_indent,
                )
            )
        return doc.concat(parts)
    if k == SyntaxKind.EFFECT_CLAUSE:
        var sc = _collect_sig_and_comments(arena, node)
        var sigs = sc[0].copy()
        if len(sc[1]) > 0:
            return _lower_inline_comments_preserving_lines(
                arena, node, doc, opts, cancel, delim_depth
            )
        var parts = List[Int32]()
        for i in range(len(sigs)):
            if i > 0 and arena.child_kind(sigs[i]) != SyntaxKind.ARG_LIST:
                parts.append(doc.space())
            parts.append(
                _lower_node(arena, sigs[i], doc, opts, cancel, delim_depth)
            )
        return doc.concat(parts)
    if k == SyntaxKind.IMPORT_CLAUSE:
        var has_p = False
        for i in range(arena.node_child_count(node)):
            var ck = arena.child_kind(arena.node_child_at(node, i))
            if not ck.is_trivia():
                has_p = ck == SyntaxKind.L_PAREN
                break
        if has_p:
            return _lower_delimited_list(
                arena, node, "(", ")", _LIST_IMPORT, doc, opts, cancel, delim_depth
            )
        return _lower_unparen_import_clause(arena, node, doc, opts, cancel)
    if k == SyntaxKind.IMPORT_ITEM:
        var sc = _collect_sig_and_comments(arena, node)
        if len(sc[1]) > 0:
            return _lower_inline_comments_preserving_lines(
                arena, node, doc, opts, cancel, delim_depth
            )
        var sigs = sc[0].copy()
        var parts = List[Int32]()
        for i in range(len(sigs)):
            var ck = arena.child_kind(sigs[i])
            if i > 0 and ck != SyntaxKind.DOT and arena.child_kind(
                sigs[i - 1]
            ) != SyntaxKind.DOT:
                parts.append(doc.space())
            parts.append(_lower_node(arena, sigs[i], doc, opts, cancel))
        return doc.concat(parts)

    # Simple statements
    if k == SyntaxKind.STMT_LIST or k == SyntaxKind.COND_CHAIN:
        var sc = _collect_sig_and_comments(arena, node)
        if len(sc[1]) > 0:
            return _lower_inline_comments_preserving_lines(
                arena, node, doc, opts, cancel, delim_depth
            )
        var parts = List[Int32]()
        var n_ch = arena.node_child_count(node)
        var prev_was_code = False
        var saw_ws = False
        var prev_ck = SyntaxKind.TOK_EOF
        for i in range(n_ch):
            var ch = arena.node_child_at(node, i)
            var ck = arena.child_kind(ch)
            if ck == SyntaxKind.TOK_WS or ck == SyntaxKind.TOK_CONTINUATION or ck == SyntaxKind.TOK_NEWLINE:
                if prev_was_code:
                    saw_ws = True
                continue
            if ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
                continue
            if ck == SyntaxKind.SEMI:
                parts.append(doc.text(";"))
                prev_was_code = True
                saw_ws = False
                prev_ck = ck
                continue
            if prev_ck == SyntaxKind.SEMI:
                parts.append(doc.space())
            elif (
                saw_ws
                and prev_was_code
                and ck != SyntaxKind.COMMA
                and ck != SyntaxKind.COLON
                and ck != SyntaxKind.DOT
                and ck != SyntaxKind.PARAM_LIST
                and ck != SyntaxKind.SUBSCRIPT_LIST
                and ck != SyntaxKind.ARG_LIST
                and ck != SyntaxKind.R_PAREN
                and ck != SyntaxKind.R_BRACKET
                and ck != SyntaxKind.R_BRACE
                and prev_ck != SyntaxKind.DOT
                and prev_ck != SyntaxKind.L_PAREN
                and prev_ck != SyntaxKind.L_BRACKET
                and prev_ck != SyntaxKind.L_BRACE
            ):
                parts.append(doc.space())
            parts.append(_lower_node(arena, ch, doc, opts, cancel))
            prev_was_code = True
            saw_ws = False
            prev_ck = ck
        return doc.concat(parts)
    if (
        k == SyntaxKind.EXPR_STMT
        or k == SyntaxKind.PASS_STMT
        or k == SyntaxKind.BREAK_STMT
        or k == SyntaxKind.CONTINUE_STMT
    ):
        var sc = _collect_sig_and_comments(arena, node)
        if len(sc[1]) > 0:
            return _lower_inline_comments_preserving_lines(
                arena, node, doc, opts, cancel, delim_depth
            )
        return _lower_spaced_children(arena, sc[0], doc, opts, cancel)
    if k == SyntaxKind.ASSIGN_STMT:
        var sc = _collect_sig_and_comments(arena, node)
        if len(sc[1]) > 0:
            return _lower_inline_comments_preserving_lines(
                arena, node, doc, opts, cancel, delim_depth
            )
        var sigs = sc[0].copy()
        var parts = List[Int32]()
        for i in range(len(sigs)):
            var ck = arena.child_kind(sigs[i])
            if ck == SyntaxKind.TYPE_ANNOTATION:
                parts.append(_lower_node(arena, sigs[i], doc, opts, cancel))
            else:
                if i > 0:
                    parts.append(doc.space())
                parts.append(_lower_node(arena, sigs[i], doc, opts, cancel))
        return doc.concat(parts)
    if (
        k == SyntaxKind.AUG_ASSIGN_STMT
        or k == SyntaxKind.RAISE_STMT
        or k == SyntaxKind.DEL_STMT
        or k == SyntaxKind.CASE_BINDING
        or k == SyntaxKind.WITH_ITEM
    ):
        var sc = _collect_sig_and_comments(arena, node)
        if len(sc[1]) > 0:
            return _lower_inline_comments_preserving_lines(
                arena, node, doc, opts, cancel, delim_depth
            )
        return _lower_spaced_children(arena, sc[0], doc, opts, cancel)
    if k == SyntaxKind.RETURN_STMT or k == SyntaxKind.YIELD_STMT:
        var has_nl_after_kw = False
        var seen_kw = False
        var seen_val_after_nl = False
        for i in range(arena.node_child_count(node)):
            var ch = arena.node_child_at(node, i)
            var ck = arena.child_kind(ch)
            if not seen_kw:
                if ck == SyntaxKind.KW_RETURN or ck == SyntaxKind.KW_YIELD:
                    seen_kw = True
                continue
            if ck == SyntaxKind.TOK_NEWLINE:
                has_nl_after_kw = True
            elif not ck.is_trivia() and has_nl_after_kw:
                seen_val_after_nl = True
                break
        if seen_val_after_nl:
            return _lower_bare_return_or_yield(arena, node, doc, opts, cancel)
        var sc = _collect_sig_and_comments(arena, node)
        if len(sc[1]) > 0:
            return _lower_inline_comments_preserving_lines(
                arena, node, doc, opts, cancel, delim_depth, True
            )
        return _lower_spaced_children(arena, sc[0], doc, opts, cancel)
    if k == SyntaxKind.ASSERT_STMT or k == SyntaxKind.GLOBAL_STMT:
        var sc = _collect_sig_and_comments(arena, node)
        if len(sc[1]) > 0:
            return _lower_inline_comments_preserving_lines(
                arena, node, doc, opts, cancel, delim_depth
            )
        var sigs = sc[0].copy()
        var parts = List[Int32]()
        for i in range(len(sigs)):
            var ck = arena.child_kind(sigs[i])
            if ck == SyntaxKind.COMMA:
                parts.append(doc.text(","))
                if i + 1 < len(sigs):
                    parts.append(doc.space())
            else:
                if i > 0 and arena.child_kind(sigs[i - 1]) != SyntaxKind.COMMA:
                    parts.append(doc.space())
                parts.append(_lower_node(arena, sigs[i], doc, opts, cancel))
        return doc.concat(parts)

    # Compound header clause nodes
    if (
        k == SyntaxKind.IF_STMT
        or k == SyntaxKind.ELIF_STMT
        or k == SyntaxKind.ELSE_STMT
        or k == SyntaxKind.FOR_STMT
        or k == SyntaxKind.WHILE_STMT
        or k == SyntaxKind.WITH_STMT
        or k == SyntaxKind.TRY_STMT
        or k == SyntaxKind.EXCEPT_STMT
        or k == SyntaxKind.FINALLY_STMT
        or k == SyntaxKind.MATCH_STMT
        or k == SyntaxKind.CASE_STMT
        or k == SyntaxKind.GUARD_STMT
        or k == SyntaxKind.COMPTIME_IF_STMT
        or k == SyntaxKind.COMPTIME_FOR_STMT
        or k == SyntaxKind.MLIR_REGION_STMT
    ):
        var sc = _collect_sig_and_comments(arena, node)
        if len(sc[1]) > 0:
            return _lower_inline_comments_preserving_lines(
                arena, node, doc, opts, cancel, delim_depth
            )
        var sigs = sc[0].copy()
        var parts = List[Int32]()
        for i in range(len(sigs)):
            var ck = arena.child_kind(sigs[i])
            if ck == SyntaxKind.COLON or ck == SyntaxKind.COMMA:
                parts.append(_lower_node(arena, sigs[i], doc, opts, cancel))
            else:
                if i > 0:
                    parts.append(doc.space())
                parts.append(_lower_node(arena, sigs[i], doc, opts, cancel))
        return doc.concat(parts)

    if k == SyntaxKind.INLINE_SUITE:
        var sc = _collect_sig_and_comments(arena, node)
        if len(sc[1]) > 0:
            return _lower_inline_comments_preserving_lines(
                arena, node, doc, opts, cancel, delim_depth
            )
        return _lower_spaced_children(arena, sc[0], doc, opts, cancel)

    # Inline `var` / `comptime` / `alias` appearing inside a STMT_LIST
    if (
        k == SyntaxKind.DECL_VAR
        or k == SyntaxKind.DECL_COMPTIME
        or k == SyntaxKind.DECL_ALIAS
    ):
        for i in range(arena.node_child_count(node)):
            var ch = arena.node_child_at(node, i)
            if arena.child_kind(ch) == SyntaxKind.HEADER:
                return _lower_var_like_header(arena, ch, doc, opts, cancel)

    # Decorator
    if k == SyntaxKind.DECORATOR:
        var sc = _collect_sig_and_comments(arena, node)
        var sigs = sc[0].copy()
        var parts = List[Int32]()
        for i in range(len(sigs)):
            parts.append(_lower_node(arena, sigs[i], doc, opts, cancel))
        var inline_cmt = extract_line_trailing_comment(arena, node)
        var dec_doc = doc.concat(parts)
        if inline_cmt:
            return doc.pair(
                dec_doc,
                doc.line_suffix(
                    doc.text(
                        "  "
                        + trim_comment_text(
                            arena,
                            inline_cmt.value(),
                            opts.trim_trailing_whitespace,
                        )
                    )
                ),
            )
        return dec_doc

    return _lower_tokens_verbatim(arena, node, doc, opts, cancel)


def _list_meta_for_node(
    arena: GreenArena, node: GreenHandle, k: SyntaxKind
) -> Tuple[Bool, StaticString, StaticString, UInt8]:
    if k == SyntaxKind.ARG_LIST:
        return (True, "(", ")", _LIST_CALL_OR_SEQ)
    if k == SyntaxKind.LIST_EXPR:
        return (True, "[", "]", _LIST_CALL_OR_SEQ)
    if k == SyntaxKind.SET_EXPR or k == SyntaxKind.DICT_EXPR:
        return (True, "{", "}", _LIST_CALL_OR_SEQ)
    if k == SyntaxKind.SUBSCRIPT_LIST:
        return (True, "[", "]", _LIST_SUBSCRIPT)
    if k == SyntaxKind.CONFORMANCE_LIST:
        return (True, "(", ")", _LIST_CONFORMANCE)
    if k == SyntaxKind.PARAM_LIST:
        var open_s: StaticString = "("
        var close_s: StaticString = ")"
        for i in range(arena.node_child_count(node)):
            var ck = arena.child_kind(arena.node_child_at(node, i))
            if ck == SyntaxKind.L_BRACKET:
                open_s = "["
                close_s = "]"
                break
            if ck == SyntaxKind.L_PAREN:
                break
        return (True, open_s, close_s, _LIST_PARAM)
    if k == SyntaxKind.TUPLE_EXPR:
        var has_paren = False
        for i in range(arena.node_child_count(node)):
            var ck = arena.child_kind(arena.node_child_at(node, i))
            if not ck.is_trivia():
                has_paren = ck == SyntaxKind.L_PAREN
                break
        if has_paren:
            return (True, "(", ")", _LIST_TUPLE_PAREN)
        return (True, "", "", _LIST_TUPLE_BARE)
    if k == SyntaxKind.IMPORT_CLAUSE:
        var has_p = False
        for i in range(arena.node_child_count(node)):
            var ck = arena.child_kind(arena.node_child_at(node, i))
            if not ck.is_trivia():
                has_p = ck == SyntaxKind.L_PAREN
                break
        if has_p:
            return (True, "(", ")", _LIST_IMPORT)
    return (False, "", "", 0)


def _build_inline_cmts_state(
    arena: GreenArena,
    node: GreenHandle,
    opts: FormatOptions,
    indent_continuations: Bool,
) -> Tuple[_InlineFrameState, List[GreenHandle]]:
    """Pre-scan `node` into flat iterative ops matching `_lower_inline_comments_preserving_lines`."""
    var ops = List[_InlineOp]()
    var texts = List[String]()
    var children = List[GreenHandle]()
    var in_cont = False
    var n = arena.node_child_count(node)
    var need_space_before = False
    var prev_was_code = False
    var prev_kind = SyntaxKind.TOK_EOF
    var saw_any_out = False
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_WS or ck == SyntaxKind.TOK_CONTINUATION:
            need_space_before = prev_was_code
            continue
        if ck == SyntaxKind.TOK_NEWLINE:
            if saw_any_out:
                if indent_continuations:
                    in_cont = True
                ops.append(_InlineOp(_IL_OP_HARD_LINE, in_cont, 0))
            need_space_before = False
            prev_was_code = False
            continue
        if ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
            continue
        if ck == SyntaxKind.TRIVIA_GROUP:
            var tl = collect_trivia_lines(arena, ch)
            for j in range(len(tl[0])):
                var ctxt = trim_comment_text(
                    arena, tl[0][j].comment, opts.trim_trailing_whitespace
                )
                if prev_was_code:
                    var sp_idx = Int32(len(texts))
                    texts.append("  ")
                    ops.append(_InlineOp(_IL_OP_TEXT, in_cont, sp_idx))
                    prev_was_code = False
                var t_idx = Int32(len(texts))
                texts.append(ctxt)
                ops.append(_InlineOp(_IL_OP_TEXT, in_cont, t_idx))
                if indent_continuations:
                    in_cont = True
                ops.append(_InlineOp(_IL_OP_HARD_LINE, in_cont, 0))
                saw_any_out = True
            need_space_before = False
            continue
        if ck == SyntaxKind.TOK_COMMENT:
            var ctxt = trim_comment_text(arena, ch, opts.trim_trailing_whitespace)
            if prev_was_code:
                var sp_idx = Int32(len(texts))
                texts.append("  ")
                ops.append(_InlineOp(_IL_OP_TEXT, in_cont, sp_idx))
            var t_idx = Int32(len(texts))
            texts.append(ctxt)
            ops.append(_InlineOp(_IL_OP_TEXT, in_cont, t_idx))
            need_space_before = False
            prev_was_code = True
            saw_any_out = True
            continue
        var need_sp = (
            need_space_before
            and prev_kind != SyntaxKind.DOT
            and ck != SyntaxKind.COMMA
            and ck != SyntaxKind.COLON
            and ck != SyntaxKind.R_PAREN
            and ck != SyntaxKind.R_BRACKET
            and ck != SyntaxKind.R_BRACE
            and prev_kind != SyntaxKind.L_PAREN
            and prev_kind != SyntaxKind.L_BRACKET
            and prev_kind != SyntaxKind.L_BRACE
        )
        if need_sp:
            ops.append(_InlineOp(_IL_OP_SPACE, in_cont, 0))
        var c_idx = Int32(len(children))
        children.append(ch)
        ops.append(_InlineOp(_IL_OP_CHILD, in_cont, c_idx))
        saw_any_out = True
        prev_was_code = True
        need_space_before = False
        prev_kind = ck
    return (_InlineFrameState(ops^, texts^, indent_continuations), children^)


def _build_comp_cmt_state(
    arena: GreenArena,
    node: GreenHandle,
    opts: FormatOptions,
) -> Tuple[_InlineFrameState, List[GreenHandle]]:
    """Pre-scan a commented comprehension node into flat iterative ops matching `_lower_comp_expr`."""
    var ops = List[_InlineOp]()
    var texts = List[String]()
    var children = List[GreenHandle]()
    var n = arena.node_child_count(node)
    var in_cont = False
    var need_sp = False
    var prev_code = False
    var prev_k = SyntaxKind.TOK_EOF
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_WS or ck == SyntaxKind.TOK_CONTINUATION:
            need_sp = prev_code
            continue
        if ck == SyntaxKind.TOK_NEWLINE:
            var next_is_close = False
            for j in range(i + 1, n):
                var jk = arena.child_kind(arena.node_child_at(node, j))
                if jk != SyntaxKind.TOK_WS:
                    next_is_close = jk.is_close_delim()
                    break
            if next_is_close:
                in_cont = False
                ops.append(_InlineOp(_IL_OP_CONT_END, False, 0))
                ops.append(_InlineOp(_IL_OP_HARD_LINE, False, 0))
            else:
                in_cont = True
                ops.append(_InlineOp(_IL_OP_HARD_LINE, True, 0))
            need_sp = False
            prev_code = False
            continue
        if ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
            continue
        if ck == SyntaxKind.TOK_COMMENT:
            var ctxt = trim_comment_text(arena, ch, opts.trim_trailing_whitespace)
            if prev_code:
                var sp_idx = Int32(len(texts))
                texts.append("  ")
                ops.append(_InlineOp(_IL_OP_TEXT, in_cont, sp_idx))
            var t_idx = Int32(len(texts))
            texts.append(ctxt)
            ops.append(_InlineOp(_IL_OP_TEXT, in_cont, t_idx))
            need_sp = False
            prev_code = True
            continue
        var emit_sp = (
            need_sp
            and prev_k != SyntaxKind.DOT
            and ck != SyntaxKind.COMMA
            and ck != SyntaxKind.COLON
            and not ck.is_close_delim()
            and not prev_k.is_open_delim()
        )
        if emit_sp:
            ops.append(_InlineOp(_IL_OP_SPACE, in_cont, 0))
        var c_idx = Int32(len(children))
        children.append(ch)
        ops.append(_InlineOp(_IL_OP_CHILD, in_cont, c_idx))
        need_sp = False
        prev_code = True
        prev_k = ck
    return (_InlineFrameState(ops^, texts^, True), children^)


def _lower_node(
    arena: GreenArena,
    root_node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    root_delim_depth: Int = 0,
    allow_expr_cont_indent: Bool = True,
    root_aux: Int32 = 0,
) -> Int32:
    """Iteratively lower any expression/pattern/clause/simple-stmt node using a heap worklist.

    Eliminates C-stack overflow on deeply nested lists, dicts, tuples, calls,
    parens, subscripts, attributes, comprehensions, walrus, patterns,
    commented expressions, and binary/unary/ternary expressions.
    """
    var results = List[Int32](capacity=32)
    results.append(DOC_NONE)
    var stack = List[_LowerFrame](capacity=32)
    var list_states = List[_ListFrameState](capacity=8)
    var sigs_pool = List[List[GreenHandle]](capacity=8)
    var lam_spaces_pool = List[List[Bool]](capacity=4)
    var comp_states = List[_CompFrameState](capacity=4)
    var inline_states = List[_InlineFrameState](capacity=4)
    var delim_dir_states = List[_DelimDirFrameState](capacity=2)
    stack.append(
        _LowerFrame(
            _FK_DISPATCH, False, root_node, 0, 0, 0, Int32(root_delim_depth), root_aux
        )
    )
    var steps = 0

    while len(stack) > 0:
        steps += 1
        if (steps & 255) == 0 and cancel.is_cancelled():
            return doc.empty()

        var top_idx = len(stack) - 1
        var f = stack[top_idx]
        var node = f.node
        var ddepth = Int(f.delim_depth)

        if f.expanded:
            _ = stack.pop()
            var base = Int(f.child_slot_base)
            var cnt = Int(f.child_count)
            var out_id = doc.empty()
            if f.kind == _FK_DELIM_LIST:
                out_id = _assemble_list_from_slots(
                    arena, list_states[Int(f.aux_idx)], results, base, doc, opts
                )
            elif f.kind == _FK_PAREN:
                var inner = List[Int32](capacity=cnt * 2 + 1)
                inner.append(doc.soft_line())
                if cnt > 1:
                    var psigs = sigs_pool[Int(f.aux_idx)].copy()
                    for i in range(cnt):
                        if i > 0:
                            var pk = arena.child_kind(psigs[i - 1])
                            var ck = arena.child_kind(psigs[i])
                            if not _no_space_between_non_comma_items(pk, ck):
                                inner.append(doc.space())
                        inner.append(results[base + i])
                else:
                    for i in range(cnt):
                        inner.append(results[base + i])
                out_id = doc.group(
                    doc.triple(
                        doc.text("("),
                        doc.indent(doc.concat(inner)),
                        doc.pair(doc.soft_line(), doc.text(")")),
                    )
                )
            elif f.kind == _FK_NO_SPACE_CHAIN:
                var parts = List[Int32](capacity=cnt)
                for i in range(cnt):
                    if i > 0 and f.aux_idx == 1:
                        parts.append(doc.space())
                    parts.append(results[base + i])
                out_id = doc.concat(parts)
            elif f.kind == _FK_BINARY:
                var sigs = sigs_pool[Int(f.aux_idx)].copy()
                if cnt == 3 and arena.child_kind(sigs[1]) == SyntaxKind.STAR_STAR:
                    out_id = doc.triple(
                        results[base], doc.text("**"), results[base + 2]
                    )
                else:
                    var parts = List[Int32](capacity=cnt * 2)
                    parts.append(results[base])
                    var sep = doc.soft_line_or_space() if ddepth > 0 else doc.space()
                    var i = 1
                    while i < cnt:
                        var op_k = arena.child_kind(sigs[i])
                        if (
                            op_k == SyntaxKind.KW_NOT
                            and i + 1 < cnt
                            and arena.child_kind(sigs[i + 1]) == SyntaxKind.KW_IN
                        ):
                            parts.append(sep)
                            parts.append(doc.text("not in"))
                            parts.append(doc.space())
                            if i + 2 < cnt:
                                parts.append(results[base + i + 2])
                                i += 3
                                continue
                            i += 2
                            continue
                        if (
                            op_k == SyntaxKind.KW_IS
                            and i + 1 < cnt
                            and arena.child_kind(sigs[i + 1]) == SyntaxKind.KW_NOT
                        ):
                            parts.append(sep)
                            parts.append(doc.text("is not"))
                            parts.append(doc.space())
                            if i + 2 < cnt:
                                parts.append(results[base + i + 2])
                                i += 3
                                continue
                            i += 2
                            continue
                        if i + 1 < cnt:
                            parts.append(sep)
                            parts.append(results[base + i])
                            parts.append(doc.space())
                            parts.append(results[base + i + 1])
                            i += 2
                        else:
                            parts.append(doc.space())
                            parts.append(results[base + i])
                            i += 1
                    out_id = doc.group(doc.concat(parts))
            elif f.kind == _FK_UNARY:
                var sigs = sigs_pool[Int(f.aux_idx)].copy()
                if cnt >= 2:
                    var op_k = arena.child_kind(sigs[0])
                    if op_k == SyntaxKind.KW_NOT or op_k == SyntaxKind.KW_AWAIT:
                        var parts = List[Int32](capacity=cnt * 2)
                        for i in range(cnt):
                            if i > 0:
                                parts.append(doc.space())
                            parts.append(results[base + i])
                        out_id = doc.concat(parts)
                    else:
                        var parts = List[Int32](capacity=cnt)
                        for i in range(cnt):
                            parts.append(results[base + i])
                        out_id = doc.concat(parts)
                else:
                    var parts = List[Int32](capacity=cnt * 2)
                    for i in range(cnt):
                        if i > 0:
                            parts.append(doc.space())
                        parts.append(results[base + i])
                    out_id = doc.concat(parts)
            elif f.kind == _FK_TERNARY:
                if cnt < 5:
                    var parts = List[Int32](capacity=cnt * 2)
                    for i in range(cnt):
                        if i > 0:
                            parts.append(doc.space())
                        parts.append(results[base + i])
                    out_id = doc.concat(parts)
                else:
                    var sep = doc.soft_line_or_space() if ddepth > 0 else doc.space()
                    var parts = List[Int32](capacity=9)
                    parts.append(results[base])
                    parts.append(sep)
                    parts.append(results[base + 1])
                    parts.append(doc.space())
                    parts.append(results[base + 2])
                    parts.append(sep)
                    parts.append(results[base + 3])
                    parts.append(doc.space())
                    parts.append(results[base + 4])
                    out_id = doc.group(doc.concat(parts))
            elif f.kind == _FK_DICT_ITEM:
                var sigs = sigs_pool[Int(f.aux_idx)].copy()
                var parts = List[Int32](capacity=cnt * 2)
                for i in range(cnt):
                    var ck = arena.child_kind(sigs[i])
                    if ck == SyntaxKind.COLON:
                        parts.append(doc.text(":"))
                        if i + 1 < cnt:
                            parts.append(doc.space())
                        continue
                    if ck == SyntaxKind.STAR_STAR:
                        parts.append(doc.text("**"))
                        continue
                    if i > 0:
                        var pk = arena.child_kind(sigs[i - 1])
                        if pk != SyntaxKind.COLON and pk != SyntaxKind.STAR_STAR:
                            parts.append(doc.space())
                    parts.append(results[base + i])
                out_id = doc.concat(parts)
            elif f.kind == _FK_KEYWORD_ARG:
                var parts = List[Int32](capacity=cnt)
                for i in range(cnt):
                    parts.append(results[base + i])
                out_id = doc.concat(parts)
            elif f.kind == _FK_LAMBDA or f.kind == _FK_SPACED_SEQ:
                var sp_flags = lam_spaces_pool[Int(f.aux_idx)].copy()
                var parts = List[Int32](capacity=cnt * 2)
                for i in range(cnt):
                    if sp_flags[i]:
                        parts.append(doc.space())
                    parts.append(results[base + i])
                out_id = doc.concat(parts)
            elif f.kind == _FK_SPACED_GROUP:
                var sp_flags = lam_spaces_pool[Int(f.aux_idx)].copy()
                var parts = List[Int32](capacity=cnt * 2)
                for i in range(cnt):
                    if sp_flags[i]:
                        parts.append(doc.space())
                    parts.append(results[base + i])
                out_id = doc.group(doc.concat(parts))
            elif f.kind == _FK_COMP_EXPR:
                var st = comp_states[Int(f.aux_idx)].copy()
                var inner = List[Int32](capacity=cnt * 2 + 1)
                inner.append(doc.soft_line())
                for i in range(cnt):
                    if i > 0:
                        if st.is_clause[i]:
                            inner.append(
                                doc.soft_line_or_space()
                                if st.inner_depth > 0
                                else doc.space()
                            )
                        else:
                            inner.append(doc.space())
                    inner.append(results[base + i])
                var parts = List[Int32](capacity=4)
                parts.append(doc.text(String(st.open_str)))
                parts.append(doc.indent(doc.concat(inner)))
                parts.append(doc.soft_line())
                parts.append(doc.text(String(st.close_str)))
                out_id = doc.group(doc.concat(parts))
            elif f.kind == _FK_INLINE_CMTS:
                var st = inline_states[Int(f.aux_idx)].copy()
                var first_parts = List[Int32]()
                var cont_parts = List[Int32]()
                for i in range(len(st.ops)):
                    var op = st.ops[i]
                    if op.kind == _IL_OP_CONT_END:
                        if len(cont_parts) > 0:
                            first_parts.append(doc.indent(doc.concat(cont_parts)))
                            cont_parts.clear()
                        continue
                    var val = DOC_NONE
                    if op.kind == _IL_OP_HARD_LINE:
                        val = doc.hard_line()
                    elif op.kind == _IL_OP_SPACE:
                        val = doc.space()
                    elif op.kind == _IL_OP_TEXT:
                        val = doc.text(st.texts[Int(op.idx)])
                    elif op.kind == _IL_OP_CHILD:
                        val = results[base + Int(op.idx)]
                    if op.in_cont:
                        cont_parts.append(val)
                    else:
                        first_parts.append(val)
                if st.indent_continuations and len(cont_parts) > 0:
                    first_parts.append(doc.indent(doc.concat(cont_parts)))
                out_id = doc.group(doc.concat(first_parts), should_break=True)
            elif f.kind == _FK_DELIM_DIR_LIST:
                var st = delim_dir_states[Int(f.aux_idx)].copy()
                var parts = List[Int32](capacity=len(st.lines) * 2)
                for li in range(len(st.lines)):
                    var ln = st.lines[li]
                    if ln.keep_raw:
                        if not ln.is_first_line:
                            parts.append(doc.empty_line())
                        if ln.raw_idx >= 0:
                            parts.append(
                                doc.raw_verbatim_bytes(
                                    st.raw_chunks[Int(ln.raw_idx)]
                                )
                            )
                    else:
                        var lp = List[Int32]()
                        for oi in range(Int(ln.op_start), Int(ln.op_end)):
                            var op = st.ops[oi]
                            if op.kind == _IL_OP_SPACE:
                                lp.append(doc.space())
                            elif op.kind == _IL_OP_TEXT:
                                lp.append(doc.text(st.texts[Int(op.idx)]))
                            elif op.kind == _IL_OP_CHILD:
                                lp.append(results[base + Int(op.idx)])
                        if ln.lines_done > 0 and len(lp) > 0:
                            if ln.first_is_close:
                                if not ln.is_first_line:
                                    parts.append(doc.hard_line())
                                parts.append(doc.concat(lp))
                            else:
                                if not ln.is_first_line:
                                    parts.append(
                                        doc.indent(
                                            doc.pair(
                                                doc.hard_line(), doc.concat(lp)
                                            )
                                        )
                                    )
                                else:
                                    parts.append(doc.indent(doc.concat(lp)))
                        else:
                            if not ln.is_first_line:
                                parts.append(doc.hard_line())
                            parts.append(doc.concat(lp))
                out_id = doc.group(doc.concat(parts), should_break=True)
            results[Int(f.out_slot)] = out_id
            continue

        # Dispatch phase
        if node.is_token():
            _ = stack.pop()
            var tk = arena.child_kind(node)
            if tk == SyntaxKind.MISSING or tk == SyntaxKind.TOK_EOF:
                results[Int(f.out_slot)] = doc.empty()
            else:
                results[Int(f.out_slot)] = _emit_token_text(arena, node, doc, opts)
            continue

        var k = arena.child_kind(node)
        if k == SyntaxKind.ERROR_NODE or k == SyntaxKind.MISSING_NODE:
            _ = stack.pop()
            results[Int(f.out_slot)] = _lower_tokens_verbatim(
                arena, node, doc, opts, cancel
            )
            continue

        var lmeta = _list_meta_for_node(arena, node, k)
        if lmeta[0]:
            var use_style = lmeta[3]
            if k == SyntaxKind.ARG_LIST and f.aux_idx == 1:
                use_style = _LIST_GROUP_PAREN
            elif k == SyntaxKind.LIST_EXPR and f.aux_idx == 2:
                use_style = _LIST_SUBSCRIPT
            if node_has_fmt_off_or_on(arena, node):
                var dd = _build_delim_dir_state(arena, node, opts)
                var dd_idx = Int32(len(delim_dir_states))
                var base = Int32(len(results))
                var dcnt = len(dd[1])
                for _ in range(dcnt):
                    results.append(DOC_NONE)
                stack[top_idx] = _LowerFrame(
                    _FK_DELIM_DIR_LIST,
                    True,
                    node,
                    f.out_slot,
                    base,
                    Int32(dcnt),
                    f.delim_depth,
                    dd_idx,
                )
                for i in range(dcnt - 1, -1, -1):
                    stack.append(
                        _LowerFrame(
                            _FK_DISPATCH,
                            False,
                            dd[1][i],
                            base + Int32(i),
                            0,
                            0,
                            Int32(ddepth + 1),
                            0,
                        )
                    )
                delim_dir_states.append(dd[0].copy())
                continue
            var st = _extract_list_state(
                arena,
                node,
                lmeta[1],
                lmeta[2],
                use_style,
                ddepth,
                allow_expr_cont_indent,
            )
            if k == SyntaxKind.ARG_LIST and (f.aux_idx == 3 or f.aux_idx == 4):
                # Bare `comptime(...)` and parenthesized `lambda () -> (T):` are grouping
                # parens when 1-element without a trailing comma (never emit `(T,)`),
                # while keeping `(1,)` intact as a 1-tuple when a comma was present.
                if len(st.entries) == 1 and not st.trailing_comma_present:
                    st.style = _LIST_GROUP_PAREN
                else:
                    st.style = _LIST_TUPLE_PAREN
            if len(st.entries) == 0:
                _ = stack.pop()
                results[Int(f.out_slot)] = _assemble_empty_list(
                    arena, st, doc, opts
                )
                continue
            var lidx = Int32(len(list_states))
            var base = Int32(len(results))
            var cnt = len(st.entries)
            var item_depth = Int32(
                ddepth + 1 if st.style != _LIST_TUPLE_BARE else ddepth
            )
            for _ in range(cnt):
                results.append(DOC_NONE)
            stack[top_idx] = _LowerFrame(
                _FK_DELIM_LIST, True, node, f.out_slot, base, Int32(cnt), f.delim_depth, lidx
            )
            for i in range(cnt - 1, -1, -1):
                stack.append(
                    _LowerFrame(
                        _FK_DISPATCH,
                        False,
                        st.entries[i].handle,
                        base + Int32(i),
                        0,
                        0,
                        item_depth,
                        0,
                    )
                )
            list_states.append(st^)
            continue

        if k == SyntaxKind.PAREN_EXPR:
            if node_has_fmt_off_or_on(arena, node):
                var dd = _build_delim_dir_state(arena, node, opts)
                var dd_idx = Int32(len(delim_dir_states))
                var base = Int32(len(results))
                var dcnt = len(dd[1])
                for _ in range(dcnt):
                    results.append(DOC_NONE)
                stack[top_idx] = _LowerFrame(
                    _FK_DELIM_DIR_LIST,
                    True,
                    node,
                    f.out_slot,
                    base,
                    Int32(dcnt),
                    f.delim_depth,
                    dd_idx,
                )
                for i in range(dcnt - 1, -1, -1):
                    stack.append(
                        _LowerFrame(
                            _FK_DISPATCH,
                            False,
                            dd[1][i],
                            base + Int32(i),
                            0,
                            0,
                            Int32(ddepth + 1),
                            0,
                        )
                    )
                delim_dir_states.append(dd[0].copy())
                continue
            if node_has_interior_comment(arena, node):
                var st = _extract_list_state(
                    arena, node, "(", ")", _LIST_GROUP_PAREN, ddepth
                )
                if len(st.entries) == 0:
                    _ = stack.pop()
                    results[Int(f.out_slot)] = _assemble_empty_list(
                        arena, st, doc, opts
                    )
                    continue
                var lidx = Int32(len(list_states))
                var base = Int32(len(results))
                var cnt = len(st.entries)
                for _ in range(cnt):
                    results.append(DOC_NONE)
                stack[top_idx] = _LowerFrame(
                    _FK_DELIM_LIST, True, node, f.out_slot, base, Int32(cnt), f.delim_depth, lidx
                )
                for i in range(cnt - 1, -1, -1):
                    stack.append(
                        _LowerFrame(
                            _FK_DISPATCH,
                            False,
                            st.entries[i].handle,
                            base + Int32(i),
                            0,
                            0,
                            Int32(ddepth + 1),
                            0,
                        )
                    )
                list_states.append(st^)
                continue
            var sc = _collect_sig_and_comments(arena, node)
            var inner_sigs = List[GreenHandle]()
            for i in range(len(sc[0])):
                var ck = arena.child_kind(sc[0][i])
                if ck != SyntaxKind.L_PAREN and ck != SyntaxKind.R_PAREN:
                    inner_sigs.append(sc[0][i])
            var base = Int32(len(results))
            var cnt = len(inner_sigs)
            var paux: Int32 = 0
            if cnt > 1:
                paux = Int32(len(sigs_pool))
                sigs_pool.append(inner_sigs.copy())
            for _ in range(cnt):
                results.append(DOC_NONE)
            stack[top_idx] = _LowerFrame(
                _FK_PAREN, True, node, f.out_slot, base, Int32(cnt), f.delim_depth, paux
            )
            for i in range(cnt - 1, -1, -1):
                stack.append(
                    _LowerFrame(
                        _FK_DISPATCH,
                        False,
                        inner_sigs[i],
                        base + Int32(i),
                        0,
                        0,
                        Int32(ddepth + 1),
                        0,
                    )
                )
            continue

        if (
            k == SyntaxKind.TRANSFER_EXPR
            or k == SyntaxKind.STARRED_EXPR
            or k == SyntaxKind.CALL_EXPR
            or k == SyntaxKind.SUBSCRIPT_EXPR
            or k == SyntaxKind.ATTR_EXPR
            or k == SyntaxKind.DOT_ENUM_EXPR
            or k == SyntaxKind.INTRINSIC_EXPR
            or k == SyntaxKind.MLIR_EXPR
            or k == SyntaxKind.KEYWORD_ARG
            or k == SyntaxKind.DICT_ITEM
            or k == SyntaxKind.BINARY_EXPR
            or k == SyntaxKind.BOOL_EXPR
            or k == SyntaxKind.COMPARE_EXPR
            or k == SyntaxKind.UNARY_EXPR
            or k == SyntaxKind.TERNARY_EXPR
        ):
            var sc = _collect_sig_and_comments(arena, node)
            var sigs = sc[0].copy()
            if len(sc[1]) > 0 or (
                ddepth == 0
                and (
                    k == SyntaxKind.BINARY_EXPR
                    or k == SyntaxKind.BOOL_EXPR
                    or k == SyntaxKind.COMPARE_EXPR
                    or k == SyntaxKind.TERNARY_EXPR
                )
                and _has_internal_unescaped_newline(arena, node)
            ):
                var indent_c = allow_expr_cont_indent and (
                    k == SyntaxKind.BINARY_EXPR
                    or k == SyntaxKind.BOOL_EXPR
                    or k == SyntaxKind.COMPARE_EXPR
                    or k == SyntaxKind.TERNARY_EXPR
                )
                var il = _build_inline_cmts_state(arena, node, opts, indent_c)
                var iaux = Int32(len(inline_states))
                var base = Int32(len(results))
                var icnt = len(il[1])
                for _ in range(icnt):
                    results.append(DOC_NONE)
                stack[top_idx] = _LowerFrame(
                    _FK_INLINE_CMTS, True, node, f.out_slot, base, Int32(icnt), f.delim_depth, iaux
                )
                for i in range(icnt - 1, -1, -1):
                    stack.append(
                        _LowerFrame(
                            _FK_DISPATCH,
                            False,
                            il[1][i],
                            base + Int32(i),
                            0,
                            0,
                            f.delim_depth,
                            0,
                        )
                    )
                inline_states.append(il[0].copy())
                continue
            var cnt = len(sigs)
            if cnt == 0:
                _ = stack.pop()
                results[Int(f.out_slot)] = doc.empty()
                continue
            var fk: UInt8 = _FK_NO_SPACE_CHAIN
            var aux: Int32 = 0
            var kw_paren_call = False
            var arg_aux: Int32 = 0
            if k == SyntaxKind.CALL_EXPR and cnt >= 2:
                var h0 = arena.child_kind(sigs[0])
                var h1 = arena.child_kind(sigs[1])
                if h1 == SyntaxKind.ARG_LIST:
                    if h0 == SyntaxKind.ARROW:
                        kw_paren_call = True
                        aux = 1
                        arg_aux = 4
                    elif h0 == SyntaxKind.KW_COMPTIME:
                        kw_paren_call = True
                        aux = 0
                        arg_aux = 3
                    elif (
                        h0 == SyntaxKind.KW_ELSE
                        or h0 == SyntaxKind.KW_ASSERT
                        or h0 == SyntaxKind.KW_IF
                        or h0 == SyntaxKind.KW_ELIF
                        or h0 == SyntaxKind.KW_WHILE
                        or h0 == SyntaxKind.KW_RETURN
                        or h0 == SyntaxKind.KW_YIELD
                        or h0 == SyntaxKind.KW_NOT
                        or h0 == SyntaxKind.KW_AND
                        or h0 == SyntaxKind.KW_OR
                        or h0 == SyntaxKind.KW_IN
                        or h0 == SyntaxKind.KW_IS
                        or h0 == SyntaxKind.KW_RAISE
                    ):
                        kw_paren_call = True
                        aux = 1
                        arg_aux = 1
            if k == SyntaxKind.BINARY_EXPR or k == SyntaxKind.BOOL_EXPR or k == SyntaxKind.COMPARE_EXPR:
                fk = _FK_BINARY
                aux = Int32(len(sigs_pool))
                sigs_pool.append(sigs.copy())
            elif k == SyntaxKind.UNARY_EXPR:
                fk = _FK_UNARY
                aux = Int32(len(sigs_pool))
                sigs_pool.append(sigs.copy())
            elif k == SyntaxKind.TERNARY_EXPR:
                fk = _FK_TERNARY
            elif k == SyntaxKind.DICT_ITEM:
                fk = _FK_DICT_ITEM
                aux = Int32(len(sigs_pool))
                sigs_pool.append(sigs.copy())
            elif k == SyntaxKind.KEYWORD_ARG:
                fk = _FK_KEYWORD_ARG
            var base = Int32(len(results))
            for _ in range(cnt):
                results.append(DOC_NONE)
            stack[top_idx] = _LowerFrame(
                fk, True, node, f.out_slot, base, Int32(cnt), f.delim_depth, aux
            )
            for i in range(cnt - 1, -1, -1):
                var caux: Int32 = 0
                if kw_paren_call and i == 1:
                    caux = arg_aux
                elif (
                    f.aux_idx == 2
                    and i == 0
                    and (
                        k == SyntaxKind.SUBSCRIPT_EXPR
                        or k == SyntaxKind.ATTR_EXPR
                        or k == SyntaxKind.CALL_EXPR
                    )
                ):
                    caux = 2
                stack.append(
                    _LowerFrame(
                        _FK_DISPATCH,
                        False,
                        sigs[i],
                        base + Int32(i),
                        0,
                        0,
                        f.delim_depth,
                        caux,
                    )
                )
            continue

        if k == SyntaxKind.LAMBDA_EXPR:
            var sc = _collect_sig_and_comments(arena, node)
            var sigs = sc[0].copy()
            if len(sc[1]) > 0:
                var il = _build_inline_cmts_state(arena, node, opts, False)
                var iaux = Int32(len(inline_states))
                var base = Int32(len(results))
                var icnt = len(il[1])
                for _ in range(icnt):
                    results.append(DOC_NONE)
                stack[top_idx] = _LowerFrame(
                    _FK_INLINE_CMTS, True, node, f.out_slot, base, Int32(icnt), f.delim_depth, iaux
                )
                for i in range(icnt - 1, -1, -1):
                    stack.append(
                        _LowerFrame(
                            _FK_DISPATCH,
                            False,
                            il[1][i],
                            base + Int32(i),
                            0,
                            0,
                            f.delim_depth,
                            0,
                        )
                    )
                inline_states.append(il[0].copy())
                continue
            var cnt = len(sigs)
            if cnt == 0:
                _ = stack.pop()
                results[Int(f.out_slot)] = doc.empty()
                continue
            var child_handles = List[GreenHandle](capacity=cnt)
            var child_aux = List[Int32](capacity=cnt)
            var sp_flags = List[Bool](capacity=cnt)
            var after_arrow = False
            var in_body = False
            var prev_was_type_base = False
            for i in range(cnt):
                var ch = sigs[i]
                var ck = arena.child_kind(ch)
                var u = _unwrap_single_param_sig(arena, ch)
                var uk = arena.child_kind(u)
                if ck == SyntaxKind.COMMA:
                    child_handles.append(ch)
                    child_aux.append(0)
                    sp_flags.append(False)
                    prev_was_type_base = False
                    continue
                if ck == SyntaxKind.COLON:
                    child_handles.append(ch)
                    child_aux.append(0)
                    sp_flags.append(False)
                    in_body = True
                    after_arrow = False
                    prev_was_type_base = False
                    continue
                if uk == SyntaxKind.ARROW and not in_body:
                    child_handles.append(u)
                    child_aux.append(0)
                    sp_flags.append(i > 0)
                    after_arrow = True
                    prev_was_type_base = False
                    continue
                if (
                    after_arrow
                    and not in_body
                    and prev_was_type_base
                    and _starts_with_dot_or_bracket(arena, u)
                ):
                    # Attach qualified/chained return-type generic args directly with subscript style.
                    var sub_aux: Int32 = 2 if (
                        uk == SyntaxKind.LIST_EXPR
                        or uk == SyntaxKind.SUBSCRIPT_EXPR
                        or uk == SyntaxKind.ATTR_EXPR
                        or uk == SyntaxKind.CALL_EXPR
                    ) else 0
                    child_handles.append(u)
                    child_aux.append(sub_aux)
                    sp_flags.append(False)
                    prev_was_type_base = True
                    continue
                var add_sp = False
                if i > 0:
                    var pk = arena.child_kind(sigs[i - 1])
                    if pk != SyntaxKind.STAR and pk != SyntaxKind.STAR_STAR:
                        add_sp = True
                child_handles.append(ch)
                child_aux.append(0)
                sp_flags.append(add_sp)
                prev_was_type_base = (
                    after_arrow and not in_body and _is_lambda_type_base(arena, u)
                )
            var laux = Int32(len(lam_spaces_pool))
            lam_spaces_pool.append(sp_flags^)
            var base = Int32(len(results))
            for _ in range(cnt):
                results.append(DOC_NONE)
            stack[top_idx] = _LowerFrame(
                _FK_LAMBDA, True, node, f.out_slot, base, Int32(cnt), f.delim_depth, laux
            )
            for i in range(cnt - 1, -1, -1):
                stack.append(
                    _LowerFrame(
                        _FK_DISPATCH,
                        False,
                        child_handles[i],
                        base + Int32(i),
                        0,
                        0,
                        f.delim_depth,
                        child_aux[i],
                    )
                )
            continue

        if (
            k == SyntaxKind.FN_TYPE_EXPR
            or k == SyntaxKind.REF_TYPE_EXPR
            or k == SyntaxKind.SLICE_EXPR
            or k == SyntaxKind.PARAM_ITEM
            or k == SyntaxKind.TYPE_ANNOTATION
            or k == SyntaxKind.RETURN_CLAUSE
            or k == SyntaxKind.RAISES_CLAUSE
            or k == SyntaxKind.TRAIT_COMPOSITION
        ):
            var sc = _collect_sig_and_comments(arena, node)
            var sigs = sc[0].copy()
            var is_hdr_clause = (
                k == SyntaxKind.RETURN_CLAUSE
                or k == SyntaxKind.RAISES_CLAUSE
                or k == SyntaxKind.TRAIT_COMPOSITION
            )
            if len(sc[1]) > 0 or (
                is_hdr_clause
                and ddepth == 0
                and _has_internal_unescaped_newline(arena, node)
            ):
                var il = _build_inline_cmts_state(
                    arena,
                    node,
                    opts,
                    allow_expr_cont_indent if is_hdr_clause else False,
                )
                var iaux = Int32(len(inline_states))
                var base = Int32(len(results))
                var icnt = len(il[1])
                for _ in range(icnt):
                    results.append(DOC_NONE)
                stack[top_idx] = _LowerFrame(
                    _FK_INLINE_CMTS, True, node, f.out_slot, base, Int32(icnt), f.delim_depth, iaux
                )
                for i in range(icnt - 1, -1, -1):
                    stack.append(
                        _LowerFrame(
                            _FK_DISPATCH,
                            False,
                            il[1][i],
                            base + Int32(i),
                            0,
                            0,
                            f.delim_depth,
                            0,
                        )
                    )
                inline_states.append(il[0].copy())
                continue
            var cnt = len(sigs)
            if cnt == 0:
                _ = stack.pop()
                results[Int(f.out_slot)] = doc.empty()
                continue
            var sp_flags = List[Bool](capacity=cnt)
            var child_dd: Int32 = f.delim_depth if k == SyntaxKind.REF_TYPE_EXPR else Int32(0)
            if k == SyntaxKind.FN_TYPE_EXPR:
                for i in range(cnt):
                    var ck = arena.child_kind(sigs[i])
                    sp_flags.append(
                        i > 0
                        and ck != SyntaxKind.PARAM_LIST
                        and ck != SyntaxKind.SUBSCRIPT_LIST
                    )
            elif k == SyntaxKind.REF_TYPE_EXPR:
                for i in range(cnt):
                    var ck = arena.child_kind(sigs[i])
                    var add_sp = False
                    if i > 0:
                        var pk = arena.child_kind(sigs[i - 1])
                        add_sp = not (
                            pk == SyntaxKind.KW_REF
                            and ck == SyntaxKind.SUBSCRIPT_LIST
                        )
                    sp_flags.append(add_sp)
            elif k == SyntaxKind.SLICE_EXPR:
                var needs_spaces = False
                for i in range(cnt):
                    if arena.child_kind(sigs[i]) != SyntaxKind.COLON:
                        if not _is_simple_slice_atom(arena, sigs[i]):
                            needs_spaces = True
                            break
                for i in range(cnt):
                    var ck = arena.child_kind(sigs[i])
                    var add_sp = False
                    if i > 0 and needs_spaces:
                        var pk = arena.child_kind(sigs[i - 1])
                        if (ck == SyntaxKind.COLON and pk != SyntaxKind.COLON) or (
                            ck != SyntaxKind.COLON and pk == SyntaxKind.COLON
                        ):
                            add_sp = True
                    sp_flags.append(add_sp)
            elif k == SyntaxKind.PARAM_ITEM:
                var has_type_ann = False
                for i in range(cnt):
                    if arena.child_kind(sigs[i]) == SyntaxKind.TYPE_ANNOTATION:
                        has_type_ann = True
                        break
                for i in range(cnt):
                    var ck = arena.child_kind(sigs[i])
                    var add_sp = False
                    if ck == SyntaxKind.TYPE_ANNOTATION:
                        add_sp = False
                    elif ck == SyntaxKind.EQUAL:
                        add_sp = has_type_ann
                    elif i > 0:
                        var pk = arena.child_kind(sigs[i - 1])
                        if (
                            pk != SyntaxKind.STAR
                            and pk != SyntaxKind.STAR_STAR
                            and pk != SyntaxKind.EQUAL
                        ):
                            add_sp = True
                        elif pk == SyntaxKind.EQUAL and has_type_ann:
                            add_sp = True
                    sp_flags.append(add_sp)
            elif k == SyntaxKind.TYPE_ANNOTATION:
                for i in range(cnt):
                    var ck = arena.child_kind(sigs[i])
                    sp_flags.append(i > 0 and ck != SyntaxKind.COLON)
            else:
                for i in range(cnt):
                    sp_flags.append(i > 0)
            var saux = Int32(len(lam_spaces_pool))
            lam_spaces_pool.append(sp_flags^)
            var base = Int32(len(results))
            for _ in range(cnt):
                results.append(DOC_NONE)
            var fk = _FK_SPACED_GROUP if is_hdr_clause else _FK_SPACED_SEQ
            stack[top_idx] = _LowerFrame(
                fk, True, node, f.out_slot, base, Int32(cnt), f.delim_depth, saux
            )
            for i in range(cnt - 1, -1, -1):
                stack.append(
                    _LowerFrame(
                        _FK_DISPATCH,
                        False,
                        sigs[i],
                        base + Int32(i),
                        0,
                        0,
                        child_dd,
                        0,
                    )
                )
            continue

        if (
            k == SyntaxKind.LIST_COMP
            or k == SyntaxKind.DICT_COMP
            or k == SyntaxKind.SET_COMP
            or k == SyntaxKind.GEN_EXPR
        ):
            if node_has_interior_comment(arena, node):
                var il = _build_comp_cmt_state(arena, node, opts)
                var iaux = Int32(len(inline_states))
                var base = Int32(len(results))
                var icnt = len(il[1])
                for _ in range(icnt):
                    results.append(DOC_NONE)
                stack[top_idx] = _LowerFrame(
                    _FK_INLINE_CMTS, True, node, f.out_slot, base, Int32(icnt), f.delim_depth, iaux
                )
                for i in range(icnt - 1, -1, -1):
                    stack.append(
                        _LowerFrame(
                            _FK_DISPATCH,
                            False,
                            il[1][i],
                            base + Int32(i),
                            0,
                            0,
                            Int32(ddepth + 1),
                            0,
                        )
                    )
                inline_states.append(il[0].copy())
                continue
            var open_s: StaticString = "["
            var close_s: StaticString = "]"
            if k == SyntaxKind.DICT_COMP or k == SyntaxKind.SET_COMP:
                open_s = "{"
                close_s = "}"
            elif k == SyntaxKind.GEN_EXPR:
                var has_p = False
                for i in range(arena.node_child_count(node)):
                    var ck = arena.child_kind(arena.node_child_at(node, i))
                    if not ck.is_trivia():
                        has_p = ck == SyntaxKind.L_PAREN
                        break
                if has_p:
                    open_s = "("
                    close_s = ")"
                else:
                    open_s = ""
                    close_s = ""
            var sc = _collect_sig_and_comments(arena, node)
            var inner_sigs = List[GreenHandle]()
            var is_clause = List[Bool]()
            for i in range(len(sc[0])):
                var ch = sc[0][i]
                var ck = arena.child_kind(ch)
                if ck.is_open_delim() or ck.is_close_delim():
                    continue
                inner_sigs.append(ch)
                is_clause.append(ck == SyntaxKind.COMP_CLAUSE)
            var inner_dd = Int32(ddepth + 1 if open_s != "" else ddepth)
            var caux = Int32(len(comp_states))
            var base = Int32(len(results))
            var cnt = len(inner_sigs)
            for _ in range(cnt):
                results.append(DOC_NONE)
            stack[top_idx] = _LowerFrame(
                _FK_COMP_EXPR, True, node, f.out_slot, base, Int32(cnt), f.delim_depth, caux
            )
            for i in range(cnt - 1, -1, -1):
                stack.append(
                    _LowerFrame(
                        _FK_DISPATCH,
                        False,
                        inner_sigs[i],
                        base + Int32(i),
                        0,
                        0,
                        inner_dd,
                        0,
                    )
                )
            comp_states.append(_CompFrameState(open_s, close_s, inner_dd, is_clause^))
            continue

        if (
            k == SyntaxKind.COMP_CLAUSE
            or k == SyntaxKind.WALRUS_EXPR
            or k == SyntaxKind.OR_PATTERN
            or k == SyntaxKind.AS_PATTERN
            or k == SyntaxKind.REF_BINDING_PATTERN
            or k == SyntaxKind.CASE_PATTERN
        ):
            var sc = _collect_sig_and_comments(arena, node)
            if len(sc[1]) > 0:
                var il = _build_inline_cmts_state(arena, node, opts, False)
                var iaux = Int32(len(inline_states))
                var base = Int32(len(results))
                var icnt = len(il[1])
                for _ in range(icnt):
                    results.append(DOC_NONE)
                stack[top_idx] = _LowerFrame(
                    _FK_INLINE_CMTS, True, node, f.out_slot, base, Int32(icnt), f.delim_depth, iaux
                )
                for i in range(icnt - 1, -1, -1):
                    stack.append(
                        _LowerFrame(
                            _FK_DISPATCH,
                            False,
                            il[1][i],
                            base + Int32(i),
                            0,
                            0,
                            f.delim_depth,
                            0,
                        )
                    )
                inline_states.append(il[0].copy())
                continue
            var sigs = sc[0].copy()
            var cnt = len(sigs)
            if cnt == 0:
                _ = stack.pop()
                results[Int(f.out_slot)] = doc.empty()
                continue
            var sp_flags = List[Bool](capacity=cnt)
            if k == SyntaxKind.COMP_CLAUSE:
                for i in range(cnt):
                    sp_flags.append(
                        i > 0 and arena.child_kind(sigs[i]) != SyntaxKind.COMMA
                    )
            else:
                for i in range(cnt):
                    sp_flags.append(i > 0)
            var saux = Int32(len(lam_spaces_pool))
            lam_spaces_pool.append(sp_flags^)
            var base = Int32(len(results))
            for _ in range(cnt):
                results.append(DOC_NONE)
            stack[top_idx] = _LowerFrame(
                _FK_SPACED_SEQ, True, node, f.out_slot, base, Int32(cnt), f.delim_depth, saux
            )
            for i in range(cnt - 1, -1, -1):
                stack.append(
                    _LowerFrame(
                        _FK_DISPATCH,
                        False,
                        sigs[i],
                        base + Int32(i),
                        0,
                        0,
                        0,
                        0,
                    )
                )
            continue

        _ = stack.pop()
        results[Int(f.out_slot)] = _lower_node_other(
            arena, node, k, doc, opts, cancel, ddepth, allow_expr_cont_indent
        )

    return results[0]


# ---------------------------------------------------------------------------
# Headers (`HEADER` for decls, imports, var/comptime/alias, compound stmts)
# ---------------------------------------------------------------------------


def _lower_var_like_header(
    arena: GreenArena,
    hdr: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
) -> Int32:
    """Walk `var`/`comptime`/`alias` `HEADER` linearly keeping wrapped continuations indented."""
    var parts = List[Int32]()
    var n = arena.node_child_count(hdr)
    var seen_any_code = False
    var prev_kind = SyntaxKind.TOK_EOF
    var line_has_code = False
    var indented_open = False
    var rhs_parts = List[Int32]()

    for i in range(n):
        var ch = arena.node_child_at(hdr, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_WS or ck == SyntaxKind.TOK_CONTINUATION or ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
            continue
        if ck == SyntaxKind.TOK_NEWLINE:
            if line_has_code or len(parts) > 0 or len(rhs_parts) > 0:
                if i + 1 < n:
                    var has_more = False
                    for j in range(i + 1, n):
                        var jk = arena.child_kind(arena.node_child_at(hdr, j))
                        if jk != SyntaxKind.TOK_WS and jk != SyntaxKind.TOK_NEWLINE:
                            has_more = True
                            break
                    if has_more:
                        if seen_any_code:
                            indented_open = True
                            rhs_parts.append(doc.hard_line())
                        else:
                            parts.append(doc.hard_line())
            line_has_code = False
            continue
        if ck == SyntaxKind.TOK_COMMENT:
            var ctxt = trim_comment_text(arena, ch, opts.trim_trailing_whitespace)
            if line_has_code:
                if indented_open:
                    rhs_parts.append(doc.line_suffix(doc.text("  " + ctxt)))
                else:
                    parts.append(doc.line_suffix(doc.text("  " + ctxt)))
            else:
                if indented_open:
                    rhs_parts.append(doc.text(ctxt))
                else:
                    parts.append(doc.text(ctxt))
            continue
        if ck == SyntaxKind.TRIVIA_GROUP:
            var tl = collect_trivia_lines(arena, ch)
            for j in range(len(tl[0])):
                var ctxt = trim_comment_text(
                    arena, tl[0][j].comment, opts.trim_trailing_whitespace
                )
                if indented_open:
                    rhs_parts.append(doc.text(ctxt))
                    rhs_parts.append(doc.hard_line())
                elif seen_any_code:
                    indented_open = True
                    rhs_parts.append(doc.hard_line())
                    rhs_parts.append(doc.text(ctxt))
                    rhs_parts.append(doc.hard_line())
                else:
                    parts.append(doc.text(ctxt))
                    parts.append(doc.hard_line())
            line_has_code = False
            continue

        # Code child
        var emit_space = False
        if seen_any_code and line_has_code:
            if (
                ck == SyntaxKind.COLON
                or ck == SyntaxKind.COMMA
                or ck == SyntaxKind.SEMI
                or ck == SyntaxKind.PARAM_LIST
            ):
                emit_space = False
            else:
                emit_space = True

        var node_doc = _lower_node(
            arena, ch, doc, opts, cancel, 0, not indented_open
        )
        if indented_open:
            if emit_space:
                rhs_parts.append(doc.space())
            rhs_parts.append(node_doc)
        else:
            if emit_space:
                parts.append(doc.space())
            parts.append(node_doc)

        seen_any_code = True
        line_has_code = True
        prev_kind = ck

    _ = prev_kind
    if indented_open and len(rhs_parts) > 0:
        parts.append(doc.indent(doc.concat(rhs_parts)))
    return doc.concat(parts)


def _lower_import_header(
    arena: GreenArena,
    hdr: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
) -> Int32:
    var parts = List[Int32]()
    var n = arena.node_child_count(hdr)
    var seen_code = False
    var prev_k = SyntaxKind.TOK_EOF
    var line_has_code = False
    for i in range(n):
        var ch = arena.node_child_at(hdr, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_WS or ck == SyntaxKind.TOK_CONTINUATION or ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
            continue
        if ck == SyntaxKind.TOK_NEWLINE:
            line_has_code = False
            continue
        if ck == SyntaxKind.TOK_COMMENT:
            var ctxt = trim_comment_text(arena, ch, opts.trim_trailing_whitespace)
            if line_has_code:
                parts.append(doc.line_suffix(doc.text("  " + ctxt)))
            else:
                parts.append(doc.text(ctxt))
                parts.append(doc.hard_line())
            continue
        if ck == SyntaxKind.TRIVIA_GROUP:
            var tl = collect_trivia_lines(arena, ch)
            for j in range(len(tl[0])):
                parts.append(
                    doc.text(
                        trim_comment_text(
                            arena, tl[0][j].comment, opts.trim_trailing_whitespace
                        )
                    )
                )
                parts.append(doc.hard_line())
            continue
        if seen_code:
            if ck == SyntaxKind.DOT or ck == SyntaxKind.ELLIPSIS:
                if prev_k == SyntaxKind.KW_FROM:
                    parts.append(doc.space())
            elif ck == SyntaxKind.COMMA or ck == SyntaxKind.SEMI:
                pass
            elif (
                (prev_k == SyntaxKind.DOT or prev_k == SyntaxKind.ELLIPSIS)
                and ck != SyntaxKind.KW_IMPORT
            ):
                pass
            else:
                parts.append(doc.space())
        parts.append(_lower_node(arena, ch, doc, opts, cancel))
        seen_code = True
        line_has_code = True
        prev_k = ck
    return doc.concat(parts)


def _doc_flat_width(doc: DocBuilder, root: Int32) -> Int:
    """Compute exact flat display width of `root`, or `-1` if it contains a hard break."""
    if root == DOC_NONE:
        return 0
    var total = 0
    var stack = List[Int32](capacity=32)
    stack.append(root)
    while len(stack) > 0:
        var id = stack.pop()
        if id == DOC_NONE:
            continue
        var el = doc.elems[Int(id)]
        var k = el.kind
        if k == DOC_TEXT or k == DOC_RAW_VERBATIM:
            if el.width < 0:
                return -1
            total += Int(el.width)
        elif k == DOC_SPACE or k == DOC_SOFT_LINE_OR_SPACE:
            total += 1
        elif k == DOC_HARD_LINE or k == DOC_EMPTY_LINE:
            return -1
        elif k == DOC_INDENT or k == DOC_DEDENT:
            stack.append(el.a)
        elif k == DOC_GROUP:
            if (el.flags & DOC_FLAG_SHOULD_BREAK) != 0:
                return -1
            stack.append(el.a)
        elif k == DOC_IF_BREAK:
            stack.append(el.b)
        elif k == DOC_CONCAT or k == DOC_FILL:
            var start = Int(el.a)
            var count = Int(el.b)
            for i in range(count - 1, -1, -1):
                stack.append(doc.children[start + i])
        elif k == DOC_BEST_FITTING:
            var start = Int(el.a)
            if el.b > 0:
                stack.append(doc.children[start])
    return total


def _param_list_has_items(arena: GreenArena, node: GreenHandle) -> Bool:
    if arena.child_kind(node) != SyntaxKind.PARAM_LIST:
        return False
    for i in range(arena.node_child_count(node)):
        var ck = arena.child_kind(arena.node_child_at(node, i))
        if (
            ck != SyntaxKind.L_PAREN
            and ck != SyntaxKind.R_PAREN
            and ck != SyntaxKind.L_BRACKET
            and ck != SyntaxKind.R_BRACKET
            and not ck.is_trivia()
            and ck != SyntaxKind.MISSING
        ):
            return True
    return False


def _lower_decl_header(
    arena: GreenArena,
    hdr: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    fmt_indent_cols: Int = 0,
) -> Int32:
    """Lower function/struct/trait/enum/union/extension `HEADER` preserving line-order comments."""
    var out_lines = List[Int32]()
    var sig_first = List[Int32]()
    var sig_first_chs = List[GreenHandle]()
    var sig_cont = List[Int32]()
    var first_param_doc: Int32 = DOC_NONE
    var n = arena.node_child_count(hdr)
    var seen_sig = False
    var prev_k = SyntaxKind.TOK_EOF
    var line_has_sig = False
    var in_cont = False
    var pending_nl_in_sig = False

    for i in range(n):
        var ch = arena.node_child_at(hdr, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.DECORATOR:
            out_lines.append(_lower_node(arena, ch, doc, opts, cancel))
            out_lines.append(doc.hard_line())
            line_has_sig = False
            continue
        if ck == SyntaxKind.TRIVIA_GROUP:
            var tl = collect_trivia_lines(arena, ch)
            for j in range(len(tl[0])):
                var ctxt = trim_comment_text(
                    arena, tl[0][j].comment, opts.trim_trailing_whitespace
                )
                if not seen_sig:
                    out_lines.append(doc.text(ctxt))
                    out_lines.append(doc.hard_line())
                else:
                    in_cont = True
                    sig_cont.append(doc.hard_line())
                    sig_cont.append(doc.text(ctxt))
                    pending_nl_in_sig = True
            line_has_sig = False
            continue
        if ck == SyntaxKind.TOK_WS or ck == SyntaxKind.TOK_CONTINUATION or ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
            continue
        if ck == SyntaxKind.TOK_NEWLINE:
            if seen_sig:
                pending_nl_in_sig = True
            line_has_sig = False
            continue
        if ck == SyntaxKind.TOK_COMMENT:
            var ctxt = trim_comment_text(arena, ch, opts.trim_trailing_whitespace)
            if not seen_sig:
                out_lines.append(doc.text(ctxt))
                out_lines.append(doc.hard_line())
            elif line_has_sig:
                if in_cont:
                    sig_cont.append(doc.line_suffix(doc.text("  " + ctxt)))
                else:
                    sig_first.append(doc.line_suffix(doc.text("  " + ctxt)))
                    sig_first_chs.append(GreenHandle.INVALID)
            else:
                in_cont = True
                sig_cont.append(doc.hard_line())
                sig_cont.append(doc.text(ctxt))
                pending_nl_in_sig = False
            continue

        # Signature token/clause (each `[...]`, `(...)`, `->`, `where` is already an independent Group!)
        if seen_sig:
            if pending_nl_in_sig:
                in_cont = True
                sig_cont.append(doc.hard_line())
                pending_nl_in_sig = False
            elif (
                ck == SyntaxKind.PARAM_LIST
                or ck == SyntaxKind.CONFORMANCE_LIST
                or ck == SyntaxKind.COLON
                or ck == SyntaxKind.COMMA
                or ck == SyntaxKind.DOT
                or ck == SyntaxKind.R_BRACE
                or ck == SyntaxKind.R_PAREN
                or ck == SyntaxKind.R_BRACKET
                or prev_k == SyntaxKind.DOT
                or prev_k == SyntaxKind.L_BRACE
                or prev_k == SyntaxKind.L_PAREN
                or prev_k == SyntaxKind.L_BRACKET
            ):
                pass
            elif seen_sig:
                if in_cont:
                    sig_cont.append(doc.space())
                else:
                    sig_first.append(doc.space())
                    sig_first_chs.append(GreenHandle.INVALID)
        var nd = _lower_node(
            arena,
            ch,
            doc,
            opts,
            cancel,
            0,
            not (
                in_cont
                and (
                    ck == SyntaxKind.WHERE_CLAUSE
                    or ck == SyntaxKind.RETURN_CLAUSE
                    or ck == SyntaxKind.RAISES_CLAUSE
                )
            ),
        )
        if in_cont:
            sig_cont.append(nd)
        else:
            if (
                first_param_doc == DOC_NONE
                and ck == SyntaxKind.PARAM_LIST
                and _param_list_has_items(arena, ch)
                and nd != DOC_NONE
                and doc.elems[Int(nd)].kind == DOC_GROUP
            ):
                first_param_doc = nd
            sig_first.append(nd)
            sig_first_chs.append(ch)
        seen_sig = True
        line_has_sig = True
        prev_k = ck

    if seen_sig:
        if len(sig_cont) > 0:
            sig_first.append(doc.indent(doc.concat(sig_cont)))
            out_lines.append(doc.group(doc.concat(sig_first), should_break=True))
        else:
            # Break the first non-empty `[...]` / `(...)` param list before `-> Ret[...]`
            # when the full single-line header exceeds `line_length`, matching `mojo format`.
            if first_param_doc != DOC_NONE:
                var flat_w = 0
                var ok_w = True
                for si in range(len(sig_first)):
                    var cw = _doc_flat_width(doc, sig_first[si])
                    if cw < 0:
                        var sch = sig_first_chs[si]
                        if (
                            sch.is_node()
                            and opts.magic_trailing_comma
                            and not node_has_interior_comment(arena, sch)
                        ):
                            var tmp_doc = DocBuilder()
                            var opts_nomtc = opts.copy()
                            opts_nomtc.magic_trailing_comma = False
                            var tmp_nd = _lower_node(
                                arena, sch, tmp_doc, opts_nomtc, cancel
                            )
                            cw = _doc_flat_width(tmp_doc, tmp_nd)
                        if cw < 0:
                            ok_w = False
                            break
                    flat_w += cw
                if ok_w and fmt_indent_cols + flat_w > opts.line_length:
                    doc.elems[Int(first_param_doc)].flags |= DOC_FLAG_SHOULD_BREAK
            out_lines.append(doc.group(doc.concat(sig_first)))
    return doc.concat(out_lines)


def _lower_compound_header(
    arena: GreenArena,
    hdr: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
) -> Int32:
    var parts = List[Int32]()
    var n = arena.node_child_count(hdr)
    var seen_code = False
    var line_has_code = False
    for i in range(n):
        var ch = arena.node_child_at(hdr, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_WS or ck == SyntaxKind.TOK_CONTINUATION or ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
            continue
        if ck == SyntaxKind.TOK_NEWLINE:
            line_has_code = False
            continue
        if ck == SyntaxKind.TRIVIA_GROUP:
            var tl = collect_trivia_lines(arena, ch)
            for j in range(len(tl[0])):
                parts.append(
                    doc.text(
                        trim_comment_text(
                            arena, tl[0][j].comment, opts.trim_trailing_whitespace
                        )
                    )
                )
                parts.append(doc.hard_line())
            continue
        if ck == SyntaxKind.TOK_COMMENT:
            var ctxt = trim_comment_text(arena, ch, opts.trim_trailing_whitespace)
            if line_has_code:
                parts.append(doc.line_suffix(doc.text("  " + ctxt)))
            else:
                parts.append(doc.text(ctxt))
                parts.append(doc.hard_line())
            continue
        if seen_code and ck != SyntaxKind.COLON:
            parts.append(doc.space())
        parts.append(_lower_node(arena, ch, doc, opts, cancel))
        seen_code = True
        line_has_code = True
    return doc.concat(parts)


# ---------------------------------------------------------------------------
# Blocks (`MODULE`, `BLOCK`), `# fmt: off/on/skip`, blank lines & `format_range`
# ---------------------------------------------------------------------------


def _desired_blank_lines(
    is_module: Bool,
    is_type_body: Bool,
    prev_item_kind: UInt8,
    cur_item_kind: UInt8,
    user_blanks: Int,
    prev_was_docstring: Bool,
) -> Int:
    """Compute blank lines matching `mojo format` (`mblack`)."""
    if prev_item_kind == _ITEM_NONE:
        return 0
    if is_module:
        if prev_item_kind == _ITEM_TRIVIA:
            return 2 if user_blanks >= 2 else (1 if user_blanks >= 1 else 0)
        if (
            cur_item_kind == _ITEM_COMPOUND_DECL
            or prev_item_kind == _ITEM_COMPOUND_DECL
        ):
            return 2
        if prev_item_kind == _ITEM_IMPORT and cur_item_kind == _ITEM_IMPORT:
            return 2 if user_blanks >= 2 else (1 if user_blanks >= 1 else 0)
        if (
            prev_item_kind == _ITEM_IMPORT
            and cur_item_kind != _ITEM_IMPORT
        ):
            return 2 if user_blanks >= 2 else 1
        if (
            prev_item_kind == _ITEM_SIMPLE_DECL
            and cur_item_kind == _ITEM_SIMPLE_DECL
        ):
            return 2 if user_blanks >= 2 else (1 if user_blanks >= 1 else 0)
        return 2 if user_blanks >= 2 else (1 if user_blanks >= 1 else 0)
    if is_type_body:
        if prev_was_docstring:
            return 1
        if prev_item_kind == _ITEM_TRIVIA:
            return 1 if user_blanks >= 1 else 0
        if (
            cur_item_kind == _ITEM_COMPOUND_DECL
            or prev_item_kind == _ITEM_COMPOUND_DECL
        ):
            return 1
        return 1 if user_blanks >= 1 else 0
    # Function / compound body: collapse >=2 blank lines to 1; 1 blank line around nested decls.
    if cur_item_kind == _ITEM_CLAUSE:
        return 0
    if prev_item_kind == _ITEM_TRIVIA:
        return 1 if user_blanks >= 1 else 0
    if (
        cur_item_kind == _ITEM_COMPOUND_DECL
        or prev_item_kind == _ITEM_COMPOUND_DECL
    ):
        return 1
    return 1 if user_blanks >= 1 else 0


def _has_val_after_nl(arena: GreenArena, node: GreenHandle) -> Bool:
    var has_nl_after_kw = False
    var seen_kw = False
    for i in range(arena.node_child_count(node)):
        var ck = arena.child_kind(arena.node_child_at(node, i))
        if not seen_kw:
            if ck == SyntaxKind.KW_RETURN or ck == SyntaxKind.KW_YIELD:
                seen_kw = True
            continue
        if ck == SyntaxKind.TOK_NEWLINE:
            has_nl_after_kw = True
        elif not ck.is_trivia() and has_nl_after_kw:
            return True
    return False


def _lower_stmt_line(
    arena: GreenArena,
    node: GreenHandle,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    outer_indents: List[Int] = List[Int](),
    extra_cont_indents: Int = 0,
) -> Int32:
    var parts = List[Int32]()
    var n = arena.node_child_count(node)
    var seen_code = False
    var prev_k = SyntaxKind.TOK_EOF
    var trailing_cmt: Optional[GreenHandle] = None
    var stmt_ind = Int(arena.node_indent_cols(node))
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_WS or ck == SyntaxKind.TOK_CONTINUATION or ck == SyntaxKind.TOK_NEWLINE or ck == SyntaxKind.MISSING or ck == SyntaxKind.TOK_EOF:
            continue
        if ck == SyntaxKind.TOK_COMMENT:
            if seen_code:
                trailing_cmt = ch
            else:
                parts.append(
                    doc.text(
                        trim_comment_text(arena, ch, opts.trim_trailing_whitespace)
                    )
                )
            continue
        if seen_code and ck != SyntaxKind.COMMA and ck != SyntaxKind.COLON and ck != SyntaxKind.SEMI and ck != SyntaxKind.PARAM_LIST and ck != SyntaxKind.SUBSCRIPT_LIST and ck != SyntaxKind.ARG_LIST and prev_k != SyntaxKind.AT:
            parts.append(doc.space())
        if (
            ck == SyntaxKind.RETURN_STMT or ck == SyntaxKind.YIELD_STMT
        ) and _has_val_after_nl(arena, ch):
            parts.append(
                _lower_bare_return_or_yield(
                    arena,
                    ch,
                    doc,
                    opts,
                    cancel,
                    stmt_ind,
                    outer_indents,
                    extra_cont_indents,
                )
            )
        else:
            parts.append(_lower_node(arena, ch, doc, opts, cancel))
        seen_code = True
        prev_k = ck
    var stmt_doc = doc.concat(parts)
    if trailing_cmt:
        return doc.pair(
            stmt_doc,
            doc.line_suffix(
                doc.text(
                    "  "
                    + trim_comment_text(
                        arena,
                        trailing_cmt.value(),
                        opts.trim_trailing_whitespace,
                    )
                )
            ),
        )
    return stmt_doc


def _expand_to_line_start(bs: Span[UInt8, _], pos: Int) -> Int:
    var s = pos
    while s > 0 and not _is_eol_byte(bs[s - 1]):
        s -= 1
    return s


def _count_blank_lines_in_slice(
    bs: Span[UInt8, _], start: Int, end: Int
) -> Int:
    """Count pure blank lines (newlines with only spaces/tabs) in `bs[start:end]`."""
    var blanks = 0
    var line_has_non_ws = False
    var i = start
    while i < end:
        var b = bs[i]
        if b == UInt8(ord("\r")):
            if not line_has_non_ws:
                blanks += 1
            line_has_non_ws = False
            i += 2 if (i + 1 < end and bs[i + 1] == UInt8(ord("\n"))) else 1
            continue
        if b == UInt8(ord("\n")):
            if not line_has_non_ws:
                blanks += 1
            line_has_non_ws = False
            i += 1
            continue
        if b != UInt8(ord(" ")) and b != UInt8(ord("\t")):
            line_has_non_ws = True
        i += 1
    return blanks


def _emit_ws_cols(
    mut out: List[UInt8], cols: Int, out_tw: Int, insert_spaces: Bool
):
    if cols <= 0:
        return
    if insert_spaces or out_tw <= 0 or (cols % out_tw) != 0:
        for _ in range(cols):
            out.append(UInt8(ord(" ")))
    else:
        for _ in range(cols // out_tw):
            out.append(UInt8(ord("\t")))


def _emit_comment_segment(
    src_bytes: Span[UInt8, _],
    seg_start: Int,
    seg_end: Int,
    is_module: Bool,
    is_type_body: Bool,
    next_kind: UInt8,
    mut doc: DocBuilder,
    opts: FormatOptions,
    mut parts: List[Int32],
    mut emitted_any: Bool,
    mut prev_item_kind: UInt8,
    mut prev_was_docstring: Bool,
    mut prev_decl_no_block: Bool,
    mut pending_blanks: Int,
    block_ind: Int,
    outer_indents: List[Int],
    mut starts_own_nl: Bool,
    mut starts_raw_verbatim: Bool,
    allow_leading_nl_dedent: Bool = True,
    preserve_first_blank: Bool = False,
):
    """Emit comment lines and track trailing blank lines from `src_bytes[seg_start:seg_end]`."""
    var i = seg_start
    var cur_blanks = 0
    var emitted_here = False
    while i < seg_end:
        var ls = i
        var le = i
        while le < seg_end and not _is_eol_byte(src_bytes[le]):
            le += 1
        var next_i = le
        if next_i < seg_end:
            if src_bytes[next_i] == UInt8(ord("\r")) and next_i + 1 < seg_end and src_bytes[next_i + 1] == UInt8(ord("\n")):
                next_i += 2
            else:
                next_i += 1
        var cs = _strip_leading_hws(src_bytes, ls, le)
        if cs < le and src_bytes[cs] == UInt8(ord("#")):
            var ce = le
            if opts.trim_trailing_whitespace:
                while ce > cs and (
                    src_bytes[ce - 1] == UInt8(ord(" "))
                    or src_bytes[ce - 1] == UInt8(ord("\t"))
                ):
                    ce -= 1
            var c_ind = 0
            for wi in range(ls, cs):
                if src_bytes[wi] == UInt8(ord("\t")):
                    c_ind = (c_ind // 8 + 1) * 8
                else:
                    c_ind += 1
            var dedent_lvls = 0
            if not is_module:
                dedent_lvls = _dedent_levels_for_comment(
                    c_ind, block_ind, outer_indents
                )
            if emitted_any:
                var want = 0
                if not emitted_here:
                    var user_b = pending_blanks + cur_blanks
                    if is_module and next_kind == _ITEM_COMPOUND_DECL and user_b >= 1:
                        want = 2
                    elif is_module and prev_item_kind == _ITEM_COMPOUND_DECL:
                        want = 2
                    elif is_module and user_b >= 2:
                        want = 2
                    elif is_type_body and (
                        prev_item_kind == _ITEM_COMPOUND_DECL
                        or prev_was_docstring
                        or (next_kind == _ITEM_COMPOUND_DECL and user_b >= 1)
                    ):
                        want = 1
                    elif user_b >= 1:
                        want = 1
                else:
                    want = 1 if cur_blanks >= 1 else 0
                for _ in range(want):
                    parts.append(doc.empty_line())
                if dedent_lvls > 0:
                    parts.append(
                        _wrap_dedents(
                            doc,
                            doc.pair(doc.hard_line(), doc.text_bytes(src_bytes[cs:ce])),
                            dedent_lvls,
                        )
                    )
                else:
                    parts.append(doc.hard_line())
                    parts.append(doc.text_bytes(src_bytes[cs:ce]))
            elif dedent_lvls > 0 or (
                not is_module and not allow_leading_nl_dedent and c_ind < block_ind
            ):
                if allow_leading_nl_dedent and dedent_lvls > 0:
                    if preserve_first_blank and cur_blanks >= 1:
                        parts.append(doc.empty_line())
                    starts_own_nl = True
                    parts.append(
                        _wrap_dedents(
                            doc,
                            doc.pair(doc.hard_line(), doc.text_bytes(src_bytes[cs:ce])),
                            dedent_lvls,
                        )
                    )
                else:
                    var raw_line = List[UInt8]()
                    _emit_ws_cols(raw_line, c_ind, 8, opts.insert_spaces)
                    for bi in range(cs, ce):
                        raw_line.append(src_bytes[bi])
                    starts_raw_verbatim = True
                    parts.append(doc.raw_verbatim_bytes(raw_line))
            elif preserve_first_blank and cur_blanks >= 1:
                starts_own_nl = True
                parts.append(doc.empty_line())
                parts.append(doc.hard_line())
                parts.append(doc.text_bytes(src_bytes[cs:ce]))
            else:
                parts.append(doc.text_bytes(src_bytes[cs:ce]))
            emitted_any = True
            emitted_here = True
            prev_item_kind = _ITEM_TRIVIA
            prev_was_docstring = False
            prev_decl_no_block = False
            pending_blanks = 0
            cur_blanks = 0
        else:
            if next_i > le:
                cur_blanks += 1
        i = next_i
    pending_blanks += cur_blanks


def _append_raw_verbatim_segment(
    src_bytes: Span[UInt8, _],
    raw_start: Int,
    raw_end: Int,
    blank_lines_before: Int,
    mut doc: DocBuilder,
    mut parts: List[Int32],
    mut emitted_any: Bool,
    mut starts_raw_verbatim: Bool,
    exact_start: Bool = False,
):
    var s = raw_start if exact_start else _expand_to_line_start(src_bytes, raw_start)
    var trimmed = _slice_trim_trailing_eol(src_bytes, s, raw_end)
    if emitted_any:
        for _ in range(blank_lines_before):
            parts.append(doc.empty_line())
        parts.append(doc.empty_line())
    else:
        starts_raw_verbatim = True
    parts.append(doc.raw_verbatim_bytes(src_bytes[trimmed[0] : trimmed[1]]))
    emitted_any = True


def _has_leading_tab(bs: Span[UInt8, _], start: Int, end: Int) -> Bool:
    var at_ls = True
    for i in range(start, end):
        var b = bs[i]
        if at_ls:
            if b == UInt8(ord("\t")):
                return True
            if b == UInt8(ord(" ")):
                continue
            at_ls = False
        if b == UInt8(ord("\n")) or b == UInt8(ord("\r")):
            at_ls = True
    return False


def _has_leading_space(bs: Span[UInt8, _], start: Int, end: Int) -> Bool:
    var at_ls = True
    for i in range(start, end):
        var b = bs[i]
        if at_ls:
            if b == UInt8(ord(" ")):
                return True
            if b == UInt8(ord("\t")):
                continue
            if b == UInt8(ord("\n")) or b == UInt8(ord("\r")):
                continue
            at_ls = False
        if b == UInt8(ord("\n")) or b == UInt8(ord("\r")):
            at_ls = True
    return False


def _append_fmt_off_segment(
    arena: GreenArena,
    scope_root: GreenHandle,
    src_bytes: Span[UInt8, _],
    raw_start: Int,
    raw_end: Int,
    blank_lines_before: Int,
    opts: FormatOptions,
    mut doc: DocBuilder,
    mut parts: List[Int32],
    mut emitted_any: Bool,
    mut starts_raw_verbatim: Bool,
    exact_start: Bool = False,
    preserve_trailing_eol: Bool = False,
    file_has_mixed: Bool = False,
):
    var s = raw_start if exact_start else _expand_to_line_start(src_bytes, raw_start)
    var t_start = s
    var t_end = raw_end
    if not preserve_trailing_eol:
        var trimmed = _slice_trim_trailing_eol(src_bytes, s, raw_end)
        t_start = trimmed[0]
        t_end = trimmed[1]
    var need_ws_rewrite: Bool
    if opts.insert_spaces:
        need_ws_rewrite = _has_leading_tab(src_bytes, t_start, t_end)
    else:
        need_ws_rewrite = _has_leading_space(src_bytes, t_start, t_end) or (
            file_has_mixed and _has_leading_tab(src_bytes, t_start, t_end)
        )
    if not need_ws_rewrite:
        if emitted_any:
            for _ in range(blank_lines_before):
                parts.append(doc.empty_line())
            parts.append(doc.empty_line())
        else:
            starts_raw_verbatim = True
        parts.append(doc.raw_verbatim_bytes(src_bytes[t_start:t_end]))
        emitted_any = True
        return
    # Normalize only line-leading `TOK_WS` via CST leaves so string/comment tabs stay untouched.
    # Use 8-col tab stops on mixed tab+space inputs (matching `lexer.mojo:scan_indent`),
    # and `opts.tab_size` on uniform inputs so verbatim blocks match formatted siblings.
    var out_tw = opts.tab_size if opts.tab_size > 0 else 4
    var src_tw = 8 if file_has_mixed else out_tw
    var out_bytes = List[UInt8](capacity=t_end - t_start + 16)
    var ls = _expand_to_line_start(src_bytes, t_start)
    var at_ls = True
    var col = 0
    for i in range(ls, t_start):
        var b = src_bytes[i]
        if at_ls and b == UInt8(ord("\t")):
            col += src_tw - (col % src_tw)
        elif at_ls and b == UInt8(ord(" ")):
            col += 1
        elif b == UInt8(ord("\n")) or b == UInt8(ord("\r")):
            at_ls = True
            col = 0
        else:
            at_ls = False
    var ws_pending = False
    var ws_base_col = col
    var ws_raw = List[UInt8]()
    var ws_had_tab = False
    var ws_had_sp = False
    var keep_mixed_tab_sp = not opts.insert_spaces and not file_has_mixed
    var node_stack = List[GreenHandle](capacity=32)
    var off_stack = List[Int](capacity=32)
    node_stack.append(scope_root)
    off_stack.append(0)
    while len(node_stack) > 0:
        var cur = node_stack.pop()
        var cur_start = off_stack.pop()
        var cur_len = Int(arena.child_text_len(cur))
        var cur_end = cur_start + cur_len
        if cur_end <= t_start or cur_start >= t_end:
            continue
        if cur.is_token():
            var tk = arena.child_kind(cur)
            var tbs = arena.token_bytes_span(cur)
            var lo = (t_start - cur_start) if t_start > cur_start else 0
            var hi = (t_end - cur_start) if t_end < cur_end else cur_len
            if hi > len(tbs):
                hi = len(tbs)
            if tk == SyntaxKind.TOK_WS and at_ls:
                if not ws_pending:
                    ws_base_col = col
                    ws_pending = True
                for wi in range(lo, hi):
                    var b = tbs[wi]
                    if b == UInt8(ord("\t")):
                        col += src_tw - (col % src_tw)
                        ws_had_tab = True
                    else:
                        col += 1
                        ws_had_sp = True
                    if keep_mixed_tab_sp:
                        ws_raw.append(b)
            else:
                if ws_pending and tk != SyntaxKind.TOK_NEWLINE:
                    if opts.insert_spaces:
                        _emit_ws_cols(out_bytes, col - ws_base_col, out_tw, True)
                    elif ws_base_col == 0:
                        if keep_mixed_tab_sp and ws_had_tab and ws_had_sp:
                            for wi in range(len(ws_raw)):
                                out_bytes.append(ws_raw[wi])
                        else:
                            _emit_ws_cols(out_bytes, col, out_tw, False)
                    else:
                        _emit_ws_cols(out_bytes, col - ws_base_col, out_tw, True)
                ws_pending = False
                ws_raw.clear()
                ws_had_tab = False
                ws_had_sp = False
                for wi in range(lo, hi):
                    out_bytes.append(tbs[wi])
                if tk == SyntaxKind.TOK_NEWLINE or tk == SyntaxKind.TOK_CONTINUATION:
                    at_ls = True
                    col = 0
                else:
                    at_ls = False
            continue
        var clen = arena.node_child_count(cur)
        var child_off = cur_end
        for ci in range(clen - 1, -1, -1):
            var ch = arena.node_child_at(cur, ci)
            var ch_len = Int(arena.child_text_len(ch))
            child_off -= ch_len
            if child_off + ch_len > t_start and child_off < t_end:
                node_stack.append(ch)
                off_stack.append(child_off)
    if not preserve_trailing_eol:
        while len(out_bytes) > 0 and _is_eol_byte(out_bytes[len(out_bytes) - 1]):
            _ = out_bytes.pop()
    if emitted_any:
        for _ in range(blank_lines_before):
            parts.append(doc.empty_line())
        parts.append(doc.empty_line())
    else:
        starts_raw_verbatim = True
    parts.append(doc.raw_verbatim_bytes(out_bytes))
    emitted_any = True


def _append_skip_verbatim_segment(
    arena: GreenArena,
    node: GreenHandle,
    src_bytes: Span[UInt8, _],
    raw_start: Int,
    raw_end: Int,
    blank_lines_before: Int,
    opts: FormatOptions,
    mut doc: DocBuilder,
    mut parts: List[Int32],
    mut emitted_any: Bool,
    mut starts_raw_verbatim: Bool,
    file_has_mixed: Bool = False,
):
    var s = _expand_to_line_start(src_bytes, raw_start)
    var trimmed = _slice_trim_trailing_eol(src_bytes, s, raw_end)
    var need_ws_rewrite: Bool
    if opts.insert_spaces:
        need_ws_rewrite = _has_leading_tab(src_bytes, trimmed[0], trimmed[1])
    else:
        need_ws_rewrite = _has_leading_space(
            src_bytes, trimmed[0], trimmed[1]
        ) or (
            file_has_mixed
            and _has_leading_tab(src_bytes, trimmed[0], trimmed[1])
        )
    if not need_ws_rewrite:
        _append_raw_verbatim_segment(
            src_bytes,
            raw_start,
            raw_end,
            blank_lines_before,
            doc,
            parts,
            emitted_any,
            starts_raw_verbatim,
        )
        return
    # Normalize only line-leading `TOK_WS` via CST leaves so string contents stay untouched.
    # Use 8-col tab stops on mixed tab+space inputs (matching `lexer.mojo:scan_indent`)
    # so invalid mixed-indent `# fmt: skip` blocks can never silently alter control flow.
    var out_tw = opts.tab_size if opts.tab_size > 0 else 4
    var src_tw = 8 if file_has_mixed else out_tw
    var out_bytes = List[UInt8](capacity=trimmed[1] - trimmed[0] + 16)
    var at_ls = True
    var col = 0
    var ws_pending = False
    var ws_raw = List[UInt8]()
    var ws_had_tab = False
    var ws_had_sp = False
    var keep_mixed_tab_sp = not opts.insert_spaces and not file_has_mixed
    for i in range(trimmed[0], raw_start):
        var b = src_bytes[i]
        if at_ls and b == UInt8(ord("\t")):
            col += src_tw - (col % src_tw)
            ws_pending = True
            ws_had_tab = True
            if keep_mixed_tab_sp:
                ws_raw.append(b)
        elif at_ls and b == UInt8(ord(" ")):
            col += 1
            ws_pending = True
            ws_had_sp = True
            if keep_mixed_tab_sp:
                ws_raw.append(b)
        else:
            if b == UInt8(ord("\n")) or b == UInt8(ord("\r")):
                ws_pending = False
                ws_raw.clear()
                ws_had_tab = False
                ws_had_sp = False
                out_bytes.append(b)
                at_ls = True
                col = 0
            else:
                if ws_pending:
                    if keep_mixed_tab_sp and ws_had_tab and ws_had_sp:
                        for wi in range(len(ws_raw)):
                            out_bytes.append(ws_raw[wi])
                    else:
                        _emit_ws_cols(out_bytes, col, out_tw, opts.insert_spaces)
                    ws_pending = False
                    ws_raw.clear()
                    ws_had_tab = False
                    ws_had_sp = False
                out_bytes.append(b)
                at_ls = False
    var stack = List[GreenHandle](capacity=16)
    stack.append(node)
    while len(stack) > 0:
        var cur = stack.pop()
        if cur.is_token():
            var tk = arena.child_kind(cur)
            var tbs = arena.token_bytes_span(cur)
            if tk == SyntaxKind.TOK_WS and at_ls:
                ws_pending = True
                for wi in range(len(tbs)):
                    var b = tbs[wi]
                    if b == UInt8(ord("\t")):
                        col += src_tw - (col % src_tw)
                        ws_had_tab = True
                    else:
                        col += 1
                        ws_had_sp = True
                    if keep_mixed_tab_sp:
                        ws_raw.append(b)
            else:
                if ws_pending and tk != SyntaxKind.TOK_NEWLINE:
                    if keep_mixed_tab_sp and ws_had_tab and ws_had_sp:
                        for wi in range(len(ws_raw)):
                            out_bytes.append(ws_raw[wi])
                    else:
                        _emit_ws_cols(out_bytes, col, out_tw, opts.insert_spaces)
                ws_pending = False
                ws_raw.clear()
                ws_had_tab = False
                ws_had_sp = False
                for wi in range(len(tbs)):
                    out_bytes.append(tbs[wi])
                if tk == SyntaxKind.TOK_NEWLINE or tk == SyntaxKind.TOK_CONTINUATION:
                    at_ls = True
                    col = 0
                else:
                    at_ls = False
            continue
        var clen = arena.node_child_count(cur)
        for ci in range(clen - 1, -1, -1):
            stack.append(arena.node_child_at(cur, ci))
    while len(out_bytes) > 0 and _is_eol_byte(out_bytes[len(out_bytes) - 1]):
        _ = out_bytes.pop()
    if emitted_any:
        for _ in range(blank_lines_before):
            parts.append(doc.empty_line())
        parts.append(doc.empty_line())
    else:
        starts_raw_verbatim = True
    parts.append(doc.raw_verbatim_bytes(out_bytes))
    emitted_any = True


def _wrap_indents(mut doc: DocBuilder, inner: Int32, depth: Int) -> Int32:
    var out = inner
    for _ in range(depth):
        out = doc.indent(out)
    return out


def _wrap_dedents(mut doc: DocBuilder, inner: Int32, depth: Int) -> Int32:
    var out = inner
    for _ in range(depth):
        out = doc.dedent(out)
    return out


def _dedent_levels_for_comment(
    c_ind: Int, block_ind: Int, outer_indents: List[Int]
) -> Int:
    if c_ind >= block_ind or len(outer_indents) == 0:
        return 0
    for i in range(len(outer_indents) - 1, -1, -1):
        if outer_indents[i] == c_ind:
            return len(outer_indents) - i
    return 0


def _flush_fmt_off_into_decl(
    arena: GreenArena,
    src_bytes: Span[UInt8, _],
    node: GreenHandle,
    node_start: Int,
    node_end: Int,
    on_byte: Int,
    on_end: Int,
    depth: Int,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    mut cancelled: Bool,
    mut fmt_off: Bool,
    mut fmt_off_start: Int,
    mut fmt_off_exact: Bool,
    mut fmt_off_blanks: Int,
    mut parts: List[Int32],
    mut emitted_any: Bool,
    mut starts_raw_verbatim: Bool,
    mut tail_parts: List[Int32],
    mut tail_has_out: Bool,
    mut tail_ends_raw: Bool,
    outer_indents: List[Int],
    scope_root: GreenHandle,
    file_has_mixed: Bool = False,
) -> Bool:
    """When `# fmt: off` closes inside a `HEADER`/`BLOCK` of `node`, flush verbatim
    through `sub_end`/`on_end` and format remaining statements in the enclosing `BLOCK`(s)
    at relative indent `depth`.
    """
    var nk = arena.child_kind(node)
    if not (nk.is_decl_node() or nk == SyntaxKind.COMPOUND_STMT):
        return False
    var sub_off = node_start
    var n = arena.node_child_count(node)
    for j in range(n):
        var sub = arena.node_child_at(node, j)
        var slen = Int(arena.child_text_len(sub))
        var sub_end = sub_off + slen
        var sk = arena.child_kind(sub)
        if (
            sk == SyntaxKind.HEADER
            and on_byte >= sub_off
            and on_byte < sub_end
            and j + 1 < n
            and arena.child_kind(arena.node_child_at(node, j + 1)) == SyntaxKind.BLOCK
        ):
            var blk = arena.node_child_at(node, j + 1)
            var is_type_body = nk.is_type_decl_node()
            _append_fmt_off_segment(
                arena,
                scope_root,
                src_bytes,
                fmt_off_start,
                sub_end,
                fmt_off_blanks,
                opts,
                doc,
                parts,
                emitted_any,
                starts_raw_verbatim,
                fmt_off_exact,
                False,
                file_has_mixed,
            )
            fmt_off = False
            fmt_off_blanks = 0
            fmt_off_exact = False
            # Re-scan `[on_end, sub_end)` for a re-opened `# fmt: off`.
            var hdr_reopened_fmt_off = False
            if on_end < sub_end:
                var re_scan = on_end
                while re_scan < sub_end:
                    var next_off = find_directive_byte_in_trivia(
                        arena, sub, sub_off, FMT_DIR_OFF, re_scan
                    )
                    if not next_off:
                        break
                    var next_on = find_directive_byte_in_trivia(
                        arena,
                        sub,
                        sub_off,
                        FMT_DIR_ON,
                        next_off.value()[1],
                    )
                    if next_on:
                        re_scan = next_on.value()[1]
                    else:
                        fmt_off = True
                        fmt_off_start = sub_end
                        fmt_off_exact = True
                        fmt_off_blanks = 0
                        hdr_reopened_fmt_off = True
                        break
            var sib_raw = False
            var sib_eof = False
            var sib_own_nl = False
            var sub_outer = outer_indents.copy()
            sub_outer.append(Int(arena.node_indent_cols(node)))
            var sib_doc = _lower_block_children(
                arena,
                scope_root,
                src_bytes,
                blk,
                sub_end,
                0,
                arena.node_child_count(blk) - 1,
                False,
                is_type_body,
                doc,
                opts,
                cancel,
                cancelled,
                fmt_off,
                fmt_off_start,
                fmt_off_exact,
                fmt_off_blanks,
                sib_raw,
                sib_eof,
                sub_outer,
                sib_own_nl,
                True,
                file_has_mixed,
            )
            if cancelled:
                return True
            if not _is_empty_doc(doc, sib_doc):
                var has_hdr_blank = False
                if not hdr_reopened_fmt_off and sub_end < len(src_bytes):
                    var bi = sub_end
                    while bi < len(src_bytes) and (
                        src_bytes[bi] == UInt8(ord(" "))
                        or src_bytes[bi] == UInt8(ord("\t"))
                    ):
                        bi += 1
                    if bi < len(src_bytes) and _is_eol_byte(src_bytes[bi]):
                        has_hdr_blank = True
                if sib_raw:
                    # Line 0 of `sib_doc` already carries original leading indentation.
                    var rlead = List[Int32]()
                    if has_hdr_blank:
                        rlead.append(doc.empty_line())
                    rlead.append(doc.empty_line())
                    rlead.append(_wrap_indents(doc, sib_doc, depth))
                    tail_parts.append(doc.concat(rlead))
                elif sib_own_nl:
                    if has_hdr_blank:
                        tail_parts.append(
                            doc.pair(
                                doc.empty_line(),
                                _wrap_indents(doc, sib_doc, depth),
                            )
                        )
                    else:
                        tail_parts.append(_wrap_indents(doc, sib_doc, depth))
                else:
                    var body_lead = doc.pair(doc.hard_line(), sib_doc)
                    if has_hdr_blank:
                        body_lead = doc.pair(doc.empty_line(), body_lead)
                    tail_parts.append(_wrap_indents(doc, body_lead, depth))
                tail_has_out = True
                tail_ends_raw = sib_eof
            return True
        if sk == SyntaxKind.BLOCK and on_byte >= sub_off and on_byte < sub_end:
            var blen = arena.node_child_count(sub)
            var boff = sub_off
            var is_type_body = nk.is_type_decl_node()
            for k in range(blen):
                var bch = arena.node_child_at(sub, k)
                var bch_len = Int(arena.child_text_len(bch))
                var bch_end = boff + bch_len
                var bck = arena.child_kind(bch)
                if on_byte >= boff and on_byte < bch_end:
                    var inner_parts = List[Int32]()
                    var inner_has = False
                    var inner_starts_raw = False
                    var inner_starts_own_nl = False
                    var inner_first_raw_blanks = 0
                    var rem_prev_kind: UInt8 = _ITEM_STMT
                    var rem_prev_doc = False
                    var rem_prev_no_blk = False
                    var rem_blanks = 0
                    var handled_here = False
                    if bck == SyntaxKind.TRIVIA_GROUP:
                        _append_fmt_off_segment(
                            arena,
                            scope_root,
                            src_bytes,
                            fmt_off_start,
                            on_end,
                            fmt_off_blanks,
                            opts,
                            doc,
                            parts,
                            emitted_any,
                            starts_raw_verbatim,
                            fmt_off_exact,
                            False,
                            file_has_mixed,
                        )
                        fmt_off = False
                        fmt_off_blanks = 0
                        fmt_off_exact = False
                        handled_here = True
                        if on_end < bch_end:
                            var sub_ind = Int(arena.node_indent_cols(sub))
                            var sub_outer = outer_indents.copy()
                            sub_outer.append(Int(arena.node_indent_cols(node)))
                            var scan_pos = on_end
                            while scan_pos < bch_end:
                                if not fmt_off:
                                    var next_off = find_directive_byte_in_trivia(
                                        arena, bch, boff, FMT_DIR_OFF, scan_pos
                                    )
                                    if next_off:
                                        var os = next_off.value()[0]
                                        var oe = next_off.value()[1]
                                        if os > scan_pos:
                                            _emit_comment_segment(
                                                src_bytes,
                                                scan_pos,
                                                os,
                                                False,
                                                is_type_body,
                                                _ITEM_STMT,
                                                doc,
                                                opts,
                                                inner_parts,
                                                inner_has,
                                                rem_prev_kind,
                                                rem_prev_doc,
                                                rem_prev_no_blk,
                                                rem_blanks,
                                                sub_ind,
                                                sub_outer,
                                                inner_starts_own_nl,
                                                inner_starts_raw,
                                                True,
                                                True,
                                            )
                                        fmt_off = True
                                        fmt_off_start = _expand_to_line_start(
                                            src_bytes, os
                                        )
                                        fmt_off_exact = False
                                        fmt_off_blanks = rem_blanks
                                        rem_blanks = 0
                                        scan_pos = oe
                                    else:
                                        var next_k: UInt8 = _ITEM_NONE
                                        if k + 1 < blen:
                                            next_k = _classify_block_item(
                                                arena,
                                                arena.node_child_at(sub, k + 1),
                                            )
                                        _emit_comment_segment(
                                            src_bytes,
                                            scan_pos,
                                            bch_end,
                                            False,
                                            is_type_body,
                                            next_k,
                                            doc,
                                            opts,
                                            inner_parts,
                                            inner_has,
                                            rem_prev_kind,
                                            rem_prev_doc,
                                            rem_prev_no_blk,
                                            rem_blanks,
                                            sub_ind,
                                            sub_outer,
                                            inner_starts_own_nl,
                                            inner_starts_raw,
                                            True,
                                            True,
                                        )
                                        break
                                else:
                                    var next_on = find_directive_byte_in_trivia(
                                        arena, bch, boff, FMT_DIR_ON, scan_pos
                                    )
                                    if not next_on:
                                        break
                                    var oe = next_on.value()[1]
                                    if not inner_has and fmt_off_blanks > 0:
                                        inner_first_raw_blanks = fmt_off_blanks
                                    _append_fmt_off_segment(
                                        arena,
                                        scope_root,
                                        src_bytes,
                                        fmt_off_start,
                                        oe,
                                        fmt_off_blanks,
                                        opts,
                                        doc,
                                        inner_parts,
                                        inner_has,
                                        inner_starts_raw,
                                        fmt_off_exact,
                                        False,
                                        file_has_mixed,
                                    )
                                    fmt_off = False
                                    fmt_off_blanks = 0
                                    fmt_off_exact = False
                                    rem_prev_kind = _ITEM_STMT
                                    rem_prev_no_blk = False
                                    rem_blanks = 0
                                    scan_pos = oe
                    elif bck.is_decl_node() or bck == SyntaxKind.COMPOUND_STMT:
                        var rec_tail = List[Int32]()
                        var rec_has = False
                        var rec_eof = False
                        var child_outer = outer_indents.copy()
                        child_outer.append(Int(arena.node_indent_cols(node)))
                        if _flush_fmt_off_into_decl(
                            arena,
                            src_bytes,
                            bch,
                            boff,
                            bch_end,
                            on_byte,
                            on_end,
                            depth + 1,
                            doc,
                            opts,
                            cancel,
                            cancelled,
                            fmt_off,
                            fmt_off_start,
                            fmt_off_exact,
                            fmt_off_blanks,
                            parts,
                            emitted_any,
                            starts_raw_verbatim,
                            rec_tail,
                            rec_has,
                            rec_eof,
                            child_outer,
                            scope_root,
                            file_has_mixed,
                        ):
                            if cancelled:
                                return True
                            if rec_has:
                                for ti in range(len(rec_tail)):
                                    tail_parts.append(rec_tail[ti])
                                tail_has_out = True
                                tail_ends_raw = rec_eof
                            handled_here = True
                            rem_prev_kind = _classify_block_item(arena, bch)
                    if not handled_here:
                        _append_fmt_off_segment(
                            arena,
                            scope_root,
                            src_bytes,
                            fmt_off_start,
                            bch_end,
                            fmt_off_blanks,
                            opts,
                            doc,
                            parts,
                            emitted_any,
                            starts_raw_verbatim,
                            fmt_off_exact,
                            False,
                            file_has_mixed,
                        )
                        fmt_off = False
                        fmt_off_blanks = 0
                        fmt_off_exact = False
                        if on_end < bch_end:
                            var re_scan = on_end
                            while re_scan < bch_end:
                                var next_off = find_directive_byte_in_trivia(
                                    arena, bch, boff, FMT_DIR_OFF, re_scan
                                )
                                if not next_off:
                                    break
                                var next_on = find_directive_byte_in_trivia(
                                    arena,
                                    bch,
                                    boff,
                                    FMT_DIR_ON,
                                    next_off.value()[1],
                                )
                                if next_on:
                                    re_scan = next_on.value()[1]
                                else:
                                    fmt_off = True
                                    fmt_off_start = bch_end
                                    fmt_off_exact = True
                                    fmt_off_blanks = 0
                                    break
                    if inner_has:
                        if inner_starts_raw:
                            var rlead = List[Int32]()
                            for _ in range(inner_first_raw_blanks):
                                rlead.append(doc.empty_line())
                            rlead.append(doc.empty_line())
                            rlead.append(
                                _wrap_indents(
                                    doc, doc.concat(inner_parts), depth
                                )
                            )
                            tail_parts.append(doc.concat(rlead))
                        elif inner_starts_own_nl:
                            tail_parts.append(
                                _wrap_indents(doc, doc.concat(inner_parts), depth)
                            )
                        else:
                            tail_parts.append(
                                _wrap_indents(
                                    doc,
                                    doc.pair(doc.hard_line(), doc.concat(inner_parts)),
                                    depth,
                                )
                            )
                        tail_has_out = True
                        tail_ends_raw = False
                    if k + 1 < blen:
                        var sib_raw = False
                        var sib_eof = False
                        var sib_own_nl = False
                        var sub_outer = outer_indents.copy()
                        sub_outer.append(Int(arena.node_indent_cols(node)))
                        var pre_sib_fmt_off_blanks = fmt_off_blanks
                        var sib_doc = _lower_block_children(
                            arena,
                            scope_root,
                            src_bytes,
                            sub,
                            sub_off,
                            k + 1,
                            blen - 1,
                            False,
                            is_type_body,
                            doc,
                            opts,
                            cancel,
                            cancelled,
                            fmt_off,
                            fmt_off_start,
                            fmt_off_exact,
                            fmt_off_blanks,
                            sib_raw,
                            sib_eof,
                            sub_outer,
                            sib_own_nl,
                            True,
                            file_has_mixed,
                        )
                        if cancelled:
                            return True
                        if not _is_empty_doc(doc, sib_doc):
                            var sib_sep_blanks = 0
                            if inner_has or tail_has_out:
                                var next_ik = _classify_block_item(
                                    arena, arena.node_child_at(sub, k + 1)
                                )
                                sib_sep_blanks = _desired_blank_lines(
                                    False,
                                    is_type_body,
                                    rem_prev_kind,
                                    next_ik,
                                    rem_blanks,
                                    False,
                                )
                            elif rem_blanks >= 1:
                                sib_sep_blanks = 1
                            elif sib_raw and pre_sib_fmt_off_blanks >= 1:
                                sib_sep_blanks = pre_sib_fmt_off_blanks
                            var wrap_p = List[Int32]()
                            for _ in range(sib_sep_blanks):
                                wrap_p.append(doc.empty_line())
                            if sib_raw:
                                # Line 0 of `sib_doc` already carries original leading indentation.
                                wrap_p.append(doc.empty_line())
                                wrap_p.append(_wrap_indents(doc, sib_doc, depth))
                                tail_parts.append(doc.concat(wrap_p))
                            elif sib_own_nl:
                                wrap_p.append(sib_doc)
                                tail_parts.append(
                                    _wrap_indents(doc, doc.concat(wrap_p), depth)
                                )
                            else:
                                wrap_p.append(doc.hard_line())
                                wrap_p.append(sib_doc)
                                tail_parts.append(
                                    _wrap_indents(doc, doc.concat(wrap_p), depth)
                                )
                            tail_has_out = True
                            tail_ends_raw = sib_eof
                    return True
                boff = bch_end
        sub_off = sub_end
    return False


def _lower_block_children(
    arena: GreenArena,
    scope_root: GreenHandle,
    src_bytes: Span[UInt8, _],
    block_node: GreenHandle,
    block_start_byte: Int,
    first_idx: Int,
    last_idx: Int,
    is_module: Bool,
    is_type_body: Bool,
    mut doc: DocBuilder,
    opts: FormatOptions,
    cancel: CancelToken,
    mut cancelled: Bool,
    mut fmt_off: Bool,
    mut fmt_off_start: Int,
    mut fmt_off_exact: Bool,
    mut fmt_off_blanks: Int,
    mut starts_raw_verbatim: Bool,
    mut ends_raw_verbatim: Bool,
    outer_indents: List[Int],
    mut starts_own_nl: Bool,
    allow_leading_nl_dedent: Bool = True,
    file_has_mixed: Bool = False,
) -> Int32:
    """Lower children `[first_idx, last_idx]` of `MODULE` or `BLOCK` handling trivia, blank lines, and `# fmt: off/on/skip`."""
    var parts = List[Int32]()
    var block_ind = Int(arena.node_indent_cols(block_node))
    var cur_byte = block_start_byte
    for i in range(first_idx):
        cur_byte += Int(arena.child_text_len(arena.node_child_at(block_node, i)))

    var prev_item_kind: UInt8 = _ITEM_NONE
    var prev_was_docstring = False
    var prev_decl_no_block = False
    var prev_decl_indent = 0
    var prev_was_bare_yield = False
    var prev_bare_yield_indent = 0
    var prev_was_comptime_match = False
    var prev_cm_indent = 0
    var prev_was_str_cont = False
    var prev_str_cont_indent = 0
    var prev_cont_val_ind = -1
    var cont_ind_stack = List[Int]()
    var cont_rank_levels = List[Int]()
    var pending_blanks = 0
    var emitted_any = False
    var skip_trivia_comments = 0
    var skip_trivia_start_byte = -1

    var idx = first_idx
    while idx <= last_idx:
        if cancel.is_cancelled():
            cancelled = True
            return doc.empty()

        var ch = arena.node_child_at(block_node, idx)
        var ch_len = Int(arena.child_text_len(ch))
        var ch_start = cur_byte
        var ch_end = cur_byte + ch_len
        var ck = arena.child_kind(ch)
        cur_byte = ch_end

        if fmt_off:
            if ck == SyntaxKind.TRIVIA_GROUP:
                if trivia_group_has_directive(arena, ch, FMT_DIR_ON):
                    var scan_pos = ch_start
                    while scan_pos < ch_end:
                        if fmt_off:
                            var on_opt = find_directive_byte_in_trivia(
                                arena, ch, ch_start, FMT_DIR_ON, scan_pos
                            )
                            if not on_opt:
                                break
                            var on_end = on_opt.value()[1]
                            _append_fmt_off_segment(
                                arena,
                                scope_root,
                                src_bytes,
                                fmt_off_start,
                                on_end,
                                fmt_off_blanks,
                                opts,
                                doc,
                                parts,
                                emitted_any,
                                starts_raw_verbatim,
                                fmt_off_exact,
                                False,
                                file_has_mixed,
                            )
                            fmt_off = False
                            fmt_off_blanks = 0
                            fmt_off_exact = False
                            prev_item_kind = _ITEM_STMT
                            prev_decl_no_block = False
                            prev_was_bare_yield = False
                            prev_was_str_cont = False
                            prev_cont_val_ind = -1
                            cont_ind_stack.clear()
                            cont_rank_levels.clear()
                            pending_blanks = 0
                            scan_pos = on_end
                        else:
                            var off_opt = find_directive_byte_in_trivia(
                                arena, ch, ch_start, FMT_DIR_OFF, scan_pos
                            )
                            if off_opt:
                                var off_s = off_opt.value()[0]
                                var off_e = off_opt.value()[1]
                                if off_s > scan_pos:
                                    _emit_comment_segment(
                                        src_bytes,
                                        scan_pos,
                                        off_s,
                                        is_module,
                                        is_type_body,
                                        _ITEM_STMT,
                                        doc,
                                        opts,
                                        parts,
                                        emitted_any,
                                        prev_item_kind,
                                        prev_was_docstring,
                                        prev_decl_no_block,
                                        pending_blanks,
                                        block_ind,
                                        outer_indents,
                                        starts_own_nl,
                                        starts_raw_verbatim,
                                        allow_leading_nl_dedent,
                                    )
                                fmt_off = True
                                fmt_off_start = _expand_to_line_start(src_bytes, off_s)
                                fmt_off_exact = False
                                fmt_off_blanks = pending_blanks
                                pending_blanks = 0
                                scan_pos = off_e
                            else:
                                var next_k: UInt8 = _ITEM_NONE
                                if idx + 1 <= last_idx:
                                    next_k = _classify_block_item(
                                        arena,
                                        arena.node_child_at(block_node, idx + 1),
                                    )
                                _emit_comment_segment(
                                    src_bytes,
                                    scan_pos,
                                    ch_end,
                                    is_module,
                                    is_type_body,
                                    next_k,
                                    doc,
                                    opts,
                                    parts,
                                    emitted_any,
                                    prev_item_kind,
                                    prev_was_docstring,
                                    prev_decl_no_block,
                                    pending_blanks,
                                    block_ind,
                                    outer_indents,
                                    starts_own_nl,
                                    starts_raw_verbatim,
                                    allow_leading_nl_dedent,
                                )
                                break
                idx += 1
                continue
            elif node_has_fmt_off_or_on(arena, ch):
                var on_opt = find_directive_byte_in_trivia(
                    arena, ch, ch_start, FMT_DIR_ON, ch_start
                )
                if on_opt:
                    var on_byte = on_opt.value()[0]
                    var on_end = on_opt.value()[1]
                    var tail_parts = List[Int32]()
                    var tail_has_out = False
                    var tail_ends_raw = False
                    var descended_flush = False
                    if on_end < ch_end and (
                        ck.is_decl_node() or ck == SyntaxKind.COMPOUND_STMT
                    ):
                        descended_flush = _flush_fmt_off_into_decl(
                            arena,
                            src_bytes,
                            ch,
                            ch_start,
                            ch_end,
                            on_byte,
                            on_end,
                            1,
                            doc,
                            opts,
                            cancel,
                            cancelled,
                            fmt_off,
                            fmt_off_start,
                            fmt_off_exact,
                            fmt_off_blanks,
                            parts,
                            emitted_any,
                            starts_raw_verbatim,
                            tail_parts,
                            tail_has_out,
                            tail_ends_raw,
                            outer_indents,
                            scope_root,
                            file_has_mixed,
                        )
                        if cancelled:
                            return doc.empty()
                        if descended_flush:
                            if tail_has_out:
                                for ti in range(len(tail_parts)):
                                    parts.append(tail_parts[ti])
                                if tail_ends_raw and idx == last_idx:
                                    ends_raw_verbatim = True
                            prev_item_kind = _classify_block_item(arena, ch)
                            prev_was_docstring = False
                            prev_decl_no_block = False
                            prev_was_bare_yield = False
                            prev_was_comptime_match = False
                            prev_was_str_cont = False
                            prev_cont_val_ind = -1
                            cont_ind_stack.clear()
                            cont_rank_levels.clear()
                            pending_blanks = 0
                    if not descended_flush:
                        var flush_end = ch_end if on_end < ch_end else on_end
                        _append_fmt_off_segment(
                            arena,
                            scope_root,
                            src_bytes,
                            fmt_off_start,
                            flush_end,
                            fmt_off_blanks,
                            opts,
                            doc,
                            parts,
                            emitted_any,
                            starts_raw_verbatim,
                            fmt_off_exact,
                            False,
                            file_has_mixed,
                        )
                        fmt_off = False
                        fmt_off_blanks = 0
                        fmt_off_exact = False
                        prev_item_kind = _ITEM_STMT
                        prev_decl_no_block = False
                        prev_was_bare_yield = False
                        prev_was_str_cont = False
                        prev_cont_val_ind = -1
                        cont_ind_stack.clear()
                        cont_rank_levels.clear()
                        pending_blanks = 0
                        # If another `# fmt: off` occurs inside `ch` after `on_end`, re-open it.
                        if on_end < ch_end:
                            var re_scan = on_end
                            while re_scan < ch_end:
                                var next_off = find_directive_byte_in_trivia(
                                    arena, ch, ch_start, FMT_DIR_OFF, re_scan
                                )
                                if not next_off:
                                    break
                                var next_on = find_directive_byte_in_trivia(
                                    arena,
                                    ch,
                                    ch_start,
                                    FMT_DIR_ON,
                                    next_off.value()[1],
                                )
                                if next_on:
                                    re_scan = next_on.value()[1]
                                else:
                                    # Already flushed verbatim through `ch_end`; track state from `ch_end` onward.
                                    fmt_off = True
                                    fmt_off_start = ch_end
                                    fmt_off_exact = True
                                    fmt_off_blanks = 0
                                    break
                idx += 1
                continue
            idx += 1
            continue

        # Handle `TRIVIA_GROUP` (with possible multiple `# fmt: off`/`# fmt: on` toggles)
        if ck == SyntaxKind.TRIVIA_GROUP:
            if trivia_group_has_directive(arena, ch, FMT_DIR_OFF):
                var scan_pos = (
                    skip_trivia_start_byte
                    if skip_trivia_start_byte >= 0
                    else ch_start
                )
                skip_trivia_comments = 0
                skip_trivia_start_byte = -1
                while scan_pos < ch_end:
                    if not fmt_off:
                        var off_opt = find_directive_byte_in_trivia(
                            arena, ch, ch_start, FMT_DIR_OFF, scan_pos
                        )
                        if off_opt:
                            var off_s = off_opt.value()[0]
                            var off_e = off_opt.value()[1]
                            if off_s > scan_pos:
                                _emit_comment_segment(
                                    src_bytes,
                                    scan_pos,
                                    off_s,
                                    is_module,
                                    is_type_body,
                                    _ITEM_STMT,
                                    doc,
                                    opts,
                                    parts,
                                    emitted_any,
                                    prev_item_kind,
                                    prev_was_docstring,
                                    prev_decl_no_block,
                                    pending_blanks,
                                    block_ind,
                                    outer_indents,
                                    starts_own_nl,
                                    starts_raw_verbatim,
                                    allow_leading_nl_dedent,
                                )
                            fmt_off = True
                            fmt_off_start = _expand_to_line_start(src_bytes, off_s)
                            fmt_off_exact = False
                            fmt_off_blanks = pending_blanks
                            pending_blanks = 0
                            scan_pos = off_e
                        else:
                            var next_k: UInt8 = _ITEM_NONE
                            if idx + 1 <= last_idx:
                                next_k = _classify_block_item(
                                    arena,
                                    arena.node_child_at(block_node, idx + 1),
                                )
                            _emit_comment_segment(
                                src_bytes,
                                scan_pos,
                                ch_end,
                                is_module,
                                is_type_body,
                                next_k,
                                doc,
                                opts,
                                parts,
                                emitted_any,
                                prev_item_kind,
                                prev_was_docstring,
                                prev_decl_no_block,
                                pending_blanks,
                                block_ind,
                                outer_indents,
                                starts_own_nl,
                                starts_raw_verbatim,
                                allow_leading_nl_dedent,
                            )
                            break
                    else:
                        var on_opt = find_directive_byte_in_trivia(
                            arena, ch, ch_start, FMT_DIR_ON, scan_pos
                        )
                        if not on_opt:
                            break
                        var on_end = on_opt.value()[1]
                        _append_fmt_off_segment(
                            arena,
                            scope_root,
                            src_bytes,
                            fmt_off_start,
                            on_end,
                            fmt_off_blanks,
                            opts,
                            doc,
                            parts,
                            emitted_any,
                            starts_raw_verbatim,
                            fmt_off_exact,
                            False,
                            file_has_mixed,
                        )
                        fmt_off = False
                        fmt_off_blanks = 0
                        fmt_off_exact = False
                        prev_item_kind = _ITEM_STMT
                        prev_decl_no_block = False
                        prev_was_bare_yield = False
                        prev_was_str_cont = False
                        prev_cont_val_ind = -1
                        cont_ind_stack.clear()
                        cont_rank_levels.clear()
                        pending_blanks = 0
                        scan_pos = on_end
                idx += 1
                continue

            # Regular `TRIVIA_GROUP` (comment lines & blank lines) — walk linearly once!
            var tl = collect_trivia_lines(arena, ch)
            var clines = tl[0].copy()
            var trail_blanks = tl[1]
            var skip_c = skip_trivia_comments
            skip_trivia_comments = 0
            skip_trivia_start_byte = -1
            if len(clines) == 0 or skip_c >= len(clines):
                pending_blanks += trail_blanks
                idx += 1
                continue

            var split_at = skip_c
            var c_inds = List[Int]()
            var need_c_inds = (
                prev_decl_no_block
                or prev_was_bare_yield
                or prev_was_comptime_match
                or prev_was_str_cont
                or (not is_module and (len(outer_indents) > 0 or not allow_leading_nl_dedent))
            )
            if need_c_inds:
                # Match `lexer.mojo:scan_indent` 8-column tab stops so `c_inds` and `node_indent_cols` align.
                c_inds = _collect_trivia_line_indents(arena, ch, 8)
            var bare_cont_active = prev_was_bare_yield or prev_was_str_cont
            var bare_cont_limit = -1
            if prev_was_bare_yield and (
                bare_cont_limit < 0 or prev_bare_yield_indent < bare_cont_limit
            ):
                bare_cont_limit = prev_bare_yield_indent
            if prev_was_str_cont and (
                bare_cont_limit < 0 or prev_str_cont_indent < bare_cont_limit
            ):
                bare_cont_limit = prev_str_cont_indent

            var next_is_cont = False
            var next_cont_ind = -1
            if bare_cont_active:
                var next_idx = idx + 1
                while (
                    next_idx <= last_idx
                    and arena.child_kind(arena.node_child_at(block_node, next_idx))
                    == SyntaxKind.TRIVIA_GROUP
                ):
                    next_idx += 1
                if next_idx <= last_idx:
                    var next_ch = arena.node_child_at(block_node, next_idx)
                    var next_ind = Int(arena.node_indent_cols(next_ch))
                    if arena.child_kind(next_ch) == SyntaxKind.STMT_LINE and (
                        (prev_was_bare_yield and next_ind > prev_bare_yield_indent)
                        or (
                            prev_was_str_cont
                            and next_ind > prev_str_cont_indent
                            and _is_string_expr_stmt_line(arena, next_ch)
                        )
                    ):
                        next_is_cont = True
                        next_cont_ind = next_ind

            var only_str_cont = (
                prev_was_str_cont
                and not prev_decl_no_block
                and not prev_was_comptime_match
            )
            if (
                prev_decl_no_block
                or prev_was_bare_yield
                or prev_was_comptime_match
                or prev_was_str_cont
            ):
                var body_limit = -1
                if prev_decl_no_block and (
                    body_limit < 0 or prev_decl_indent < body_limit
                ):
                    body_limit = prev_decl_indent
                if prev_was_bare_yield and (
                    body_limit < 0 or prev_bare_yield_indent < body_limit
                ):
                    body_limit = prev_bare_yield_indent
                if prev_was_comptime_match and (
                    body_limit < 0 or prev_cm_indent < body_limit
                ):
                    body_limit = prev_cm_indent
                if prev_was_str_cont and (
                    body_limit < 0 or prev_str_cont_indent < body_limit
                ):
                    body_limit = prev_str_cont_indent
                if not only_str_cont:
                    while (
                        split_at < len(clines)
                        and split_at < len(c_inds)
                        and c_inds[split_at] > body_limit
                    ):
                        split_at += 1
                    if split_at > 0:
                        var body_parts = List[Int32]()
                        for ci in range(split_at):
                            var item = clines[ci].copy()
                            if ci > 0:
                                if item.blanks_before >= 1:
                                    body_parts.append(doc.empty_line())
                                body_parts.append(doc.hard_line())
                            body_parts.append(
                                doc.text(
                                    trim_comment_text(
                                        arena,
                                        item.comment,
                                        opts.trim_trailing_whitespace,
                                    )
                                )
                            )
                        parts.append(
                            doc.indent(
                                doc.pair(doc.hard_line(), doc.concat(body_parts))
                            )
                        )
                        emitted_any = True
                        prev_was_docstring = False
                        if split_at == len(clines):
                            pending_blanks = trail_blanks
                            idx += 1
                            continue
                        prev_item_kind = _ITEM_TRIVIA
                        pending_blanks = 0
                prev_decl_no_block = False
                prev_was_comptime_match = False

            var next_kind: UInt8 = _ITEM_NONE
            if idx + 1 <= last_idx:
                next_kind = _classify_block_item(
                    arena, arena.node_child_at(block_node, idx + 1)
                )

            for ci in range(split_at, len(clines)):
                var item = clines[ci].copy()
                var c_txt = trim_comment_text(
                    arena, item.comment, opts.trim_trailing_whitespace
                )
                var dedent_lvls = 0
                if not is_module and ci < len(c_inds):
                    dedent_lvls = _dedent_levels_for_comment(
                        c_inds[ci], block_ind, outer_indents
                    )
                if emitted_any:
                    var want = 0
                    if ci == split_at:
                        var user_b = pending_blanks + item.blanks_before
                        if is_module and next_kind == _ITEM_COMPOUND_DECL and user_b >= 1:
                            want = 2
                        elif is_module and prev_item_kind == _ITEM_COMPOUND_DECL:
                            want = 2
                        elif is_module and user_b >= 2:
                            want = 2
                        elif is_type_body and (
                            prev_item_kind == _ITEM_COMPOUND_DECL
                            or prev_was_docstring
                            or (next_kind == _ITEM_COMPOUND_DECL and user_b >= 1)
                        ):
                            want = 1
                        elif user_b >= 1:
                            want = 1
                    else:
                        want = 1 if item.blanks_before >= 1 else 0
                    for _ in range(want):
                        parts.append(doc.empty_line())
                    var cont_indents = 0
                    if (
                        dedent_lvls == 0
                        and ci < len(c_inds)
                        and c_inds[ci] > bare_cont_limit
                    ):
                        if only_str_cont:
                            cont_indents = _str_cont_comment_indents(
                                c_inds[ci],
                                cont_ind_stack,
                                cont_rank_levels,
                                next_is_cont,
                                next_cont_ind,
                            )
                        elif (
                            next_is_cont
                            and (
                                prev_cont_val_ind < 0
                                or next_cont_ind >= prev_cont_val_ind
                                or c_inds[ci] >= prev_cont_val_ind
                            )
                        ):
                            cont_indents = 1
                    if dedent_lvls > 0:
                        parts.append(
                            _wrap_dedents(
                                doc,
                                doc.pair(doc.hard_line(), doc.text(c_txt)),
                                dedent_lvls,
                            )
                        )
                    elif cont_indents > 0:
                        parts.append(
                            _wrap_indents(
                                doc,
                                doc.pair(doc.hard_line(), doc.text(c_txt)),
                                cont_indents,
                            )
                        )
                    else:
                        parts.append(doc.hard_line())
                        parts.append(doc.text(c_txt))
                elif dedent_lvls > 0 or (
                    not is_module
                    and not allow_leading_nl_dedent
                    and ci < len(c_inds)
                    and c_inds[ci] < block_ind
                ):
                    if allow_leading_nl_dedent and dedent_lvls > 0:
                        starts_own_nl = True
                        parts.append(
                            _wrap_dedents(
                                doc,
                                doc.pair(doc.hard_line(), doc.text(c_txt)),
                                dedent_lvls,
                            )
                        )
                    else:
                        var raw_line = List[UInt8]()
                        var c_col = c_inds[ci]
                        _emit_ws_cols(raw_line, c_col, 8, opts.insert_spaces)
                        var cbs = c_txt.as_bytes()
                        for bi in range(len(cbs)):
                            raw_line.append(cbs[bi])
                        starts_raw_verbatim = True
                        parts.append(doc.raw_verbatim_bytes(raw_line))
                else:
                    parts.append(doc.text(c_txt))
                emitted_any = True
                prev_item_kind = _ITEM_TRIVIA
                prev_was_docstring = False
                prev_decl_no_block = False
                prev_was_comptime_match = False
                pending_blanks = 0

            pending_blanks = trail_blanks
            idx += 1
            continue

        # Handle `# fmt: skip` verbatim emission (preserving entire bare-`return`/`yield`
        # string continuation chains verbatim when root or any continuation line carries `# fmt: skip`).
        var is_root_skip = node_has_trailing_fmt_skip(arena, ch)
        var skip_chain_end = -1
        if ck == SyntaxKind.STMT_LINE and _is_str_cont_return_stmt(arena, ch):
            var ret_ind_chk = Int(arena.node_indent_cols(ch))
            var cand_end = _find_str_cont_chain_end(
                arena, block_node, idx, last_idx, ret_ind_chk
            )
            if is_root_skip or (
                not node_first_inline_fmt_dir(arena, ch, FMT_DIR_OFF)
                and _str_cont_chain_has_skip(arena, block_node, idx, cand_end)
            ):
                skip_chain_end = cand_end
        if skip_chain_end >= idx:
            var item_k = _classify_block_item(arena, ch)
            var want = 0
            if emitted_any:
                want = _desired_blank_lines(
                    is_module,
                    is_type_body,
                    prev_item_kind,
                    item_k,
                    pending_blanks,
                    prev_was_docstring,
                )
            var skip_ind = Int(arena.node_indent_cols(ch))
            var chain_node_end = ch_end
            for sk_k in range(idx + 1, skip_chain_end + 1):
                chain_node_end += Int(
                    arena.child_text_len(arena.node_child_at(block_node, sk_k))
                )
            var post_fmt_off = False
            for sk_k in range(idx, skip_chain_end + 1):
                _update_fmt_off_state_rec(
                    arena, arena.node_child_at(block_node, sk_k), post_fmt_off
                )
            var emit_end_byte = chain_node_end
            if not post_fmt_off and skip_chain_end + 1 <= last_idx:
                var nxt_ch = arena.node_child_at(block_node, skip_chain_end + 1)
                if arena.child_kind(nxt_ch) == SyntaxKind.TRIVIA_GROUP:
                    var tc = _trailing_cont_comments_end(
                        arena, nxt_ch, chain_node_end, skip_ind
                    )
                    if tc[1] > 0:
                        emit_end_byte = tc[0]
                        skip_trivia_comments = tc[1]
                        skip_trivia_start_byte = tc[0]
            _append_fmt_off_segment(
                arena,
                scope_root,
                src_bytes,
                ch_start,
                emit_end_byte,
                want,
                opts,
                doc,
                parts,
                emitted_any,
                starts_raw_verbatim,
                False,
                False,
                file_has_mixed,
            )
            prev_item_kind = item_k
            prev_was_docstring = False
            prev_decl_no_block = False
            prev_was_comptime_match = False
            prev_was_bare_yield = False
            prev_was_str_cont = False
            prev_cont_val_ind = -1
            cont_ind_stack.clear()
            cont_rank_levels.clear()
            pending_blanks = 0
            if post_fmt_off:
                fmt_off = True
                fmt_off_start = chain_node_end
                fmt_off_exact = True
                fmt_off_blanks = 0
            cur_byte = chain_node_end
            idx = skip_chain_end + 1
            continue
        if is_root_skip:
            var item_k = _classify_block_item(arena, ch)
            var want = 0
            if emitted_any:
                want = _desired_blank_lines(
                    is_module,
                    is_type_body,
                    prev_item_kind,
                    item_k,
                    pending_blanks,
                    prev_was_docstring,
                )
            _append_skip_verbatim_segment(
                arena,
                ch,
                src_bytes,
                ch_start,
                ch_end,
                want,
                opts,
                doc,
                parts,
                emitted_any,
                starts_raw_verbatim,
                file_has_mixed,
            )
            prev_item_kind = item_k
            prev_was_docstring = False
            var skip_had_block = False
            if ck.is_decl_node() or ck == SyntaxKind.COMPOUND_STMT:
                for sj in range(arena.node_child_count(ch)):
                    if arena.child_kind(arena.node_child_at(ch, sj)) == SyntaxKind.BLOCK:
                        skip_had_block = True
                        break
            var skip_ind = Int(arena.node_indent_cols(ch))
            if not skip_had_block and (
                item_k == _ITEM_COMPOUND_DECL or ck == SyntaxKind.COMPOUND_STMT
            ):
                prev_decl_no_block = True
                prev_decl_indent = skip_ind
            else:
                prev_decl_no_block = False
            if not skip_had_block and _is_comptime_match_decl(arena, ch):
                prev_was_comptime_match = True
                prev_cm_indent = skip_ind
            else:
                prev_was_comptime_match = False
            prev_was_bare_yield = _is_bare_yield_stmt_line(arena, ch) or (
                not skip_had_block and _is_bare_tuple_decl(arena, ch)
            )
            if prev_was_bare_yield:
                prev_bare_yield_indent = skip_ind
            prev_was_str_cont = _is_str_cont_return_stmt(arena, ch)
            cont_ind_stack.clear()
            if prev_was_str_cont:
                prev_str_cont_indent = skip_ind
                var s_ind = _str_cont_return_last_indent(arena, ch)
                cont_rank_levels = _collect_str_cont_ranks(
                    arena, block_node, idx, last_idx, skip_ind, s_ind
                )
                prev_cont_val_ind = s_ind
                if s_ind >= 0:
                    cont_ind_stack.append(s_ind)
            else:
                prev_cont_val_ind = -1
                cont_rank_levels.clear()
            pending_blanks = 0
            idx += 1
            continue

        # Handle inline `# fmt: off` on statement/header line, or `# fmt: off` between stacked decorators.
        var hdr_has_fmt_off = False
        if (
            ck.is_decl_node()
            or ck == SyntaxKind.IMPORT_STMT
            or ck == SyntaxKind.COMPOUND_STMT
        ):
            for hj in range(arena.node_child_count(ch)):
                var hsub = arena.node_child_at(ch, hj)
                if arena.child_kind(hsub) == SyntaxKind.HEADER:
                    # Only trigger whole-decl verbatim for `# fmt: off/on` directly in HEADER
                    # (e.g. between stacked decorators), NOT inside nested list/expr values.
                    for hk in range(arena.node_child_count(hsub)):
                        var hch = arena.node_child_at(hsub, hk)
                        var hck = arena.child_kind(hch)
                        if hck == SyntaxKind.TRIVIA_GROUP:
                            if trivia_group_has_directive(arena, hch, FMT_DIR_OFF):
                                hdr_has_fmt_off = True
                                break
                        elif hck == SyntaxKind.TOK_COMMENT:
                            if comment_directive(arena, hch) == FMT_DIR_OFF:
                                hdr_has_fmt_off = True
                                break
                    break
        if node_first_inline_fmt_dir(arena, ch, FMT_DIR_OFF) or hdr_has_fmt_off:
            var item_k = _classify_block_item(arena, ch)
            var want = 0
            if emitted_any:
                want = _desired_blank_lines(
                    is_module,
                    is_type_body,
                    prev_item_kind,
                    item_k,
                    pending_blanks,
                    prev_was_docstring,
                )
            var off_opt = find_directive_byte_in_trivia(
                arena, ch, ch_start, FMT_DIR_OFF, ch_start
            )
            var on_after: Optional[Tuple[Int, Int]] = None
            if off_opt:
                on_after = find_directive_byte_in_trivia(
                    arena, ch, ch_start, FMT_DIR_ON, off_opt.value()[1]
                )
            if on_after:
                var on_byte = on_after.value()[0]
                var on_end = on_after.value()[1]
                var tail_parts = List[Int32]()
                var tail_has_out = False
                var tail_ends_raw = False
                var descended_flush = False
                if on_end < ch_end and (
                    ck.is_decl_node() or ck == SyntaxKind.COMPOUND_STMT
                ):
                    fmt_off_start = _expand_to_line_start(src_bytes, ch_start)
                    fmt_off_exact = False
                    fmt_off_blanks = want
                    descended_flush = _flush_fmt_off_into_decl(
                        arena,
                        src_bytes,
                        ch,
                        ch_start,
                        ch_end,
                        on_byte,
                        on_end,
                        1,
                        doc,
                        opts,
                        cancel,
                        cancelled,
                        fmt_off,
                        fmt_off_start,
                        fmt_off_exact,
                        fmt_off_blanks,
                        parts,
                        emitted_any,
                        starts_raw_verbatim,
                        tail_parts,
                        tail_has_out,
                        tail_ends_raw,
                        outer_indents,
                        scope_root,
                        file_has_mixed,
                    )
                    if cancelled:
                        return doc.empty()
                    if descended_flush and tail_has_out:
                        for ti in range(len(tail_parts)):
                            parts.append(tail_parts[ti])
                        if tail_ends_raw and idx == last_idx:
                            ends_raw_verbatim = True
                if not descended_flush:
                    _append_fmt_off_segment(
                        arena,
                        scope_root,
                        src_bytes,
                        ch_start,
                        ch_end,
                        want,
                        opts,
                        doc,
                        parts,
                        emitted_any,
                        starts_raw_verbatim,
                        False,
                        False,
                        file_has_mixed,
                    )
                    # Re-scan `[on_end, ch_end)` for another unclosed `# fmt: off`.
                    if on_end < ch_end:
                        var re_scan = on_end
                        while re_scan < ch_end:
                            var next_off = find_directive_byte_in_trivia(
                                arena, ch, ch_start, FMT_DIR_OFF, re_scan
                            )
                            if not next_off:
                                break
                            var next_on = find_directive_byte_in_trivia(
                                arena,
                                ch,
                                ch_start,
                                FMT_DIR_ON,
                                next_off.value()[1],
                            )
                            if next_on:
                                re_scan = next_on.value()[1]
                            else:
                                fmt_off = True
                                fmt_off_start = ch_end
                                fmt_off_exact = True
                                fmt_off_blanks = 0
                                break
                prev_item_kind = item_k
                prev_was_docstring = False
                prev_decl_no_block = False
                prev_was_bare_yield = False
                prev_was_comptime_match = False
                prev_was_str_cont = False
                cont_ind_stack.clear()
                cont_rank_levels.clear()
                pending_blanks = 0
            else:
                fmt_off = True
                fmt_off_start = _expand_to_line_start(src_bytes, ch_start)
                fmt_off_exact = False
                fmt_off_blanks = want
                pending_blanks = 0
            idx += 1
            continue

        # Regular statement or declaration item
        var item_k = _classify_block_item(arena, ch)
        var ch_ind_cur = Int(arena.node_indent_cols(ch))
        if prev_was_comptime_match and ch_ind_cur <= prev_cm_indent:
            prev_was_comptime_match = False
        if prev_was_bare_yield and ch_ind_cur <= prev_bare_yield_indent:
            prev_was_bare_yield = False
        var indent_str_cont = (
            ck == SyntaxKind.STMT_LINE
            and prev_was_str_cont
            and ch_ind_cur > prev_str_cont_indent
            and _is_string_expr_stmt_line(arena, ch)
        )
        if prev_was_str_cont and not indent_str_cont:
            prev_was_str_cont = False
            cont_ind_stack.clear()
            cont_rank_levels.clear()
        var indent_cm_case = prev_was_comptime_match and ch_ind_cur > prev_cm_indent
        var indent_bare_yield_cont = (
            ck == SyntaxKind.STMT_LINE
            and prev_was_bare_yield
            and ch_ind_cur > prev_bare_yield_indent
        ) or indent_str_cont
        if not prev_was_bare_yield and not prev_was_str_cont:
            prev_cont_val_ind = -1
            cont_ind_stack.clear()
            cont_rank_levels.clear()
        if emitted_any:
            var want = _desired_blank_lines(
                is_module,
                is_type_body,
                prev_item_kind,
                item_k,
                pending_blanks,
                prev_was_docstring,
            )
            for _ in range(want):
                parts.append(doc.empty_line())
            if not indent_bare_yield_cont and not indent_cm_case:
                parts.append(doc.hard_line())
        pending_blanks = 0

        prev_decl_no_block = False
        if ck == SyntaxKind.STMT_LINE:
            var stmt_extra_cont = 0
            var next_is_str_cont_root = False
            var root_s_ind = -1
            if not indent_str_cont and _is_str_cont_return_stmt(arena, ch):
                next_is_str_cont_root = True
                root_s_ind = _str_cont_return_last_indent(arena, ch)
                cont_rank_levels = _collect_str_cont_ranks(
                    arena, block_node, idx, last_idx, ch_ind_cur, root_s_ind
                )
                if root_s_ind >= 0:
                    stmt_extra_cont = (
                        _str_cont_rank_of(cont_rank_levels, root_s_ind) - 1
                    )
            var stmt_doc = _lower_stmt_line(
                arena, ch, doc, opts, cancel, outer_indents, stmt_extra_cont
            )
            if indent_str_cont:
                while (
                    len(cont_ind_stack) > 0
                    and ch_ind_cur < cont_ind_stack[len(cont_ind_stack) - 1]
                ):
                    _ = cont_ind_stack.pop()
                if (
                    len(cont_ind_stack) == 0
                    or ch_ind_cur > cont_ind_stack[len(cont_ind_stack) - 1]
                ):
                    cont_ind_stack.append(ch_ind_cur)
                var emit_lvls = _str_cont_rank_of(cont_rank_levels, ch_ind_cur)
                parts.append(
                    _wrap_indents(
                        doc,
                        doc.pair(doc.hard_line(), stmt_doc),
                        emit_lvls,
                    )
                )
                prev_cont_val_ind = cont_ind_stack[len(cont_ind_stack) - 1]
            elif indent_bare_yield_cont:
                parts.append(doc.indent(doc.pair(doc.hard_line(), stmt_doc)))
                if prev_cont_val_ind < 0:
                    prev_cont_val_ind = ch_ind_cur
            else:
                parts.append(stmt_doc)
                prev_was_bare_yield = _is_bare_yield_stmt_line(arena, ch)
                if prev_was_bare_yield:
                    prev_bare_yield_indent = ch_ind_cur
                prev_was_str_cont = next_is_str_cont_root
                cont_ind_stack.clear()
                if prev_was_str_cont:
                    prev_str_cont_indent = ch_ind_cur
                    prev_cont_val_ind = root_s_ind
                    if root_s_ind >= 0:
                        cont_ind_stack.append(root_s_ind)
                else:
                    prev_cont_val_ind = -1
                    cont_rank_levels.clear()
            var post_off = False
            _update_fmt_off_state_rec(arena, ch, post_off)
            if post_off:
                fmt_off = True
                fmt_off_start = ch_end
                fmt_off_exact = True
                fmt_off_blanks = 0
            prev_was_docstring = _is_docstring_stmt(arena, ch)
        elif (
            ck.is_decl_node()
            or ck == SyntaxKind.IMPORT_STMT
            or ck == SyntaxKind.COMPOUND_STMT
        ):
            prev_was_bare_yield = False
            prev_was_str_cont = False
            prev_cont_val_ind = -1
            cont_ind_stack.clear()
            cont_rank_levels.clear()
            var decl_is_type = ck.is_type_decl_node()
            var sub_off = ch_start
            var emitted_hdr = False
            var had_block = False
            var item_parts = List[Int32]()
            for j in range(arena.node_child_count(ch)):
                var sub = arena.node_child_at(ch, j)
                var slen = Int(arena.child_text_len(sub))
                var sk = arena.child_kind(sub)
                if sk == SyntaxKind.HEADER:
                    if emitted_hdr:
                        item_parts.append(doc.hard_line())
                    if (
                        ck == SyntaxKind.DECL_VAR
                        or ck == SyntaxKind.DECL_COMPTIME
                        or ck == SyntaxKind.DECL_ALIAS
                    ):
                        item_parts.append(
                            _lower_var_like_header(arena, sub, doc, opts, cancel)
                        )
                    elif ck == SyntaxKind.IMPORT_STMT:
                        item_parts.append(
                            _lower_import_header(arena, sub, doc, opts, cancel)
                        )
                    elif ck == SyntaxKind.COMPOUND_STMT:
                        item_parts.append(
                            _lower_compound_header(arena, sub, doc, opts, cancel)
                        )
                    else:
                        item_parts.append(
                            _lower_decl_header(
                                arena,
                                sub,
                                doc,
                                opts,
                                cancel,
                                len(outer_indents) * opts.tab_size,
                            )
                        )
                    var hdr_post_off = False
                    _update_fmt_off_state_rec(arena, sub, hdr_post_off)
                    if hdr_post_off:
                        fmt_off = True
                        fmt_off_start = sub_off + slen
                        fmt_off_exact = True
                        fmt_off_blanks = 0
                    emitted_hdr = True
                elif sk == SyntaxKind.BLOCK:
                    had_block = True
                    var child_starts_raw = False
                    var child_ends_raw = False
                    var child_starts_own_nl = False
                    var child_outer = outer_indents.copy()
                    child_outer.append(ch_ind_cur)
                    var body_doc = _lower_block_children(
                        arena,
                        scope_root,
                        src_bytes,
                        sub,
                        sub_off,
                        0,
                        arena.node_child_count(sub) - 1,
                        False,
                        decl_is_type,
                        doc,
                        opts,
                        cancel,
                        cancelled,
                        fmt_off,
                        fmt_off_start,
                        fmt_off_exact,
                        fmt_off_blanks,
                        child_starts_raw,
                        child_ends_raw,
                        child_outer,
                        child_starts_own_nl,
                        True,
                        file_has_mixed,
                    )
                    if cancelled:
                        return doc.empty()
                    if child_starts_raw:
                        # Line 0 of `body_doc` already contains original leading indentation.
                        item_parts.append(doc.pair(doc.empty_line(), doc.indent(body_doc)))
                    elif child_starts_own_nl:
                        item_parts.append(doc.indent(body_doc))
                    elif body_doc != doc.empty() or not fmt_off:
                        item_parts.append(doc.indent(doc.pair(doc.hard_line(), body_doc)))
                elif sk == SyntaxKind.TRIVIA_GROUP:
                    var tl = collect_trivia_lines(arena, sub)
                    for tj in range(len(tl[0])):
                        item_parts.append(doc.hard_line())
                        item_parts.append(
                            doc.text(
                                trim_comment_text(
                                    arena,
                                    tl[0][tj].comment,
                                    opts.trim_trailing_whitespace,
                                )
                            )
                        )
                elif sk != SyntaxKind.TOK_EOF:
                    item_parts.append(_lower_tokens_verbatim(arena, sub, doc, opts, cancel))
                sub_off += slen
            if indent_cm_case:
                parts.append(doc.indent(doc.pair(doc.hard_line(), doc.concat(item_parts))))
            else:
                parts.append(doc.concat(item_parts))
            if not had_block and _is_comptime_match_decl(arena, ch):
                prev_was_comptime_match = True
                prev_cm_indent = ch_ind_cur
            if not had_block and _is_bare_tuple_decl(arena, ch):
                prev_was_bare_yield = True
                prev_bare_yield_indent = ch_ind_cur
            if not had_block and (
                item_k == _ITEM_COMPOUND_DECL or ck == SyntaxKind.COMPOUND_STMT
            ):
                prev_decl_no_block = True
                prev_decl_indent = ch_ind_cur
            prev_was_docstring = False
        elif ck == SyntaxKind.DECORATOR:
            parts.append(_lower_node(arena, ch, doc, opts, cancel))
            prev_was_docstring = False
        else:
            parts.append(
                _lower_tokens_verbatim(arena, ch, doc, opts, cancel, True)
            )
            prev_was_docstring = False

        emitted_any = True
        prev_item_kind = item_k
        idx += 1

    # Unclosed `# fmt: off` running through EOF (only flush at module level so it spans across blocks!)
    if fmt_off and is_module:
        var end_byte = cur_byte
        var raw_s = (
            fmt_off_start
            if fmt_off_exact
            else _expand_to_line_start(src_bytes, fmt_off_start)
        )
        if raw_s < end_byte:
            _append_fmt_off_segment(
                arena,
                scope_root,
                src_bytes,
                fmt_off_start,
                end_byte,
                fmt_off_blanks,
                opts,
                doc,
                parts,
                emitted_any,
                starts_raw_verbatim,
                fmt_off_exact,
                True,
                file_has_mixed,
            )
        elif (
            fmt_off_exact
            and end_byte > 0
            and _is_eol_byte(src_bytes[end_byte - 1])
        ):
            var eol_s = end_byte - 1
            if (
                eol_s > 0
                and src_bytes[eol_s - 1] == UInt8(ord("\r"))
                and src_bytes[end_byte - 1] == UInt8(ord("\n"))
            ):
                eol_s -= 1
            parts.append(doc.raw_verbatim_bytes(src_bytes[eol_s:end_byte]))
        ends_raw_verbatim = True
        fmt_off = False
        fmt_off_blanks = 0
        fmt_off_exact = False
    elif (
        is_module
        and not opts.trim_final_newlines
        and pending_blanks > 0
        and emitted_any
    ):
        for _ in range(pending_blanks + 1):
            parts.append(doc.empty_line())

    return doc.concat(parts)


# ---------------------------------------------------------------------------
# Public API (`format_source`, `format_tree`, `format_range`)
# ---------------------------------------------------------------------------


def _has_tree_errors(tree: GreenTree) -> Bool:
    return tree.has_errors()


def format_tree(
    src: String,
    tree: GreenTree,
    opts: FormatOptions = FormatOptions(),
    cancel: CancelToken = CancelToken.none(),
) -> FormatResult:
    """Format `src` using `tree` (re-parses with `PARSE_STRUCTURED` if needed)."""
    if cancel.is_cancelled():
        return FormatResult.failure(
            FMT_ERR_CANCELLED, "formatting cancelled", src
        )
    if src.byte_length() == 0:
        return FormatResult.success("", False)

    var use_tree = tree.copy()
    if use_tree.mode != PARSE_STRUCTURED:
        use_tree = parse_source(src, PARSE_STRUCTURED)

    if _has_tree_errors(use_tree):
        var d0 = use_tree.diagnostics[][0].copy()
        return FormatResult.failure(
            FMT_ERR_SYNTAX,
            String(
                t"syntax error prevents formatting: {d0.code}: {d0.message} at byte {d0.start_byte}"
            ),
            src,
        )

    ref arena = use_tree.arena[]
    var root = use_tree.root
    var bs = src.as_bytes()
    var src_len = len(bs)
    var doc = DocBuilder()
    doc.text_pool.reserve(src_len + 256)
    doc.elems.reserve(src_len // 3 + 64)
    doc.children.reserve(src_len // 2 + 64)
    var cancelled = False
    var fmt_off = False
    var fmt_off_start = 0
    var fmt_off_exact = False
    var fmt_off_blanks = 0
    var starts_raw_verbatim = False
    var ends_raw_verbatim = False
    var root_outer = List[Int]()
    var root_own_nl = False
    var file_has_mixed = _has_mixed_leading_indent_node(arena, root)
    var eff_opts = opts.copy()
    if not eff_opts.insert_spaces:
        var fb_unit = _verbatim_space_fallback_unit(
            arena, root, eff_opts, file_has_mixed
        )
        if fb_unit > 0:
            eff_opts.insert_spaces = True
            eff_opts.tab_size = fb_unit
    var root_doc = _lower_block_children(
        arena,
        root,
        bs,
        root,
        0,
        0,
        arena.node_child_count(root) - 1,
        True,
        False,
        doc,
        eff_opts,
        cancel,
        cancelled,
        fmt_off,
        fmt_off_start,
        fmt_off_exact,
        fmt_off_blanks,
        starts_raw_verbatim,
        ends_raw_verbatim,
        root_outer,
        root_own_nl,
        True,
        file_has_mixed,
    )
    if cancelled or cancel.is_cancelled():
        return FormatResult.failure(
            FMT_ERR_CANCELLED, "formatting cancelled", src
        )

    var printed = print_doc(
        doc, root_doc, eff_opts, cancel, 0, not ends_raw_verbatim, False
    )
    if printed[2]:
        return FormatResult.failure(
            FMT_ERR_CANCELLED, "formatting cancelled", src
        )
    var formatted = printed[1]

    if opts.safe_verify:
        var sres = verify_format_safety(src, formatted, opts)
        if not sres[0]:
            return FormatResult.failure(FMT_ERR_SAFETY, sres[1], src)

    return FormatResult.success(formatted, formatted != src)


def format_source(
    src: String,
    opts: FormatOptions = FormatOptions(),
    cancel: CancelToken = CancelToken.none(),
) -> FormatResult:
    """Parse `src` with `PARSE_STRUCTURED` and format it."""
    if cancel.is_cancelled():
        return FormatResult.failure(
            FMT_ERR_CANCELLED, "formatting cancelled", src
        )
    if src.byte_length() == 0:
        return FormatResult.success("", False)
    var tree = parse_source(src, PARSE_STRUCTURED)
    return format_tree(src, tree, opts, cancel)


def _update_fmt_off_state_rec(
    arena: GreenArena, node: GreenHandle, mut fmt_off: Bool
):
    var stack = List[GreenHandle](capacity=16)
    stack.append(node)
    while len(stack) > 0:
        var cur = stack.pop()
        if cur.is_token():
            var d = comment_directive(arena, cur)
            if d == FMT_DIR_OFF:
                fmt_off = True
            elif d == FMT_DIR_ON:
                fmt_off = False
            continue
        var clen = arena.node_child_count(cur)
        for i in range(clen - 1, -1, -1):
            stack.append(arena.node_child_at(cur, i))


def _last_fmt_dir_in_node(arena: GreenArena, node: GreenHandle) -> UInt8:
    var last_d: UInt8 = 0
    var stack = List[GreenHandle](capacity=16)
    stack.append(node)
    while len(stack) > 0:
        var cur = stack.pop()
        if cur.is_token():
            var d = comment_directive(arena, cur)
            if d == FMT_DIR_OFF or d == FMT_DIR_ON:
                last_d = d
            continue
        var clen = arena.node_child_count(cur)
        for i in range(clen - 1, -1, -1):
            stack.append(arena.node_child_at(cur, i))
    return last_d


def _block_has_active_fmt_off_before(
    arena: GreenArena, block: GreenHandle, before_idx: Int
) -> Bool:
    var fmt_off = False
    for i in range(before_idx):
        _update_fmt_off_state_rec(arena, arena.node_child_at(block, i), fmt_off)
    return fmt_off


def _first_code_indent_cols(
    arena: GreenArena, block: GreenHandle, fallback_cols: Int
) -> Int:
    for i in range(arena.node_child_count(block)):
        var ch = arena.node_child_at(block, i)
        if arena.child_kind(ch) != SyntaxKind.TRIVIA_GROUP:
            var ic = Int(arena.node_indent_cols(ch))
            if ic > 0:
                return ic
    return fallback_cols


def _first_code_has_tab_indent(arena: GreenArena, block: GreenHandle) -> Bool:
    for i in range(arena.node_child_count(block)):
        var ch = arena.node_child_at(block, i)
        if arena.child_kind(ch) == SyntaxKind.TRIVIA_GROUP:
            continue
        var cur = ch
        while cur.is_node() and arena.node_child_count(cur) > 0:
            cur = arena.node_child_at(cur, 0)
        if cur.is_token() and arena.child_kind(cur) == SyntaxKind.TOK_WS:
            var wbs = arena.token_bytes_span(cur)
            if len(wbs) > 0 and wbs[0] == UInt8(ord("\t")):
                return True
        return False
    return False


def _first_code_has_space_indent(arena: GreenArena, block: GreenHandle) -> Bool:
    for i in range(arena.node_child_count(block)):
        var ch = arena.node_child_at(block, i)
        if arena.child_kind(ch) == SyntaxKind.TRIVIA_GROUP:
            continue
        var cur = ch
        while cur.is_node() and arena.node_child_count(cur) > 0:
            cur = arena.node_child_at(cur, 0)
        if cur.is_token() and arena.child_kind(cur) == SyntaxKind.TOK_WS:
            var wbs = arena.token_bytes_span(cur)
            if len(wbs) > 0 and wbs[0] == UInt8(ord(" ")):
                return True
        return False
    return False


def _convert_lf_to_crlf(s: String) -> String:
    var bs = s.as_bytes()
    var out = List[UInt8](capacity=len(bs) + 16)
    for i in range(len(bs)):
        var b = bs[i]
        if b == UInt8(ord("\n")) and (i == 0 or bs[i - 1] != UInt8(ord("\r"))):
            out.append(UInt8(ord("\r")))
        out.append(b)
    return String(unsafe_from_utf8=out)


def _has_crlf(bs: Span[UInt8, _]) -> Bool:
    for i in range(len(bs) - 1):
        if bs[i] == UInt8(ord("\r")) and bs[i + 1] == UInt8(ord("\n")):
            return True
    return False


def format_range(
    src: String,
    tree: GreenTree,
    start_byte: Int,
    end_byte: Int,
    opts: FormatOptions = FormatOptions(),
    cancel: CancelToken = CancelToken.none(),
) -> FormatResult:
    """Format the enclosing CST statements/declarations overlapping `[start_byte, end_byte)`
    using their real enclosing indentation and remaining line-width budget."""
    if cancel.is_cancelled():
        return FormatResult.failure(
            FMT_ERR_CANCELLED, "formatting cancelled", src
        )
    var n = src.byte_length()
    if n == 0:
        return FormatResult.success("", False)

    var s = start_byte if start_byte >= 0 else 0
    if s > n:
        s = n
    var e = end_byte if end_byte >= 0 else 0
    if e > n:
        e = n
    if e <= s:
        return FormatResult.success(src, False)

    var use_tree = tree.copy()
    if use_tree.mode != PARSE_STRUCTURED:
        use_tree = parse_source(src, PARSE_STRUCTURED)

    if _has_tree_errors(use_tree):
        var d0 = use_tree.diagnostics[][0].copy()
        return FormatResult.failure(
            FMT_ERR_SYNTAX,
            String(
                t"syntax error prevents formatting: {d0.code}: {d0.message} at byte {d0.start_byte}"
            ),
            src,
        )

    ref arena = use_tree.arena[]
    var cur_block = use_tree.root
    var cur_start = 0
    var cur_indent = 0
    var is_module = True
    var is_type_body = False
    var outer_fmt_off = False
    var outer_indents = List[Int]()

    # Descend into the deepest MODULE/BLOCK whose single child BLOCK fully covers `[s, e)`,
    # tracking active `# fmt: off` across every enclosing block from root down.
    while True:
        var clen = arena.node_child_count(cur_block)
        var off = cur_start
        var descended = False
        var scan_off = outer_fmt_off
        for i in range(clen):
            if off > s:
                break
            var ch = arena.node_child_at(cur_block, i)
            var tlen = Int(arena.child_text_len(ch))
            var ch_end = off + tlen
            var ck = arena.child_kind(ch)
            if ck.is_decl_node() or ck == SyntaxKind.COMPOUND_STMT:
                var boff = off
                var ch_hdr_off = scan_off
                for j in range(arena.node_child_count(ch)):
                    var sub = arena.node_child_at(ch, j)
                    var slen = Int(arena.child_text_len(sub))
                    var bend = boff + slen
                    if arena.child_kind(sub) == SyntaxKind.HEADER:
                        _update_fmt_off_state_rec(arena, sub, ch_hdr_off)
                    if (
                        arena.child_kind(sub) == SyntaxKind.BLOCK
                        and boff <= s
                        and e <= bend
                    ):
                        outer_fmt_off = ch_hdr_off
                        outer_indents.append(cur_indent)
                        is_module = False
                        is_type_body = ck.is_type_decl_node()
                        cur_indent = _first_code_indent_cols(
                            arena, sub, cur_indent + opts.tab_size
                        )
                        cur_block = sub
                        cur_start = boff
                        descended = True
                        break
                    boff = bend
                if descended:
                    break
            _update_fmt_off_state_rec(arena, ch, scan_off)
            off = ch_end
        if not descended:
            break

    # Find contiguous sibling range `[first_idx, last_idx]` overlapping `[s, e)`.
    var clen = arena.node_child_count(cur_block)
    var first_idx = -1
    var last_idx = -1
    var range_start = 0
    var range_end = 0
    var off = cur_start
    for i in range(clen):
        var ch = arena.node_child_at(cur_block, i)
        var tlen = Int(arena.child_text_len(ch))
        var ch_end = off + tlen
        if ch_end > s and off < e:
            var ck = arena.child_kind(ch)
            if first_idx < 0:
                if ck == SyntaxKind.TRIVIA_GROUP:
                    var tl = collect_trivia_lines(arena, ch)
                    if len(tl[0]) == 0:
                        off = ch_end
                        continue
                first_idx = i
                range_start = off
            if ck == SyntaxKind.TRIVIA_GROUP:
                var tl = collect_trivia_lines(arena, ch)
                if len(tl[0]) == 0:
                    off = ch_end
                    continue
            last_idx = i
            range_end = ch_end
        off = ch_end

    if first_idx < 0 or last_idx < first_idx:
        return FormatResult.success(src, False)

    # Check active `# fmt: off` from enclosing outer blocks or earlier siblings in this block.
    if outer_fmt_off or _block_has_active_fmt_off_before(arena, cur_block, first_idx):
        return FormatResult.success(src, False)

    var bs = src.as_bytes()
    # Leave pure blank lines bundled at the start of a selected `TRIVIA_GROUP` intact in `prefix`.
    if arena.child_kind(arena.node_child_at(cur_block, first_idx)) == SyntaxKind.TRIVIA_GROUP:
        var r_i = range_start
        while r_i < range_end:
            var line_end = r_i
            while line_end < range_end and not _is_eol_byte(bs[line_end]):
                line_end += 1
            var non_ws = _strip_leading_hws(bs, r_i, line_end)
            if non_ws == line_end and line_end < range_end:
                if bs[line_end] == UInt8(ord("\r")) and line_end + 1 < range_end and bs[line_end + 1] == UInt8(ord("\n")):
                    r_i = line_end + 2
                else:
                    r_i = line_end + 1
                continue
            break
        range_start = r_i

    var had_trailing_nl = range_end > range_start and (
        bs[range_end - 1] == UInt8(ord("\n"))
        or bs[range_end - 1] == UInt8(ord("\r"))
    )

    var file_has_mixed = _has_mixed_leading_indent_node(arena, use_tree.root)
    var range_opts = opts.copy()
    if not is_module and (range_start > 0 or range_end < n):
        # Preserve tab/space indentation style of untouched siblings so partial
        # range edits never mix tabs with spaces or shift dedented comments.
        if _first_code_has_tab_indent(arena, cur_block):
            range_opts.insert_spaces = False
            range_opts.tab_size = 8
        elif _first_code_has_space_indent(arena, cur_block):
            range_opts.insert_spaces = True
            if len(outer_indents) > 0:
                var step = cur_indent - outer_indents[len(outer_indents) - 1]
                var uniform = step > 0
                if uniform:
                    for oi in range(1, len(outer_indents)):
                        if outer_indents[oi] - outer_indents[oi - 1] != step:
                            uniform = False
                            break
                if uniform:
                    range_opts.tab_size = step
    elif is_module and not range_opts.insert_spaces:
        var fb_unit = _verbatim_space_fallback_unit(
            arena, use_tree.root, range_opts, file_has_mixed
        )
        if fb_unit > 0:
            range_opts.insert_spaces = True
            range_opts.tab_size = fb_unit
    var doc = DocBuilder()
    var r_est = range_end - range_start
    doc.text_pool.reserve(r_est + 128)
    doc.elems.reserve(r_est // 3 + 64)
    doc.children.reserve(r_est // 2 + 64)
    var cancelled = False
    var fmt_off = False
    var fmt_off_start = 0
    var fmt_off_exact = False
    var fmt_off_blanks = 0
    var starts_raw_verbatim = False
    var ends_raw_verbatim = False
    var slice_own_nl = False
    var slice_doc = _lower_block_children(
        arena,
        use_tree.root,
        bs,
        cur_block,
        cur_start,
        first_idx,
        last_idx,
        is_module,
        is_type_body,
        doc,
        range_opts,
        cancel,
        cancelled,
        fmt_off,
        fmt_off_start,
        fmt_off_exact,
        fmt_off_blanks,
        starts_raw_verbatim,
        ends_raw_verbatim,
        outer_indents,
        slice_own_nl,
        False,
        file_has_mixed,
    )
    if cancelled or cancel.is_cancelled():
        return FormatResult.failure(
            FMT_ERR_CANCELLED, "formatting cancelled", src
        )
    if fmt_off:
        ends_raw_verbatim = True
        var end_b = range_end
        var raw_s = (
            fmt_off_start
            if fmt_off_exact
            else _expand_to_line_start(bs, fmt_off_start)
        )
        if raw_s < end_b:
            var tail_parts = List[Int32]()
            var r_emitted = slice_doc != doc.empty()
            if r_emitted:
                tail_parts.append(slice_doc)
            _append_fmt_off_segment(
                arena,
                use_tree.root,
                bs,
                fmt_off_start,
                end_b,
                fmt_off_blanks,
                range_opts,
                doc,
                tail_parts,
                r_emitted,
                starts_raw_verbatim,
                fmt_off_exact,
                False,
                file_has_mixed,
            )
            slice_doc = doc.concat(tail_parts)

    var is_eof_slice = range_end == n
    var printed = print_doc(
        doc,
        slice_doc,
        range_opts,
        cancel,
        cur_indent,
        False,
        not starts_raw_verbatim,
    )
    if printed[2]:
        return FormatResult.failure(
            FMT_ERR_CANCELLED, "formatting cancelled", src
        )
    var mid = printed[1]
    var mid_len = mid.byte_length()
    var mid_ends_nl = mid_len > 0 and mid.as_bytes()[mid_len - 1] == UInt8(
        ord("\n")
    )
    if had_trailing_nl and not mid_ends_nl:
        mid += "\n"
    elif (
        is_eof_slice
        and not ends_raw_verbatim
        and opts.insert_final_newline
        and mid_len > 0
        and not mid_ends_nl
    ):
        mid += "\n"
    if _has_crlf(bs):
        mid = _convert_lf_to_crlf(mid)

    var prefix = String(StringSpan(unsafe_from_utf8=bs[0:range_start]))
    var suffix = String(StringSpan(unsafe_from_utf8=bs[range_end:n]))
    var full = prefix + mid + suffix

    if opts.safe_verify:
        var sres = verify_format_safety(src, full, opts)
        if not sres[0]:
            return FormatResult.failure(FMT_ERR_SAFETY, sres[1], src)

    return FormatResult.success(full, full != src)
