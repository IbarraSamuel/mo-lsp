"""L1 LSP syntax & navigation features over lossless CST, `ItemTree`, `mo_v4.resolve`, and `mo_v4.sig`.

Implements:
- `hover` (resolved signature via `DeclSignaturePrinter` + module/location markdown)
- `goto_definition` (`.mojo` target spans + virtual `mojoc://` URI + stub for BaseImage decls)
- `documentSymbol` (hierarchical `DocumentSymbolTree` from `ItemTree` + CST)
- `workspace/symbol` (case-insensitive substring match across workspace + BaseImage)
- `semanticTokens` (`full`, `full/delta` with bounded cache, and `range`)
- `foldingRange` (indented blocks, multiline strings, comment runs, import groups)
- `selectionRange` (parent CST node chain, innermost -> outermost)
- Push + pull diagnostics (`textDocument/diagnostic`, `workspace/diagnostic`,
  content-hashed `resultId` returning `unchanged` when untouched)

# upstream: Mojo/lib/MojoParser/DeclResolution.cpp
# upstream: Mojo/lib/MojoParser/OverloadSet.cpp
"""

from std.collections import Dict, List, Optional
from std.sys import stderr

from mo_v4.base import (
    CancelToken,
    DeclId,
    FNV1A_64_OFFSET_BASIS,
    FileId,
    FileLineIndex,
    FrozenArc,
    INVALID_RAW_ID,
    LspPosition,
    LspRange,
    Severity,
    StringInterner,
    TypeId,
    fnv1a_64_extend,
    fnv1a_64_str,
    fnv1a_64_u32,
    fnv1a_64_u64,
)
from mo_v4.core_ir import (
    CoreDeclKind,
    CoreTypeStore,
    FlatDeclRecord,
    ParamExprStore,
)
from mo_v4.lsp.protocol import (
    DocumentSymbolTree,
    LspFnSigSummary,
    LspSemanticSnapshot,
    LSP_SYM_CONSTANT,
    LSP_SYM_ENUM,
    LSP_SYM_ENUM_MEMBER,
    LSP_SYM_FIELD,
    LSP_SYM_FUNCTION,
    LSP_SYM_INTERFACE,
    LSP_SYM_METHOD,
    LSP_SYM_NAMESPACE,
    LSP_SYM_STRUCT,
    LSP_SYM_TYPE_PARAMETER,
    LSP_SYM_VARIABLE,
    LspDefinitionTarget,
    LspDiagnostic,
    LspDiagnosticsResult,
    LspFoldingRange,
    LspHover,
    LspLocation,
    LspWorkspaceSymbol,
    SEM_MOD_ASYNC,
    SEM_MOD_DECLARATION,
    SEM_MOD_DEFINITION,
    SEM_MOD_READONLY,
    SEM_TOK_COMMENT,
    SEM_TOK_DECORATOR,
    SEM_TOK_ENUM,
    SEM_TOK_ENUM_MEMBER,
    SEM_TOK_FUNCTION,
    SEM_TOK_KEYWORD,
    SEM_TOK_METHOD,
    SEM_TOK_NAMESPACE,
    SEM_TOK_NUMBER,
    SEM_TOK_OPERATOR,
    SEM_TOK_PARAMETER,
    SEM_TOK_PROPERTY,
    SEM_TOK_STRING,
    SEM_TOK_STRUCT,
    SEM_TOK_TYPE,
    SEM_TOK_VARIABLE,
    SemanticTokens,
    SemanticTokensDelta,
    SemanticTokensEdit,
    WorkspaceDocumentDiagnosticReport,
    compute_semantic_tokens_delta,
    make_mojoc_uri,
)
from mo_v4.mojoc_base import FrozenBaseImage, format_hex_u64
from mo_v4.resolve import (
    PRELUDE_MODULE_NAME,
    ResolverContext,
    ResolvedSymbol,
    SYMBOL_ORIGIN_BASE,
    SYMBOL_ORIGIN_SOURCE,
    load_module_item_tree,
    lookup_member,
    module_scope,
    resolve_path,
)
from mo_v4.sema_infer import InferenceState
from mo_v4.sema_overload import (
    CallOperand,
    CallSyntax,
    OverloadCandidate,
    OverloadResolutionKind,
    resolve_overload_set,
)
from mo_v4.sig import DeclSignature, decl_signature
from mo_v4.sig.builder import (
    build_decl_signature_from_base_image,
    build_decl_signature_from_cst,
)
from mo_v4.sig.printer import print_decl_signature
from mo_v4.syntax import (
    GreenArena,
    GreenHandle,
    GreenTree,
    ItemKind,
    ItemTree,
    SyntaxKind,
)


comptime DEFAULT_SEM_TOKEN_CACHE_URIS: Int = 64
comptime DEFAULT_SEM_TOKEN_CACHE_REVS: Int = 8
comptime DEFAULT_WORKSPACE_SYMBOL_LIMIT: Int = 200


# ---------------------------------------------------------------------------
# Internal String, Span & Identifier Helpers
# ---------------------------------------------------------------------------


def _ascii_lower(b: UInt8) -> UInt8:
    if b >= UInt8(ord("A")) and b <= UInt8(ord("Z")):
        return b + UInt8(32)
    return b


def _contains_case_insensitive(haystack: String, needle: String) -> Bool:
    var hb = haystack.as_bytes()
    var nb = needle.as_bytes()
    var hn = len(hb)
    var nn = len(nb)
    if nn == 0:
        return True
    if nn > hn:
        return False
    for i in range(hn - nn + 1):
        var ok = True
        for j in range(nn):
            if _ascii_lower(hb[i + j]) != _ascii_lower(nb[j]):
                ok = False
                break
        if ok:
            return True
    return False


def _is_ident_char(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or b == UInt8(ord("_"))
    )


def _trim_ascii_ws(s: String) -> String:
    var bs = s.as_bytes()
    var lo = 0
    var hi = len(bs)
    while lo < hi and (
        bs[lo] == UInt8(ord(" "))
        or bs[lo] == UInt8(ord("\t"))
        or bs[lo] == UInt8(ord("\r"))
        or bs[lo] == UInt8(ord("\n"))
    ):
        lo += 1
    while hi > lo and (
        bs[hi - 1] == UInt8(ord(" "))
        or bs[hi - 1] == UInt8(ord("\t"))
        or bs[hi - 1] == UInt8(ord("\r"))
        or bs[hi - 1] == UInt8(ord("\n"))
    ):
        hi -= 1
    return String(s[byte=lo:hi])


@always_inline
def _sf_is_eol(b: UInt8) -> Bool:
    return b == UInt8(ord("\n")) or b == UInt8(ord("\r"))


@always_inline
def _sf_consume_eol(bs: Span[UInt8, _], pos: Int, end: Int) -> Int:
    if (
        pos < end
        and bs[pos] == UInt8(ord("\r"))
        and pos + 1 < end
        and bs[pos + 1] == UInt8(ord("\n"))
    ):
        return pos + 2
    return pos + 1


@always_inline
def _sf_is_quote(b: UInt8) -> Bool:
    return b == UInt8(ord('"')) or b == UInt8(ord("'"))


@always_inline
def _sf_is_triple_at(
    bs: Span[UInt8, _], pos: Int, end: Int, quote: UInt8
) -> Bool:
    return (
        pos + 2 < end
        and bs[pos] == quote
        and bs[pos + 1] == quote
        and bs[pos + 2] == quote
    )


struct MlSpansIndex(Copyable, Movable):
    """Sorted, disjoint multiline/continued string spans `[open_start, close_end)`.
    """

    var spans: List[Tuple[Int, Int]]
    var closed: List[Bool]

    def __init__(out self):
        self.spans = List[Tuple[Int, Int]]()
        self.closed = List[Bool]()

    def __init__(out self, *, copy: Self):
        self.spans = copy.spans.copy()
        self.closed = copy.closed.copy()


@always_inline
def _sf_match_str_prefix_at_quote(
    bs: Span[UInt8, _], qpos: Int, end: Int, min_start: Int = 0
) -> Tuple[Int, Int, Bool, Bool]:
    """Given `_sf_is_quote(bs[qpos])`, return `(open_start, pref_len, is_raw, is_triple)`.
    """
    var q = bs[qpos]
    var is_triple = _sf_is_triple_at(bs, qpos, end, q)
    var pref_len = 0
    var is_raw = False
    if qpos - min_start >= 2:
        var l1 = _ascii_lower(bs[qpos - 1])
        var l0 = _ascii_lower(bs[qpos - 2])
        var r0 = l0 == UInt8(ord("r"))
        var r1 = l1 == UInt8(ord("r"))
        var o0 = (
            l0 == UInt8(ord("t"))
            or l0 == UInt8(ord("f"))
            or l0 == UInt8(ord("b"))
        )
        var o1 = (
            l1 == UInt8(ord("t"))
            or l1 == UInt8(ord("f"))
            or l1 == UInt8(ord("b"))
        )
        if ((r0 and o1) or (o0 and r1)) and (
            qpos - 2 == min_start or not _is_ident_char(bs[qpos - 3])
        ):
            pref_len = 2
            is_raw = True
    if pref_len == 0 and qpos - min_start >= 1:
        var l0 = _ascii_lower(bs[qpos - 1])
        var is_p0 = (
            l0 == UInt8(ord("r"))
            or l0 == UInt8(ord("b"))
            or l0 == UInt8(ord("f"))
            or l0 == UInt8(ord("t"))
        )
        if is_p0 and (
            qpos - 1 == min_start or not _is_ident_char(bs[qpos - 2])
        ):
            pref_len = 1
            is_raw = l0 == UInt8(ord("r"))
    return (qpos - pref_len, pref_len, is_raw, is_triple)


def _fill_ml_spans(
    bs: Span[UInt8, _],
    limit: Int,
    mut spans: List[Tuple[Int, Int]],
    mut closed: List[Bool],
    record_closed: Bool,
    cancel: CancelToken = CancelToken.none(),
):
    """Collect `[open_start, close_end)` spans (and optional closed flags) in `bs[0:limit]`.
    """
    var end = min(limit, len(bs))
    var i = 0
    var next_cancel_check = 4096
    while i < end:
        if i >= next_cancel_check:
            if cancel.is_cancelled():
                return
            next_cancel_check = i + 4096
        var b = bs[i]
        if (
            b != UInt8(ord('"'))
            and b != UInt8(ord("'"))
            and b != UInt8(ord("#"))
            and b != UInt8(ord("`"))
        ):
            i += 1
            continue
        if b == UInt8(ord("#")):
            i += 1
            while i < end and not _sf_is_eol(bs[i]):
                i += 1
            continue
        if b == UInt8(ord("`")):
            i += 1
            while (
                i < end and bs[i] != UInt8(ord("`")) and not _sf_is_eol(bs[i])
            ):
                i += 1
            if i < end and bs[i] == UInt8(ord("`")):
                i += 1
            continue
        var mp = _sf_match_str_prefix_at_quote(bs, i, end, 0)
        var open_start = mp[0]
        var is_raw = mp[2]
        var is_triple = mp[3]
        var q = b
        i += 3 if is_triple else 1
        var saw_nl = False
        var is_closed = False
        while i < end:
            if i >= next_cancel_check:
                if cancel.is_cancelled():
                    return
                next_cancel_check = i + 4096
            var c = bs[i]
            if c == UInt8(ord("\\")):
                if is_raw:
                    if i + 1 < end and (
                        bs[i + 1] == q or bs[i + 1] == UInt8(ord("\\"))
                    ):
                        i += 2
                    elif (
                        not is_triple and i + 1 < end and _sf_is_eol(bs[i + 1])
                    ):
                        i = _sf_consume_eol(bs, i + 1, end)
                        saw_nl = True
                    else:
                        i += 1
                else:
                    if i + 1 < end and _sf_is_eol(bs[i + 1]):
                        i = _sf_consume_eol(bs, i + 1, end)
                        saw_nl = True
                    else:
                        i += 2 if i + 1 < end else 1
                continue
            if is_triple:
                if _sf_is_triple_at(bs, i, end, q):
                    i += 3
                    is_closed = True
                    break
                if _sf_is_eol(c):
                    i = _sf_consume_eol(bs, i, end)
                    saw_nl = True
                else:
                    i += 1
            else:
                if c == q:
                    i += 1
                    is_closed = True
                    break
                if _sf_is_eol(c):
                    break
                i += 1
        if saw_nl:
            spans.append((open_start, i))
            if record_closed:
                closed.append(is_closed)


def build_ml_spans_index(
    bs: Span[UInt8, _],
    limit: Int,
    cancel: CancelToken = CancelToken.none(),
) -> MlSpansIndex:
    """Collect `[open_start, close_end)` spans and closed flags of multiline strings in `bs[0:limit]`.
    """
    var out = MlSpansIndex()
    _fill_ml_spans(bs, limit, out.spans, out.closed, True, cancel)
    return out^


def _collect_multiline_string_spans(
    bs: Span[UInt8, _], limit: Int
) -> List[Tuple[Int, Int]]:
    """Collect `[open_start, close_end)` byte spans of multiline/continued strings in `bs[0:limit]`.
    """
    var spans = List[Tuple[Int, Int]]()
    var unused_closed = List[Bool]()
    _fill_ml_spans(bs, limit, spans, unused_closed, False)
    return spans^


def _is_byte_in_string_or_comment_from(
    bs: Span[UInt8, _],
    scan_start: Int,
    target: Int,
    n: Int,
    exclude_open_start: Bool,
) -> Bool:
    var pos = scan_start
    var max_pos = target + 2
    if max_pos >= n:
        max_pos = n - 1
    while pos <= max_pos:
        var b = bs[pos]
        if (
            b != UInt8(ord('"'))
            and b != UInt8(ord("'"))
            and b != UInt8(ord("#"))
            and b != UInt8(ord("`"))
        ):
            if pos > target and _sf_is_eol(b):
                break
            pos += 1
            continue
        if pos > target and (b == UInt8(ord("#")) or b == UInt8(ord("`"))):
            break
        if b == UInt8(ord("#")):
            var start = pos
            pos += 1
            while pos < n and not _sf_is_eol(bs[pos]):
                pos += 1
            var in_cmt_start = (
                target > start if exclude_open_start else target >= start
            )
            if in_cmt_start and target <= pos:
                return True
            continue
        if b == UInt8(ord("`")):
            var start = pos
            pos += 1
            while (
                pos < n
                and bs[pos] != UInt8(ord("`"))
                and not _sf_is_eol(bs[pos])
            ):
                pos += 1
            if pos < n and bs[pos] == UInt8(ord("`")):
                pos += 1
            if target >= start and target < pos:
                return False
            continue
        var mp = _sf_match_str_prefix_at_quote(bs, pos, n, scan_start)
        var open_start = mp[0]
        var is_raw = mp[2]
        var is_triple = mp[3]
        var quote = b
        pos += 3 if is_triple else 1
        var closed = False
        while pos < n:
            var c = bs[pos]
            if c == UInt8(ord("\\")):
                if is_raw:
                    if pos + 1 < n and (
                        bs[pos + 1] == quote or bs[pos + 1] == UInt8(ord("\\"))
                    ):
                        pos += 2
                    elif (
                        not is_triple
                        and pos + 1 < n
                        and _sf_is_eol(bs[pos + 1])
                    ):
                        pos = _sf_consume_eol(bs, pos + 1, n)
                    else:
                        pos += 1
                else:
                    if pos + 1 < n and _sf_is_eol(bs[pos + 1]):
                        pos = _sf_consume_eol(bs, pos + 1, n)
                    elif pos + 1 < n:
                        pos += 2
                    else:
                        pos += 1
                continue
            if is_triple:
                if _sf_is_triple_at(bs, pos, n, quote):
                    pos += 3
                    closed = True
                    break
                if _sf_is_eol(c):
                    pos = _sf_consume_eol(bs, pos, n)
                else:
                    pos += 1
            else:
                if c == quote:
                    pos += 1
                    closed = True
                    break
                if _sf_is_eol(c):
                    break
                pos += 1
        var in_start = (
            target > open_start if exclude_open_start else target >= open_start
        )
        if closed:
            if in_start and target < pos:
                return True
        else:
            if is_triple:
                if in_start:
                    return True
            else:
                if in_start and target <= pos:
                    return True
    return False


def _is_byte_in_string_or_comment(
    bs: Span[UInt8, _],
    target: Int,
    exclude_open_start: Bool = False,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
) -> Bool:
    """Zero-alloc scan matching lexer string/comment/backtick rules up to `target`.

    When `ml_spans_opt` is provided, binary-searches multiline spans in `O(log M)`
    and scans only the current line (starting at `sp[1]` if a multiline string
    closes earlier on `target`'s line).
    """
    var n = len(bs)
    if n == 0 or target < 0 or target > n:
        return False
    if case .some(ml_arc) = ml_spans_opt:
        ref spans = ml_arc.get().spans
        ref closed = ml_arc.get().closed
        var ls = target
        if (
            ls > 0
            and ls < n
            and bs[ls] == UInt8(ord("\n"))
            and bs[ls - 1] == UInt8(ord("\r"))
        ):
            ls -= 1
        while ls > 0 and not _sf_is_eol(bs[ls - 1]):
            ls -= 1
        var lo = 0
        var hi = len(spans)
        while lo < hi:
            var mid = (lo + hi) >> 1
            if spans[mid][0] <= target:
                lo = mid + 1
            else:
                hi = mid
        var scan_start = ls
        if lo > 0:
            var idx = lo - 1
            var sp = spans[idx]
            if exclude_open_start and target == sp[0]:
                return False
            var in_start = (
                target > sp[0] if exclude_open_start else target >= sp[0]
            )
            if closed[idx]:
                if in_start and target < sp[1]:
                    return True
            else:
                if in_start and target <= sp[1]:
                    return True
            if sp[1] > scan_start and sp[1] <= target:
                scan_start = sp[1]
        return _is_byte_in_string_or_comment_from(
            bs, scan_start, target, n, exclude_open_start
        )
    return _is_byte_in_string_or_comment_from(
        bs, 0, target, n, exclude_open_start
    )


def _extract_ident_at_byte(
    src: String,
    byte_off: Int,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
) -> Tuple[String, Int, Int, String]:
    """Return `(ident, start_byte, end_byte, qualifier_before_dot)` at `byte_off`.
    """
    var bs = src.as_bytes()
    var n = len(bs)
    if n == 0 or byte_off < 0 or byte_off > n:
        return (String(""), 0, 0, String(""))
    var pos = byte_off
    if pos == n:
        var prev = bs[n - 1]
        if (
            prev == UInt8(ord("\n"))
            or prev == UInt8(ord("\r"))
            or not _is_ident_char(prev)
        ):
            return (String(""), pos, pos, String(""))
        pos = n - 1
    if _is_byte_in_string_or_comment(bs, pos, ml_spans_opt=ml_spans_opt):
        return (String(""), pos, pos, String(""))
    var ls = pos
    while (
        ls > 0
        and bs[ls - 1] != UInt8(ord("\n"))
        and bs[ls - 1] != UInt8(ord("\r"))
    ):
        ls -= 1
    if not _is_ident_char(bs[pos]) and pos > ls and _is_ident_char(bs[pos - 1]):
        pos -= 1
        if _is_byte_in_string_or_comment(bs, pos, ml_spans_opt=ml_spans_opt):
            return (String(""), pos, pos, String(""))
    if not _is_ident_char(bs[pos]):
        return (String(""), pos, pos, String(""))

    var lo = pos
    while lo > 0 and _is_ident_char(bs[lo - 1]):
        lo -= 1
    var hi = pos + 1
    while hi < n and _is_ident_char(bs[hi]):
        hi += 1

    var qualifier = String("")
    if lo >= 2 and bs[lo - 1] == UInt8(ord(".")):
        var qhi = lo - 1
        var qlo = qhi
        while qlo > 0 and _is_ident_char(bs[qlo - 1]):
            qlo -= 1
        if qlo < qhi:
            qualifier = String(src[byte=qlo:qhi])

    return (String(src[byte=lo:hi]), lo, hi, qualifier^)


def _replace_dots_with_slashes(s: String) -> String:
    var bs = s.as_bytes()
    var out = List[UInt8](capacity=len(bs))
    for i in range(len(bs)):
        var b = bs[i]
        out.append(UInt8(ord("/")) if b == UInt8(ord(".")) else b)
    var res = String()
    res.write(StringSpan(unsafe_from_utf8=Span(out)))
    return res^


def _split_archive_and_mount(mod_qname: String) -> Tuple[String, String]:
    """Split `std.builtin.int` -> `("std", "builtin/int")` for `mojoc://` URIs.
    """
    var bs = mod_qname.as_bytes()
    var n = len(bs)
    if n == 0:
        return (String("std"), String("prelude"))
    var dot = -1
    for i in range(n):
        if bs[i] == UInt8(ord(".")):
            dot = i
            break
    if dot < 0:
        return (mod_qname, String(""))
    var archive = String(mod_qname[byte=0:dot])
    var rest = _replace_dots_with_slashes(String(mod_qname[byte = dot + 1 : n]))
    return (archive^, rest^)


def make_mojoc_virtual_uri(module_qname: String, decl_name: String) -> String:
    """Build canonical RFC 3986 `mojoc://<archive>/<mount_path>/<decl_name>.mojo` URI.
    """
    var parts = _split_archive_and_mount(module_qname)
    var name = decl_name if decl_name.byte_length() > 0 else String("decl")
    return make_mojoc_uri(parts[0], parts[1], name)


def _zero_range() -> LspRange:
    return LspRange(
        LspPosition(UInt32(0), UInt32(0)), LspPosition(UInt32(0), UInt32(0))
    )


def _item_kind_to_lsp_sym_kind(ik: ItemKind, is_member: Bool) -> Int:
    if ik == ItemKind.FUNC:
        return LSP_SYM_METHOD if is_member else LSP_SYM_FUNCTION
    if ik == ItemKind.STRUCT:
        return LSP_SYM_STRUCT
    if ik == ItemKind.TRAIT:
        return LSP_SYM_INTERFACE
    if ik == ItemKind.ENUM:
        return LSP_SYM_ENUM
    if ik == ItemKind.UNION:
        return LSP_SYM_STRUCT
    if ik == ItemKind.EXTENSION:
        return LSP_SYM_NAMESPACE
    if ik == ItemKind.ALIAS:
        return LSP_SYM_TYPE_PARAMETER
    if ik == ItemKind.COMPTIME:
        return LSP_SYM_CONSTANT
    if ik == ItemKind.VAR:
        return LSP_SYM_FIELD if is_member else LSP_SYM_VARIABLE
    if ik == ItemKind.VARIANT:
        return LSP_SYM_ENUM_MEMBER
    return LSP_SYM_NAMESPACE


def _core_decl_kind_to_lsp_sym_kind(dk: UInt8) -> Int:
    if dk == CoreDeclKind.STRUCT.code:
        return LSP_SYM_STRUCT
    if dk == CoreDeclKind.ENUM.code:
        return LSP_SYM_ENUM
    if dk == CoreDeclKind.UNION.code:
        return LSP_SYM_STRUCT
    if dk == CoreDeclKind.TRAIT.code:
        return LSP_SYM_INTERFACE
    if dk == CoreDeclKind.FN.code:
        return LSP_SYM_FUNCTION
    if dk == CoreDeclKind.ALIAS.code:
        return LSP_SYM_TYPE_PARAMETER
    if dk == CoreDeclKind.FIELD.code:
        return LSP_SYM_FIELD
    if dk == CoreDeclKind.GLOBAL.code:
        return LSP_SYM_CONSTANT
    return LSP_SYM_NAMESPACE


def _is_variant_compound_stmt(arena: GreenArena, node: GreenHandle) -> Bool:
    var ch_n = arena.node_child_count(node)
    for hi in range(ch_n):
        var hch = arena.node_child_at(node, hi)
        if arena.child_kind(hch) == SyntaxKind.HEADER:
            for j in range(arena.node_child_count(hch)):
                var tok = arena.node_child_at(hch, j)
                var tk = arena.child_kind(tok)
                if tk.is_trivia():
                    continue
                return tk == SyntaxKind.KW_CASE
            return False
    return False


def _collect_item_byte_offsets_in_scope(
    arena: GreenArena,
    scope_block: GreenHandle,
    block_start_byte: UInt32,
    parent_is_enum_or_union: Bool,
    item_tree: ItemTree,
    stop_after_idx: Int,
    mut cursor_idx: Int,
    mut offsets: List[UInt32],
):
    """Pre-order walk mirroring `extract_item_tree` so deduplicated GreenHandles get exact offsets.
    """
    if not scope_block.is_node():
        return
    var n = arena.node_child_count(scope_block)
    var off = block_start_byte
    var total_items = len(item_tree.items)
    for i in range(n):
        if cursor_idx >= total_items or (
            stop_after_idx >= 0 and cursor_idx > stop_after_idx
        ):
            return
        var ch = arena.node_child_at(scope_block, i)
        var tlen = arena.child_text_len(ch)
        if ch.is_node():
            var ck = arena.child_kind(ch)
            var is_decl = (
                ck == SyntaxKind.DECL_FUNC
                or ck == SyntaxKind.DECL_STRUCT
                or ck == SyntaxKind.DECL_TRAIT
                or ck == SyntaxKind.DECL_ENUM
                or ck == SyntaxKind.DECL_UNION
                or ck == SyntaxKind.DECL_EXTENSION
                or ck == SyntaxKind.DECL_ALIAS
                or ck == SyntaxKind.DECL_COMPTIME
                or ck == SyntaxKind.DECL_VAR
                or ck == SyntaxKind.IMPORT_STMT
            )
            var is_variant = (
                not is_decl
                and parent_is_enum_or_union
                and ck == SyntaxKind.COMPOUND_STMT
                and _is_variant_compound_stmt(arena, ch)
            )
            if is_decl or is_variant:
                var has_hdr = False
                var blk = GreenHandle.INVALID
                var blk_off = off
                var inner_off = off
                var ch_n = arena.node_child_count(ch)
                for ci in range(ch_n):
                    var cch = arena.node_child_at(ch, ci)
                    var ckind = arena.child_kind(cch)
                    if ckind == SyntaxKind.HEADER and not has_hdr:
                        has_hdr = True
                    elif ckind == SyntaxKind.BLOCK and not blk.is_valid():
                        blk = cch
                        blk_off = inner_off
                    inner_off += arena.child_text_len(cch)
                if has_hdr:
                    offsets[cursor_idx] = off
                    cursor_idx += 1
                    if blk.is_valid() and ck.is_type_decl_node():
                        var child_is_eu = (
                            ck == SyntaxKind.DECL_ENUM
                            or ck == SyntaxKind.DECL_UNION
                        )
                        _collect_item_byte_offsets_in_scope(
                            arena,
                            blk,
                            blk_off,
                            child_is_eu,
                            item_tree,
                            stop_after_idx,
                            cursor_idx,
                            offsets,
                        )
        off += tlen


def compute_item_byte_offsets(
    tree: GreenTree, item_tree: ItemTree
) -> List[UInt32]:
    """Compute exact starting byte offset for every item in `item_tree` structurally.
    """
    var total = len(item_tree.items)
    var offsets = List[UInt32](capacity=total)
    for _ in range(total):
        offsets.append(UInt32(0))
    if total == 0 or not tree.root.is_node():
        return offsets^
    var cursor_idx = 0
    _collect_item_byte_offsets_in_scope(
        tree.arena[],
        tree.root,
        UInt32(0),
        False,
        item_tree,
        -1,
        cursor_idx,
        offsets,
    )
    return offsets^


def find_item_byte_offset(
    tree: GreenTree, item_tree: ItemTree, item_idx: Int
) -> UInt32:
    """Compute exact starting byte offset for `item_tree.items[item_idx]` structurally.
    """
    var total = len(item_tree.items)
    if item_idx < 0 or item_idx >= total or not tree.root.is_node():
        return UInt32(0)
    var offsets = List[UInt32](capacity=total)
    for _ in range(total):
        offsets.append(UInt32(0))
    var cursor_idx = 0
    _collect_item_byte_offsets_in_scope(
        tree.arena[],
        tree.root,
        UInt32(0),
        False,
        item_tree,
        item_idx,
        cursor_idx,
        offsets,
    )
    return offsets[item_idx]


def _node_header_summary(arena: GreenArena, node: GreenHandle) -> String:
    if not node.is_node():
        return String("")
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        if arena.child_kind(ch) == SyntaxKind.HEADER:
            var raw = _trim_ascii_ws(arena.render(ch))
            var bs = raw.as_bytes()
            var out = List[UInt8](capacity=len(bs))
            var prev_ws = False
            for j in range(len(bs)):
                var b = bs[j]
                if (
                    b == UInt8(ord(" "))
                    or b == UInt8(ord("\t"))
                    or b == UInt8(ord("\n"))
                    or b == UInt8(ord("\r"))
                ):
                    if not prev_ws:
                        out.append(UInt8(ord(" ")))
                        prev_ws = True
                else:
                    out.append(b)
                    prev_ws = False
            var s = String()
            s.write(StringSpan(unsafe_from_utf8=Span(out)))
            return s^
    return String("")


def _base_decl_module_qname(
    img: FrozenBaseImage, rec: FlatDeclRecord
) -> String:
    if case .some(mrec) = img.module_record(rec.module_id):
        var mn = String(img.get_str(mrec.qualified_name_sym))
        if mn.byte_length() > 0:
            return mn^
    return String("std")


struct CstDecoratorMeta(Copyable, Movable):
    """Parsed multi-argument metadata from `@deprecated`, `@unavailable`, and `@stable`.
    """

    var is_deprecated: Bool
    var deprecated_message: String
    var deprecated_replacement: String
    var is_unavailable: Bool
    var unavailable_reason: String
    var unavailable_replacement: String
    var since_version: String

    def __init__(out self):
        self.is_deprecated = False
        self.deprecated_message = String("")
        self.deprecated_replacement = String("")
        self.is_unavailable = False
        self.unavailable_reason = String("")
        self.unavailable_replacement = String("")
        self.since_version = String("")

    def __init__(out self, *, copy: Self):
        self.is_deprecated = copy.is_deprecated
        self.deprecated_message = copy.deprecated_message.copy()
        self.deprecated_replacement = copy.deprecated_replacement.copy()
        self.is_unavailable = copy.is_unavailable
        self.unavailable_reason = copy.unavailable_reason.copy()
        self.unavailable_replacement = copy.unavailable_replacement.copy()
        self.since_version = copy.since_version.copy()


def _unquote_dec_value(raw: String) -> String:
    var s = _trim_ascii_ws(raw)
    var n = s.byte_length()
    if n < 2:
        return s^
    var bs = s.as_bytes()
    # Handle triple-quoted strings first.
    if n >= 6 and (
        (
            bs[0] == UInt8(ord('"'))
            and bs[1] == UInt8(ord('"'))
            and bs[2] == UInt8(ord('"'))
            and bs[n - 1] == UInt8(ord('"'))
            and bs[n - 2] == UInt8(ord('"'))
            and bs[n - 3] == UInt8(ord('"'))
        )
        or (
            bs[0] == UInt8(ord("'"))
            and bs[1] == UInt8(ord("'"))
            and bs[2] == UInt8(ord("'"))
            and bs[n - 1] == UInt8(ord("'"))
            and bs[n - 2] == UInt8(ord("'"))
            and bs[n - 3] == UInt8(ord("'"))
        )
    ):
        return _unescape_dec_str(String(s[byte = 3 : n - 3]))
    var q = bs[0]
    if (q == UInt8(ord('"')) or q == UInt8(ord("'"))) and bs[n - 1] == q:
        return _unescape_dec_str(String(s[byte = 1 : n - 1]))
    return s^


def _unescape_dec_str(inner: String) -> String:
    var bs = inner.as_bytes()
    var n = len(bs)
    var out = List[UInt8](capacity=n)
    var i = 0
    while i < n:
        if bs[i] == UInt8(ord("\\")) and i + 1 < n:
            var nxt = bs[i + 1]
            if nxt == UInt8(ord("n")):
                out.append(UInt8(ord("\n")))
            elif nxt == UInt8(ord("t")):
                out.append(UInt8(ord("\t")))
            elif nxt == UInt8(ord("r")):
                out.append(UInt8(ord("\r")))
            else:
                out.append(nxt)
            i += 2
            continue
        out.append(bs[i])
        i += 1
    var s = String()
    s.write(StringSpan(unsafe_from_utf8=Span(out)))
    return s^


def _parse_decorator_call_args(
    src: String, open_paren: Int, close_paren: Int
) -> List[Tuple[String, String]]:
    """Split top-level decorator args into `(kw_name, unquoted_value)` pairs."""
    var out = List[Tuple[String, String]]()
    var bs = src.as_bytes()
    var pd = 0
    var bd = 0
    var cd = 0
    var q: UInt8 = 0
    var triple = False
    var seg_s = open_paren + 1
    var i = open_paren + 1
    while i <= close_paren:
        var at_end = i == close_paren
        var b: UInt8 = UInt8(ord(",")) if at_end else bs[i]
        if not at_end:
            if q != 0:
                if b == UInt8(ord("\\")) and i + 1 < close_paren:
                    i += 2
                    continue
                if triple:
                    if (
                        b == q
                        and i + 2 < close_paren
                        and bs[i + 1] == q
                        and bs[i + 2] == q
                    ):
                        q = 0
                        triple = False
                        i += 3
                        continue
                elif b == q:
                    q = 0
                i += 1
                continue
            if b == UInt8(ord("#")):
                while i < close_paren and bs[i] != UInt8(ord("\n")):
                    i += 1
                continue
            if b == UInt8(ord('"')) or b == UInt8(ord("'")):
                q = b
                triple = (
                    i + 2 < close_paren and bs[i + 1] == b and bs[i + 2] == b
                )
                i += 3 if triple else 1
                continue
            if b == UInt8(ord("(")):
                pd += 1
            elif b == UInt8(ord(")")) and pd > 0:
                pd -= 1
            elif b == UInt8(ord("[")):
                bd += 1
            elif b == UInt8(ord("]")) and bd > 0:
                bd -= 1
            elif b == UInt8(ord("{")):
                cd += 1
            elif b == UInt8(ord("}")) and cd > 0:
                cd -= 1
        if pd == 0 and bd == 0 and cd == 0 and b == UInt8(ord(",")):
            var seg = _trim_ascii_ws(
                _strip_dec_seg_comments(String(src[byte=seg_s:i]))
            )
            if seg.byte_length() > 0:
                # Find top-level `=` outside quotes (including triple-quoted strings).
                var sb = seg.as_bytes()
                var eq_idx = -1
                var sq: UInt8 = 0
                var sq_triple = False
                var si = 0
                while si < len(sb):
                    if sq != 0:
                        if sb[si] == UInt8(ord("\\")) and si + 1 < len(sb):
                            si += 2
                            continue
                        if sq_triple:
                            if (
                                sb[si] == sq
                                and si + 2 < len(sb)
                                and sb[si + 1] == sq
                                and sb[si + 2] == sq
                            ):
                                sq = 0
                                sq_triple = False
                                si += 3
                                continue
                        elif sb[si] == sq:
                            sq = 0
                        si += 1
                        continue
                    if sb[si] == UInt8(ord('"')) or sb[si] == UInt8(ord("'")):
                        sq = sb[si]
                        sq_triple = (
                            si + 2 < len(sb)
                            and sb[si + 1] == sq
                            and sb[si + 2] == sq
                        )
                        si += 3 if sq_triple else 1
                        continue
                    if sb[si] == UInt8(ord("=")):
                        eq_idx = si
                        break
                    si += 1
                if eq_idx > 0:
                    var kw = _trim_ascii_ws(String(seg[byte=0:eq_idx]))
                    var val = _unquote_dec_value(
                        String(seg[byte = eq_idx + 1 :])
                    )
                    out.append((kw^, val^))
                else:
                    out.append((String(""), _unquote_dec_value(seg)))
            seg_s = i + 1
        i += 1
    return out^


def _strip_dec_seg_comments(seg: String) -> String:
    """Strip `# ...` comments outside single- and triple-quoted strings in a decorator arg segment.
    """
    var sb = seg.as_bytes()
    var n = len(sb)
    if n == 0:
        return String("")
    var has_hash = False
    for hi in range(n):
        if sb[hi] == UInt8(ord("#")):
            has_hash = True
            break
    if not has_hash:
        return seg.copy()
    var out = String("")
    var q: UInt8 = 0
    var triple = False
    var i = 0
    while i < n:
        var b = sb[i]
        if q != 0:
            if b == UInt8(ord("\\")) and i + 1 < n:
                out.write(seg[byte = i : i + 2])
                i += 2
                continue
            if (
                triple
                and b == q
                and i + 2 < n
                and sb[i + 1] == q
                and sb[i + 2] == q
            ):
                out.write(seg[byte = i : i + 3])
                q = 0
                triple = False
                i += 3
                continue
            if not triple and b == q:
                q = 0
            out.write(seg[byte = i : i + 1])
            i += 1
            continue
        if b == UInt8(ord("#")):
            while i < n and sb[i] != UInt8(ord("\n")):
                i += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            q = b
            triple = i + 2 < n and sb[i + 1] == b and sb[i + 2] == b
            var step = 3 if triple else 1
            out.write(seg[byte = i : i + step])
            i += step
            continue
        out.write(seg[byte = i : i + 1])
        i += 1
    return out^


def _find_matching_dec_paren(bs: Span[UInt8, _], open_paren: Int) -> Int:
    var n = len(bs)
    var depth = 0
    var q: UInt8 = 0
    var triple = False
    var i = open_paren
    while i < n:
        var b = bs[i]
        if q != 0:
            if b == UInt8(ord("\\")) and i + 1 < n:
                i += 2
                continue
            if triple:
                if b == q and i + 2 < n and bs[i + 1] == q and bs[i + 2] == q:
                    q = 0
                    triple = False
                    i += 3
                    continue
            elif b == q:
                q = 0
            i += 1
            continue
        if b == UInt8(ord("#")):
            while i < n and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            q = b
            triple = i + 2 < n and bs[i + 1] == b and bs[i + 2] == b
            i += 3 if triple else 1
            continue
        if b == UInt8(ord("(")):
            depth += 1
        elif b == UInt8(ord(")")):
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _apply_parsed_decorator(
    src: String, at_pos: Int, mut meta: CstDecoratorMeta
) -> Int:
    """Parse decorator starting at `@` (`at_pos`), updating `meta`, returning byte offset past decorator.
    """
    var bs = src.as_bytes()
    var n = len(bs)
    var p = at_pos + 1
    while p < n and (bs[p] == UInt8(ord(" ")) or bs[p] == UInt8(ord("\t"))):
        p += 1
    var ns = p
    while p < n and (
        (bs[p] >= UInt8(ord("a")) and bs[p] <= UInt8(ord("z")))
        or (bs[p] >= UInt8(ord("A")) and bs[p] <= UInt8(ord("Z")))
        or (bs[p] >= UInt8(ord("0")) and bs[p] <= UInt8(ord("9")))
        or bs[p] == UInt8(ord("_"))
        or bs[p] == UInt8(ord("."))
    ):
        p += 1
    var dname = String(src[byte=ns:p])
    while p < n and (bs[p] == UInt8(ord(" ")) or bs[p] == UInt8(ord("\t"))):
        p += 1
    var end_pos = p
    var args = List[Tuple[String, String]]()
    if p < n and bs[p] == UInt8(ord("(")):
        var cp = _find_matching_dec_paren(bs, p)
        if cp > p:
            args = _parse_decorator_call_args(src, p, cp)
            end_pos = cp + 1
    while end_pos < n and bs[end_pos] != UInt8(ord("\n")):
        end_pos += 1

    if dname == "deprecated":
        meta.is_deprecated = True
        var pos_idx = 0
        for ai in range(len(args)):
            var kw = args[ai][0]
            var val = args[ai][1]
            if kw == "reason" or kw == "message" or (kw == "" and pos_idx == 0):
                if val.byte_length() > 0:
                    meta.deprecated_message = val.copy()
                if kw == "":
                    pos_idx += 1
            elif kw == "use":
                if val.byte_length() > 0:
                    meta.deprecated_replacement = val.copy()
            elif kw == "since":
                if val.byte_length() > 0:
                    meta.since_version = val.copy()
            elif kw == "":
                pos_idx += 1
    elif dname == "unavailable":
        meta.is_unavailable = True
        var pos_idx = 0
        for ai in range(len(args)):
            var kw = args[ai][0]
            var val = args[ai][1]
            if kw == "reason" or kw == "message" or (kw == "" and pos_idx == 0):
                if val.byte_length() > 0:
                    meta.unavailable_reason = val.copy()
                if kw == "":
                    pos_idx += 1
            elif kw == "use":
                if val.byte_length() > 0:
                    meta.unavailable_replacement = val.copy()
            elif kw == "":
                pos_idx += 1
    elif dname == "stable":
        for ai in range(len(args)):
            var kw = args[ai][0]
            var val = args[ai][1]
            if kw == "since" or kw == "":
                if val.byte_length() > 0:
                    meta.since_version = val.copy()
                    break
    return end_pos


def _sf_code_paren_delta(bs: Span[UInt8, _], seg_s: Int, seg_e: Int) -> Int:
    """Return net `)` minus `(` delta in `bs[seg_s:seg_e]`, ignoring comments and strings.
    """
    var paren_delta = 0
    var tq_scan: UInt8 = 0
    var q_scan: UInt8 = 0
    var is_raw = False
    var i = seg_s
    while i < seg_e:
        var ch = bs[i]
        if tq_scan != 0:
            if ch == UInt8(ord("\\")):
                if is_raw:
                    if i + 1 < seg_e and (
                        bs[i + 1] == tq_scan or bs[i + 1] == UInt8(ord("\\"))
                    ):
                        i += 2
                    else:
                        i += 1
                else:
                    i += 2 if i + 1 < seg_e else 1
                continue
            if _sf_is_triple_at(bs, i, seg_e, tq_scan):
                tq_scan = 0
                is_raw = False
                i += 3
                continue
            i += 1
            continue
        if q_scan != 0:
            if ch == UInt8(ord("\\")):
                if is_raw:
                    if i + 1 < seg_e and (
                        bs[i + 1] == q_scan or bs[i + 1] == UInt8(ord("\\"))
                    ):
                        i += 2
                    else:
                        i += 1
                else:
                    i += 2 if i + 1 < seg_e else 1
                continue
            if ch == q_scan:
                q_scan = 0
                is_raw = False
            i += 1
            continue
        if ch == UInt8(ord("#")):
            break
        if _sf_is_quote(ch):
            var mp = _sf_match_str_prefix_at_quote(bs, i, seg_e, seg_s)
            is_raw = mp[2]
            if mp[3]:
                tq_scan = ch
                i += 3
            else:
                q_scan = ch
                i += 1
            continue
        if ch == UInt8(ord(")")):
            paren_delta += 1
        elif ch == UInt8(ord("(")):
            paren_delta -= 1
        i += 1
    return paren_delta


def extract_cst_decorator_meta(
    src: String, decl_byte_off: Int
) -> CstDecoratorMeta:
    """Parse multi-argument `@deprecated`, `@unavailable`, and `@stable` decorators around `decl_byte_off`.

    Scans both backward (when `decl_byte_off` points to `def`/`struct`/etc.) and
    forward (when the CST node starts at the leading `@decorator` token).
    """
    var meta = CstDecoratorMeta()
    var bs = src.as_bytes()
    var n = len(bs)
    if n == 0 or decl_byte_off < 0:
        return meta^
    var off = decl_byte_off if decl_byte_off <= n else n

    # Find start of line containing `off`.
    var line_s = off
    while line_s > 0 and bs[line_s - 1] != UInt8(ord("\n")):
        line_s -= 1

    # 1. Walk backward to find the start of any contiguous decorator block above `line_s`.
    # Lazily index real multiline strings forward with `build_ml_spans_index` so closing-line
    # prose (apostrophes, quotes, `#`) and `# comment inside """` are jumped accurately.
    var scan_s = line_s
    var depth_back = 0
    var ml_built = False
    var ml_spans = MlSpansIndex()
    var ml_idx = -1
    var p = line_s
    while p > 0:
        var prev_e = p - 1  # points to `\n`
        var prev_s = prev_e
        while prev_s > 0 and bs[prev_s - 1] != UInt8(ord("\n")):
            prev_s -= 1
        var trimmed = _trim_ascii_ws(String(src[byte=prev_s:prev_e]))
        var has_tq = '"""' in trimmed or "'''" in trimmed
        if has_tq and not ml_built:
            ml_spans = build_ml_spans_index(bs, line_s)
            ml_idx = len(ml_spans.spans) - 1
            ml_built = True
        var cur_line_s = prev_s
        var cur_end = prev_e
        var line_delta = 0
        var hit_ml = False
        if ml_built:
            while ml_idx >= 0 and ml_spans.spans[ml_idx][0] >= cur_end:
                ml_idx -= 1
            while ml_idx >= 0 and ml_spans.spans[ml_idx][1] > cur_line_s:
                hit_ml = True
                var sp_s = ml_spans.spans[ml_idx][0]
                var sp_e = ml_spans.spans[ml_idx][1]
                if sp_e < cur_end:
                    line_delta += _sf_code_paren_delta(bs, sp_e, cur_end)
                if depth_back == 0 and line_delta <= 0:
                    break
                cur_end = sp_s
                cur_line_s = sp_s
                while cur_line_s > 0 and bs[cur_line_s - 1] != UInt8(ord("\n")):
                    cur_line_s -= 1
                ml_idx -= 1
                while ml_idx >= 0 and ml_spans.spans[ml_idx][0] >= cur_end:
                    ml_idx -= 1
            if hit_ml and depth_back == 0 and line_delta <= 0:
                break
        if not hit_ml and (
            trimmed.byte_length() == 0 or trimmed.startswith("#")
        ):
            p = prev_s
            continue
        var starts_with_at: Bool
        if hit_ml:
            var as_p = cur_line_s
            while as_p < cur_end and (
                bs[as_p] == UInt8(ord(" "))
                or bs[as_p] == UInt8(ord("\t"))
                or bs[as_p] == UInt8(ord("\r"))
            ):
                as_p += 1
            starts_with_at = as_p < cur_end and bs[as_p] == UInt8(ord("@"))
        else:
            starts_with_at = trimmed.startswith("@")
        if not hit_ml and starts_with_at and depth_back == 0:
            scan_s = prev_s
            p = prev_s
            continue
        line_delta += _sf_code_paren_delta(bs, cur_line_s, cur_end)
        if depth_back > 0 or line_delta > 0 or (hit_ml and starts_with_at):
            depth_back += line_delta
            if depth_back < 0:
                depth_back = 0
            if starts_with_at:
                scan_s = cur_line_s
                if depth_back == 0:
                    p = cur_line_s
                    continue
            if depth_back == 0 and not starts_with_at:
                break
            p = cur_line_s
            continue
        break

    # 2. Scan forward from `scan_s` across contiguous `@decorator` / comment / blank lines.
    var cur = scan_s
    while cur < n:
        var ws_p = cur
        while ws_p < n and (
            bs[ws_p] == UInt8(ord(" "))
            or bs[ws_p] == UInt8(ord("\t"))
            or bs[ws_p] == UInt8(ord("\r"))
        ):
            ws_p += 1
        if ws_p >= n:
            break
        if bs[ws_p] == UInt8(ord("\n")):
            cur = ws_p + 1
            continue
        if bs[ws_p] == UInt8(ord("#")):
            while ws_p < n and bs[ws_p] != UInt8(ord("\n")):
                ws_p += 1
            cur = ws_p + 1 if ws_p < n else n
            continue
        if bs[ws_p] == UInt8(ord("@")):
            var after_dec = _apply_parsed_decorator(src, ws_p, meta)
            cur = after_dec + 1 if after_dec < n else n
            continue
        break
    return meta^


def _find_declaration_body_start(src: String, item_start_byte: Int) -> Int:
    """If `item_start_byte` starts at a leading `@decorator`, advance to the line above the first `@`.
    """
    var bs = src.as_bytes()
    var n = len(bs)
    var p = item_start_byte if item_start_byte <= n else n
    while p > 0 and bs[p - 1] != UInt8(ord("\n")):
        p -= 1
    var cur = p
    while cur > 0:
        var prev_e = cur - 1
        var prev_s = prev_e
        while prev_s > 0 and bs[prev_s - 1] != UInt8(ord("\n")):
            prev_s -= 1
        var trimmed = _trim_ascii_ws(String(src[byte=prev_s:prev_e]))
        if trimmed.startswith("@"):
            cur = prev_s
        else:
            break
    return cur


def extract_leading_docstring_from_src(
    src: String, arena: GreenArena, node: GreenHandle, item_start_byte: UInt32
) -> Optional[String]:
    """Extract leading triple-quoted body docstring or contiguous `#` comments above declaration.
    """
    # 1. Check triple-quoted docstring right inside a `BLOCK` child.
    if node.is_node():
        var n = arena.node_child_count(node)
        for i in range(n):
            var ch = arena.node_child_at(node, i)
            if arena.child_kind(ch) == SyntaxKind.BLOCK:
                var bn = arena.node_child_count(ch)
                for bi in range(bn):
                    var bch = arena.node_child_at(ch, bi)
                    var bk = arena.child_kind(bch)
                    if bk == SyntaxKind.TOK_WS or bk == SyntaxKind.TOK_NEWLINE:
                        continue
                    var txt = _trim_ascii_ws(arena.render(bch))
                    if (
                        txt.startswith('"""')
                        and txt.endswith('"""')
                        and txt.byte_length() >= 6
                    ) or (
                        txt.startswith("'''")
                        and txt.endswith("'''")
                        and txt.byte_length() >= 6
                    ):
                        var inner = _trim_ascii_ws(
                            String(txt[byte = 3 : txt.byte_length() - 3])
                        )
                        if inner.byte_length() > 0:
                            return Optional(inner^)
                    break
                break

    # 2. Fall back to contiguous `#` comment lines immediately preceding declaration/decorators.
    var bs = src.as_bytes()
    var end = _find_declaration_body_start(src, Int(item_start_byte))
    if end <= 0 or end > len(bs):
        return None
    var lines = List[String]()
    var p = end
    while p > 0:
        if bs[p - 1] == UInt8(ord("\n")):
            p -= 1
        var ls = p
        while ls > 0 and bs[ls - 1] != UInt8(ord("\n")):
            ls -= 1
        var trimmed = _trim_ascii_ws(String(src[byte=ls:p]))
        if trimmed.startswith("#"):
            var body = _trim_ascii_ws(String(trimmed[byte=1:]))
            lines.append(body^)
            p = ls
        else:
            break
    if len(lines) == 0:
        return None
    var doc = String("")
    var i = len(lines) - 1
    while i >= 0:
        if doc.byte_length() > 0:
            doc.write("\n")
        doc.write(lines[i])
        i -= 1
    return Optional(doc^)


def extract_declared_traits_from_cst_header(
    arena: GreenArena, node: GreenHandle
) -> List[String]:
    """Extract declared parent trait names from a struct/trait/enum/union CST `HEADER`.
    """
    var traits = List[String]()
    if not node.is_node():
        return traits^
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        if arena.child_kind(ch) == SyntaxKind.HEADER:
            var hdr_txt = arena.render(ch)
            var hb = hdr_txt.as_bytes()
            var hlen = len(hb)
            var scan_start = 0
            # Skip leading whitespace, comments, and decorators (`@name(...)`).
            while scan_start < hlen:
                var b0 = hb[scan_start]
                if (
                    b0 == UInt8(ord(" "))
                    or b0 == UInt8(ord("\t"))
                    or b0 == UInt8(ord("\r"))
                    or b0 == UInt8(ord("\n"))
                ):
                    scan_start += 1
                    continue
                if b0 == UInt8(ord("#")):
                    scan_start += 1
                    while scan_start < hlen and not _sf_is_eol(hb[scan_start]):
                        scan_start += 1
                    continue
                if b0 == UInt8(ord("@")):
                    scan_start += 1
                    while scan_start < hlen and (
                        _is_ident_char(hb[scan_start])
                        or hb[scan_start] == UInt8(ord("."))
                    ):
                        scan_start += 1
                    while scan_start < hlen and (
                        hb[scan_start] == UInt8(ord(" "))
                        or hb[scan_start] == UInt8(ord("\t"))
                    ):
                        scan_start += 1
                    if scan_start < hlen and hb[scan_start] == UInt8(ord("(")):
                        var d_pd = 1
                        scan_start += 1
                        var d_q: UInt8 = 0
                        while scan_start < hlen and d_pd > 0:
                            var db = hb[scan_start]
                            if d_q != 0:
                                if (
                                    db == UInt8(ord("\\"))
                                    and scan_start + 1 < hlen
                                ):
                                    scan_start += 2
                                    continue
                                if db == d_q:
                                    d_q = 0
                                scan_start += 1
                                continue
                            if db == UInt8(ord('"')) or db == UInt8(ord("'")):
                                d_q = db
                            elif db == UInt8(ord("#")):
                                while scan_start < hlen and not _sf_is_eol(
                                    hb[scan_start]
                                ):
                                    scan_start += 1
                                continue
                            elif db == UInt8(ord("(")):
                                d_pd += 1
                            elif db == UInt8(ord(")")):
                                d_pd -= 1
                            scan_start += 1
                    continue
                break
            # Advance past `struct` / `trait` / `enum` / `union` keyword and type name.
            var kw_pos = scan_start
            while kw_pos < hlen:
                var kb = hb[kw_pos]
                if (
                    kb == UInt8(ord(" "))
                    or kb == UInt8(ord("\t"))
                    or kb == UInt8(ord("\r"))
                    or kb == UInt8(ord("\n"))
                ):
                    kw_pos += 1
                    continue
                if _is_ident_start_byte(kb):
                    var ke = kw_pos + 1
                    while ke < hlen and _is_ident_char(hb[ke]):
                        ke += 1
                    var kw = String(hdr_txt[byte=kw_pos:ke])
                    if (
                        kw == "struct"
                        or kw == "trait"
                        or kw == "enum"
                        or kw == "union"
                    ):
                        scan_start = ke
                        while scan_start < hlen and (
                            hb[scan_start] == UInt8(ord(" "))
                            or hb[scan_start] == UInt8(ord("\t"))
                            or hb[scan_start] == UInt8(ord("\r"))
                            or hb[scan_start] == UInt8(ord("\n"))
                        ):
                            scan_start += 1
                        while scan_start < hlen and _is_ident_char(
                            hb[scan_start]
                        ):
                            scan_start += 1
                        break
                    kw_pos = ke
                    continue
                break
            var bd = 0
            var pd = 0
            var lp = -1
            var rp = -1
            for j in range(scan_start, hlen):
                var bj = hb[j]
                if bj == UInt8(ord("#")) and bd == 0 and pd == 0:
                    break
                if bj == UInt8(ord(":")) and bd == 0 and pd == 0:
                    break
                if bj == UInt8(ord("[")):
                    bd += 1
                elif bj == UInt8(ord("]")) and bd > 0:
                    bd -= 1
                elif bd == 0 and bj == UInt8(ord("(")):
                    if lp < 0:
                        lp = j
                    pd += 1
                elif bd == 0 and bj == UInt8(ord(")")) and lp >= 0:
                    pd -= 1
                    if pd == 0:
                        rp = j
                        break
            if lp >= 0 and rp > lp + 1:
                var inner = String(hdr_txt[byte = lp + 1 : rp])
                var ib = inner.as_bytes()
                var p_bd = 0
                var p_pd = 0
                var p_cd = 0
                var part_s = 0
                for pi in range(len(ib) + 1):
                    var at_end = pi == len(ib)
                    var ch_b: UInt8 = UInt8(ord(",")) if at_end else ib[pi]
                    if not at_end:
                        if ch_b == UInt8(ord("[")):
                            p_bd += 1
                        elif ch_b == UInt8(ord("]")) and p_bd > 0:
                            p_bd -= 1
                        elif ch_b == UInt8(ord("(")):
                            p_pd += 1
                        elif ch_b == UInt8(ord(")")) and p_pd > 0:
                            p_pd -= 1
                        elif ch_b == UInt8(ord("{")):
                            p_cd += 1
                        elif ch_b == UInt8(ord("}")) and p_cd > 0:
                            p_cd -= 1
                    if (
                        p_bd == 0
                        and p_pd == 0
                        and p_cd == 0
                        and ch_b == UInt8(ord(","))
                    ):
                        var t = _strip_generic_type_args(
                            _trim_ascii_ws(String(inner[byte=part_s:pi]))
                        )
                        if t.byte_length() > 0:
                            traits.append(t^)
                        part_s = pi + 1
            break
    return traits^


def _extract_module_breadcrumb(uri_or_path: String) -> String:
    if uri_or_path.byte_length() == 0:
        return String("")
    var p = uri_or_path.copy()
    if p.startswith("file://"):
        var tail_p = String(p[byte=7:])
        p = tail_p^
    var n = p.byte_length()
    while n > 1 and p.as_bytes()[n - 1] == UInt8(ord("/")):
        n -= 1
    var trimmed_p = String(p[byte=0:n])
    p = trimmed_p^
    var base = p.copy()
    var dir_part = String("")
    if case .some(slash) = p.rfind("/"):
        base = String(p[byte = slash + 1 :])
        dir_part = String(p[byte=0:slash])
    if base == "__init__.mojo" or base == "__init__.🔥":
        if case .some(dslash) = dir_part.rfind("/"):
            return String(dir_part[byte = dslash + 1 :])
        return dir_part^
    if base.endswith(".mojo"):
        return String(base[byte = 0 : base.byte_length() - 5])
    if base.endswith(".🔥"):
        return String(base[byte = 0 : base.byte_length() - 5])
    return base^


def _msg_mentions_replacement(msg: String, repl: String) -> Bool:
    if msg.byte_length() == 0 or repl.byte_length() == 0:
        return False
    var mb = msg.as_bytes()
    var rb = repl.as_bytes()
    var mn = len(mb)
    var rn = len(rb)
    if rn > mn:
        return False
    var i = 0
    while i + 3 + rn <= mn:
        if (
            _ascii_lower(mb[i]) == UInt8(ord("u"))
            and _ascii_lower(mb[i + 1]) == UInt8(ord("s"))
            and _ascii_lower(mb[i + 2]) == UInt8(ord("e"))
            and mb[i + 3] == UInt8(ord(" "))
        ):
            var p = i + 4
            while p < mn and (
                mb[p] == UInt8(ord(" "))
                or mb[p] == UInt8(ord("`"))
                or mb[p] == UInt8(ord("'"))
                or mb[p] == UInt8(ord('"'))
            ):
                p += 1
            if p + rn <= mn:
                var eq = True
                for k in range(rn):
                    if mb[p + k] != rb[k]:
                        eq = False
                        break
                if eq:
                    var after = p + rn
                    if after >= mn or not _is_ident_char(mb[after]):
                        return True
        i += 1
    return False


def _format_meta_fields_md(
    is_dep: Bool,
    dep_msg: String,
    dep_repl: String,
    is_unavail: Bool,
    unavail_reason: String,
    unavail_repl: String,
    since_ver: String,
) -> String:
    var md = String("")
    if is_dep:
        md.write("\n\n**Deprecated**")
        if dep_msg.byte_length() > 0:
            md.write(": ")
            md.write(dep_msg)
        if dep_repl.byte_length() > 0 and not _msg_mentions_replacement(
            dep_msg, dep_repl
        ):
            md.write(" (use `")
            md.write(dep_repl)
            md.write("`)")
    if is_unavail:
        md.write("\n\n**Unavailable**")
        if unavail_reason.byte_length() > 0:
            md.write(": ")
            md.write(unavail_reason)
        if unavail_repl.byte_length() > 0 and not _msg_mentions_replacement(
            unavail_reason, unavail_repl
        ):
            md.write(" (use `")
            md.write(unavail_repl)
            md.write("`)")
    if since_ver.byte_length() > 0:
        md.write("\n\nSince: ")
        md.write(since_ver)
    return md^


def format_decl_meta_md(
    sig: DeclSignature, cst_meta: Optional[CstDecoratorMeta] = None
) -> String:
    """Format deprecation, unavailability, and since-version badges merging CST multi-arg meta.
    """
    var is_dep = sig.is_deprecated
    var dep_msg = sig.deprecated_message.copy()
    var dep_repl = sig.deprecated_replacement.copy()
    var is_unavail = sig.is_unavailable
    var unavail_reason = sig.unavailable_reason.copy()
    var unavail_repl = sig.unavailable_replacement.copy()
    var since_ver = sig.since_version.copy()
    if case .some(ref cm) = cst_meta:
        if cm.is_deprecated:
            is_dep = True
        if (
            dep_msg.byte_length() == 0
            and cm.deprecated_message.byte_length() > 0
        ):
            dep_msg = cm.deprecated_message.copy()
        if (
            dep_repl.byte_length() == 0
            and cm.deprecated_replacement.byte_length() > 0
        ):
            dep_repl = cm.deprecated_replacement.copy()
        if cm.is_unavailable:
            is_unavail = True
        if (
            unavail_reason.byte_length() == 0
            and cm.unavailable_reason.byte_length() > 0
        ):
            unavail_reason = cm.unavailable_reason.copy()
        if (
            unavail_repl.byte_length() == 0
            and cm.unavailable_replacement.byte_length() > 0
        ):
            unavail_repl = cm.unavailable_replacement.copy()
        if since_ver.byte_length() == 0 and cm.since_version.byte_length() > 0:
            since_ver = cm.since_version.copy()
    return _format_meta_fields_md(
        is_dep,
        dep_msg,
        dep_repl,
        is_unavail,
        unavail_reason,
        unavail_repl,
        since_ver,
    )


def format_cst_decorator_meta_md(cst_meta: CstDecoratorMeta) -> String:
    """Format deprecation, unavailability, and since-version badges from CST metadata alone.
    """
    return _format_meta_fields_md(
        cst_meta.is_deprecated,
        cst_meta.deprecated_message,
        cst_meta.deprecated_replacement,
        cst_meta.is_unavailable,
        cst_meta.unavailable_reason,
        cst_meta.unavailable_replacement,
        cst_meta.since_version,
    )


def _append_decl_meta_md(
    mut md: String,
    sig: DeclSignature,
    cst_meta: Optional[CstDecoratorMeta] = None,
):
    """Append deprecation, unavailability, and since-version metadata after module/location line.
    """
    var meta_md = format_decl_meta_md(sig, cst_meta)
    if meta_md.byte_length() > 0:
        md.write(meta_md)


def _append_cst_type_summary_md(
    mut md: String,
    arena: GreenArena,
    item_tree: ItemTree,
    interner: StringInterner,
    item_idx: Int,
):
    """Append conformances and fields/variants summary for CST structs, traits, enums, and unions.
    """
    if item_idx < 0 or item_idx >= len(item_tree.items):
        return
    ref it = item_tree.items[item_idx]
    if (
        it.kind != ItemKind.STRUCT
        and it.kind != ItemKind.TRAIT
        and it.kind != ItemKind.ENUM
        and it.kind != ItemKind.UNION
    ):
        return
    var traits = extract_declared_traits_from_cst_header(arena, it.node_handle)
    if len(traits) > 0:
        md.write("\n\nConformances: ")
        for ti in range(len(traits)):
            if ti > 0:
                md.write(", ")
            md.write("`")
            md.write(traits[ti])
            md.write("`")
    var kids = item_tree.children_of(item_idx)
    var fields = List[String]()
    var variants = List[String]()
    for ki in range(len(kids)):
        ref kit = item_tree.items[kids[ki]]
        if kit.kind == ItemKind.VAR and len(fields) < 8:
            var hdr = _node_header_summary(arena, kit.node_handle)
            if hdr.startswith("var "):
                var tail_hdr = String(hdr[byte=4:])
                hdr = tail_hdr^
            if hdr.byte_length() == 0:
                hdr = interner.resolve(kit.name)
            if hdr.byte_length() > 0:
                fields.append(hdr^)
        elif kit.kind == ItemKind.VARIANT and len(variants) < 8:
            var vn = interner.resolve(kit.name)
            if vn.byte_length() > 0:
                variants.append(vn^)
    if len(fields) > 0:
        md.write("\n\nFields: ")
        for fi in range(len(fields)):
            if fi > 0:
                md.write(", ")
            md.write("`")
            md.write(fields[fi])
            md.write("`")
    if len(variants) > 0:
        md.write("\n\nVariants: ")
        for vi in range(len(variants)):
            if vi > 0:
                md.write(", ")
            md.write("`")
            md.write(variants[vi])
            md.write("`")


def _append_base_type_summary_md(
    mut md: String, img: FrozenBaseImage, decl_idx: UInt32
):
    """Append conformances and fields summary for `FrozenBaseImage` types."""
    if case .some(rec) = img.decl_record(decl_idx):
        if (
            rec.kind != CoreDeclKind.STRUCT.code
            and rec.kind != CoreDeclKind.TRAIT.code
            and rec.kind != CoreDeclKind.ENUM.code
            and rec.kind != CoreDeclKind.UNION.code
        ):
            return
        var confs = img.conformances_for_subject(decl_idx)
        var c_names = List[String]()
        for ci in range(min(len(confs), 8)):
            var tdecl = confs[ci].trait_decl
            if tdecl != INVALID_RAW_ID:
                if case .some(trec) = img.decl_record(tdecl):
                    var tn = String(img.get_str(trec.name_sym))
                    if tn.byte_length() > 0:
                        c_names.append(tn^)
        if len(c_names) > 0:
            md.write("\n\nConformances: ")
            for ci in range(len(c_names)):
                if ci > 0:
                    md.write(", ")
                md.write("`")
                md.write(c_names[ci])
                md.write("`")
        var flds = img.decl_fields(decl_idx)
        var f_lim = min(len(flds), 8)
        if f_lim > 0:
            md.write("\n\nFields: ")
            for fi in range(f_lim):
                if fi > 0:
                    md.write(", ")
                md.write("`")
                md.write(String(img.get_str(flds[fi].name_sym)))
                var ft = img.format_type(flds[fi].type_id)
                if ft.byte_length() > 0:
                    md.write(": ")
                    md.write(ft)
                md.write("`")


def _format_cst_item_hover_md(
    uri_or_path: String,
    label_prefix: String,
    sig_txt: String,
    sig_opt: Optional[DeclSignature],
    src: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    item_idx: Int,
) -> String:
    var crumb = _extract_module_breadcrumb(uri_or_path)
    var md = String(
        "```mojo\n", sig_txt, "\n```\n", label_prefix, " `", uri_or_path, "`"
    )
    if crumb.byte_length() > 0:
        md.write(" (module `")
        md.write(crumb)
        md.write("`)")
    if item_idx >= 0 and item_idx < len(item_tree.items):
        var start_b = find_item_byte_offset(tree, item_tree, item_idx)
        var ds = extract_leading_docstring_from_src(
            src, tree.arena[], item_tree.items[item_idx].node_handle, start_b
        )
        if case .some(ref doc_txt) = ds:
            if doc_txt.byte_length() > 0:
                md.write("\n\n")
                md.write(doc_txt)
        _append_cst_type_summary_md(
            md, tree.arena[], item_tree, interner, item_idx
        )
        var cst_meta = extract_cst_decorator_meta(src, Int(start_b))
        if case .some(ref dsig) = sig_opt:
            _append_decl_meta_md(md, dsig, Optional(cst_meta^))
        else:
            var meta_md = _format_meta_fields_md(
                cst_meta.is_deprecated,
                cst_meta.deprecated_message,
                cst_meta.deprecated_replacement,
                cst_meta.is_unavailable,
                cst_meta.unavailable_reason,
                cst_meta.unavailable_replacement,
                cst_meta.since_version,
            )
            if meta_md.byte_length() > 0:
                md.write(meta_md)
    elif case .some(ref dsig) = sig_opt:
        _append_decl_meta_md(md, dsig)
    return md^


def _print_base_decl_signature_with_sig(
    img: FrozenBaseImage, decl_idx: UInt32
) -> Tuple[String, String, String, Optional[DeclSignature]]:
    """Return `(decl_name, signature_text, module_qname, sig_opt)` via `mo_v4.sig`.
    """
    var decl_name = String("")
    var mod_qname = String("std")
    if case .some(rec) = img.decl_record(decl_idx):
        decl_name = String(img.get_str(rec.name_sym))
        mod_qname = _base_decl_module_qname(img, rec)
    var sres = build_decl_signature_from_base_image(img, DeclId(decl_idx))
    if sres.is_known():
        var sig_copy = sres.value.value().copy()
        var rendered = print_decl_signature(sig_copy)
        if rendered.byte_length() > 0:
            return (decl_name^, rendered^, mod_qname^, Optional(sig_copy^))
        return (decl_name^, decl_name, mod_qname^, Optional(sig_copy^))
    return (decl_name^, decl_name, mod_qname^, None)


def _print_base_decl_signature(
    img: FrozenBaseImage, decl_idx: UInt32
) -> Tuple[String, String, String]:
    """Return `(decl_name, signature_text, module_qname)` via `mo_v4.sig.DeclSignaturePrinter`.
    """
    var info = _print_base_decl_signature_with_sig(img, decl_idx)
    return (info[0], info[1], info[2])


def _print_cst_item_signature_with_sig(
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    item_idx: Int,
) -> Tuple[String, Optional[DeclSignature]]:
    ref it = item_tree.items[item_idx]
    var owner = String("")
    if it.parent_idx >= 0:
        owner = interner.resolve(item_tree.items[Int(it.parent_idx)].name)
    var sres = build_decl_signature_from_cst(
        tree.arena[],
        it,
        interner,
        DeclId(UInt32(item_idx)),
        owner,
        it.parent_idx >= 0 and it.kind == ItemKind.FUNC,
    )
    if sres.is_known():
        var sig_copy = sres.value.value().copy()
        var rendered = print_decl_signature(sig_copy)
        if rendered.byte_length() > 0:
            return (rendered^, Optional(sig_copy^))
        return (
            _node_header_summary(tree.arena[], it.node_handle),
            Optional(sig_copy^),
        )
    return (_node_header_summary(tree.arena[], it.node_handle), None)


def _print_cst_item_signature(
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    item_idx: Int,
) -> String:
    return _print_cst_item_signature_with_sig(
        tree, item_tree, interner, item_idx
    )[0]


def _item_selection_range_with_offset(
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    item_idx: Int,
    start_byte: UInt32,
) -> Tuple[LspRange, LspRange]:
    """Return `(full_decl_range, name_selection_range)` for `item_tree.items[item_idx]`.
    """
    ref it = item_tree.items[item_idx]
    var name = interner.resolve(it.name)
    var end_byte = start_byte + tree.arena[].child_text_len(it.node_handle)
    var full_r = line_index.utf16_range(src, start_byte, end_byte)
    var sel_start = start_byte + it.anchor_rel_offset
    var sel_end = sel_start + UInt32(name.byte_length())
    if sel_end > end_byte:
        sel_end = end_byte
    var sel_r = line_index.utf16_range(src, sel_start, sel_end)
    return (full_r, sel_r)


def _item_selection_range(
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    item_idx: Int,
) -> Tuple[LspRange, LspRange]:
    var start_byte = find_item_byte_offset(tree, item_tree, item_idx)
    return _item_selection_range_with_offset(
        tree, item_tree, interner, src, line_index, item_idx, start_byte
    )


# ---------------------------------------------------------------------------
# `documentSymbol` (`DocumentSymbolTree` from `ItemTree` + CST)
# ---------------------------------------------------------------------------


def _add_doc_symbol_recursive(
    tree: GreenTree,
    item_tree: ItemTree,
    item_offsets: List[UInt32],
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    item_idx: Int,
    parent_sym_idx: Int,
    mut out: DocumentSymbolTree,
):
    ref it = item_tree.items[item_idx]
    if it.kind == ItemKind.IMPORT:
        return
    var name = interner.resolve(it.name)
    if name.byte_length() == 0:
        name = String("<anonymous>")
    var detail = _print_cst_item_signature(tree, item_tree, interner, item_idx)
    var kind = _item_kind_to_lsp_sym_kind(it.kind, parent_sym_idx >= 0)
    var spans = _item_selection_range_with_offset(
        tree,
        item_tree,
        interner,
        src,
        line_index,
        item_idx,
        item_offsets[item_idx],
    )
    var sym_idx = out.add_symbol(
        name, kind, spans[0], spans[1], detail, False, parent_sym_idx
    )
    var kids = item_tree.children_of(item_idx)
    for k in range(len(kids)):
        _add_doc_symbol_recursive(
            tree,
            item_tree,
            item_offsets,
            interner,
            src,
            line_index,
            kids[k],
            sym_idx,
            out,
        )


def compute_document_symbols(
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
) -> DocumentSymbolTree:
    """Compute hierarchical LSP `DocumentSymbolTree` from `ItemTree` and CST."""
    var out = DocumentSymbolTree()
    var item_offsets = compute_item_byte_offsets(tree, item_tree)
    var tops = item_tree.top_level_indices()
    for i in range(len(tops)):
        _add_doc_symbol_recursive(
            tree,
            item_tree,
            item_offsets,
            interner,
            src,
            line_index,
            tops[i],
            -1,
            out,
        )
    return out^


# ---------------------------------------------------------------------------
# `workspace/symbol` (substring match across workspace + `FrozenBaseImage`)
# ---------------------------------------------------------------------------


def collect_file_workspace_symbols(
    uri: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
) -> List[LspWorkspaceSymbol]:
    var out = List[LspWorkspaceSymbol]()
    var item_offsets = compute_item_byte_offsets(tree, item_tree)
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if it.kind == ItemKind.IMPORT:
            continue
        var name = interner.resolve(it.name)
        if name.byte_length() == 0:
            continue
        var spans = _item_selection_range_with_offset(
            tree, item_tree, interner, src, line_index, i, item_offsets[i]
        )
        var container = String("")
        if it.parent_idx >= 0:
            container = interner.resolve(
                item_tree.items[Int(it.parent_idx)].name
            )
        out.append(
            LspWorkspaceSymbol(
                name,
                _item_kind_to_lsp_sym_kind(it.kind, it.parent_idx >= 0),
                LspLocation(uri, spans[1]),
                container,
            )
        )
    return out^


def compute_workspace_symbols(
    query: String,
    workspace_entries: List[LspWorkspaceSymbol],
    base_image: Optional[FrozenBaseImage] = None,
    limit: Int = DEFAULT_WORKSPACE_SYMBOL_LIMIT,
) -> List[LspWorkspaceSymbol]:
    """Case-insensitive substring match across indexed workspace files and `FrozenBaseImage`.
    """
    var out = List[LspWorkspaceSymbol]()
    var cap = limit if limit > 0 else DEFAULT_WORKSPACE_SYMBOL_LIMIT

    for i in range(len(workspace_entries)):
        if len(out) >= cap:
            return out^
        ref e = workspace_entries[i]
        if _contains_case_insensitive(e.name, query):
            out.append(e.copy())

    if case .some(img) = base_image:
        var decls = img.decls()
        for i in range(len(decls)):
            if len(out) >= cap:
                return out^
            var rec = decls[i]
            if (
                rec.kind == CoreDeclKind.MODULE.code
                or rec.kind == CoreDeclKind.PACKAGE.code
            ):
                continue
            var name = String(img.get_str(rec.name_sym))
            if name.byte_length() == 0 or name.startswith("_"):
                continue
            if not _contains_case_insensitive(name, query):
                continue
            var mod_qname = _base_decl_module_qname(img, rec)
            var vuri = make_mojoc_virtual_uri(mod_qname, name)
            out.append(
                LspWorkspaceSymbol(
                    name,
                    _core_decl_kind_to_lsp_sym_kind(rec.kind),
                    LspLocation(vuri, _zero_range()),
                    mod_qname,
                )
            )
    return out^


# ---------------------------------------------------------------------------
# `foldingRange` (indented blocks, multiline strings, comment runs, imports)
# ---------------------------------------------------------------------------


def _block_last_nonblank_line(
    arena: GreenArena,
    blk: GreenHandle,
    start_byte: UInt32,
    line_index: FileLineIndex,
    src: String,
) -> UInt32:
    var end_byte = start_byte + arena.child_text_len(blk)
    var line = line_index.utf16_pos(src, end_byte).line
    var s_line = line_index.utf16_pos(src, start_byte).line
    while line > s_line:
        var text = _trim_ascii_ws(line_index.line_text(src, Int(line) + 1))
        if text.byte_length() > 0:
            return line
        line -= 1
    return line


def _collect_folding_ranges(
    arena: GreenArena,
    node: GreenHandle,
    start_byte: UInt32,
    line_index: FileLineIndex,
    src: String,
    mut out: List[LspFoldingRange],
):
    if node.is_token():
        var td = arena.token_data(node)
        var k = SyntaxKind(td.kind)
        if k.is_string_literal() and td.nl_count > 0:
            var sline = line_index.utf16_pos(src, start_byte).line
            var eline = line_index.utf16_pos(src, start_byte + td.text_len).line
            if eline > sline:
                out.append(
                    LspFoldingRange(sline, eline, None, None, String("region"))
                )
        return

    var nd = arena.node_data(node)
    var nk = SyntaxKind(nd.kind)
    var cl = Int(nd.children_len)

    if nk != SyntaxKind.MODULE and nk != SyntaxKind.BLOCK:
        var hdr_line: Optional[UInt32] = None
        var child_off = start_byte
        for i in range(cl):
            var ch = arena.node_child_at(node, i)
            var ck = arena.child_kind(ch)
            if ck == SyntaxKind.HEADER and not hdr_line:
                hdr_line = Optional(line_index.utf16_pos(src, child_off).line)
            elif ck == SyntaxKind.BLOCK:
                var sline = (
                    hdr_line.value() if hdr_line else line_index.utf16_pos(
                        src, start_byte
                    ).line
                )
                var eline = _block_last_nonblank_line(
                    arena, ch, child_off, line_index, src
                )
                if eline > sline:
                    out.append(
                        LspFoldingRange(
                            sline, eline, None, None, String("region")
                        )
                    )
            child_off += arena.child_text_len(ch)

    var off = start_byte
    var import_start: Optional[UInt32] = None
    var import_end: UInt32 = 0
    var comment_start: Optional[UInt32] = None
    var comment_end: UInt32 = 0

    for i in range(cl):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        var tlen = arena.child_text_len(ch)
        var ch_start = line_index.utf16_pos(src, off).line
        var ch_end = line_index.utf16_pos(src, off + tlen).line

        if ck == SyntaxKind.IMPORT_STMT:
            var ie = ch_start
            if ch_end > ch_start and tlen > 0:
                var trimmed_end = line_index.utf16_pos(
                    src, off + tlen - UInt32(1)
                ).line
                if trimmed_end >= ch_start:
                    ie = trimmed_end
            if case .some(ist) = import_start:
                if ch_start <= import_end + UInt32(1):
                    import_end = ie if ie > import_end else import_end
                else:
                    if import_end > ist:
                        out.append(
                            LspFoldingRange(
                                ist, import_end, None, None, String("imports")
                            )
                        )
                    import_start = Optional(ch_start)
                    import_end = ie
            else:
                import_start = Optional(ch_start)
                import_end = ie
        elif ck != SyntaxKind.TOK_WS and ck != SyntaxKind.TOK_NEWLINE:
            if case .some(ist) = import_start:
                if import_end > ist:
                    out.append(
                        LspFoldingRange(
                            ist, import_end, None, None, String("imports")
                        )
                    )
                import_start = None

        if ck == SyntaxKind.TOK_COMMENT:
            if case .some(cst) = comment_start:
                if ch_start <= comment_end + UInt32(1):
                    comment_end = ch_start
                else:
                    if comment_end > cst:
                        out.append(
                            LspFoldingRange(
                                cst, comment_end, None, None, String("comment")
                            )
                        )
                    comment_start = Optional(ch_start)
                    comment_end = ch_start
            else:
                comment_start = Optional(ch_start)
                comment_end = ch_start
        elif ck != SyntaxKind.TOK_WS and ck != SyntaxKind.TOK_NEWLINE:
            if case .some(cst) = comment_start:
                if comment_end > cst:
                    out.append(
                        LspFoldingRange(
                            cst, comment_end, None, None, String("comment")
                        )
                    )
                comment_start = None

        _collect_folding_ranges(arena, ch, off, line_index, src, out)
        off += tlen

    if case .some(ist) = import_start:
        if import_end > ist:
            out.append(
                LspFoldingRange(ist, import_end, None, None, String("imports"))
            )
    if case .some(cst) = comment_start:
        if comment_end > cst:
            out.append(
                LspFoldingRange(cst, comment_end, None, None, String("comment"))
            )


def compute_folding_ranges(
    tree: GreenTree, src: String, line_index: FileLineIndex
) -> List[LspFoldingRange]:
    """Compute LSP `FoldingRange[]` for blocks, multiline strings, comments, and imports.
    """
    var raw = List[LspFoldingRange]()
    _collect_folding_ranges(
        tree.arena[], tree.root, UInt32(0), line_index, src, raw
    )
    var out = List[LspFoldingRange](capacity=len(raw))
    for i in range(len(raw)):
        var dup = False
        for j in range(len(out)):
            if (
                out[j].start_line == raw[i].start_line
                and out[j].end_line == raw[i].end_line
                and out[j].kind == raw[i].kind
            ):
                dup = True
                break
        if not dup:
            out.append(raw[i].copy())
    return out^


# ---------------------------------------------------------------------------
# `selectionRange` (parent CST node chain, innermost -> outermost)
# ---------------------------------------------------------------------------


def _collect_selection_chain(
    arena: GreenArena,
    node: GreenHandle,
    start_byte: UInt32,
    target_byte: UInt32,
    mut chain: List[Tuple[UInt32, UInt32]],
):
    var tlen = arena.child_text_len(node)
    var end_byte = start_byte + tlen
    if target_byte < start_byte or target_byte > end_byte:
        return
    if tlen > 0:
        chain.append((start_byte, end_byte))
    if not node.is_node():
        return
    var nd = arena.node_data(node)
    var cl = Int(nd.children_len)
    var off = start_byte
    for i in range(cl):
        var ch = arena.node_child_at(node, i)
        var ctlen = arena.child_text_len(ch)
        var cend = off + ctlen
        if target_byte >= off and target_byte < cend:
            _collect_selection_chain(arena, ch, off, target_byte, chain)
            return
        if target_byte == cend and i + 1 == cl:
            _collect_selection_chain(arena, ch, off, target_byte, chain)
            return
        off = cend


def compute_selection_ranges(
    tree: GreenTree,
    src: String,
    line_index: FileLineIndex,
    positions: List[LspPosition],
) -> List[List[LspRange]]:
    """Compute nested ancestor CST `LspRange` chains (innermost -> outermost) per cursor.
    """
    var out = List[List[LspRange]](capacity=len(positions))
    for i in range(len(positions)):
        var target_byte = line_index.byte_offset_from_utf16(src, positions[i])
        var top_down = List[Tuple[UInt32, UInt32]]()
        _collect_selection_chain(
            tree.arena[], tree.root, UInt32(0), target_byte, top_down
        )
        var chain = List[LspRange]()
        var idx = len(top_down) - 1
        while idx >= 0:
            var span = top_down[idx]
            var r = line_index.utf16_range(src, span[0], span[1])
            if len(chain) == 0 or chain[len(chain) - 1] != r:
                chain.append(r)
            idx -= 1
        if len(chain) == 0:
            chain.append(_zero_range())
        out.append(chain^)
    return out^


# ---------------------------------------------------------------------------
# `semanticTokens` (`full`, `full/delta` with bounded cache, and `range`)
# ---------------------------------------------------------------------------


@fieldwise_init
struct _RawSemToken(Copyable, Movable):
    var line: UInt32
    var start_char: UInt32
    var length: UInt32
    var token_type: UInt32
    var token_modifiers: UInt32


def _emit_token_spans(
    src: String,
    line_index: FileLineIndex,
    start_byte: UInt32,
    end_byte: UInt32,
    tok_type: UInt32,
    tok_mods: UInt32,
    mut out: List[_RawSemToken],
):
    if end_byte <= start_byte:
        return
    var s_pos = line_index.utf16_pos(src, start_byte)
    var e_pos = line_index.utf16_pos(src, end_byte)
    if s_pos.line == e_pos.line:
        var length = e_pos.col - s_pos.col if e_pos.col > s_pos.col else UInt32(
            0
        )
        if length > 0:
            out.append(
                _RawSemToken(s_pos.line, s_pos.col, length, tok_type, tok_mods)
            )
        return
    var line = Int(s_pos.line)
    var last = Int(e_pos.line)
    while line <= last:
        var ltxt = line_index.line_text(src, line + 1)
        var llen = UInt32(ltxt.byte_length())
        var sc: UInt32 = s_pos.col if line == Int(s_pos.line) else UInt32(0)
        var ec: UInt32 = e_pos.col if line == last else llen
        if ec > sc:
            out.append(
                _RawSemToken(UInt32(line), sc, ec - sc, tok_type, tok_mods)
            )
        line += 1


def _collect_semantic_tokens(
    arena: GreenArena,
    node: GreenHandle,
    start_byte: UInt32,
    parent_kind: SyntaxKind,
    prev_sig_kind: SyntaxKind,
    in_type_decl: Bool,
    in_decorator: Bool,
    in_param_list: Bool,
    is_async_decl: Bool,
    src: String,
    line_index: FileLineIndex,
    mut out: List[_RawSemToken],
    has_range: Bool = False,
    range_start_b: UInt32 = UInt32(0),
    range_end_b: UInt32 = UInt32(0),
):
    if node.is_token():
        var td = arena.token_data(node)
        var k = SyntaxKind(td.kind)
        if (
            k == SyntaxKind.TOK_EOF
            or k == SyntaxKind.TOK_WS
            or k == SyntaxKind.TOK_NEWLINE
            or k == SyntaxKind.TOK_CONTINUATION
            or k == SyntaxKind.TOK_INDENT
            or k == SyntaxKind.TOK_DEDENT
            or k == SyntaxKind.TOK_SKIPPED_BODY
            or k == SyntaxKind.MISSING
            or k == SyntaxKind.ERROR
        ):
            return
        var end_byte = start_byte + td.text_len
        if has_range and (
            end_byte <= range_start_b or start_byte >= range_end_b
        ):
            return
        var tok_type: Optional[UInt32] = None
        var tok_mods: UInt32 = 0

        if k == SyntaxKind.TOK_COMMENT:
            tok_type = Optional(SEM_TOK_COMMENT)
        elif k.is_string_literal():
            tok_type = Optional(SEM_TOK_STRING)
        elif k == SyntaxKind.TOK_INT or k == SyntaxKind.TOK_FLOAT:
            tok_type = Optional(SEM_TOK_NUMBER)
        elif k == SyntaxKind.AT and in_decorator:
            tok_type = Optional(SEM_TOK_DECORATOR)
        elif k.is_keyword():
            tok_type = Optional(SEM_TOK_KEYWORD)
        elif k.is_ident_like():
            if in_decorator:
                tok_type = Optional(SEM_TOK_DECORATOR)
            elif (
                prev_sig_kind == SyntaxKind.KW_DEF
                or prev_sig_kind == SyntaxKind.KW_FN
            ):
                tok_type = Optional(
                    SEM_TOK_METHOD if in_type_decl else SEM_TOK_FUNCTION
                )
                tok_mods = SEM_MOD_DECLARATION | SEM_MOD_DEFINITION
                if is_async_decl:
                    tok_mods |= SEM_MOD_ASYNC
            elif (
                prev_sig_kind == SyntaxKind.KW_STRUCT
                or prev_sig_kind == SyntaxKind.KW_CLASS
            ):
                tok_type = Optional(SEM_TOK_STRUCT)
                tok_mods = SEM_MOD_DECLARATION | SEM_MOD_DEFINITION
            elif prev_sig_kind == SyntaxKind.KW_ENUM:
                tok_type = Optional(SEM_TOK_ENUM)
                tok_mods = SEM_MOD_DECLARATION | SEM_MOD_DEFINITION
            elif (
                prev_sig_kind == SyntaxKind.KW_TRAIT
                or prev_sig_kind == SyntaxKind.KW_ALIAS
            ):
                tok_type = Optional(SEM_TOK_TYPE)
                tok_mods = SEM_MOD_DECLARATION
                if prev_sig_kind == SyntaxKind.KW_ALIAS:
                    tok_mods |= SEM_MOD_READONLY
            elif prev_sig_kind == SyntaxKind.KW_COMPTIME:
                tok_type = Optional(SEM_TOK_VARIABLE)
                tok_mods = SEM_MOD_DECLARATION | SEM_MOD_READONLY
            elif prev_sig_kind == SyntaxKind.KW_VAR:
                tok_type = Optional(
                    SEM_TOK_PROPERTY if in_type_decl else SEM_TOK_VARIABLE
                )
                tok_mods = SEM_MOD_DECLARATION
            elif prev_sig_kind == SyntaxKind.KW_CASE:
                tok_type = Optional(SEM_TOK_ENUM_MEMBER)
                tok_mods = SEM_MOD_DECLARATION
            elif (
                prev_sig_kind == SyntaxKind.KW_IMPORT
                or prev_sig_kind == SyntaxKind.KW_FROM
            ):
                tok_type = Optional(SEM_TOK_NAMESPACE)
            elif in_param_list:
                tok_type = Optional(SEM_TOK_PARAMETER)
            elif parent_kind == SyntaxKind.CALL_EXPR:
                tok_type = Optional(SEM_TOK_FUNCTION)
            else:
                var txt = arena.token_text(node)
                var tbs = txt.as_bytes()
                if (
                    len(tbs) > 0
                    and tbs[0] >= UInt8(ord("A"))
                    and tbs[0] <= UInt8(ord("Z"))
                ):
                    tok_type = Optional(SEM_TOK_TYPE)
                else:
                    tok_type = Optional(SEM_TOK_VARIABLE)
        elif k.is_punct() and (
            k != SyntaxKind.L_PAREN
            and k != SyntaxKind.R_PAREN
            and k != SyntaxKind.L_BRACKET
            and k != SyntaxKind.R_BRACKET
            and k != SyntaxKind.L_BRACE
            and k != SyntaxKind.R_BRACE
            and k != SyntaxKind.COMMA
            and k != SyntaxKind.COLON
            and k != SyntaxKind.SEMI
            and k != SyntaxKind.DOT
        ):
            tok_type = Optional(SEM_TOK_OPERATOR)

        if case .some(tt) = tok_type:
            _emit_token_spans(
                src, line_index, start_byte, end_byte, tt, tok_mods, out
            )
        return

    var nd = arena.node_data(node)
    var nk = SyntaxKind(nd.kind)
    var cl = Int(nd.children_len)
    var next_in_type = in_type_decl or nk.is_type_decl_node()
    var next_in_dec = in_decorator or nk == SyntaxKind.DECORATOR
    var next_in_param = in_param_list or nk == SyntaxKind.PARAM_LIST
    var off = start_byte
    var last_sig = SyntaxKind.TOK_EOF
    var saw_async = is_async_decl
    for i in range(cl):
        var ch = arena.node_child_at(node, i)
        var ch_len = arena.child_text_len(ch)
        var ch_end = off + ch_len
        var ck = arena.child_kind(ch)
        if not has_range or (ch_end > range_start_b and off < range_end_b):
            _collect_semantic_tokens(
                arena,
                ch,
                off,
                nk,
                last_sig,
                next_in_type,
                next_in_dec,
                next_in_param,
                saw_async,
                src,
                line_index,
                out,
                has_range,
                range_start_b,
                range_end_b,
            )
        if not ck.is_trivia():
            if ck == SyntaxKind.KW_ASYNC:
                saw_async = True
            last_sig = ck
        off = ch_end


def _encode_raw_semantic_tokens(raw: List[_RawSemToken]) -> List[UInt32]:
    var data = List[UInt32](capacity=len(raw) * 5)
    var prev_line: UInt32 = 0
    var prev_char: UInt32 = 0
    for i in range(len(raw)):
        ref t = raw[i]
        var dline = t.line - prev_line if t.line >= prev_line else UInt32(0)
        var dchar = (
            t.start_char - prev_char if dline == 0
            and t.start_char >= prev_char else t.start_char
        )
        data.append(dline)
        data.append(dchar)
        data.append(t.length)
        data.append(t.token_type)
        data.append(t.token_modifiers)
        prev_line = t.line
        prev_char = t.start_char
    return data^


def _token_intersects_range(
    line: UInt32, col: UInt32, length: UInt32, r: LspRange
) -> Bool:
    if line < r.start.line or line > r.end.line:
        return False
    if line == r.start.line and (col + length) <= r.start.col:
        return False
    if line == r.end.line and col >= r.end.col:
        return False
    return True


def _compute_semantic_data(
    tree: GreenTree,
    src: String,
    line_index: FileLineIndex,
    filter_range: Optional[LspRange] = None,
) -> List[UInt32]:
    var raw = List[_RawSemToken]()
    if case .some(r) = filter_range:
        if r.end.line < r.start.line or (
            r.end.line == r.start.line and r.end.col <= r.start.col
        ):
            return List[UInt32]()
        var start_b = line_index.byte_offset_from_utf16(src, r.start)
        var end_b = line_index.byte_offset_from_utf16(src, r.end)
        if end_b <= start_b:
            return List[UInt32]()
        _collect_semantic_tokens(
            tree.arena[],
            tree.root,
            UInt32(0),
            SyntaxKind.MODULE,
            SyntaxKind.TOK_EOF,
            False,
            False,
            False,
            False,
            src,
            line_index,
            raw,
            True,
            start_b,
            end_b,
        )
        var filtered = List[_RawSemToken]()
        for i in range(len(raw)):
            ref t = raw[i]
            if _token_intersects_range(t.line, t.start_char, t.length, r):
                filtered.append(t.copy())
        return _encode_raw_semantic_tokens(filtered)
    _collect_semantic_tokens(
        tree.arena[],
        tree.root,
        UInt32(0),
        SyntaxKind.MODULE,
        SyntaxKind.TOK_EOF,
        False,
        False,
        False,
        False,
        src,
        line_index,
        raw,
    )
    return _encode_raw_semantic_tokens(raw)


struct _SemTokenRev(Copyable, Movable):
    var result_id: String
    var data: List[UInt32]

    def __init__(out self, result_id: String, var data: List[UInt32]):
        self.result_id = result_id
        self.data = data^

    def __init__(out self, *, copy: Self):
        self.result_id = copy.result_id
        self.data = copy.data.copy()


struct _SemTokenHistory(Copyable, Movable):
    var revs: List[_SemTokenRev]

    def __init__(out self):
        self.revs = List[_SemTokenRev]()

    def __init__(out self, *, copy: Self):
        self.revs = copy.revs.copy()


@inline(.never)
def _log_syntax_warn(op: StaticString, detail: String):
    print(
        "[mo-lsp] level=warn method=syntax_features.",
        op,
        " id=- detail=",
        detail,
        sep="",
        file=stderr,
        flush=True,
    )


struct SemanticTokensCache(Copyable, Movable):
    """Bounded per-URI cache supporting `full`, `full/delta`, and `range`."""

    var _by_uri: Dict[String, _SemTokenHistory]
    var _uri_order: List[String]
    var _max_uris: Int
    var _max_revs: Int
    var _next_id: UInt64

    def __init__(
        out self,
        max_uris: Int = DEFAULT_SEM_TOKEN_CACHE_URIS,
        max_revs: Int = DEFAULT_SEM_TOKEN_CACHE_REVS,
    ):
        self._by_uri = Dict[String, _SemTokenHistory]()
        self._uri_order = List[String]()
        self._max_uris = max_uris if max_uris > 0 else 1
        self._max_revs = max_revs if max_revs > 0 else 1
        self._next_id = UInt64(1)

    def _evict_uri_if_full(mut self):
        while (
            len(self._uri_order) >= self._max_uris and len(self._uri_order) > 0
        ):
            var oldest = self._uri_order[0]
            var n = len(self._uri_order)
            for i in range(1, n):
                self._uri_order[i - 1] = self._uri_order[i]
            _ = self._uri_order.pop()
            if oldest in self._by_uri:
                try:
                    _ = self._by_uri.pop(oldest)
                except err:
                    _log_syntax_warn(
                        "SemanticTokensCache._evict_uri_if_full",
                        String("pop failed for ", oldest, ": ", err),
                    )

    def _record(mut self, uri: String, rid: String, data: List[UInt32]):
        if uri not in self._by_uri:
            self._evict_uri_if_full()
            self._by_uri[uri] = _SemTokenHistory()
            self._uri_order.append(uri)
        try:
            var hist = self._by_uri[uri].copy()
            while len(hist.revs) >= self._max_revs and len(hist.revs) > 0:
                var rn = len(hist.revs)
                for i in range(1, rn):
                    hist.revs[i - 1] = hist.revs[i].copy()
                _ = hist.revs.pop()
            hist.revs.append(_SemTokenRev(rid, data.copy()))
            self._by_uri[uri] = hist^
        except err:
            _log_syntax_warn(
                "SemanticTokensCache._record",
                String("record failed for ", uri, ": ", err),
            )

    def compute_full(
        mut self,
        uri: String,
        tree: GreenTree,
        src: String,
        line_index: FileLineIndex,
    ) -> SemanticTokens:
        var data = _compute_semantic_data(tree, src, line_index, None)
        var rid = String("tok-", self._next_id)
        self._next_id += UInt64(1)
        self._record(uri, rid, data)
        return SemanticTokens(Optional(rid^), data^)

    def compute_delta(
        mut self,
        uri: String,
        previous_result_id: String,
        tree: GreenTree,
        src: String,
        line_index: FileLineIndex,
    ) -> Tuple[Bool, SemanticTokensDelta, SemanticTokens]:
        """Return `(is_delta, delta, full_fallback)`."""
        var data = _compute_semantic_data(tree, src, line_index, None)
        var rid = String("tok-", self._next_id)
        self._next_id += UInt64(1)

        var prev_data: Optional[List[UInt32]] = None
        if case .some(hist) = self._by_uri.find(uri):
            for i in range(len(hist.revs)):
                if hist.revs[i].result_id == previous_result_id:
                    prev_data = Optional(hist.revs[i].data.copy())
                    break

        self._record(uri, rid, data)
        if case .some(old) = prev_data:
            var delta = compute_semantic_tokens_delta(old, data, rid)
            return (True, delta^, SemanticTokens(None, List[UInt32]()))
        return (
            False,
            SemanticTokensDelta(None, List[SemanticTokensEdit]()),
            SemanticTokens(Optional(rid^), data^),
        )

    def compute_range(
        self,
        tree: GreenTree,
        src: String,
        line_index: FileLineIndex,
        range: LspRange,
    ) -> SemanticTokens:
        var data = _compute_semantic_data(
            tree, src, line_index, Optional(range)
        )
        return SemanticTokens(None, data^)

    def remove_uri(mut self, uri: String):
        if uri not in self._by_uri:
            return
        try:
            _ = self._by_uri.pop(uri)
        except err:
            _log_syntax_warn(
                "SemanticTokensCache.remove_uri",
                String("pop failed for ", uri, ": ", err),
            )
        var next_order = List[String](capacity=len(self._uri_order))
        for i in range(len(self._uri_order)):
            if self._uri_order[i] != uri:
                next_order.append(self._uri_order[i])
        self._uri_order = next_order^


# ---------------------------------------------------------------------------
# Push + Pull Diagnostics (`resultId` content-hashed `unchanged` reports)
# ---------------------------------------------------------------------------


def collect_syntax_diagnostics(
    file_path: String, tree: GreenTree, src: String, line_index: FileLineIndex
) -> List[LspDiagnostic]:
    ref sdiags = tree.diagnostics[]
    var out = List[LspDiagnostic](capacity=len(sdiags))
    for i in range(len(sdiags)):
        ref sd = sdiags[i]
        var r = line_index.utf16_range(src, sd.start_byte, sd.end_byte)
        out.append(
            LspDiagnostic(file_path, r, Severity.ERROR, sd.code, sd.message)
        )
    return out^


def compute_diagnostics_digest(
    content_hash: UInt64, items: List[LspDiagnostic]
) -> UInt64:
    var h = FNV1A_64_OFFSET_BASIS
    h = fnv1a_64_u64(h, content_hash)
    h = fnv1a_64_u32(h, UInt32(len(items)))
    for i in range(len(items)):
        ref d = items[i]
        h = fnv1a_64_u32(h, d.range.start.line)
        h = fnv1a_64_u32(h, d.range.start.col)
        h = fnv1a_64_u32(h, d.range.end.line)
        h = fnv1a_64_u32(h, d.range.end.col)
        h = fnv1a_64_u32(h, UInt32(d.severity.code))
        h = fnv1a_64_extend(h, d.code.as_bytes())
        h = fnv1a_64_extend(h, d.message.as_bytes())
    return h


def build_diagnostics_result(
    file_path: String, src: String, items: List[LspDiagnostic]
) -> LspDiagnosticsResult:
    """Build `LspDiagnosticsResult` with deterministic content-hashed `resultId`.
    """
    var digest = compute_diagnostics_digest(fnv1a_64_str(src), items)
    var rid = format_hex_u64(digest)
    return LspDiagnosticsResult(file_path, items, digest, rid, False)


def build_workspace_diag_entry(
    uri: String,
    version: Optional[Int64],
    res: LspDiagnosticsResult,
    previous_result_id: String = "",
) -> WorkspaceDocumentDiagnosticReport:
    if (
        previous_result_id.byte_length() > 0
        and previous_result_id == res.result_id
    ):
        return WorkspaceDocumentDiagnosticReport(
            uri, version, res.result_id, True, List[LspDiagnostic]()
        )
    return WorkspaceDocumentDiagnosticReport(
        uri, version, res.result_id, False, res.diagnostics.copy()
    )


# ---------------------------------------------------------------------------
# L1 `hover` & `goto_definition` via `mo_v4.resolve` + `mo_v4.sig`
# ---------------------------------------------------------------------------


def _strip_generic_type_args(raw: String) -> String:
    var s = _trim_ascii_ws(raw)
    if case .some(b) = s.find("["):
        return _trim_ascii_ws(String(s[byte=0:b]))
    return s^


def _unwrap_snap_alias(
    raw_name: String, sem_snapshot: LspSemanticSnapshot
) -> String:
    var base = _strip_generic_type_args(raw_name)
    if sem_snapshot.valid:
        return _strip_generic_type_args(sem_snapshot.unwrap_alias(base))
    return base^


def _is_ident_start_byte(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or b == UInt8(ord("_"))
    )


@always_inline
def _sf_bytes_startswith(
    bs: Span[UInt8, _], start: Int, end: Int, lit: StaticString
) -> Bool:
    var lbs = lit.as_bytes()
    var ln = len(lbs)
    if start + ln > end:
        return False
    for i in range(ln):
        if bs[start + i] != lbs[i]:
            return False
    return True


def _find_enclosing_fn_and_type(
    src: String, byte_off: Int
) -> Tuple[Int, Int, String]:
    """Return `(fn_header_start, fn_header_end, enclosing_type_name)` for `byte_off`.
    """
    var bs = src.as_bytes()
    var n = len(bs)
    var pos = min(max(byte_off, 0), n)
    var scan_end = pos
    var fn_start = -1
    var fn_indent = 0
    var fn_end = pos
    var encl_type = String("")
    var first_line = True
    while scan_end > 0 or first_line:
        first_line = False
        var ls = scan_end
        if ls > 0 and ls <= n:
            if ls == n and bs[ls - 1] == UInt8(ord("\n")):
                ls -= 1
            while ls > 0 and bs[ls - 1] != UInt8(ord("\n")):
                ls -= 1
        var le = ls
        while le < n and bs[le] != UInt8(ord("\n")):
            le += 1
        var next_end = ls - 1 if ls > 0 else 0
        var has_more = ls > 0
        var ind = 0
        var p = ls
        var skip_ind = False
        while p < le:
            var b = bs[p]
            if b == UInt8(ord(" ")):
                ind += 1
            elif b == UInt8(ord("\t")):
                ind += 4
            else:
                break
            if fn_start >= 0 and ind >= fn_indent:
                skip_ind = True
                break
            p += 1
        if skip_ind or p == le or bs[p] == UInt8(ord("#")):
            if not has_more:
                break
            scan_end = next_end
            continue
        if fn_start < 0:
            var b0 = bs[p]
            if (
                (
                    b0 == UInt8(ord("d"))
                    and _sf_bytes_startswith(bs, p, le, "def ")
                )
                or (
                    b0 == UInt8(ord("f"))
                    and _sf_bytes_startswith(bs, p, le, "fn ")
                )
                or (
                    b0 == UInt8(ord("a"))
                    and (
                        _sf_bytes_startswith(bs, p, le, "async def ")
                        or _sf_bytes_startswith(bs, p, le, "async fn ")
                    )
                )
            ):
                fn_start = ls
                fn_indent = ind
                # Scan header end (`):` or `) -> ...:`)
                var hp = p
                var pd = 0
                while hp < n:
                    var ch = bs[hp]
                    if ch == UInt8(ord("(")):
                        pd += 1
                    elif ch == UInt8(ord(")")) and pd > 0:
                        pd -= 1
                    elif ch == UInt8(ord(":")) and pd == 0:
                        fn_end = hp + 1
                        break
                    hp += 1
                if fn_indent == 0:
                    break
        elif ind < fn_indent:
            var b0 = bs[p]
            var kw_len = 0
            if b0 == UInt8(ord("s")) and _sf_bytes_startswith(
                bs, p, le, "struct "
            ):
                kw_len = 7
            elif b0 == UInt8(ord("_")) and _sf_bytes_startswith(
                bs, p, le, "__extension "
            ):
                kw_len = 12
            elif b0 == UInt8(ord("t")) and _sf_bytes_startswith(
                bs, p, le, "trait "
            ):
                kw_len = 6
            elif b0 == UInt8(ord("e")) and _sf_bytes_startswith(
                bs, p, le, "enum "
            ):
                kw_len = 5
            if kw_len > 0:
                var rp = p + kw_len
                while rp < le and (
                    bs[rp] == UInt8(ord(" ")) or bs[rp] == UInt8(ord("\t"))
                ):
                    rp += 1
                var re = rp
                while re < le and _is_ident_char(bs[re]):
                    re += 1
                if re > rp:
                    encl_type = String(src[byte=rp:re])
            if encl_type.byte_length() > 0 or ind == 0:
                break
        if not has_more:
            break
        scan_end = next_end
    return (fn_start, fn_end, encl_type^)


def _parse_qualified_member_rhs(rhs_raw: String) -> Tuple[String, String]:
    """Match `Head.Member` or `Head.Member(...)`, returning `(Head, Member)`."""
    var rhs = _trim_ascii_ws(rhs_raw)
    var n = rhs.byte_length()
    if n == 0:
        return (String(""), String(""))
    var bs = rhs.as_bytes()
    var he = 0
    while he < n and _is_ident_char(bs[he]):
        he += 1
    if he == 0 or he >= n or bs[he] != UInt8(ord(".")):
        return (String(""), String(""))
    var ms = he + 1
    var me = ms
    while me < n and _is_ident_char(bs[me]):
        me += 1
    if me == ms:
        return (String(""), String(""))
    var after = me
    while after < n and (
        bs[after] == UInt8(ord(" ")) or bs[after] == UInt8(ord("\t"))
    ):
        after += 1
    if after == n or bs[after] == UInt8(ord("(")):
        return (String(rhs[byte=0:he]), String(rhs[byte=ms:me]))
    if bs[after] == UInt8(ord("#")):
        return (String(rhs[byte=0:he]), String(rhs[byte=ms:me]))
    return (String(""), String(""))


def _infer_rhs_type_fast(
    rhs_raw: String,
    item_tree: ItemTree,
    interner: StringInterner,
    sem_snapshot: LspSemanticSnapshot,
) -> String:
    var rhs = _trim_ascii_ws(rhs_raw)
    var n = rhs.byte_length()
    if n == 0:
        return String("")
    var bs = rhs.as_bytes()
    if bs[0] == UInt8(ord('"')) or bs[0] == UInt8(ord("'")):
        return String("String")
    if rhs == "True" or rhs == "False":
        return String("Bool")
    if (bs[0] >= UInt8(ord("0")) and bs[0] <= UInt8(ord("9"))) or (
        bs[0] == UInt8(ord("-"))
        and n > 1
        and bs[1] >= UInt8(ord("0"))
        and bs[1] <= UInt8(ord("9"))
    ):
        for i in range(n):
            if bs[i] == UInt8(ord(".")):
                return String("Float64")
        return String("Int")
    var he = 0
    while he < n and _is_ident_char(bs[he]):
        he += 1
    if he == 0:
        return String("")
    var head = String(rhs[byte=0:he])
    var after = he
    while after < n and (
        bs[after] == UInt8(ord(" ")) or bs[after] == UInt8(ord("\t"))
    ):
        after += 1
    if after < n and bs[after] == UInt8(ord(".")):
        var qm = _parse_qualified_member_rhs(rhs)
        if qm[0].byte_length() > 0 and qm[1].byte_length() > 0:
            for ii in range(len(item_tree.items)):
                ref it = item_tree.items[ii]
                if it.parent_idx >= 0:
                    continue
                if interner.resolve(it.name) == qm[0] and (
                    it.kind == ItemKind.ENUM or it.kind == ItemKind.UNION
                ):
                    return qm[0].copy()
            if sem_snapshot.valid:
                if case .some(ms) = sem_snapshot.lookup_member(qm[0], qm[1]):
                    if (
                        not ms.is_method
                        and ms.type_name.byte_length() > 0
                        and ms.type_name != "None"
                    ):
                        return ms.type_name.copy()
        return String("")
    if after < n and (
        bs[after] == UInt8(ord("[")) or bs[after] == UInt8(ord("("))
    ):
        if sem_snapshot.valid:
            if case .some(fsigs) = sem_snapshot.local_fn_sigs.find(head):
                if len(fsigs) > 0 and fsigs[0].return_type.byte_length() > 0:
                    return fsigs[0].return_type.copy()
            if (
                head in sem_snapshot.local_init_sigs
                or head in sem_snapshot.local_struct_members
            ):
                return head^
            var un = sem_snapshot.unwrap_alias(head)
            if un != head and (
                un in sem_snapshot.local_init_sigs
                or un in sem_snapshot.local_struct_members
            ):
                return head^
        var h0 = head.as_bytes()[0]
        if h0 >= UInt8(ord("A")) and h0 <= UInt8(ord("Z")):
            return head^
    return String("")


def _extract_binding_rhs_on_line(src: String, decl_end_b: Int) -> String:
    var bs = src.as_bytes()
    var n = len(bs)
    if decl_end_b < 0 or decl_end_b >= n:
        return String("")
    var le = decl_end_b
    while le < n and bs[le] != UInt8(ord("\n")):
        le += 1
    var rest = _trim_ascii_ws(String(src[byte=decl_end_b:le]))
    if rest.startswith("=") and not rest.startswith("=="):
        return _trim_ascii_ws(String(rest[byte=1:]))
    return String("")


def _infer_qualified_rhs_type_via_rctx(
    rhs: String,
    mut rctx: ResolverContext,
    mname: String,
    base_image: Optional[FrozenBaseImage],
) -> String:
    var qm = _parse_qualified_member_rhs(rhs)
    if qm[0].byte_length() == 0 or qm[1].byte_length() == 0:
        return String("")
    var head = qm[0]
    var mem = qm[1]
    var rsyms = _resolve_symbol_list_for_cursor(rctx, mname, head, String(""))
    for si in range(len(rsyms)):
        ref sym = rsyms[si]
        if (
            sym.decl_kind == CoreDeclKind.ENUM.code
            or sym.decl_kind == CoreDeclKind.UNION.code
        ):
            return head.copy()
        if sym.decl_kind == CoreDeclKind.STRUCT.code and sym.decl_id.is_valid():
            var mres = lookup_member(rctx, sym.decl_id, mem)
            if mres.is_known():
                var mlist = mres.value.value().copy()
                for mi in range(len(mlist)):
                    if mlist[mi].decl_id.is_valid():
                        var sres = decl_signature(rctx, mlist[mi].decl_id)
                        if sres.is_known():
                            ref sig = sres.value.value()
                            if (
                                (
                                    sig.kind == CoreDeclKind.FIELD
                                    or sig.kind == CoreDeclKind.GLOBAL
                                )
                                and sig.return_type.byte_length() > 0
                                and sig.return_type != "None"
                            ):
                                return sig.return_type.copy()
    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(head)
        for mi in range(len(matches)):
            if case .some(rec) = img.decl_record(matches[mi].raw):
                if (
                    rec.kind == CoreDeclKind.ENUM.code
                    or rec.kind == CoreDeclKind.UNION.code
                ):
                    return head.copy()
    return String("")


def _scan_local_binding_at_cursor(
    src: String,
    byte_off: Int,
    target_name: String,
    item_tree: ItemTree,
    interner: StringInterner,
    sem_snapshot: LspSemanticSnapshot,
) -> Tuple[Bool, String, String, UInt32, UInt32]:
    """Return `(found, kind_label, type_name, decl_start_b, decl_end_b)` in enclosing fn.
    """
    var fn_info = _find_enclosing_fn_and_type(src, byte_off)
    var fn_start = fn_info[0]
    var fn_end = fn_info[1]
    var encl_type = fn_info[2]
    if fn_start < 0 or byte_off <= fn_end:
        return (False, String(""), String(""), UInt32(0), UInt32(0))
    var bs = src.as_bytes()
    var n = len(bs)

    var found = False
    var kind_label = String("variable")
    var type_name = String("")
    var decl_s: UInt32 = 0
    var decl_e: UInt32 = 0

    # 1. Scan parameter list between first `(` and matching `)` of header.
    var open_p = -1
    var close_p = -1
    var hp = fn_start
    var depth = 0
    while hp < min(fn_end, n):
        var ch = bs[hp]
        if ch == UInt8(ord("(")):
            if open_p < 0:
                open_p = hp
            depth += 1
        elif ch == UInt8(ord(")")):
            depth -= 1
            if depth == 0 and open_p >= 0:
                close_p = hp
                break
        hp += 1
    if open_p >= 0 and close_p > open_p:
        var seg_s = open_p + 1
        var pd = 0
        var bd = 0
        for i in range(open_p + 1, close_p + 1):
            var ch = bs[i] if i < close_p else UInt8(ord(","))
            if ch == UInt8(ord("(")):
                pd += 1
            elif ch == UInt8(ord(")")) and pd > 0:
                pd -= 1
            elif ch == UInt8(ord("[")):
                bd += 1
            elif ch == UInt8(ord("]")) and bd > 0:
                bd -= 1
            elif ch == UInt8(ord(",")) and pd == 0 and bd == 0:
                var ps = seg_s
                while ps < i and (
                    bs[ps] == UInt8(ord(" "))
                    or bs[ps] == UInt8(ord("\t"))
                    or bs[ps] == UInt8(ord("\n"))
                    or bs[ps] == UInt8(ord("\r"))
                ):
                    ps += 1
                var part = _trim_ascii_ws(String(src[byte=ps:i]))
                for pref_i in range(6):
                    var pref = String(
                        "read " if pref_i
                        == 0 else (
                            "mut " if pref_i
                            == 1 else (
                                "owned " if pref_i
                                == 2 else (
                                    "out " if pref_i
                                    == 3 else (
                                        "var " if pref_i == 4 else "deinit "
                                    )
                                )
                            )
                        )
                    )
                    if part.startswith(pref):
                        ps += pref.byte_length()
                        while ps < i and bs[ps] == UInt8(ord(" ")):
                            ps += 1
                        part = _trim_ascii_ws(String(src[byte=ps:i]))
                        break
                var ne = ps
                while ne < i and _is_ident_char(bs[ne]):
                    ne += 1
                if ne > ps and String(src[byte=ps:ne]) == target_name:
                    found = True
                    kind_label = String("parameter")
                    decl_s = UInt32(ps)
                    decl_e = UInt32(ne)
                    if target_name == "self" and encl_type.byte_length() > 0:
                        type_name = encl_type.copy()
                    elif case .some(col) = part.find(":"):
                        var ty_raw = String(part[byte = col + 1 :])
                        if case .some(eq) = ty_raw.find("="):
                            var tmp_ty_raw = String(ty_raw[byte=0:eq])
                            ty_raw = tmp_ty_raw^
                        type_name = _trim_ascii_ws(ty_raw)
                seg_s = i + 1

    # 2. Scan `var` / `comptime` bindings in body lines up to `byte_off` (last wins = shadowing).
    var p = fn_end
    var cur_line_end = min(byte_off, n)
    while cur_line_end < n and bs[cur_line_end] != UInt8(ord("\n")):
        cur_line_end += 1
    while p < cur_line_end:
        var le = p
        while le < n and bs[le] != UInt8(ord("\n")):
            le += 1
        var lp = p
        while lp < le and (
            bs[lp] == UInt8(ord(" ")) or bs[lp] == UInt8(ord("\t"))
        ):
            lp += 1
        var is_var = (
            lp + 4 <= le
            and bs[lp] == UInt8(ord("v"))
            and _sf_bytes_startswith(bs, lp, le, "var ")
        )
        var is_ct = (
            lp + 9 <= le
            and bs[lp] == UInt8(ord("c"))
            and _sf_bytes_startswith(bs, lp, le, "comptime ")
        )
        if is_var or is_ct:
            var np = lp + (4 if is_var else 9)
            while np < le and bs[np] == UInt8(ord(" ")):
                np += 1
            var ne = np
            while ne < le and _is_ident_char(bs[ne]):
                ne += 1
            if ne > np and String(src[byte=np:ne]) == target_name:
                # Ignore declarations strictly after `byte_off` on the same line.
                if np <= byte_off:
                    found = True
                    kind_label = String("comptime" if is_ct else "variable")
                    decl_s = UInt32(np)
                    decl_e = UInt32(ne)
                    var rest = _trim_ascii_ws(String(src[byte=ne:le]))
                    if rest.startswith(":"):
                        var ty_part = String(rest[byte=1:])
                        if case .some(eq) = ty_part.find("="):
                            var tmp_ty_part = String(ty_part[byte=0:eq])
                            ty_part = tmp_ty_part^
                        type_name = _trim_ascii_ws(ty_part)
                    elif rest.startswith("=") and not rest.startswith("=="):
                        var rhs = _trim_ascii_ws(String(rest[byte=1:]))
                        var inferred = _infer_rhs_type_fast(
                            rhs, item_tree, interner, sem_snapshot
                        )
                        if inferred.byte_length() > 0:
                            type_name = inferred^
        p = le + 1
    return (found, kind_label^, type_name^, decl_s, decl_e)


def _find_local_var_type_fast(
    src: String,
    byte_off: Int,
    name: String,
    item_tree: ItemTree,
    interner: StringInterner,
    sem_snapshot: LspSemanticSnapshot,
) -> String:
    var b = _scan_local_binding_at_cursor(
        src, byte_off, name, item_tree, interner, sem_snapshot
    )
    if b[0] and b[2].byte_length() > 0:
        return b[2].copy()
    if name == "self":
        var fn_info = _find_enclosing_fn_and_type(src, byte_off)
        if fn_info[2].byte_length() > 0:
            return fn_info[2].copy()
    if sem_snapshot.valid:
        var st = sem_snapshot.lookup_symbol_type(name)
        if st.byte_length() > 0:
            return st^
    return String("")


def _parse_call_site_args(
    src: String, ident_end_byte: Int
) -> Tuple[Bool, List[String], List[String]]:
    """If `ident_end_byte` starts a call `( ... )`, return `(True, kw_names, arg_exprs)`.
    """
    var bs = src.as_bytes()
    var n = len(bs)
    var p = ident_end_byte
    while p < n and (bs[p] == UInt8(ord(" ")) or bs[p] == UInt8(ord("\t"))):
        p += 1
    # Skip explicit parametric brackets `foo[Int](...)`.
    if p < n and bs[p] == UInt8(ord("[")):
        var bd = 1
        p += 1
        while p < n and bd > 0:
            if bs[p] == UInt8(ord("[")):
                bd += 1
            elif bs[p] == UInt8(ord("]")):
                bd -= 1
            p += 1
        while p < n and (bs[p] == UInt8(ord(" ")) or bs[p] == UInt8(ord("\t"))):
            p += 1
    if p >= n or bs[p] != UInt8(ord("(")):
        return (False, List[String](), List[String]())

    var kws = List[String]()
    var exprs = List[String]()
    var seg_s = p + 1
    var pd = 1
    var bd = 0
    var cd = 0
    var i = p + 1
    while i < n and pd > 0:
        var b = bs[i]
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            var q = b
            i += 1
            while i < n:
                if bs[i] == UInt8(ord("\\")):
                    i += 2
                    continue
                if bs[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if b == UInt8(ord("(")):
            pd += 1
        elif b == UInt8(ord(")")):
            pd -= 1
            if pd == 0:
                var last = _trim_ascii_ws(String(src[byte=seg_s:i]))
                if last.byte_length() > 0:
                    var kw = String("")
                    var ex = last.copy()
                    if case .some(eq) = last.find("="):
                        var is_cmp = (
                            eq + 1 < last.byte_length()
                            and last.as_bytes()[eq + 1] == UInt8(ord("="))
                        )
                        if eq > 0 and not is_cmp:
                            var cand_kw = _trim_ascii_ws(
                                String(last[byte=0:eq])
                            )
                            var ok_kw = cand_kw.byte_length() > 0
                            var cbs = cand_kw.as_bytes()
                            for ki in range(len(cbs)):
                                if not _is_ident_char(cbs[ki]):
                                    ok_kw = False
                                    break
                            if ok_kw:
                                kw = cand_kw^
                                ex = _trim_ascii_ws(
                                    String(last[byte = eq + 1 :])
                                )
                    kws.append(kw^)
                    exprs.append(ex^)
                break
        elif b == UInt8(ord("[")):
            bd += 1
        elif b == UInt8(ord("]")) and bd > 0:
            bd -= 1
        elif b == UInt8(ord("{")):
            cd += 1
        elif b == UInt8(ord("}")) and cd > 0:
            cd -= 1
        elif b == UInt8(ord(",")) and pd == 1 and bd == 0 and cd == 0:
            var seg = _trim_ascii_ws(String(src[byte=seg_s:i]))
            if seg.byte_length() > 0:
                var kw = String("")
                var ex = seg.copy()
                if case .some(eq) = seg.find("="):
                    var is_cmp = eq + 1 < seg.byte_length() and seg.as_bytes()[
                        eq + 1
                    ] == UInt8(ord("="))
                    if eq > 0 and not is_cmp:
                        var cand_kw = _trim_ascii_ws(String(seg[byte=0:eq]))
                        var ok_kw = cand_kw.byte_length() > 0
                        var cbs = cand_kw.as_bytes()
                        for ki in range(len(cbs)):
                            if not _is_ident_char(cbs[ki]):
                                ok_kw = False
                                break
                        if ok_kw:
                            kw = cand_kw^
                            ex = _trim_ascii_ws(String(seg[byte = eq + 1 :]))
                kws.append(kw^)
                exprs.append(ex^)
            seg_s = i + 1
        i += 1
    return (True, kws^, exprs^)


def _intern_type_for_overload(
    raw_type: String,
    mut types: CoreTypeStore,
    mut strings: StringInterner,
    sem_snapshot: LspSemanticSnapshot,
) -> TypeId:
    var ty = _unwrap_snap_alias(raw_type, sem_snapshot)
    if ty.byte_length() == 0:
        return TypeId.INVALID
    if ty == "Bool":
        return types.bool_type()
    if ty == "Int" or ty == "Int64":
        return types.int_type(UInt32(64), False)
    if ty == "Int32":
        return types.int_type(UInt32(32), False)
    if ty == "UInt64":
        return types.int_type(UInt32(64), True)
    if ty == "Float64":
        return types.float_type(UInt32(64))
    if ty == "Float32":
        return types.float_type(UInt32(32))
    var sym = strings.intern(ty)
    return types.struct_type(DeclId.INVALID, sym)


def _infer_arg_type_for_overload(
    arg_expr: String,
    src: String,
    byte_off: Int,
    item_tree: ItemTree,
    interner: StringInterner,
    sem_snapshot: LspSemanticSnapshot,
    mut types: CoreTypeStore,
    mut strings: StringInterner,
) -> TypeId:
    var ex = _trim_ascii_ws(arg_expr)
    var n = ex.byte_length()
    if n == 0:
        return TypeId.INVALID
    var bs = ex.as_bytes()
    if bs[0] == UInt8(ord('"')) or bs[0] == UInt8(ord("'")):
        var sym = strings.intern(String("String"))
        return types.struct_type(DeclId.INVALID, sym)
    if ex == "True" or ex == "False":
        return types.bool_type()
    if (bs[0] >= UInt8(ord("0")) and bs[0] <= UInt8(ord("9"))) or (
        bs[0] == UInt8(ord("-"))
        and n > 1
        and bs[1] >= UInt8(ord("0"))
        and bs[1] <= UInt8(ord("9"))
    ):
        for i in range(n):
            if bs[i] == UInt8(ord(".")):
                return types.float_type(UInt32(64))
        return types.int_type(UInt32(64), False)
    var all_ident = _is_ident_start_byte(bs[0])
    for i in range(1, n):
        if not _is_ident_char(bs[i]):
            all_ident = False
            break
    if all_ident:
        var vty = _find_local_var_type_fast(
            src, byte_off, ex, item_tree, interner, sem_snapshot
        )
        if vty.byte_length() > 0:
            return _intern_type_for_overload(vty, types, strings, sem_snapshot)
    var inferred = _infer_rhs_type_fast(ex, item_tree, interner, sem_snapshot)
    if inferred.byte_length() > 0:
        return _intern_type_for_overload(inferred, types, strings, sem_snapshot)
    return TypeId.INVALID


def _select_best_overload_idx(
    base_name: String,
    sigs: List[DeclSignature],
    src: String,
    byte_off: Int,
    ident_end_byte: Int,
    is_method: Bool,
    item_tree: ItemTree,
    interner: StringInterner,
    sem_snapshot: LspSemanticSnapshot,
) -> Int:
    """Select active overload index via `mo_v4.sema_overload.resolve_overload_set`.
    """
    if len(sigs) <= 1:
        return 0
    var call_info = _parse_call_site_args(src, ident_end_byte)
    if not call_info[0]:
        return 0

    var types = CoreTypeStore()
    var params = ParamExprStore()
    var strings = StringInterner()
    var state = InferenceState()

    var cands = List[OverloadCandidate](capacity=len(sigs))
    for i in range(len(sigs)):
        var sig_copy = sigs[i].copy()
        for ai in range(len(sig_copy.args)):
            if (
                not sig_copy.args[ai].is_self
                and sig_copy.args[ai].type_name.byte_length() > 0
            ):
                sig_copy.args[ai].type_id = _intern_type_for_overload(
                    sig_copy.args[ai].type_name, types, strings, sem_snapshot
                )
        cands.append(OverloadCandidate(sig_copy^, DeclId(UInt32(i))))

    var kws = call_info[1].copy()
    var exprs = call_info[2].copy()
    var operands = List[CallOperand](capacity=len(exprs))
    for i in range(len(exprs)):
        var ty = _infer_arg_type_for_overload(
            exprs[i],
            src,
            byte_off,
            item_tree,
            interner,
            sem_snapshot,
            types,
            strings,
        )
        operands.append(CallOperand(type_id=ty, name_str=kws[i]))

    var res = resolve_overload_set(
        base_name,
        cands,
        operands,
        state,
        types,
        params,
        strings,
        syntax=CallSyntax.METHOD_CALL if is_method else CallSyntax.DIRECT_CALL,
        has_self_operand=False,
    )
    if res.kind == OverloadResolutionKind.SELECTED:
        if case .some(ref win) = res.selected:
            var widx = Int(win.decl_id.raw)
            if widx >= 0 and widx < len(sigs):
                return widx

    # Fallback: match arity + keyword names cleanly when arg types are unknown.
    var want = len(exprs)
    var best_idx = 0
    var best_score = 1_000_000
    for i in range(len(sigs)):
        var non_self = 0
        var kw_hits = 0
        for ai in range(len(sigs[i].args)):
            if sigs[i].args[ai].is_self or (
                ai == 0 and sigs[i].args[ai].name == "self"
            ):
                continue
            non_self += 1
            for ki in range(len(kws)):
                if (
                    kws[ki].byte_length() > 0
                    and kws[ki] == sigs[i].args[ai].name
                ):
                    kw_hits += 1
        var diff = non_self - want
        if diff < 0:
            diff = -diff
        var score = diff * 10 - kw_hits * 5
        if score < best_score:
            best_score = score
            best_idx = i
    return best_idx


def _resolve_symbol_list_for_cursor(
    mut rctx: ResolverContext,
    module_name: String,
    name: String,
    qualifier: String,
    recv_type_override: String = "",
) -> List[ResolvedSymbol]:
    var scope_res = module_scope(rctx, module_name)
    if not scope_res.is_known():
        scope_res = module_scope(rctx, String(PRELUDE_MODULE_NAME))
    if not scope_res.is_known():
        return List[ResolvedSymbol]()
    var scope = scope_res.value.value().copy()

    if recv_type_override.byte_length() > 0:
        var ores = resolve_path(rctx, scope, recv_type_override)
        if ores.is_known():
            var osyms = ores.value.value().copy()
            if len(osyms) > 0:
                var mres = lookup_member(rctx, osyms[0].decl_id, name)
                if mres.is_known():
                    var msyms = mres.value.value().copy()
                    if len(msyms) > 0:
                        return msyms^

    if qualifier.byte_length() > 0:
        var qres = resolve_path(rctx, scope, qualifier)
        if qres.is_known():
            var qsyms = qres.value.value().copy()
            if len(qsyms) > 0:
                var owner_id = qsyms[0].decl_id
                var mres = lookup_member(rctx, owner_id, name)
                if mres.is_known():
                    var msyms = mres.value.value().copy()
                    if len(msyms) > 0:
                        return msyms^
        return List[ResolvedSymbol]()

    var res = resolve_path(rctx, scope, name)
    if res.is_known():
        var syms = res.value.value().copy()
        if len(syms) > 0:
            return syms^
    return List[ResolvedSymbol]()


def _resolve_symbol_for_cursor(
    mut rctx: ResolverContext,
    module_name: String,
    name: String,
    qualifier: String,
) -> Optional[ResolvedSymbol]:
    var syms = _resolve_symbol_list_for_cursor(
        rctx, module_name, name, qualifier
    )
    if len(syms) > 0:
        return Optional(syms[0].copy())
    return None


def _build_sig_for_resolved_symbol(
    mut rctx: ResolverContext,
    sym: ResolvedSymbol,
    base_image: Optional[FrozenBaseImage],
) -> Optional[DeclSignature]:
    if (
        sym.source_kind == SYMBOL_ORIGIN_BASE
        and sym.base_decl_idx != INVALID_RAW_ID
    ):
        if case .some(img) = base_image:
            var sres = build_decl_signature_from_base_image(
                img, DeclId(sym.base_decl_idx)
            )
            if sres.is_known():
                return Optional(sres.value.value().copy())
    elif sym.source_kind == SYMBOL_ORIGIN_SOURCE and sym.item_index >= 0:
        var tres = load_module_item_tree(rctx, sym.file_id)
        if tres.is_known():
            if case .some(gt) = rctx.green_tree_for_file(sym.file_id):
                var it_tree = tres.value.value().copy()
                var idx = Int(sym.item_index)
                if idx < len(it_tree.items):
                    var item_copy = it_tree.items[idx].copy()
                    var sym_text = rctx.sym_name(item_copy.name)
                    var tmp_interner = StringInterner()
                    item_copy.name = tmp_interner.intern(sym_text)
                    var owner = String("")
                    if item_copy.parent_idx >= 0:
                        owner = rctx.sym_name(
                            it_tree.items[Int(item_copy.parent_idx)].name
                        )
                    var is_m = (
                        item_copy.parent_idx >= 0
                        and item_copy.kind == ItemKind.FUNC
                    )
                    var sres = build_decl_signature_from_cst(
                        gt.arena[],
                        item_copy,
                        tmp_interner,
                        sym.decl_id,
                        owner,
                        is_m,
                    )
                    if sres.is_known():
                        return Optional(sres.value.value().copy())
    return None


def _pick_resolved_symbol_for_call(
    mut rctx: ResolverContext,
    syms: List[ResolvedSymbol],
    base_name: String,
    src: String,
    byte_off: Int,
    ident_end_byte: Int,
    is_method: Bool,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    sem_snapshot: LspSemanticSnapshot,
) -> ResolvedSymbol:
    if len(syms) <= 1:
        return syms[0].copy()
    var sigs = List[DeclSignature]()
    var kept = List[Int]()
    for i in range(len(syms)):
        if case .some(s) = _build_sig_for_resolved_symbol(
            rctx, syms[i], base_image
        ):
            sigs.append(s.copy())
            kept.append(i)
    if len(sigs) <= 1:
        return syms[0].copy()
    var win_idx = _select_best_overload_idx(
        base_name,
        sigs,
        src,
        byte_off,
        ident_end_byte,
        is_method,
        item_tree,
        interner,
        sem_snapshot,
    )
    return syms[kept[win_idx]].copy()


def _find_local_member_items(
    item_tree: ItemTree,
    interner: StringInterner,
    recv_type: String,
    member_name: String,
) -> List[Int]:
    var matches = List[Int]()
    var clean_recv = _strip_generic_type_args(recv_type)
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if (
            it.kind == ItemKind.STRUCT
            or it.kind == ItemKind.TRAIT
            or it.kind == ItemKind.ENUM
            or it.kind == ItemKind.UNION
            or it.kind == ItemKind.EXTENSION
        ) and _strip_generic_type_args(interner.resolve(it.name)) == clean_recv:
            var kids = item_tree.children_of(i)
            for k in range(len(kids)):
                var kidx = kids[k]
                if interner.resolve(item_tree.items[kidx].name) == member_name:
                    matches.append(kidx)
    return matches^


def _find_local_top_level_items(
    item_tree: ItemTree, interner: StringInterner, name: String
) -> List[Int]:
    var matches = List[Int]()
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if it.parent_idx >= 0 or it.kind == ItemKind.IMPORT:
            continue
        if interner.resolve(it.name) == name:
            matches.append(i)
    return matches^


def _pick_local_item_idx(
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    idxs: List[Int],
    base_name: String,
    src: String,
    byte_off: Int,
    ident_end_byte: Int,
    is_method: Bool,
    sem_snapshot: LspSemanticSnapshot,
) -> Int:
    if len(idxs) <= 1:
        return idxs[0]
    var sigs = List[DeclSignature]()
    var kept = List[Int]()
    for i in range(len(idxs)):
        var idx = idxs[i]
        ref it = item_tree.items[idx]
        var owner = String("")
        if it.parent_idx >= 0:
            owner = interner.resolve(item_tree.items[Int(it.parent_idx)].name)
        var sres = build_decl_signature_from_cst(
            tree.arena[],
            it,
            interner,
            DeclId(UInt32(idx)),
            owner,
            is_method,
        )
        if sres.is_known():
            sigs.append(sres.value.value().copy())
            kept.append(idx)
    if len(sigs) <= 1:
        return idxs[0]
    var win_idx = _select_best_overload_idx(
        base_name,
        sigs,
        src,
        byte_off,
        ident_end_byte,
        is_method,
        item_tree,
        interner,
        sem_snapshot,
    )
    return kept[win_idx]


def compute_hover_local(
    uri: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    base_image: Optional[FrozenBaseImage] = None,
) -> Optional[LspHover]:
    """L1 hover over local `ItemTree` and optional `FrozenBaseImage`."""
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return None
    var byte_off = Int(off_opt.value())
    var ident_info = _extract_ident_at_byte(src, byte_off)
    var name = ident_info[0]
    if name.byte_length() == 0:
        return None
    var tok_range = line_index.utf16_range(
        src, UInt32(ident_info[1]), UInt32(ident_info[2])
    )

    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if it.kind == ItemKind.IMPORT:
            continue
        var iname = interner.resolve(it.name)
        if iname == name:
            var sig_info = _print_cst_item_signature_with_sig(
                tree, item_tree, interner, i
            )
            var md = _format_cst_item_hover_md(
                uri,
                String("Declared in"),
                sig_info[0],
                sig_info[1],
                src,
                tree,
                item_tree,
                interner,
                i,
            )
            return Optional(
                LspHover(
                    sig_info[0],
                    None,
                    None,
                    md^,
                    Optional(tok_range),
                    DeclId(UInt32(i)),
                )
            )

    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(name)
        if len(matches) > 0:
            var info = _print_base_decl_signature_with_sig(img, matches[0].raw)
            var vuri = make_mojoc_virtual_uri(info[2], info[0])
            var md = String(
                "```mojo\n",
                info[1],
                "\n```\nModule: `",
                info[2],
                "` (`",
                vuri,
                "`)",
            )
            _append_base_type_summary_md(md, img, matches[0].raw)
            if case .some(ref dsig) = info[3]:
                _append_decl_meta_md(md, dsig)
            return Optional(
                LspHover(
                    info[1], None, None, md^, Optional(tok_range), matches[0]
                )
            )
    return None


def _hover_for_resolved_symbol(
    mut rctx: ResolverContext,
    file_path: String,
    sym: ResolvedSymbol,
    tok_range: LspRange,
    base_image: Optional[FrozenBaseImage],
) -> Optional[LspHover]:
    if (
        sym.source_kind == SYMBOL_ORIGIN_BASE
        and sym.base_decl_idx != INVALID_RAW_ID
    ):
        if case .some(img) = base_image:
            var info = _print_base_decl_signature_with_sig(
                img, sym.base_decl_idx
            )
            var vuri = make_mojoc_virtual_uri(info[2], info[0])
            var md = String(
                "```mojo\n",
                info[1],
                "\n```\nModule: `",
                info[2],
                "` (`",
                vuri,
                "`)",
            )
            _append_base_type_summary_md(md, img, sym.base_decl_idx)
            if case .some(ref dsig) = info[3]:
                _append_decl_meta_md(md, dsig)
            return Optional(
                LspHover(
                    info[1],
                    None,
                    None,
                    md^,
                    Optional(tok_range),
                    sym.decl_id,
                )
            )
    elif sym.source_kind == SYMBOL_ORIGIN_SOURCE and sym.item_index >= 0:
        var tres = load_module_item_tree(rctx, sym.file_id)
        if tres.is_known():
            var target_tree = rctx.green_tree_for_file(sym.file_id)
            if case .some(gt) = target_tree:
                var it_tree = tres.value.value().copy()
                var idx = Int(sym.item_index)
                if idx < len(it_tree.items):
                    var item_copy = it_tree.items[idx].copy()
                    var sym_text = rctx.sym_name(item_copy.name)
                    var tmp_interner = StringInterner()
                    item_copy.name = tmp_interner.intern(sym_text)
                    var owner = String("")
                    if item_copy.parent_idx >= 0:
                        owner = rctx.sym_name(
                            it_tree.items[Int(item_copy.parent_idx)].name
                        )
                    var sres = build_decl_signature_from_cst(
                        gt.arena[],
                        item_copy,
                        tmp_interner,
                        sym.decl_id,
                        owner,
                        item_copy.parent_idx >= 0
                        and item_copy.kind == ItemKind.FUNC,
                    )
                    var sig_txt = print_decl_signature(
                        sres.value.value()
                    ) if sres.is_known() else _node_header_summary(
                        gt.arena[], item_copy.node_handle
                    )
                    if sig_txt.byte_length() == 0:
                        sig_txt = sym_text
                    var tpath = file_path
                    if case .some(vp) = rctx.state.vfs.path_for_file_id(
                        sym.file_id
                    ):
                        tpath = vp
                    var crumb = _extract_module_breadcrumb(tpath)
                    var md = String(
                        "```mojo\n",
                        sig_txt,
                        "\n```\nDefined in `",
                        tpath,
                        "`",
                    )
                    if crumb.byte_length() > 0:
                        md.write(" (module `")
                        md.write(crumb)
                        md.write("`)")
                    var target_src = String("")
                    if case .some(ft) = rctx.state.vfs.read(sym.file_id):
                        target_src = ft.get().text().copy()
                    var start_b = find_item_byte_offset(gt, it_tree, idx)
                    if target_src.byte_length() > 0:
                        var ds = extract_leading_docstring_from_src(
                            target_src,
                            gt.arena[],
                            item_copy.node_handle,
                            start_b,
                        )
                        if case .some(ref doc_txt) = ds:
                            if doc_txt.byte_length() > 0:
                                md.write("\n\n")
                                md.write(doc_txt)
                    var summary_it = it_tree.copy()
                    var summary_int = StringInterner()
                    if (
                        item_copy.kind == ItemKind.STRUCT
                        or item_copy.kind == ItemKind.TRAIT
                        or item_copy.kind == ItemKind.ENUM
                        or item_copy.kind == ItemKind.UNION
                    ):
                        var kids = summary_it.children_of(idx)
                        for ki in range(len(kids)):
                            var kidx = kids[ki]
                            if (
                                summary_it.items[kidx].kind == ItemKind.VAR
                                or summary_it.items[kidx].kind
                                == ItemKind.VARIANT
                            ):
                                summary_it.items[
                                    kidx
                                ].name = summary_int.intern(
                                    rctx.sym_name(summary_it.items[kidx].name)
                                )
                    _append_cst_type_summary_md(
                        md, gt.arena[], summary_it, summary_int, idx
                    )
                    if target_src.byte_length() > 0:
                        var cst_meta = extract_cst_decorator_meta(
                            target_src, Int(start_b)
                        )
                        if sres.is_known():
                            _append_decl_meta_md(
                                md, sres.value.value(), Optional(cst_meta^)
                            )
                        else:
                            var meta_md = _format_meta_fields_md(
                                cst_meta.is_deprecated,
                                cst_meta.deprecated_message,
                                cst_meta.deprecated_replacement,
                                cst_meta.is_unavailable,
                                cst_meta.unavailable_reason,
                                cst_meta.unavailable_replacement,
                                cst_meta.since_version,
                            )
                            if meta_md.byte_length() > 0:
                                md.write(meta_md)
                    elif sres.is_known():
                        _append_decl_meta_md(md, sres.value.value())
                    return Optional(
                        LspHover(
                            sig_txt,
                            None,
                            None,
                            md^,
                            Optional(tok_range),
                            sym.decl_id,
                        )
                    )
    return None


def _compute_hover_l1_impl(
    uri: String,
    file_path: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    base_image: Optional[FrozenBaseImage],
    mut rctx: ResolverContext,
    module_name: String,
    sem_snapshot: LspSemanticSnapshot,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
) -> Optional[LspHover]:
    """L1 hover resolving qualifier/local/snapshot/rctx/overloads via `mo_v4.resolve`, `sema_overload`, and `sig`.
    """
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return None
    var byte_off = Int(off_opt.value())
    var ident_info = _extract_ident_at_byte(
        src, byte_off, ml_spans_opt=ml_spans_opt
    )
    var name = ident_info[0]
    if name.byte_length() == 0:
        return None
    var ident_end = ident_info[2]
    var qualifier = ident_info[3]
    var tok_range = line_index.utf16_range(
        src, UInt32(ident_info[1]), UInt32(ident_end)
    )
    var mname = module_name if module_name.byte_length() > 0 else String(
        PRELUDE_MODULE_NAME
    )

    # Case A: Qualified access (`obj.member`, `self.field`, `pkg.sym`) — NEVER shadowed by bare top-level name!
    if qualifier.byte_length() > 0:
        var recv_raw = _find_local_var_type_fast(
            src, byte_off, qualifier, item_tree, interner, sem_snapshot
        )
        if recv_raw.byte_length() == 0:
            var qbind = _scan_local_binding_at_cursor(
                src, byte_off, qualifier, item_tree, interner, sem_snapshot
            )
            if qbind[0] and qbind[2].byte_length() == 0:
                var qrhs = _extract_binding_rhs_on_line(src, Int(qbind[4]))
                if qrhs.byte_length() > 0:
                    recv_raw = _infer_qualified_rhs_type_via_rctx(
                        qrhs, rctx, mname, base_image
                    )
        var recv_type = _unwrap_snap_alias(recv_raw, sem_snapshot)
        var lookup_owner = (
            recv_type if recv_type.byte_length() > 0 else qualifier
        )

        # 1. Local struct / trait / enum / union / `__extension` members (overload-aware).
        var local_m = _find_local_member_items(
            item_tree, interner, lookup_owner, name
        )
        if len(local_m) > 0:
            var idx = _pick_local_item_idx(
                tree,
                item_tree,
                interner,
                local_m,
                name,
                src,
                byte_off,
                ident_end,
                True,
                sem_snapshot,
            )
            var sig_info = _print_cst_item_signature_with_sig(
                tree, item_tree, interner, idx
            )
            var md = _format_cst_item_hover_md(
                uri,
                String("Declared in"),
                sig_info[0],
                sig_info[1],
                src,
                tree,
                item_tree,
                interner,
                idx,
            )
            return Optional(
                LspHover(
                    sig_info[0],
                    None,
                    None,
                    md^,
                    Optional(tok_range),
                    DeclId(UInt32(idx)),
                )
            )

        # 2. Cross-file / extension / stdlib member lookup via `rctx` (overload-aware).
        var rsyms = _resolve_symbol_list_for_cursor(
            rctx, mname, name, qualifier, recv_type
        )
        if len(rsyms) > 0:
            var chosen = _pick_resolved_symbol_for_call(
                rctx,
                rsyms,
                name,
                src,
                byte_off,
                ident_end,
                True,
                item_tree,
                interner,
                base_image,
                sem_snapshot,
            )
            var hov = _hover_for_resolved_symbol(
                rctx, file_path, chosen, tok_range, base_image
            )
            if hov:
                return hov^

        # 3. `LspSemanticSnapshot` member fallback (covers inferred cross-file/extension members).
        if sem_snapshot.valid:
            if case .some(ms) = sem_snapshot.lookup_member(lookup_owner, name):
                var m_sig = String(
                    "def ", lookup_owner, ".", name, "(...)"
                ) if ms.is_method else String("var ", name, ": ", ms.type_name)
                if ms.is_method:
                    var fn_key = String(lookup_owner, ".", name)
                    if case .some(fsigs) = sem_snapshot.local_fn_sigs.find(
                        fn_key
                    ):
                        if (
                            len(fsigs) > 0
                            and fsigs[0].signature_text.byte_length() > 0
                        ):
                            m_sig = fsigs[0].signature_text.copy()
                    elif case .some(fsigs2) = sem_snapshot.local_fn_sigs.find(
                        name
                    ):
                        for fi in range(len(fsigs2)):
                            if (
                                fsigs2[fi].owner_name == lookup_owner
                                and fsigs2[fi].signature_text.byte_length() > 0
                            ):
                                m_sig = fsigs2[fi].signature_text.copy()
                                break
                var md = String(
                    "```mojo\n", m_sig, "\n```\nMember of `", lookup_owner, "`"
                )
                return Optional(
                    LspHover(
                        m_sig,
                        None,
                        None,
                        md^,
                        Optional(tok_range),
                        DeclId.INVALID,
                    )
                )

        # 4. If receiver was resolved to a known type, do NOT fall back to an unrelated bare top-level symbol.
        if recv_type.byte_length() > 0:
            if case .some(img) = base_image:
                var omatches = img.lookup_decls_by_name_global(recv_type)
                var member_dids = List[DeclId]()
                var member_sigs = List[DeclSignature]()
                for oi in range(len(omatches)):
                    if case .some(orec) = img.decl_record(omatches[oi].raw):
                        var cands = img.lookup_decls_by_name(
                            orec.module_id, name
                        )
                        for ci in range(len(cands)):
                            if case .some(crec) = img.decl_record(
                                cands[ci].raw
                            ):
                                if crec.parent_decl == omatches[oi].raw:
                                    var sres = (
                                        build_decl_signature_from_base_image(
                                            img, cands[ci]
                                        )
                                    )
                                    if sres.is_known():
                                        member_dids.append(cands[ci])
                                        member_sigs.append(
                                            sres.value.value().copy()
                                        )
                if len(member_dids) > 0:
                    var widx = _select_best_overload_idx(
                        name,
                        member_sigs,
                        src,
                        byte_off,
                        ident_end,
                        True,
                        item_tree,
                        interner,
                        sem_snapshot,
                    )
                    var info = _print_base_decl_signature_with_sig(
                        img, member_dids[widx].raw
                    )
                    var vuri = make_mojoc_virtual_uri(info[2], info[0])
                    var md = String(
                        "```mojo\n",
                        info[1],
                        "\n```\nModule: `",
                        info[2],
                        "` (`",
                        vuri,
                        "`)",
                    )
                    _append_base_type_summary_md(md, img, member_dids[widx].raw)
                    if case .some(ref dsig) = info[3]:
                        _append_decl_meta_md(md, dsig)
                    return Optional(
                        LspHover(
                            info[1],
                            None,
                            None,
                            md^,
                            Optional(tok_range),
                            member_dids[widx],
                        )
                    )
            return None

    # Case B: Bare identifier — local variable/param FIRST (shadows top-level & prelude).
    var lbind = _scan_local_binding_at_cursor(
        src, byte_off, name, item_tree, interner, sem_snapshot
    )
    if lbind[0]:
        var lty = lbind[2].copy()
        if lty.byte_length() == 0:
            var lrhs = _extract_binding_rhs_on_line(src, Int(lbind[4]))
            if lrhs.byte_length() > 0:
                lty = _infer_qualified_rhs_type_via_rctx(
                    lrhs, rctx, mname, base_image
                )
        var ty_disp = lty if lty.byte_length() > 0 else String("unknown")
        var sig_txt = String("(", lbind[1], ") ", name, ": ", ty_disp)
        var md = String("```mojo\n", sig_txt, "\n```")
        return Optional(
            LspHover(
                sig_txt, None, None, md^, Optional(tok_range), DeclId.INVALID
            )
        )

    # Bare identifier: local top-level `ItemTree` (overload-aware, skips imports so aliases resolve via `rctx`).
    var local_tops = _find_local_top_level_items(item_tree, interner, name)
    if len(local_tops) > 0:
        var idx = _pick_local_item_idx(
            tree,
            item_tree,
            interner,
            local_tops,
            name,
            src,
            byte_off,
            ident_end,
            False,
            sem_snapshot,
        )
        var sig_info = _print_cst_item_signature_with_sig(
            tree, item_tree, interner, idx
        )
        var sig = sig_info[0].copy()
        if item_tree.items[idx].kind == ItemKind.ALIAS:
            if sem_snapshot.valid:
                if case .some(rhs) = sem_snapshot.local_alias_targets.find(
                    name
                ):
                    if rhs.byte_length() > 0 and not (rhs in sig):
                        sig = String(sig, " # -> ", rhs)
        var md = _format_cst_item_hover_md(
            uri,
            String("Declared in"),
            sig,
            sig_info[1],
            src,
            tree,
            item_tree,
            interner,
            idx,
        )
        return Optional(
            LspHover(
                sig, None, None, md^, Optional(tok_range), DeclId(UInt32(idx))
            )
        )

    # Bare identifier: `rctx` in `doc.module_name` (imports, re-exports, aliases, cross-file, overloads).
    var rsyms = _resolve_symbol_list_for_cursor(rctx, mname, name, String(""))
    if len(rsyms) > 0:
        var chosen = _pick_resolved_symbol_for_call(
            rctx,
            rsyms,
            name,
            src,
            byte_off,
            ident_end,
            False,
            item_tree,
            interner,
            base_image,
            sem_snapshot,
        )
        var hov = _hover_for_resolved_symbol(
            rctx, file_path, chosen, tok_range, base_image
        )
        if hov:
            return hov^

    # Bare identifier: `LspSemanticSnapshot` file-scope symbol (e.g. inferred global/alias).
    if sem_snapshot.valid:
        if case .some(fs) = sem_snapshot.file_scope_symbols.find(name):
            var sig_txt = String(
                "comptime " if fs.is_comptime else "var ",
                name,
                ": ",
                fs.type_name,
            )
            var md = String("```mojo\n", sig_txt, "\n```")
            return Optional(
                LspHover(
                    sig_txt,
                    None,
                    None,
                    md^,
                    Optional(tok_range),
                    DeclId.INVALID,
                )
            )

    # Bare identifier: `base_image` global lookup (overload-aware).
    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(name)
        if len(matches) > 0:
            var sigs = List[DeclSignature]()
            var kept = List[DeclId]()
            var scan_n = min(len(matches), 16)
            for mi in range(scan_n):
                var sres = build_decl_signature_from_base_image(
                    img, matches[mi]
                )
                if sres.is_known():
                    sigs.append(sres.value.value().copy())
                    kept.append(matches[mi])
            var chosen_did = matches[0]
            if len(sigs) > 1:
                var widx = _select_best_overload_idx(
                    name,
                    sigs,
                    src,
                    byte_off,
                    ident_end,
                    False,
                    item_tree,
                    interner,
                    sem_snapshot,
                )
                chosen_did = kept[widx]
            elif len(kept) == 1:
                chosen_did = kept[0]
            var info = _print_base_decl_signature_with_sig(img, chosen_did.raw)
            var vuri = make_mojoc_virtual_uri(info[2], info[0])
            var md = String(
                "```mojo\n",
                info[1],
                "\n```\nModule: `",
                info[2],
                "` (`",
                vuri,
                "`)",
            )
            _append_base_type_summary_md(md, img, chosen_did.raw)
            if case .some(ref dsig) = info[3]:
                _append_decl_meta_md(md, dsig)
            return Optional(
                LspHover(
                    info[1], None, None, md^, Optional(tok_range), chosen_did
                )
            )
    return None


def compute_definition_local(
    uri: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    base_image: Optional[FrozenBaseImage] = None,
) -> Optional[LspDefinitionTarget]:
    """L1 goto-definition over local `ItemTree` and optional `FrozenBaseImage`.
    """
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return None
    var byte_off = Int(off_opt.value())
    var ident_info = _extract_ident_at_byte(src, byte_off)
    var name = ident_info[0]
    if name.byte_length() == 0:
        return None

    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if it.kind == ItemKind.IMPORT:
            continue
        var iname = interner.resolve(it.name)
        if iname == name:
            var spans = _item_selection_range(
                tree, item_tree, interner, src, line_index, i
            )
            return Optional(
                LspDefinitionTarget(
                    Optional(LspLocation(uri, spans[1])),
                    None,
                    None,
                    False,
                    DeclId(UInt32(i)),
                )
            )

    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(name)
        if len(matches) > 0:
            var info = _print_base_decl_signature(img, matches[0].raw)
            var vuri = make_mojoc_virtual_uri(info[2], info[0])
            var stub = String(
                "# Synthesized stub for ",
                info[2],
                ".",
                info[0],
                "\n",
                info[1],
                "\n",
            )
            return Optional(
                LspDefinitionTarget(
                    None, Optional(vuri^), Optional(stub^), True, matches[0]
                )
            )
    return None


def _definition_for_resolved_symbol(
    mut rctx: ResolverContext,
    sym: ResolvedSymbol,
    fallback_name: String,
    base_image: Optional[FrozenBaseImage],
) -> Optional[LspDefinitionTarget]:
    if (
        sym.source_kind == SYMBOL_ORIGIN_BASE
        and sym.base_decl_idx != INVALID_RAW_ID
    ):
        if case .some(img) = base_image:
            var info = _print_base_decl_signature(img, sym.base_decl_idx)
            var vuri = make_mojoc_virtual_uri(info[2], info[0])
            var stub = String(
                "# Synthesized stub for ",
                info[2],
                ".",
                info[0],
                "\n",
                info[1],
                "\n",
            )
            return Optional(
                LspDefinitionTarget(
                    None,
                    Optional(vuri^),
                    Optional(stub^),
                    True,
                    sym.decl_id,
                )
            )
    elif sym.source_kind == SYMBOL_ORIGIN_SOURCE:
        if case .some(tpath) = rctx.state.vfs.path_for_file_id(sym.file_id):
            var target_range = _zero_range()
            var tres = load_module_item_tree(rctx, sym.file_id)
            if tres.is_known() and sym.item_index >= 0:
                var it_tree = tres.value.value().copy()
                var idx = Int(sym.item_index)
                if idx < len(it_tree.items):
                    var gt_opt = rctx.green_tree_for_file(sym.file_id)
                    var src_opt = rctx.state.vfs.read(sym.file_id)
                    var target_name = rctx.sym_name(it_tree.items[idx].name)
                    if target_name.byte_length() == 0:
                        target_name = fallback_name.copy()
                    if case .some(gt) = gt_opt:
                        if case .some(ft) = src_opt:
                            var tsrc = ft.get().text()
                            var tli = FileLineIndex(tsrc)
                            var start_b = find_item_byte_offset(
                                gt, it_tree, idx
                            )
                            var sel_s = (
                                start_b + it_tree.items[idx].anchor_rel_offset
                            )
                            var sel_e = sel_s + UInt32(
                                target_name.byte_length()
                            )
                            target_range = tli.utf16_range(tsrc, sel_s, sel_e)
            return Optional(
                LspDefinitionTarget(
                    Optional(LspLocation(tpath, target_range)),
                    None,
                    None,
                    False,
                    sym.decl_id,
                )
            )
    return None


def compute_hover_l1(
    uri: String,
    file_path: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    base_image: Optional[FrozenBaseImage],
    mut rctx: ResolverContext,
    module_name: String = "",
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> Optional[LspHover]:
    """L1 hover resolving qualifier/local/snapshot/rctx/overloads via `mo_v4.resolve`, `sema_overload`, and `sig`.
    """
    if case .some(ref snap) = sem_snapshot:
        return _compute_hover_l1_impl(
            uri,
            file_path,
            tree,
            item_tree,
            interner,
            src,
            line_index,
            pos,
            base_image,
            rctx,
            module_name,
            snap,
        )
    var empty_snap = LspSemanticSnapshot()
    return _compute_hover_l1_impl(
        uri,
        file_path,
        tree,
        item_tree,
        interner,
        src,
        line_index,
        pos,
        base_image,
        rctx,
        module_name,
        empty_snap,
    )


def compute_hover_l1_snap(
    uri: String,
    file_path: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    base_image: Optional[FrozenBaseImage],
    mut rctx: ResolverContext,
    sem_snapshot: LspSemanticSnapshot,
    module_name: String = "",
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
) -> Optional[LspHover]:
    """Zero-copy variant of `compute_hover_l1` borrowing `sem_snapshot`."""
    return _compute_hover_l1_impl(
        uri,
        file_path,
        tree,
        item_tree,
        interner,
        src,
        line_index,
        pos,
        base_image,
        rctx,
        module_name,
        sem_snapshot,
        ml_spans_opt,
    )


def compute_definition_l1(
    uri: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    base_image: Optional[FrozenBaseImage],
    mut rctx: ResolverContext,
    module_name: String = "",
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> Optional[LspDefinitionTarget]:
    """L1 goto-definition resolving qualifier/local/snapshot/rctx/overloads to `.mojo` or `mojoc://`.
    """
    if case .some(ref snap) = sem_snapshot:
        return _compute_definition_l1_impl(
            uri,
            tree,
            item_tree,
            interner,
            src,
            line_index,
            pos,
            base_image,
            rctx,
            module_name,
            snap,
        )
    var empty_snap = LspSemanticSnapshot()
    return _compute_definition_l1_impl(
        uri,
        tree,
        item_tree,
        interner,
        src,
        line_index,
        pos,
        base_image,
        rctx,
        module_name,
        empty_snap,
    )


def compute_definition_l1_snap(
    uri: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    base_image: Optional[FrozenBaseImage],
    mut rctx: ResolverContext,
    sem_snapshot: LspSemanticSnapshot,
    module_name: String = "",
) -> Optional[LspDefinitionTarget]:
    """Zero-copy variant of `compute_definition_l1` borrowing `sem_snapshot`."""
    return _compute_definition_l1_impl(
        uri,
        tree,
        item_tree,
        interner,
        src,
        line_index,
        pos,
        base_image,
        rctx,
        module_name,
        sem_snapshot,
    )


def _compute_definition_l1_impl(
    uri: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    base_image: Optional[FrozenBaseImage],
    mut rctx: ResolverContext,
    module_name: String,
    sem_snapshot: LspSemanticSnapshot,
) -> Optional[LspDefinitionTarget]:
    """L1 goto-definition resolving qualifier/local/snapshot/rctx/overloads to `.mojo` or `mojoc://`.
    """
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return None
    var byte_off = Int(off_opt.value())
    var ident_info = _extract_ident_at_byte(src, byte_off)
    var name = ident_info[0]
    if name.byte_length() == 0:
        return None
    var ident_end = ident_info[2]
    var qualifier = ident_info[3]
    var mname = module_name if module_name.byte_length() > 0 else String(
        PRELUDE_MODULE_NAME
    )

    # Case A: Qualified access (`obj.member`, `self.field`, `pkg.sym`) — NEVER shadowed by bare top-level name!
    if qualifier.byte_length() > 0:
        var recv_raw = _find_local_var_type_fast(
            src, byte_off, qualifier, item_tree, interner, sem_snapshot
        )
        if recv_raw.byte_length() == 0:
            var qbind = _scan_local_binding_at_cursor(
                src, byte_off, qualifier, item_tree, interner, sem_snapshot
            )
            if qbind[0] and qbind[2].byte_length() == 0:
                var qrhs = _extract_binding_rhs_on_line(src, Int(qbind[4]))
                if qrhs.byte_length() > 0:
                    recv_raw = _infer_qualified_rhs_type_via_rctx(
                        qrhs, rctx, mname, base_image
                    )
        var recv_type = _unwrap_snap_alias(recv_raw, sem_snapshot)
        var lookup_owner = (
            recv_type if recv_type.byte_length() > 0 else qualifier
        )

        var local_m = _find_local_member_items(
            item_tree, interner, lookup_owner, name
        )
        if len(local_m) > 0:
            var idx = _pick_local_item_idx(
                tree,
                item_tree,
                interner,
                local_m,
                name,
                src,
                byte_off,
                ident_end,
                True,
                sem_snapshot,
            )
            var spans = _item_selection_range(
                tree, item_tree, interner, src, line_index, idx
            )
            return Optional(
                LspDefinitionTarget(
                    Optional(LspLocation(uri, spans[1])),
                    None,
                    None,
                    False,
                    DeclId(UInt32(idx)),
                )
            )

        var rsyms = _resolve_symbol_list_for_cursor(
            rctx, mname, name, qualifier, recv_type
        )
        if len(rsyms) > 0:
            var chosen = _pick_resolved_symbol_for_call(
                rctx,
                rsyms,
                name,
                src,
                byte_off,
                ident_end,
                True,
                item_tree,
                interner,
                base_image,
                sem_snapshot,
            )
            var dt = _definition_for_resolved_symbol(
                rctx, chosen, name, base_image
            )
            if dt:
                return dt^

        if recv_type.byte_length() > 0:
            if case .some(img) = base_image:
                var omatches = img.lookup_decls_by_name_global(recv_type)
                var member_dids = List[DeclId]()
                var member_sigs = List[DeclSignature]()
                for oi in range(len(omatches)):
                    if case .some(orec) = img.decl_record(omatches[oi].raw):
                        var cands = img.lookup_decls_by_name(
                            orec.module_id, name
                        )
                        for ci in range(len(cands)):
                            if case .some(crec) = img.decl_record(
                                cands[ci].raw
                            ):
                                if crec.parent_decl == omatches[oi].raw:
                                    var sres = (
                                        build_decl_signature_from_base_image(
                                            img, cands[ci]
                                        )
                                    )
                                    if sres.is_known():
                                        member_dids.append(cands[ci])
                                        member_sigs.append(
                                            sres.value.value().copy()
                                        )
                if len(member_dids) > 0:
                    var widx = _select_best_overload_idx(
                        name,
                        member_sigs,
                        src,
                        byte_off,
                        ident_end,
                        True,
                        item_tree,
                        interner,
                        sem_snapshot,
                    )
                    var info = _print_base_decl_signature(
                        img, member_dids[widx].raw
                    )
                    var vuri = make_mojoc_virtual_uri(info[2], info[0])
                    var stub = String(
                        "# Synthesized stub for ",
                        info[2],
                        ".",
                        info[0],
                        "\n",
                        info[1],
                        "\n",
                    )
                    return Optional(
                        LspDefinitionTarget(
                            None,
                            Optional(vuri^),
                            Optional(stub^),
                            True,
                            member_dids[widx],
                        )
                    )
            return None

    # Case B: Bare identifier — local variable/param FIRST.
    var lbind = _scan_local_binding_at_cursor(
        src, byte_off, name, item_tree, interner, sem_snapshot
    )
    if lbind[0]:
        var rng = line_index.utf16_range(src, lbind[3], lbind[4])
        return Optional(
            LspDefinitionTarget(
                Optional(LspLocation(uri, rng)),
                None,
                None,
                False,
                DeclId.INVALID,
            )
        )

    # Local top-level `ItemTree` (overload-aware, skips imports so re-exports/aliases resolve via `rctx`).
    var local_tops = _find_local_top_level_items(item_tree, interner, name)
    if len(local_tops) > 0:
        var idx = _pick_local_item_idx(
            tree,
            item_tree,
            interner,
            local_tops,
            name,
            src,
            byte_off,
            ident_end,
            False,
            sem_snapshot,
        )
        var spans = _item_selection_range(
            tree, item_tree, interner, src, line_index, idx
        )
        return Optional(
            LspDefinitionTarget(
                Optional(LspLocation(uri, spans[1])),
                None,
                None,
                False,
                DeclId(UInt32(idx)),
            )
        )

    # Cross-file / imported / re-exported / aliased lookup via `rctx`.
    var rsyms = _resolve_symbol_list_for_cursor(rctx, mname, name, String(""))
    if len(rsyms) > 0:
        var chosen = _pick_resolved_symbol_for_call(
            rctx,
            rsyms,
            name,
            src,
            byte_off,
            ident_end,
            False,
            item_tree,
            interner,
            base_image,
            sem_snapshot,
        )
        var dt = _definition_for_resolved_symbol(rctx, chosen, name, base_image)
        if dt:
            return dt^

    # `base_image` fallback (overload-aware).
    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(name)
        if len(matches) > 0:
            var sigs = List[DeclSignature]()
            var kept = List[DeclId]()
            var scan_n = min(len(matches), 16)
            for mi in range(scan_n):
                var sres = build_decl_signature_from_base_image(
                    img, matches[mi]
                )
                if sres.is_known():
                    sigs.append(sres.value.value().copy())
                    kept.append(matches[mi])
            var chosen_did = matches[0]
            if len(sigs) > 1:
                var widx = _select_best_overload_idx(
                    name,
                    sigs,
                    src,
                    byte_off,
                    ident_end,
                    False,
                    item_tree,
                    interner,
                    sem_snapshot,
                )
                chosen_did = kept[widx]
            elif len(kept) == 1:
                chosen_did = kept[0]
            var info = _print_base_decl_signature(img, chosen_did.raw)
            var vuri = make_mojoc_virtual_uri(info[2], info[0])
            var stub = String(
                "# Synthesized stub for ",
                info[2],
                ".",
                info[0],
                "\n",
                info[1],
                "\n",
            )
            return Optional(
                LspDefinitionTarget(
                    None, Optional(vuri^), Optional(stub^), True, chosen_did
                )
            )
    return None
