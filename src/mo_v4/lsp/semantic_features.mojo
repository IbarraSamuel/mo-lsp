"""L2 semantic LSP features over lossless CST, `ItemTree`, `mo_v4.sig`, and `FrozenBaseImage`.

Implements:
- `compute_signature_help` (active overload + `active_parameter` index)
- `compute_inlay_hints` (inferred local `var` types + call parameter names)
- `compute_workspace_references` (mention-index candidate narrowing + per-file
  resolution across open & unopened workspace files, honoring shadowing &
  member qualification)
- `prepare_rename` & `compute_rename` (workspace-wide `LspWorkspaceEdit` with
  keyword, stdlib, syntax, and scope-collision guards)
- `compute_document_highlight` (`LSP_HIGHLIGHT_READ` / `LSP_HIGHLIGHT_WRITE`)
- `compute_type_definition` & `compute_implementation` (struct/trait/extension
  lookups across workspace + `FrozenBaseImage`)
- `compute_code_actions` (quick fix-its mirroring upstream `--experimental-fixit`:
  missing `match` cases / exhaustive scaffold, typo near-miss suggestions,
  unused variable fixes, `var`/`comptime`/`alias`/`fn->def`/convention/copy/move
  fixes)

Optional hook structs (`SemanticTypeHint`, `MentionIndexSnapshot`) allow
`sema_expr` and `engine.indices` to plug in directly with zero API churn.

# upstream: Mojo/lib/MojoParser/OverloadSet.cpp
# upstream: Mojo/lib/MojoParser/ExprPatterns.cpp
# upstream: Mojo/lib/MojoParser/ExprNodes.cpp
# upstream: Mojo/lib/MojoParser/ParserStmts.cpp
# upstream: Mojo/lib/MojoParser/ParserExprs.cpp
# upstream: Mojo/lib/MojoParser/DeclResolution.cpp
# upstream: Mojo/lib/MojoParser/IREmitter.cpp
# upstream: Mojo/lib/MojoParser/Signatures.cpp
# upstream: Mojo/lib/MojoParser/Traits.cpp
"""

from std.collections import Dict, List, Optional, Set
from std.memory import MutPointer, Pointer
from std.os.path import basename, dirname, normpath

from mo_v4.base import (
    CancelToken,
    DeclId,
    FileId,
    FileLineIndex,
    FrozenArc,
    INVALID_RAW_ID,
    LspPosition,
    LspRange,
    Severity,
    StringInterner,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import (
    ARG_SPEC_IMPLICIT,
    ARG_SPEC_SELF,
    CoreDeclKind,
    CoreTypeStore,
    ParamExprStore,
)
from mo_v4.lifetimes import (
    MATCH_CODE_ACTION_KIND,
    MATCH_CODE_ACTION_TITLE,
    MatchCaseInput,
    PatternSpace,
    UnionVariantSpec,
    check_match_exhaustiveness,
)
from mo_v4.lsp.completion import (
    CompletionLocalBinding,
    _classify_header_line,
    _find_enclosing_call_context,
    _follow_base_alias_chain,
    _is_ident_char,
    _is_ident_start,
    _is_line_in_or_starts_multiline_string,
    _line_indent_cols,
    _lookup_field_type_on_type,
    _lookup_fn_return_type,
    _lookup_local_type,
    _match_multiline_fn_header_closing_line,
    _parse_type_expr_from_annotation,
    _strip_generic_args,
    _trim_ws,
    extract_enclosing_block_slice,
    scan_block_locals,
)
from mo_v4.lsp.protocol import (
    CODE_ACTION_QUICKFIX,
    CODE_ACTION_REFACTOR,
    LSP_HIGHLIGHT_READ,
    LSP_HIGHLIGHT_WRITE,
    LSP_INLAY_PARAMETER,
    LSP_INLAY_TYPE,
    LspCodeAction,
    LspDefinitionTarget,
    LspDiagnostic,
    LspDocumentHighlight,
    LspFnSigSummary,
    LspInlayHint,
    LspLocation,
    LspParamInfo,
    LspPrepareRenameResult,
    LspSemanticSnapshot,
    LspSignatureHelp,
    LspSignatureInfo,
    LspTextEdit,
    LspWorkspaceEdit,
)
from mo_v4.lsp.syntax_features import (
    MlSpansIndex,
    _collect_multiline_string_spans,
    _is_byte_in_string_or_comment,
    build_ml_spans_index,
    compute_item_byte_offsets,
    find_item_byte_offset,
    make_mojoc_virtual_uri,
)
from mo_v4.mojoc_base import FrozenBaseImage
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
from mo_v4.sema_traits import conforms_by_name, is_subtrait_by_name
from mo_v4.sig import PassingKind
from mo_v4.sig.builder import (
    build_decl_signature_from_base_image,
    build_decl_signature_from_cst,
    build_struct_layout_from_cst,
)
from mo_v4.sig.model import DeclSignature
from mo_v4.sig.printer import print_decl_signature
from mo_v4.syntax import (
    GreenArena,
    GreenHandle,
    GreenTree,
    ItemKind,
    ItemTree,
    PARSE_FULL,
    PARSE_LAZY_DECL,
    SyntaxKind,
    extract_item_tree_from_tree,
    lex_source,
    lookup_keyword,
    parse_source,
)


# ---------------------------------------------------------------------------
# Workspace Document & Mention Index Types (mirrors `engine.indices` hook)
# ---------------------------------------------------------------------------


struct WorkspaceFileDoc(Copyable, Movable):
    """Open or unopened workspace file passed to cross-file semantic queries."""

    var uri: String
    var path: String
    var src: String
    var is_open: Bool

    def __init__(
        out self,
        uri: String,
        path: String,
        src: String,
        is_open: Bool = True,
    ):
        self.uri = uri.copy()
        self.path = path.copy()
        self.src = src.copy()
        self.is_open = is_open

    def __init__(out self, *, copy: Self):
        self.uri = copy.uri.copy()
        self.path = copy.path.copy()
        self.src = copy.src.copy()
        self.is_open = copy.is_open


struct MentionIndexSnapshot(Copyable, Movable):
    """Lightweight identifier -> file-URI mention index for narrowing ref/rename scans.
    """

    var _by_name: Dict[String, List[String]]

    def __init__(out self):
        self._by_name = Dict[String, List[String]]()

    def __init__(out self, *, copy: Self):
        self._by_name = copy._by_name.copy()

    def index_file(mut self, uri: String, src: String):
        var seen_in_file = Set[String]()
        var bs = src.as_bytes()
        var n = len(bs)
        var i = 0
        while i < n:
            var b = bs[i]
            if b == UInt8(ord("#")):
                while i < n and bs[i] != UInt8(ord("\n")):
                    i += 1
                continue
            var str_pref = _match_str_prefix_sf(bs, i, n)
            if str_pref[0]:
                i = _skip_string_literal_at(bs, i + str_pref[1], n, str_pref[2])
                continue
            if _is_number_start(bs, i, n):
                i = _skip_number_literal(bs, i, n)
                continue
            if _is_ident_start(b):
                var s = i
                i += 1
                while i < n and _is_ident_char(bs[i]):
                    i += 1
                var tok = String(src[byte=s:i])
                if tok not in seen_in_file:
                    seen_in_file.add(tok.copy())
                    if case .some(existing) = self._by_name.find(tok):
                        var lst = existing.copy()
                        var dup = False
                        for j in range(len(lst)):
                            if lst[j] == uri:
                                dup = True
                                break
                        if not dup:
                            lst.append(uri.copy())
                            self._by_name[tok] = lst^
                    else:
                        var fresh = List[String]()
                        fresh.append(uri.copy())
                        self._by_name[tok] = fresh^
                continue
            i += 1

    def candidate_uris(self, name: String) -> List[String]:
        if case .some(lst) = self._by_name.find(name):
            return lst.copy()
        return List[String]()


def build_mention_index_snapshot(
    files: List[WorkspaceFileDoc],
) -> MentionIndexSnapshot:
    var idx = MentionIndexSnapshot()
    for i in range(len(files)):
        idx.index_file(files[i].uri, files[i].src)
    return idx^


# ---------------------------------------------------------------------------
# Internal Token, Span & Comparison Helpers
# ---------------------------------------------------------------------------


@always_inline
def _sf2_ascii_lower(b: UInt8) -> UInt8:
    if b >= UInt8(ord("A")) and b <= UInt8(ord("Z")):
        return b + UInt8(32)
    return b


@always_inline
def _sf2_is_digit(b: UInt8) -> Bool:
    return b >= UInt8(ord("0")) and b <= UInt8(ord("9"))


@always_inline
def _sf2_is_hex_digit(b: UInt8) -> Bool:
    var l = _sf2_ascii_lower(b)
    return _sf2_is_digit(b) or (l >= UInt8(ord("a")) and l <= UInt8(ord("f")))


@always_inline
def _sf2_is_quote(b: UInt8) -> Bool:
    return b == UInt8(ord('"')) or b == UInt8(ord("'"))


def _match_str_prefix_sf(
    bs: Span[UInt8, _], pos: Int, n: Int
) -> Tuple[Bool, Int, Bool]:
    """Return `(matched, prefix_len, is_raw)` for 0/1/2-char string prefixes (never backticks).
    """
    var b = bs[pos]
    if _sf2_is_quote(b):
        return (True, 0, False)
    if pos > 0 and _is_ident_char(bs[pos - 1]):
        return (False, 0, False)
    var l0 = _sf2_ascii_lower(b)
    var is_p0 = (
        l0 == UInt8(ord("r"))
        or l0 == UInt8(ord("b"))
        or l0 == UInt8(ord("f"))
        or l0 == UInt8(ord("t"))
    )
    if not is_p0:
        return (False, 0, False)
    if pos + 1 < n and _sf2_is_quote(bs[pos + 1]):
        return (True, 1, l0 == UInt8(ord("r")))
    if pos + 2 < n and _sf2_is_quote(bs[pos + 2]):
        var l1 = _sf2_ascii_lower(bs[pos + 1])
        var r0 = l0 == UInt8(ord("r"))
        var r1 = l1 == UInt8(ord("r"))
        var o1 = (
            l1 == UInt8(ord("t"))
            or l1 == UInt8(ord("f"))
            or l1 == UInt8(ord("b"))
        )
        var o0 = (
            l0 == UInt8(ord("t"))
            or l0 == UInt8(ord("f"))
            or l0 == UInt8(ord("b"))
        )
        if (r0 and o1) or (o0 and r1):
            return (True, 2, True)
    return (False, 0, False)


@always_inline
def _is_number_start(bs: Span[UInt8, _], pos: Int, n: Int) -> Bool:
    var b = bs[pos]
    if _sf2_is_digit(b):
        return True
    if b == UInt8(ord(".")) and pos + 1 < n and _sf2_is_digit(bs[pos + 1]):
        return True
    return False


def _skip_number_literal(bs: Span[UInt8, _], start: Int, n: Int) -> Int:
    """Skip decimal/hex/bin/oct/float/exp/imaginary literal without crossing `..`.
    """
    var i = start
    if (
        bs[i] == UInt8(ord("0"))
        and i + 1 < n
        and (
            _sf2_ascii_lower(bs[i + 1]) == UInt8(ord("x"))
            or _sf2_ascii_lower(bs[i + 1]) == UInt8(ord("b"))
            or _sf2_ascii_lower(bs[i + 1]) == UInt8(ord("o"))
        )
    ):
        var base_ch = _sf2_ascii_lower(bs[i + 1])
        i += 2
        while i < n:
            var c = bs[i]
            if c == UInt8(ord("_")):
                i += 1
                continue
            if base_ch == UInt8(ord("x")):
                if not _sf2_is_hex_digit(c):
                    break
            elif base_ch == UInt8(ord("b")):
                if c != UInt8(ord("0")) and c != UInt8(ord("1")):
                    break
            else:
                if c < UInt8(ord("0")) or c > UInt8(ord("7")):
                    break
            i += 1
        return i

    var saw_dot = False
    if bs[i] == UInt8(ord(".")):
        saw_dot = True
        i += 1
    while i < n and (_sf2_is_digit(bs[i]) or bs[i] == UInt8(ord("_"))):
        i += 1
    if (
        not saw_dot
        and i < n
        and bs[i] == UInt8(ord("."))
        and not (i + 1 < n and bs[i + 1] == UInt8(ord(".")))
    ):
        i += 1
        while i < n and (_sf2_is_digit(bs[i]) or bs[i] == UInt8(ord("_"))):
            i += 1
    if i < n and _sf2_ascii_lower(bs[i]) == UInt8(ord("e")):
        var ei = i + 1
        if ei < n and (bs[ei] == UInt8(ord("+")) or bs[ei] == UInt8(ord("-"))):
            ei += 1
        if ei < n and _sf2_is_digit(bs[ei]):
            i = ei + 1
            while i < n and (_sf2_is_digit(bs[i]) or bs[i] == UInt8(ord("_"))):
                i += 1
    if i < n and _sf2_ascii_lower(bs[i]) == UInt8(ord("j")):
        i += 1
    return i


def _skip_string_literal_at(
    bs: Span[UInt8, _], start: Int, n: Int, is_raw: Bool
) -> Int:
    var q = bs[start]
    if start + 2 < n and bs[start + 1] == q and bs[start + 2] == q:
        var i = start + 3
        while i + 2 < n:
            if bs[i] == UInt8(ord("\\")):
                if is_raw:
                    if bs[i + 1] == q or bs[i + 1] == UInt8(ord("\\")):
                        i += 2
                    else:
                        i += 1
                else:
                    i += 2
                continue
            if bs[i] == q and bs[i + 1] == q and bs[i + 2] == q:
                return i + 3
            i += 1
        return n
    var i = start + 1
    while i < n:
        var b = bs[i]
        if b == UInt8(ord("\\")) and i + 1 < n:
            if is_raw:
                if bs[i + 1] == q or bs[i + 1] == UInt8(ord("\\")):
                    i += 2
                elif (
                    bs[i + 1] == UInt8(ord("\r"))
                    and i + 2 < n
                    and bs[i + 2] == UInt8(ord("\n"))
                ):
                    i += 3
                elif bs[i + 1] == UInt8(ord("\n")) or bs[i + 1] == UInt8(
                    ord("\r")
                ):
                    i += 2
                else:
                    i += 1
            else:
                if (
                    i + 2 < n
                    and bs[i + 1] == UInt8(ord("\r"))
                    and bs[i + 2] == UInt8(ord("\n"))
                ):
                    i += 3
                else:
                    i += 2
            continue
        if b == q:
            return i + 1
        if b == UInt8(ord("\n")):
            return i + 1
        i += 1
    return n


def _skip_string_literal(bs: Span[UInt8, _], start: Int, n: Int) -> Int:
    return _skip_string_literal_at(bs, start, n, False)


def _is_valid_identifier(name: String) -> Bool:
    var bs = name.as_bytes()
    if len(bs) == 0:
        return False
    if not _is_ident_start(bs[0]):
        return False
    for i in range(1, len(bs)):
        if not _is_ident_char(bs[i]):
            return False
    return True


def _is_mojo_keyword(name: String) -> Bool:
    var k = lookup_keyword(name.as_bytes(), 0, name.byte_length())
    return k != SyntaxKind.TOK_IDENT


def _pos_less_or_eq(a: LspPosition, b: LspPosition) -> Bool:
    if a.line != b.line:
        return a.line < b.line
    return a.col <= b.col


def _pos_in_range(pos: LspPosition, r: LspRange) -> Bool:
    return _pos_less_or_eq(r.start, pos) and _pos_less_or_eq(pos, r.end)


def _ranges_overlap(a: LspRange, b: LspRange) -> Bool:
    if a.end.line < b.start.line or (
        a.end.line == b.start.line and a.end.col < b.start.col
    ):
        return False
    if b.end.line < a.start.line or (
        b.end.line == a.start.line and b.end.col < a.start.col
    ):
        return False
    return True


def _extract_ident_span_at_byte(
    src: String,
    byte_off: Int,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
) -> Tuple[String, Int, Int, String]:
    """Return `(ident, start_byte, end_byte, qualifier_before_dot)` or empty if in comment/string.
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
    var ls = pos
    while (
        ls > 0
        and bs[ls - 1] != UInt8(ord("\n"))
        and bs[ls - 1] != UInt8(ord("\r"))
    ):
        ls -= 1
    if _is_byte_in_string_or_comment(bs, pos, ml_spans_opt=ml_spans_opt):
        return (String(""), pos, pos, String(""))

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

    if lo > 0 and not _is_ident_start(bs[lo]):
        return (String(""), lo, hi, String(""))

    var qual = String("")
    if lo >= 2 and bs[lo - 1] == UInt8(ord(".")):
        var qhi = lo - 1
        var qlo = qhi
        while qlo > 0 and _is_ident_char(bs[qlo - 1]):
            qlo -= 1
        if qlo < qhi:
            qual = String(src[byte=qlo:qhi])
    return (String(src[byte=lo:hi]), lo, hi, qual^)


def _collect_dot_preceded_ident_offsets(
    src: String, stop_after_byte: Int = -1
) -> Set[Int]:
    """Collect start byte offsets of identifiers preceded by a member-access `.`.
    """
    var out = Set[Int]()
    if src.byte_length() == 0:
        return out^
    var lexed = lex_source(src)
    var last_sig_kind = SyntaxKind.TOK_EOF
    var last_sig_is_member_dot = False
    for i in range(len(lexed.tokens)):
        ref tok = lexed.tokens[i]
        var k = tok.kind
        if k == SyntaxKind.TOK_EOF:
            break
        if (
            k.is_trivia()
            or k == SyntaxKind.TOK_INDENT
            or k == SyntaxKind.TOK_DEDENT
        ):
            continue
        var sb = Int(tok.start_byte)
        if stop_after_byte >= 0 and sb > stop_after_byte:
            break
        if last_sig_is_member_dot:
            if k == SyntaxKind.TOK_IDENT or k.is_keyword():
                out.add(sb)
            elif k == SyntaxKind.TOK_BACKTICK and sb + 1 < src.byte_length():
                out.add(sb + 1)
        if k == SyntaxKind.DOT:
            # Consecutive dots (`..`, `...`, `....`) are range/ellipsis syntax, not member access.
            last_sig_is_member_dot = (
                last_sig_kind != SyntaxKind.DOT
                and last_sig_kind != SyntaxKind.ELLIPSIS
            )
        else:
            last_sig_is_member_dot = False
        last_sig_kind = k
    return out^


def _is_preceded_by_dot(src: String, start_byte: Int) -> Bool:
    """Return True if `start_byte` is preceded by a member-access `.` (not `..`/`...`/float).
    """
    if start_byte <= 0 or start_byte > src.byte_length():
        return False
    return start_byte in _collect_dot_preceded_ident_offsets(src, start_byte)


def _item_name_range_with_offset(
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    item_idx: Int,
    start_byte: UInt32,
) -> LspRange:
    ref it = item_tree.items[item_idx]
    var name = interner.resolve(it.name)
    var sel_s = start_byte + it.anchor_rel_offset
    var sel_e = sel_s + UInt32(name.byte_length())
    if Int(sel_e) > src.byte_length():
        sel_e = UInt32(src.byte_length())
    return line_index.utf16_range(src, sel_s, sel_e)


def _item_name_range(
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    item_idx: Int,
) -> LspRange:
    var sb = find_item_byte_offset(tree, item_tree, item_idx)
    return _item_name_range_with_offset(
        tree, item_tree, interner, src, line_index, item_idx, sb
    )


def _zero_range() -> LspRange:
    return LspRange(
        LspPosition(UInt32(0), UInt32(0)), LspPosition(UInt32(0), UInt32(0))
    )


def _levenshtein(a: String, b: String) -> Int:
    var ab = a.as_bytes()
    var bb = b.as_bytes()
    var m = len(ab)
    var n = len(bb)
    if m == 0:
        return n
    if n == 0:
        return m
    if m > 64 or n > 64:
        return 99
    var prev = List[Int](capacity=n + 1)
    var curr = List[Int](capacity=n + 1)
    for j in range(n + 1):
        prev.append(j)
        curr.append(0)
    for i in range(1, m + 1):
        curr[0] = i
        for j in range(1, n + 1):
            var cost = 0 if ab[i - 1] == bb[j - 1] else 1
            var del_c = prev[j] + 1
            var ins_c = curr[j - 1] + 1
            var sub_c = prev[j - 1] + cost
            var best = del_c if del_c < ins_c else ins_c
            if sub_c < best:
                best = sub_c
            curr[j] = best
        for j in range(n + 1):
            prev[j] = curr[j]
    return prev[n]


def _extract_declared_traits_list(
    arena: GreenArena, node: GreenHandle
) -> List[String]:
    var out = List[String]()
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        if arena.child_kind(ch) == SyntaxKind.HEADER:
            var hdr = arena.render(ch)
            var hb = hdr.as_bytes()
            var lp = -1
            var rp = -1
            for j in range(len(hb)):
                if hb[j] == UInt8(ord("(")) and lp < 0:
                    lp = j
                elif hb[j] == UInt8(ord(")")) and lp >= 0:
                    rp = j
                    break
            if lp >= 0 and rp > lp + 1:
                var inner = String(hdr[byte = lp + 1 : rp])
                var normalized = inner.replace("&", ",")
                var parts = normalized.split(",")
                for pi in range(len(parts)):
                    var tr = _strip_generic_args(String(parts[pi]))
                    if tr.byte_length() > 0:
                        out.append(tr^)
            break
    return out^


# ---------------------------------------------------------------------------
# 1. `signatureHelp` (active overload + activeParameter index)
# ---------------------------------------------------------------------------


def _sig_to_lsp_sig_info(
    sig: DeclSignature, strip_self: Bool
) -> LspSignatureInfo:
    var label = print_decl_signature(sig)
    var params = List[LspParamInfo]()
    for i in range(len(sig.args)):
        ref a = sig.args[i]
        if a.is_synthetic or a.passing_kind == PassingKind.IMPLICIT:
            continue
        if strip_self and (a.is_self or (i == 0 and a.name == "self")):
            continue
        var plabel = a.name.copy()
        if a.type_name.byte_length() > 0:
            plabel.write(": ")
            plabel.write(a.type_name)
        var has_def = a.default_expr.byte_length() > 0
        if has_def:
            plabel.write(" = ")
            plabel.write(a.default_expr)
        params.append(LspParamInfo(plabel^, a.type_name.copy(), has_def))
    return LspSignatureInfo(label^, None, params^, sig.decl_id)


def _current_arg_kw_name(
    src: String, bs: Span[UInt8, _], block_start: Int, cursor: Int
) -> String:
    var p = cursor
    var pd = 0
    while p > block_start:
        p -= 1
        var b = bs[p]
        if b == UInt8(ord(")")):
            pd += 1
        elif b == UInt8(ord("(")):
            if pd == 0:
                break
            pd -= 1
        elif pd == 0 and b == UInt8(ord(",")):
            p += 1
            break
    var seg = _trim_ws(String(src[byte=p:cursor]))
    if case .some(eq) = seg.find("="):
        if eq > 0:
            return _trim_ws(String(seg[byte=0:eq]))
    return String("")


def _strip_mojo_mod_ext(rel: String) -> String:
    if rel.endswith(".mojo"):
        return String(rel[byte = 0 : rel.byte_length() - 5])
    if rel.endswith(".🔥"):
        return String(rel[byte = 0 : rel.byte_length() - 5])
    return rel.copy()


def _strip_trailing_slash_lsp(p: String) -> String:
    var np = normpath(p)
    var n = np.byte_length()
    if n > 1 and np.as_bytes()[n - 1] == UInt8(ord("/")):
        return String(np[byte = 0 : n - 1])
    return np^


def compute_lsp_module_name(
    file_path: String, include_roots: List[String]
) -> String:
    """Compute dotted module name using longest matching `include_roots` prefix.
    """
    if file_path.byte_length() == 0:
        return String("")
    var norm_fp = _strip_trailing_slash_lsp(file_path)
    var best_len = -1
    var best_mod = String("")
    for i in range(len(include_roots)):
        var root = _strip_trailing_slash_lsp(include_roots[i])
        if root.byte_length() == 0:
            continue
        var prefix = String("/") if root == "/" else String(root, "/")
        if not norm_fp.startswith(prefix):
            continue
        if root.byte_length() <= best_len:
            continue
        var rel = String(norm_fp[byte = prefix.byte_length() :])
        var clean = _strip_mojo_mod_ext(rel)
        if clean.endswith("/__init__"):
            var trimmed_clean = String(
                clean[byte = 0 : clean.byte_length() - 9]
            )
            clean = trimmed_clean^
        elif clean == "__init__":
            clean = basename(root)
        var dotted = clean.replace("/", ".")
        if dotted.byte_length() > 0:
            best_len = root.byte_length()
            best_mod = dotted^
    if best_mod.byte_length() > 0:
        return best_mod^
    var leaf = _strip_mojo_mod_ext(basename(norm_fp))
    if leaf == "__init__":
        return basename(dirname(norm_fp))
    return leaf^


def _unwrap_snap_alias_sem(
    raw_name: String, sem_snapshot: Optional[LspSemanticSnapshot]
) -> String:
    var clean = _strip_generic_args(raw_name)
    if case .some(ref snap) = sem_snapshot:
        if snap.valid:
            return _strip_generic_args(snap.unwrap_alias(clean))
    return clean^


def _unwrap_snap_alias_sem_ref(
    raw_name: String, sem_snapshot: LspSemanticSnapshot
) -> String:
    var clean = _strip_generic_args(raw_name)
    if sem_snapshot.valid:
        return _strip_generic_args(sem_snapshot.unwrap_alias(clean))
    return clean^


def _intern_sem_type(
    raw_type: String,
    mut types: CoreTypeStore,
    mut strings: StringInterner,
    sem_snapshot: Optional[LspSemanticSnapshot],
) -> TypeId:
    var ty = _unwrap_snap_alias_sem(raw_type, sem_snapshot)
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


def _infer_sem_arg_type(
    arg_expr: String,
    locals_list: List[CompletionLocalBinding],
    sem_snapshot: Optional[LspSemanticSnapshot],
    mut types: CoreTypeStore,
    mut strings: StringInterner,
) -> TypeId:
    var ex = _trim_ws(arg_expr)
    var n = ex.byte_length()
    if n == 0:
        return TypeId.INVALID
    var bs = ex.as_bytes()
    if bs[0] == UInt8(ord('"')) or bs[0] == UInt8(ord("'")):
        return types.struct_type(
            DeclId.INVALID, strings.intern(String("String"))
        )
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
    var is_ident = _is_ident_start(bs[0])
    for i in range(1, n):
        if not _is_ident_char(bs[i]):
            is_ident = False
            break
    if is_ident:
        var lt = _lookup_local_type(locals_list, ex)
        if lt.byte_length() > 0:
            return _intern_sem_type(lt, types, strings, sem_snapshot)
        if case .some(ref snap) = sem_snapshot:
            if snap.valid:
                var st = snap.lookup_symbol_type(ex)
                if st.byte_length() > 0:
                    return _intern_sem_type(st, types, strings, sem_snapshot)
    var head_end = 0
    while head_end < n and _is_ident_char(bs[head_end]):
        head_end += 1
    if (
        head_end > 0
        and head_end < n
        and (bs[head_end] == UInt8(ord("(")) or bs[head_end] == UInt8(ord("[")))
    ):
        var head = String(ex[byte=0:head_end])
        if case .some(ref snap) = sem_snapshot:
            if snap.valid:
                if case .some(fsigs) = snap.local_fn_sigs.find(head):
                    if (
                        len(fsigs) > 0
                        and fsigs[0].return_type.byte_length() > 0
                    ):
                        return _intern_sem_type(
                            fsigs[0].return_type, types, strings, sem_snapshot
                        )
        var h0 = head.as_bytes()[0]
        if h0 >= UInt8(ord("A")) and h0 <= UInt8(ord("Z")):
            return _intern_sem_type(head, types, strings, sem_snapshot)
    return TypeId.INVALID


def _intern_sem_type_ref(
    raw_type: String,
    mut types: CoreTypeStore,
    mut strings: StringInterner,
    sem_snapshot: LspSemanticSnapshot,
) -> TypeId:
    var ty = _unwrap_snap_alias_sem_ref(raw_type, sem_snapshot)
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


def _infer_sem_arg_type_ref(
    arg_expr: String,
    locals_list: List[CompletionLocalBinding],
    sem_snapshot: LspSemanticSnapshot,
    mut types: CoreTypeStore,
    mut strings: StringInterner,
) -> TypeId:
    var ex = _trim_ws(arg_expr)
    var n = ex.byte_length()
    if n == 0:
        return TypeId.INVALID
    var bs = ex.as_bytes()
    if bs[0] == UInt8(ord('"')) or bs[0] == UInt8(ord("'")):
        return types.struct_type(
            DeclId.INVALID, strings.intern(String("String"))
        )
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
    var is_ident = _is_ident_start(bs[0])
    for i in range(1, n):
        if not _is_ident_char(bs[i]):
            is_ident = False
            break
    if is_ident:
        var lt = _lookup_local_type(locals_list, ex)
        if lt.byte_length() > 0:
            return _intern_sem_type_ref(lt, types, strings, sem_snapshot)
        if sem_snapshot.valid:
            var st = sem_snapshot.lookup_symbol_type(ex)
            if st.byte_length() > 0:
                return _intern_sem_type_ref(st, types, strings, sem_snapshot)
    var head_end = 0
    while head_end < n and _is_ident_char(bs[head_end]):
        head_end += 1
    if (
        head_end > 0
        and head_end < n
        and (bs[head_end] == UInt8(ord("(")) or bs[head_end] == UInt8(ord("[")))
    ):
        var head = String(ex[byte=0:head_end])
        if sem_snapshot.valid:
            if case .some(fsigs) = sem_snapshot.local_fn_sigs.find(head):
                if len(fsigs) > 0 and fsigs[0].return_type.byte_length() > 0:
                    return _intern_sem_type_ref(
                        fsigs[0].return_type, types, strings, sem_snapshot
                    )
        var h0 = head.as_bytes()[0]
        if h0 >= UInt8(ord("A")) and h0 <= UInt8(ord("Z")):
            return _intern_sem_type_ref(head, types, strings, sem_snapshot)
    return TypeId.INVALID


def _extract_call_args_before_cursor(
    src: String, bs: Span[UInt8, _], block_start: Int, cursor: Int
) -> Tuple[List[String], List[String]]:
    """Extract `(kw_names, arg_exprs)` inside the innermost enclosing call `(` before `cursor`.
    """
    var p = cursor
    var pd = 0
    var open_p = -1
    while p > block_start:
        p -= 1
        var b = bs[p]
        if b == UInt8(ord(")")):
            pd += 1
        elif b == UInt8(ord("(")):
            if pd == 0:
                open_p = p
                break
            pd -= 1
    if open_p < 0:
        return (List[String](), List[String]())
    var kws = List[String]()
    var exprs = List[String]()
    var n = len(bs)
    var seg_s = open_p + 1
    var d_p = 0
    var d_b = 0
    var d_c = 0
    var i = open_p + 1
    while i < n:
        var b = bs[i]
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            i = _skip_string_literal(bs, i, n)
            continue
        if b == UInt8(ord("(")):
            d_p += 1
        elif b == UInt8(ord(")")):
            if d_p == 0:
                var seg = _trim_ws(String(src[byte=seg_s:i]))
                if seg.byte_length() > 0:
                    var kw = String("")
                    var ex = seg.copy()
                    if case .some(eq) = seg.find("="):
                        var is_cmp = (
                            eq + 1 < seg.byte_length()
                            and seg.as_bytes()[eq + 1] == UInt8(ord("="))
                        )
                        if eq > 0 and not is_cmp:
                            kw = _trim_ws(String(seg[byte=0:eq]))
                            ex = _trim_ws(String(seg[byte = eq + 1 :]))
                    kws.append(kw^)
                    exprs.append(ex^)
                break
            d_p -= 1
        elif b == UInt8(ord("[")):
            d_b += 1
        elif b == UInt8(ord("]")) and d_b > 0:
            d_b -= 1
        elif b == UInt8(ord("{")):
            d_c += 1
        elif b == UInt8(ord("}")) and d_c > 0:
            d_c -= 1
        elif b == UInt8(ord(",")) and d_p == 0 and d_b == 0 and d_c == 0:
            var seg = _trim_ws(String(src[byte=seg_s:i]))
            if seg.byte_length() > 0:
                var kw = String("")
                var ex = seg.copy()
                if case .some(eq) = seg.find("="):
                    var is_cmp = eq + 1 < seg.byte_length() and seg.as_bytes()[
                        eq + 1
                    ] == UInt8(ord("="))
                    if eq > 0 and not is_cmp:
                        kw = _trim_ws(String(seg[byte=0:eq]))
                        ex = _trim_ws(String(seg[byte = eq + 1 :]))
                kws.append(kw^)
                exprs.append(ex^)
            seg_s = i + 1
        i += 1
    return (kws^, exprs^)


def _snap_sig_to_lsp_sig_info(
    fs: LspFnSigSummary, strip_self: Bool
) -> LspSignatureInfo:
    var params = List[LspParamInfo]()
    for i in range(len(fs.arg_names)):
        var nm = fs.arg_names[i]
        if strip_self and i == 0 and nm == "self":
            continue
        var ty = fs.arg_types[i] if i < len(fs.arg_types) else String("")
        var has_def = (
            fs.arg_has_default[i] if i < len(fs.arg_has_default) else False
        )
        var pl = nm.copy()
        if ty.byte_length() > 0:
            pl.write(": ")
            pl.write(ty)
        params.append(LspParamInfo(pl^, ty^, has_def))
    var label = fs.signature_text.copy()
    if label.byte_length() == 0:
        label = String("def ", fs.name, "(...)")
        if fs.return_type.byte_length() > 0:
            label.write(" -> ")
            label.write(fs.return_type)
    return LspSignatureInfo(label^, None, params^, DeclId.INVALID)


# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:resolveOverload
def _compute_signature_help_impl(
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    extra_locals: List[CompletionLocalBinding],
    receiver_type_override: String,
    sem_snapshot: LspSemanticSnapshot,
    module_name: String,
    rctx_opt: Optional[MutPointer[ResolverContext, MutUnsafeUntrackedOrigin]],
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
) -> Optional[LspSignatureHelp]:
    """Compute LSP `SignatureHelp` with overload selection and `activeParameter`.
    """
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return None
    var cursor = Int(off_opt.value())
    var bs = src.as_bytes()
    var n = len(bs)
    if cursor < 0 or cursor > n:
        return None
    var cur_le = cursor
    while cur_le < n and bs[cur_le] != UInt8(ord("\n")):
        cur_le += 1
    var eff_ml_spans = ml_spans_opt.value() if ml_spans_opt else FrozenArc[
        MlSpansIndex
    ](build_ml_spans_index(bs, cur_le))
    var eff_ml_opt = Optional(eff_ml_spans)
    if _is_byte_in_string_or_comment(
        bs, cursor, exclude_open_start=True, ml_spans_opt=eff_ml_opt
    ):
        return None

    var binfo = extract_enclosing_block_slice(
        src, cursor, ml_spans_opt=eff_ml_opt
    )
    var call_ctx = _find_enclosing_call_context(src, bs, binfo[0], cursor)
    if not call_ctx[0]:
        return None

    var callee_name = call_ctx[1]
    var callee_recv = call_ctx[2]
    var pos_count = call_ctx[3]
    var used_kw = call_ctx[4].copy()
    var active_param = pos_count + len(used_kw)
    var cur_kw = _current_arg_kw_name(src, bs, binfo[0], cursor)

    var locals_list = scan_block_locals(
        src, binfo[0], cursor, binfo[3], extra_locals
    )
    var is_method = callee_recv.byte_length() > 0
    var recv_type = String("")
    if is_method:
        if receiver_type_override.byte_length() > 0:
            recv_type = _unwrap_snap_alias_sem_ref(
                receiver_type_override, sem_snapshot
            )
        elif callee_recv == "self" and binfo[3].byte_length() > 0:
            recv_type = _unwrap_snap_alias_sem_ref(binfo[3], sem_snapshot)
        else:
            recv_type = _unwrap_snap_alias_sem_ref(
                _lookup_local_type(locals_list, callee_recv), sem_snapshot
            )
            if recv_type.byte_length() == 0:
                recv_type = _unwrap_snap_alias_sem_ref(
                    callee_recv, sem_snapshot
                )

    var sigs = List[LspSignatureInfo]()
    var decl_sigs = List[DeclSignature]()

    if is_method:
        for i in range(len(item_tree.items)):
            ref it = item_tree.items[i]
            if (
                it.kind == ItemKind.STRUCT
                or it.kind == ItemKind.TRAIT
                or it.kind == ItemKind.ENUM
                or it.kind == ItemKind.UNION
                or it.kind == ItemKind.EXTENSION
            ) and _strip_generic_args(interner.resolve(it.name)) == recv_type:
                var kids = item_tree.children_of(i)
                for k in range(len(kids)):
                    var kidx = kids[k]
                    ref kit = item_tree.items[kidx]
                    if (
                        kit.kind == ItemKind.FUNC
                        and interner.resolve(kit.name) == callee_name
                    ):
                        var sres = build_decl_signature_from_cst(
                            tree.arena[],
                            kit,
                            interner,
                            DeclId(UInt32(kidx)),
                            recv_type,
                            True,
                        )
                        if sres.is_known():
                            decl_sigs.append(sres.value.value().copy())
                            sigs.append(
                                _sig_to_lsp_sig_info(sres.value.value(), True)
                            )
        if len(sigs) == 0 and sem_snapshot.valid:
            var mkey = String(recv_type, ".", callee_name)
            if case .some(sn_sigs) = sem_snapshot.local_fn_sigs.find(mkey):
                for si in range(len(sn_sigs)):
                    sigs.append(_snap_sig_to_lsp_sig_info(sn_sigs[si], True))
        if case .some(img) = base_image:
            var rmatches = img.lookup_decls_by_name_global(recv_type)
            for ri in range(len(rmatches)):
                var owner_idx = _follow_base_alias_chain(img, rmatches[ri].raw)
                if case .some(orec) = img.decl_record(owner_idx):
                    var cands = img.lookup_decls_by_name(
                        orec.module_id, callee_name
                    )
                    for ci in range(len(cands)):
                        if case .some(crec) = img.decl_record(cands[ci].raw):
                            if (
                                crec.parent_decl == owner_idx
                                and crec.kind == CoreDeclKind.FN.code
                            ):
                                var sres = build_decl_signature_from_base_image(
                                    img, cands[ci]
                                )
                                if sres.is_known():
                                    decl_sigs.append(sres.value.value().copy())
                                    sigs.append(
                                        _sig_to_lsp_sig_info(
                                            sres.value.value(), True
                                        )
                                    )
    else:
        for i in range(len(item_tree.items)):
            ref it = item_tree.items[i]
            if it.parent_idx >= 0 or interner.resolve(it.name) != callee_name:
                continue
            if it.kind == ItemKind.FUNC:
                var sres = build_decl_signature_from_cst(
                    tree.arena[], it, interner, DeclId(UInt32(i))
                )
                if sres.is_known():
                    decl_sigs.append(sres.value.value().copy())
                    sigs.append(_sig_to_lsp_sig_info(sres.value.value(), False))
            elif it.kind == ItemKind.STRUCT:
                var lres = build_struct_layout_from_cst(
                    tree.arena[], it, interner, DeclId(UInt32(i))
                )
                if lres.is_known():
                    ref layout = lres.value.value()
                    for si in range(len(layout.synthesized_methods)):
                        if layout.synthesized_methods[si].signature.is_init:
                            decl_sigs.append(
                                layout.synthesized_methods[si].signature.copy()
                            )
                            sigs.append(
                                _sig_to_lsp_sig_info(
                                    layout.synthesized_methods[si].signature,
                                    True,
                                )
                            )
                var kids = item_tree.children_of(i)
                for k in range(len(kids)):
                    ref kit = item_tree.items[kids[k]]
                    if (
                        kit.kind == ItemKind.FUNC
                        and interner.resolve(kit.name) == "__init__"
                    ):
                        var sres = build_decl_signature_from_cst(
                            tree.arena[],
                            kit,
                            interner,
                            DeclId(UInt32(kids[k])),
                            callee_name,
                            True,
                        )
                        if sres.is_known():
                            decl_sigs.append(sres.value.value().copy())
                            sigs.append(
                                _sig_to_lsp_sig_info(sres.value.value(), True)
                            )

        if len(sigs) == 0 and sem_snapshot.valid:
            if case .some(sn_sigs) = sem_snapshot.local_fn_sigs.find(
                callee_name
            ):
                for si in range(len(sn_sigs)):
                    sigs.append(_snap_sig_to_lsp_sig_info(sn_sigs[si], False))
            if len(sigs) == 0:
                var un = _unwrap_snap_alias_sem_ref(callee_name, sem_snapshot)
                if case .some(inits) = sem_snapshot.local_init_sigs.find(un):
                    for si in range(len(inits)):
                        sigs.append(_snap_sig_to_lsp_sig_info(inits[si], True))

        if len(sigs) == 0:
            if case .some(rcp) = rctx_opt:
                var mname = (
                    module_name if module_name.byte_length()
                    > 0 else String(PRELUDE_MODULE_NAME)
                )
                var sc_res = module_scope(rcp[], mname)
                if sc_res.is_known():
                    var rres = resolve_path(
                        rcp[], sc_res.value.value(), callee_name
                    )
                    if rres.is_known():
                        var syms = rres.value.value().copy()
                        for si in range(len(syms)):
                            ref sym = syms[si]
                            if (
                                sym.source_kind == SYMBOL_ORIGIN_SOURCE
                                and sym.item_index >= 0
                            ):
                                var tres = load_module_item_tree(
                                    rcp[], sym.file_id
                                )
                                var gt_opt = rcp[].green_tree_for_file(
                                    sym.file_id
                                )
                                if tres.is_known() and gt_opt:
                                    var tit = tres.value.value().copy()
                                    var idx = Int(sym.item_index)
                                    if (
                                        idx < len(tit.items)
                                        and tit.items[idx].kind == ItemKind.FUNC
                                    ):
                                        var item_copy = tit.items[idx].copy()
                                        var tmp_int = StringInterner()
                                        item_copy.name = tmp_int.intern(
                                            rcp[].sym_name(item_copy.name)
                                        )
                                        var sres = (
                                            build_decl_signature_from_cst(
                                                gt_opt.value().arena[],
                                                item_copy,
                                                tmp_int,
                                                sym.decl_id,
                                            )
                                        )
                                        if sres.is_known():
                                            decl_sigs.append(
                                                sres.value.value().copy()
                                            )
                                            sigs.append(
                                                _sig_to_lsp_sig_info(
                                                    sres.value.value(), False
                                                )
                                            )
                            elif (
                                sym.source_kind == SYMBOL_ORIGIN_BASE
                                and sym.base_decl_idx != INVALID_RAW_ID
                            ):
                                if case .some(img) = base_image:
                                    var sres = (
                                        build_decl_signature_from_base_image(
                                            img, DeclId(sym.base_decl_idx)
                                        )
                                    )
                                    if sres.is_known():
                                        decl_sigs.append(
                                            sres.value.value().copy()
                                        )
                                        sigs.append(
                                            _sig_to_lsp_sig_info(
                                                sres.value.value(), False
                                            )
                                        )

        if len(sigs) == 0:
            if case .some(img) = base_image:
                var matches = img.lookup_decls_by_name_global(callee_name)
                for mi in range(len(matches)):
                    var did = _follow_base_alias_chain(img, matches[mi].raw)
                    if case .some(rec) = img.decl_record(did):
                        if rec.kind == CoreDeclKind.FN.code:
                            var sres = build_decl_signature_from_base_image(
                                img, DeclId(did)
                            )
                            if sres.is_known():
                                decl_sigs.append(sres.value.value().copy())
                                sigs.append(
                                    _sig_to_lsp_sig_info(
                                        sres.value.value(), False
                                    )
                                )
                        elif rec.kind == CoreDeclKind.STRUCT.code:
                            var inits = img.lookup_decls_by_name(
                                rec.module_id, "__init__"
                            )
                            for ii in range(len(inits)):
                                if case .some(irec) = img.decl_record(
                                    inits[ii].raw
                                ):
                                    if irec.parent_decl == did:
                                        var sres = build_decl_signature_from_base_image(
                                            img, inits[ii]
                                        )
                                        if sres.is_known():
                                            decl_sigs.append(
                                                sres.value.value().copy()
                                            )
                                            sigs.append(
                                                _sig_to_lsp_sig_info(
                                                    sres.value.value(), True
                                                )
                                            )

    if len(sigs) == 0:
        return None

    # First consult `mo_v4.sema_overload.resolve_overload_set` using call-site arity, kwargs, and arg types.
    var active_sig = 0
    var overload_picked = False
    if len(decl_sigs) > 1 and len(decl_sigs) == len(sigs):
        var call_args = _extract_call_args_before_cursor(
            src, bs, binfo[0], cursor
        )
        var c_kws = call_args[0].copy()
        var c_exprs = call_args[1].copy()
        if len(c_exprs) > 0:
            var types = CoreTypeStore()
            var params = ParamExprStore()
            var strings = StringInterner()
            var state = InferenceState()
            var cands = List[OverloadCandidate](capacity=len(decl_sigs))
            for di in range(len(decl_sigs)):
                var sc = decl_sigs[di].copy()
                for ai in range(len(sc.args)):
                    if (
                        not sc.args[ai].is_self
                        and sc.args[ai].type_name.byte_length() > 0
                    ):
                        sc.args[ai].type_id = _intern_sem_type_ref(
                            sc.args[ai].type_name, types, strings, sem_snapshot
                        )
                cands.append(OverloadCandidate(sc^, DeclId(UInt32(di))))
            var operands = List[CallOperand](capacity=len(c_exprs))
            for oi in range(len(c_exprs)):
                var ty = _infer_sem_arg_type_ref(
                    c_exprs[oi], locals_list, sem_snapshot, types, strings
                )
                operands.append(CallOperand(type_id=ty, name_str=c_kws[oi]))
            var ores = resolve_overload_set(
                callee_name,
                cands,
                operands,
                state,
                types,
                params,
                strings,
                syntax=CallSyntax.METHOD_CALL if is_method else CallSyntax.DIRECT_CALL,
                has_self_operand=False,
            )
            if ores.kind == OverloadResolutionKind.SELECTED:
                if case .some(ref win) = ores.selected:
                    var widx = Int(win.decl_id.raw)
                    if widx >= 0 and widx < len(sigs):
                        active_sig = widx
                        overload_picked = True

    if not overload_picked:
        # Fallback: prefer kwarg match, then smallest arity >= active_param + 1.
        var best_score = 1_000_000
        for si in range(len(sigs)):
            ref s = sigs[si]
            var n_params = len(s.parameters)
            if cur_kw.byte_length() > 0:
                for pi in range(n_params):
                    var pl = s.parameters[pi].label
                    if pl.startswith(String(cur_kw, ":")) or pl == cur_kw:
                        active_sig = si
                        active_param = pi
                        best_score = -1
                        break
                if best_score < 0:
                    break
            if n_params > active_param:
                var score = n_params - active_param
                if score < best_score:
                    best_score = score
                    active_sig = si
            elif best_score == 1_000_000:
                active_sig = si
    elif cur_kw.byte_length() > 0:
        for pi in range(len(sigs[active_sig].parameters)):
            var pl = sigs[active_sig].parameters[pi].label
            if pl.startswith(String(cur_kw, ":")) or pl == cur_kw:
                active_param = pi
                break

    if (
        active_param >= len(sigs[active_sig].parameters)
        and len(sigs[active_sig].parameters) > 0
    ):
        active_param = len(sigs[active_sig].parameters) - 1

    return Optional(LspSignatureHelp(sigs^, active_sig, active_param))


def compute_signature_help(
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage] = None,
    extra_locals: List[CompletionLocalBinding] = List[CompletionLocalBinding](),
    receiver_type_override: String = "",
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> Optional[LspSignatureHelp]:
    """Compute LSP `SignatureHelp` with overload selection and `activeParameter`.
    """
    if case .some(ref snap) = sem_snapshot:
        return _compute_signature_help_impl(
            src,
            line_index,
            pos,
            tree,
            item_tree,
            interner,
            base_image,
            extra_locals,
            receiver_type_override,
            snap,
            String(""),
            None,
        )
    var empty_snap = LspSemanticSnapshot()
    return _compute_signature_help_impl(
        src,
        line_index,
        pos,
        tree,
        item_tree,
        interner,
        base_image,
        extra_locals,
        receiver_type_override,
        empty_snap,
        String(""),
        None,
    )


def compute_signature_help_with_ctx(
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    mut rctx: ResolverContext,
    module_name: String = "",
    base_image: Optional[FrozenBaseImage] = None,
    extra_locals: List[CompletionLocalBinding] = List[CompletionLocalBinding](),
    receiver_type_override: String = "",
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> Optional[LspSignatureHelp]:
    """Compute LSP `SignatureHelp` with cross-file `ResolverContext` fallback for imports/aliases.
    """
    var rctx_ptr = Pointer(to=rctx).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    if case .some(ref snap) = sem_snapshot:
        return _compute_signature_help_impl(
            src,
            line_index,
            pos,
            tree,
            item_tree,
            interner,
            base_image,
            extra_locals,
            receiver_type_override,
            snap,
            module_name,
            Optional(rctx_ptr),
        )
    var empty_snap = LspSemanticSnapshot()
    return _compute_signature_help_impl(
        src,
        line_index,
        pos,
        tree,
        item_tree,
        interner,
        base_image,
        extra_locals,
        receiver_type_override,
        empty_snap,
        module_name,
        Optional(rctx_ptr),
    )


def compute_signature_help_with_ctx_snap(
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    mut rctx: ResolverContext,
    sem_snapshot: LspSemanticSnapshot,
    module_name: String = "",
    base_image: Optional[FrozenBaseImage] = None,
    extra_locals: List[CompletionLocalBinding] = List[CompletionLocalBinding](),
    receiver_type_override: String = "",
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
) -> Optional[LspSignatureHelp]:
    """Zero-copy variant of `compute_signature_help_with_ctx` borrowing `sem_snapshot`.
    """
    var rctx_ptr = Pointer(to=rctx).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    return _compute_signature_help_impl(
        src,
        line_index,
        pos,
        tree,
        item_tree,
        interner,
        base_image,
        extra_locals,
        receiver_type_override,
        sem_snapshot,
        module_name,
        Optional(rctx_ptr),
        ml_spans_opt,
    )


# ---------------------------------------------------------------------------
# 2. `inlayHints` (inferred local `var` types + call parameter names)
# ---------------------------------------------------------------------------


def _infer_rhs_type_for_hint(
    rhs_raw: String,
    locals_list: List[CompletionLocalBinding],
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> String:
    var rhs = _trim_ws(rhs_raw)
    var n = rhs.byte_length()
    if n == 0:
        return String("")
    var bs = rhs.as_bytes()
    if bs[0] == UInt8(ord('"')) or bs[0] == UInt8(ord("'")):
        return String("String")
    if rhs == "True" or rhs == "False":
        return String("Bool")
    if rhs == "None":
        return String("NoneType")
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

    # Field access `obj.field`
    if case .some(dot_idx) = rhs.find("."):
        if dot_idx > 0 and dot_idx + 1 < n and not ("(" in rhs):
            var obj_nm = _trim_ws(String(rhs[byte=0:dot_idx]))
            var fld_nm = _trim_ws(String(rhs[byte = dot_idx + 1 :]))
            var obj_ty = _unwrap_snap_alias_sem(
                _lookup_local_type(locals_list, obj_nm), sem_snapshot
            )
            if obj_ty.byte_length() > 0:
                var fty = _lookup_field_type_on_type(
                    obj_ty, fld_nm, tree, item_tree, interner, base_image
                )
                if fty.byte_length() == 0:
                    if case .some(ref snap) = sem_snapshot:
                        if snap.valid:
                            if case .some(ms) = snap.lookup_member(
                                obj_ty, fld_nm
                            ):
                                fty = ms.type_name.copy()
                if fty.byte_length() > 0:
                    return fty^

    # Call or constructor `foo(...)` or `Type[T](...)`
    var head_end = 0
    while head_end < n and _is_ident_char(bs[head_end]):
        head_end += 1
    if head_end > 0:
        var head = String(rhs[byte=0:head_end])
        if head_end == n:
            var lt = _lookup_local_type(locals_list, head)
            if lt.byte_length() > 0:
                return lt^
            if case .some(ref snap) = sem_snapshot:
                if snap.valid:
                    return snap.lookup_symbol_type(head)
            return String("")
        var after = head_end
        while after < n and (
            bs[after] == UInt8(ord(" ")) or bs[after] == UInt8(ord("\t"))
        ):
            after += 1
        if after < n and (
            bs[after] == UInt8(ord("[")) or bs[after] == UInt8(ord("("))
        ):
            # Keep generic args for constructor hints like `List[Int]()`.
            if bs[after] == UInt8(ord("[")):
                var close_b = after + 1
                var bd = 1
                while close_b < n and bd > 0:
                    if bs[close_b] == UInt8(ord("[")):
                        bd += 1
                    elif bs[close_b] == UInt8(ord("]")):
                        bd -= 1
                    close_b += 1
                var h0 = head.as_bytes()[0]
                if h0 >= UInt8(ord("A")) and h0 <= UInt8(ord("Z")):
                    return String(rhs[byte=0:close_b])
            var h0 = head.as_bytes()[0]
            if h0 >= UInt8(ord("A")) and h0 <= UInt8(ord("Z")):
                return head^
            if case .some(ref snap) = sem_snapshot:
                if snap.valid:
                    if case .some(fsigs) = snap.local_fn_sigs.find(head):
                        if (
                            len(fsigs) > 0
                            and fsigs[0].return_type.byte_length() > 0
                        ):
                            return fsigs[0].return_type.copy()
            var ret = _lookup_fn_return_type(
                head, tree, item_tree, interner, base_image
            )
            if ret.byte_length() > 0:
                return ret^
    return String("")


def _lookup_callee_param_names(
    callee_name: String,
    recv_name: String,
    locals_list: List[CompletionLocalBinding],
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> List[String]:
    var names = List[String]()
    var is_method = recv_name.byte_length() > 0
    var recv_type = String("")
    if is_method:
        recv_type = _unwrap_snap_alias_sem(
            _lookup_local_type(locals_list, recv_name), sem_snapshot
        )
        if recv_type.byte_length() == 0:
            recv_type = _unwrap_snap_alias_sem(recv_name, sem_snapshot)

    if is_method:
        for i in range(len(item_tree.items)):
            ref it = item_tree.items[i]
            if (
                it.kind == ItemKind.STRUCT
                or it.kind == ItemKind.TRAIT
                or it.kind == ItemKind.ENUM
                or it.kind == ItemKind.UNION
                or it.kind == ItemKind.EXTENSION
            ) and _strip_generic_args(interner.resolve(it.name)) == recv_type:
                var kids = item_tree.children_of(i)
                for k in range(len(kids)):
                    ref kit = item_tree.items[kids[k]]
                    if (
                        kit.kind == ItemKind.FUNC
                        and interner.resolve(kit.name) == callee_name
                    ):
                        var sres = build_decl_signature_from_cst(
                            tree.arena[],
                            kit,
                            interner,
                            DeclId(UInt32(kids[k])),
                            recv_type,
                            True,
                        )
                        if sres.is_known():
                            ref args = sres.value.value().args
                            for ai in range(len(args)):
                                if args[ai].is_self or (
                                    ai == 0 and args[ai].name == "self"
                                ):
                                    continue
                                names.append(args[ai].name.copy())
                            return names^
        if case .some(ref snap) = sem_snapshot:
            if snap.valid:
                if case .some(ms) = snap.lookup_member(recv_type, callee_name):
                    for ai in range(len(ms.arg_names)):
                        if ai == 0 and ms.arg_names[ai] == "self":
                            continue
                        names.append(ms.arg_names[ai].copy())
                    if len(names) > 0:
                        return names^
    else:
        for i in range(len(item_tree.items)):
            ref it = item_tree.items[i]
            if it.parent_idx >= 0 or interner.resolve(it.name) != callee_name:
                continue
            if it.kind == ItemKind.FUNC:
                var sres = build_decl_signature_from_cst(
                    tree.arena[], it, interner, DeclId(UInt32(i))
                )
                if sres.is_known():
                    ref args = sres.value.value().args
                    for ai in range(len(args)):
                        if args[ai].is_self:
                            continue
                        names.append(args[ai].name.copy())
                    return names^
            elif it.kind == ItemKind.STRUCT:
                var lres = build_struct_layout_from_cst(
                    tree.arena[], it, interner, DeclId(UInt32(i))
                )
                if lres.is_known():
                    ref layout = lres.value.value()
                    for si in range(len(layout.synthesized_methods)):
                        if layout.synthesized_methods[si].signature.is_init:
                            ref args = layout.synthesized_methods[
                                si
                            ].signature.args
                            for ai in range(len(args)):
                                if args[ai].is_self or (
                                    ai == 0 and args[ai].name == "self"
                                ):
                                    continue
                                names.append(args[ai].name.copy())
                            return names^
        if case .some(ref snap) = sem_snapshot:
            if snap.valid:
                if case .some(fsigs) = snap.local_fn_sigs.find(callee_name):
                    if len(fsigs) > 0:
                        for ai in range(len(fsigs[0].arg_names)):
                            names.append(fsigs[0].arg_names[ai].copy())
                        return names^

    if case .some(img) = base_image:
        if not is_method:
            var matches = img.lookup_decls_by_name_global(callee_name)
            for mi in range(len(matches)):
                var did = _follow_base_alias_chain(img, matches[mi].raw)
                if case .some(rec) = img.decl_record(did):
                    if rec.kind == CoreDeclKind.FN.code:
                        var args = img.decl_args(did)
                        for ai in range(len(args)):
                            if (args[ai].flags & ARG_SPEC_SELF) != 0 or (
                                args[ai].flags & ARG_SPEC_IMPLICIT
                            ) != 0:
                                continue
                            names.append(String(img.get_str(args[ai].name_sym)))
                        return names^
    return names^


def _line_starts_with_ascii_lit(
    bs: Span[UInt8, _], start: Int, end: Int, lit: StaticString
) -> Bool:
    var lb = lit.as_bytes()
    var ln = len(lb)
    if end - start < ln:
        return False
    for i in range(ln):
        if bs[start + i] != lb[i]:
            return False
    return True


def compute_inlay_hints(
    src: String,
    line_index: FileLineIndex,
    range_filter: LspRange,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage] = None,
    type_hints_override: List[CompletionLocalBinding] = List[
        CompletionLocalBinding
    ](),
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> List[LspInlayHint]:
    """Compute LSP `InlayHint[]` for inferred local `var` types and call parameter names.
    """
    var hints = List[LspInlayHint]()
    if range_filter.end.line < range_filter.start.line:
        return hints^
    var bs = src.as_bytes()
    var n = len(bs)
    if n == 0:
        return hints^
    var locals_list = List[CompletionLocalBinding]()
    for i in range(len(type_hints_override)):
        locals_list.append(type_hints_override[i].copy())

    # Jump to the enclosing function overlapping `range_filter.start.line` so
    # windowed queries on large files never scan/allocate unrelated declarations.
    var pos = 0
    var line_no: UInt32 = 0
    if range_filter.start.line > UInt32(0):
        var range_start_byte = Int(
            line_index.byte_offset_from_utf16(
                src, LspPosition(range_filter.start.line, UInt32(0))
            )
        )
        var binfo = extract_enclosing_block_slice(src, range_start_byte)
        if binfo[0] > 0:
            pos = binfo[0]
            line_no = line_index.utf16_pos(src, UInt32(pos)).line
    while pos < n:
        if line_no > range_filter.end.line:
            break
        var nl = pos
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        var in_range = (
            line_no >= range_filter.start.line
            and line_no <= range_filter.end.line
        )
        var first_nb = pos
        while first_nb < nl and (
            bs[first_nb] == UInt8(ord(" ")) or bs[first_nb] == UInt8(ord("\t"))
        ):
            first_nb += 1
        if first_nb >= nl or bs[first_nb] == UInt8(ord("#")):
            pos = nl + 1
            line_no += UInt32(1)
            continue
        # Outside the target window, skip lines that cannot reset fn scope or bind a `var`.
        if not in_range:
            var maybe_fn = first_nb == pos and (
                _line_starts_with_ascii_lit(bs, first_nb, nl, "def ")
                or _line_starts_with_ascii_lit(bs, first_nb, nl, "fn ")
                or _line_starts_with_ascii_lit(bs, first_nb, nl, "async def ")
                or _line_starts_with_ascii_lit(bs, first_nb, nl, "async fn ")
            )
            var maybe_var = _line_starts_with_ascii_lit(
                bs, first_nb, nl, "var "
            )
            if not maybe_fn and not maybe_var:
                pos = nl + 1
                line_no += UInt32(1)
                continue

        var line = String(src[byte=pos:nl])
        var trimmed = _trim_ws(line)

        if trimmed.byte_length() > 0 and not trimmed.startswith("#"):
            # Track function scope resets at col-0 `def`/`fn`.
            var lead_ind = _line_indent_cols(bs, pos, nl)
            if lead_ind == 0 and (
                trimmed.startswith("def ")
                or trimmed.startswith("fn ")
                or trimmed.startswith("async def ")
                or trimmed.startswith("async fn ")
            ):
                locals_list = List[CompletionLocalBinding]()
                for i in range(len(type_hints_override)):
                    locals_list.append(type_hints_override[i].copy())
                var b_locals = scan_block_locals(src, pos, nl + 1, String(""))
                for i in range(len(b_locals)):
                    locals_list.append(b_locals[i].copy())

            # 1. Local `var x = <expr>` without explicit `: Type` annotation.
            if trimmed.startswith("var ") and not trimmed.startswith(
                "var self"
            ):
                var kw_off = 0
                while pos + kw_off < nl and (
                    bs[pos + kw_off] == UInt8(ord(" "))
                    or bs[pos + kw_off] == UInt8(ord("\t"))
                ):
                    kw_off += 1
                var nm_start = pos + kw_off + 4
                while nm_start < nl and (
                    bs[nm_start] == UInt8(ord(" "))
                    or bs[nm_start] == UInt8(ord("\t"))
                ):
                    nm_start += 1
                var nm_end = nm_start
                while nm_end < nl and _is_ident_char(bs[nm_end]):
                    nm_end += 1
                if nm_end > nm_start:
                    var vname = String(src[byte=nm_start:nm_end])
                    var after_nm = _trim_ws(String(src[byte=nm_end:nl]))
                    if after_nm.startswith(":") and lead_ind > 0:
                        var vtype = _parse_type_expr_from_annotation(
                            String(after_nm[byte=1:])
                        )
                        locals_list.append(
                            CompletionLocalBinding(
                                vname, vtype, False, False, UInt32(pos)
                            )
                        )
                    elif after_nm.startswith("=") and not after_nm.startswith(
                        "=="
                    ):
                        var rhs = String(after_nm[byte=1:])
                        var inf_ty = _lookup_local_type(
                            type_hints_override, vname
                        )
                        if inf_ty.byte_length() == 0:
                            inf_ty = _infer_rhs_type_for_hint(
                                rhs,
                                locals_list,
                                tree,
                                item_tree,
                                interner,
                                base_image,
                                sem_snapshot,
                            )
                        if inf_ty.byte_length() > 0:
                            locals_list.append(
                                CompletionLocalBinding(
                                    vname, inf_ty, False, False, UInt32(pos)
                                )
                            )
                            if in_range and lead_ind > 0:
                                var hpos = line_index.utf16_pos(
                                    src, UInt32(nm_end)
                                )
                                if _pos_in_range(hpos, range_filter):
                                    hints.append(
                                        LspInlayHint(
                                            hpos,
                                            String(": ", inf_ty),
                                            LSP_INLAY_TYPE,
                                            False,
                                            False,
                                            Optional(
                                                String(
                                                    "Inferred type: ", inf_ty
                                                )
                                            ),
                                        )
                                    )

            # 2. Call argument parameter-name hints on non-declaration lines.
            var is_decl_hdr = (
                trimmed.startswith("def ")
                or trimmed.startswith("fn ")
                or trimmed.startswith("async def ")
                or trimmed.startswith("async fn ")
                or trimmed.startswith("struct ")
                or trimmed.startswith("trait ")
                or trimmed.startswith("enum ")
                or trimmed.startswith("union ")
                or trimmed.startswith("__extension ")
            )
            if in_range and not is_decl_hdr:
                var i = pos
                while i < nl:
                    var b = bs[i]
                    if b == UInt8(ord("#")):
                        break
                    if b == UInt8(ord('"')) or b == UInt8(ord("'")):
                        i = _skip_string_literal(bs, i, nl)
                        continue
                    if b == UInt8(ord("(")):
                        var cal_end = i
                        while cal_end > pos and (
                            bs[cal_end - 1] == UInt8(ord(" "))
                            or bs[cal_end - 1] == UInt8(ord("\t"))
                        ):
                            cal_end -= 1
                        var cal_start = cal_end
                        while cal_start > pos and _is_ident_char(
                            bs[cal_start - 1]
                        ):
                            cal_start -= 1
                        if cal_end > cal_start:
                            var cname = String(src[byte=cal_start:cal_end])
                            if not _is_mojo_keyword(cname) and cname != "print":
                                var recv = String("")
                                if cal_start > pos and bs[
                                    cal_start - 1
                                ] == UInt8(ord(".")):
                                    var re = cal_start - 1
                                    var rs = re
                                    while rs > pos and _is_ident_char(
                                        bs[rs - 1]
                                    ):
                                        rs -= 1
                                    if rs < re:
                                        recv = String(src[byte=rs:re])
                                var close_p = -1
                                var pd = 1
                                var j = i + 1
                                while j < nl and pd > 0:
                                    var jb = bs[j]
                                    if jb == UInt8(ord('"')) or jb == UInt8(
                                        ord("'")
                                    ):
                                        j = _skip_string_literal(bs, j, nl)
                                        continue
                                    if jb == UInt8(ord("(")):
                                        pd += 1
                                    elif jb == UInt8(ord(")")):
                                        pd -= 1
                                        if pd == 0:
                                            close_p = j
                                            break
                                    j += 1
                                if close_p > i + 1:
                                    var pnames = _lookup_callee_param_names(
                                        cname,
                                        recv,
                                        locals_list,
                                        tree,
                                        item_tree,
                                        interner,
                                        base_image,
                                        sem_snapshot,
                                    )
                                    if len(pnames) > 0:
                                        var arg_s = i + 1
                                        var arg_idx = 0
                                        var sub_p = 0
                                        var sub_b = 0
                                        var k = i + 1
                                        while k <= close_p:
                                            var at_c = k == close_p
                                            var kb: UInt8 = UInt8(
                                                ord(",")
                                            ) if at_c else bs[k]
                                            if not at_c:
                                                if kb == UInt8(
                                                    ord('"')
                                                ) or kb == UInt8(ord("'")):
                                                    k = _skip_string_literal(
                                                        bs, k, close_p
                                                    )
                                                    continue
                                                if kb == UInt8(ord("(")):
                                                    sub_p += 1
                                                elif (
                                                    kb == UInt8(ord(")"))
                                                    and sub_p > 0
                                                ):
                                                    sub_p -= 1
                                                elif kb == UInt8(ord("[")):
                                                    sub_b += 1
                                                elif (
                                                    kb == UInt8(ord("]"))
                                                    and sub_b > 0
                                                ):
                                                    sub_b -= 1
                                            if (
                                                sub_p == 0
                                                and sub_b == 0
                                                and kb == UInt8(ord(","))
                                            ):
                                                var as_trim = arg_s
                                                while as_trim < k and (
                                                    bs[as_trim]
                                                    == UInt8(ord(" "))
                                                    or bs[as_trim]
                                                    == UInt8(ord("\t"))
                                                ):
                                                    as_trim += 1
                                                var seg = _trim_ws(
                                                    String(src[byte=as_trim:k])
                                                )
                                                var is_kw = False
                                                var sbs = seg.as_bytes()
                                                for si in range(len(sbs)):
                                                    if sbs[si] == UInt8(
                                                        ord("=")
                                                    ):
                                                        var is_cmp = (
                                                            si > 0
                                                            and (
                                                                sbs[si - 1]
                                                                == UInt8(
                                                                    ord("!")
                                                                )
                                                                or sbs[si - 1]
                                                                == UInt8(
                                                                    ord("<")
                                                                )
                                                                or sbs[si - 1]
                                                                == UInt8(
                                                                    ord(">")
                                                                )
                                                                or sbs[si - 1]
                                                                == UInt8(
                                                                    ord("=")
                                                                )
                                                            )
                                                        ) or (
                                                            si + 1 < len(sbs)
                                                            and sbs[si + 1]
                                                            == UInt8(ord("="))
                                                        )
                                                        if not is_cmp:
                                                            is_kw = True
                                                        break
                                                if (
                                                    seg.byte_length() > 0
                                                    and not is_kw
                                                    and arg_idx < len(pnames)
                                                ):
                                                    var pn = pnames[arg_idx]
                                                    if (
                                                        pn.byte_length() > 0
                                                        and seg != pn
                                                    ):
                                                        var apos = line_index.utf16_pos(
                                                            src, UInt32(as_trim)
                                                        )
                                                        if _pos_in_range(
                                                            apos, range_filter
                                                        ):
                                                            hints.append(
                                                                LspInlayHint(
                                                                    apos,
                                                                    String(
                                                                        pn, ": "
                                                                    ),
                                                                    LSP_INLAY_PARAMETER,
                                                                    False,
                                                                    False,
                                                                    None,
                                                                )
                                                            )
                                                arg_idx += 1
                                                arg_s = k + 1
                                            k += 1
                    i += 1
        pos = nl + 1
        line_no += UInt32(1)
    return hints^


# ---------------------------------------------------------------------------
# 3. `document_highlight` & `workspace_references`
# ---------------------------------------------------------------------------


def _is_write_occurrence(
    bs: Span[UInt8, _],
    tok_start: Int,
    tok_end: Int,
    line_start: Int,
    line_end: Int,
) -> Bool:
    """Classify identifier token occurrence as WRITE vs READ."""
    # Check declaration keyword immediately preceding token (`var`, `def`, `fn`, `struct`, etc.),
    # skipping an optional leading backtick for quoted decl names such as ``def `copy`():``.
    var p = tok_start
    if p > line_start and bs[p - 1] == UInt8(ord("`")):
        p -= 1
    while p > line_start and (
        bs[p - 1] == UInt8(ord(" ")) or bs[p - 1] == UInt8(ord("\t"))
    ):
        p -= 1
    var kw_e = p
    while p > line_start and _is_ident_char(bs[p - 1]):
        p -= 1
    if kw_e > p:
        var prev_len = kw_e - p
        if (
            (
                prev_len == 3
                and bs[p] == UInt8(ord("v"))
                and bs[p + 1] == UInt8(ord("a"))
                and bs[p + 2] == UInt8(ord("r"))
            )
            or (
                prev_len == 3
                and bs[p] == UInt8(ord("d"))
                and bs[p + 1] == UInt8(ord("e"))
                and bs[p + 2] == UInt8(ord("f"))
            )
            or (
                prev_len == 2
                and bs[p] == UInt8(ord("f"))
                and bs[p + 1] == UInt8(ord("n"))
            )
            or (
                prev_len == 3
                and bs[p] == UInt8(ord("f"))
                and bs[p + 1] == UInt8(ord("o"))
                and bs[p + 2] == UInt8(ord("r"))
            )
            or (
                prev_len == 2
                and bs[p] == UInt8(ord("a"))
                and bs[p + 1] == UInt8(ord("s"))
            )
            or (
                prev_len == 5
                and bs[p] == UInt8(ord("a"))
                and bs[p + 1] == UInt8(ord("l"))
                and bs[p + 2] == UInt8(ord("i"))
                and bs[p + 3] == UInt8(ord("a"))
                and bs[p + 4] == UInt8(ord("s"))
            )
            or (
                prev_len == 6
                and bs[p] == UInt8(ord("s"))
                and bs[p + 1] == UInt8(ord("t"))
                and bs[p + 2] == UInt8(ord("r"))
                and bs[p + 3] == UInt8(ord("u"))
                and bs[p + 4] == UInt8(ord("c"))
                and bs[p + 5] == UInt8(ord("t"))
            )
            or (
                prev_len == 5
                and bs[p] == UInt8(ord("t"))
                and bs[p + 1] == UInt8(ord("r"))
                and bs[p + 2] == UInt8(ord("a"))
                and bs[p + 3] == UInt8(ord("i"))
                and bs[p + 4] == UInt8(ord("t"))
            )
            or (
                prev_len == 4
                and bs[p] == UInt8(ord("e"))
                and bs[p + 1] == UInt8(ord("n"))
                and bs[p + 2] == UInt8(ord("u"))
                and bs[p + 3] == UInt8(ord("m"))
            )
            or (
                prev_len == 5
                and bs[p] == UInt8(ord("u"))
                and bs[p + 1] == UInt8(ord("n"))
                and bs[p + 2] == UInt8(ord("i"))
                and bs[p + 3] == UInt8(ord("o"))
                and bs[p + 4] == UInt8(ord("n"))
            )
            or (
                prev_len == 8
                and bs[p] == UInt8(ord("c"))
                and bs[p + 1] == UInt8(ord("o"))
                and bs[p + 2] == UInt8(ord("m"))
                and bs[p + 3] == UInt8(ord("p"))
                and bs[p + 4] == UInt8(ord("t"))
                and bs[p + 5] == UInt8(ord("i"))
                and bs[p + 6] == UInt8(ord("m"))
                and bs[p + 7] == UInt8(ord("e"))
            )
        ):
            return True

    # Check assignment operator immediately after token (`=`, `+=`, `-=`, etc., NOT `==`),
    # skipping an optional trailing backtick.
    var q = tok_end
    if q < line_end and bs[q] == UInt8(ord("`")):
        q += 1
    while q < line_end and (
        bs[q] == UInt8(ord(" ")) or bs[q] == UInt8(ord("\t"))
    ):
        q += 1
    if q < line_end:
        var c = bs[q]
        if c == UInt8(ord("=")):
            var is_eq_eq = q + 1 < line_end and bs[q + 1] == UInt8(ord("="))
            if not is_eq_eq:
                return True
        if (
            (
                c == UInt8(ord("+"))
                or c == UInt8(ord("-"))
                or c == UInt8(ord("*"))
                or c == UInt8(ord("/"))
                or c == UInt8(ord("%"))
                or c == UInt8(ord("&"))
                or c == UInt8(ord("|"))
                or c == UInt8(ord("^"))
            )
            and q + 1 < line_end
            and bs[q + 1] == UInt8(ord("="))
        ):
            return True
    return False


def _is_fn_local_symbol(
    src: String, block_start: Int, block_end: Int, name: String
) -> Bool:
    var locals_list = scan_block_locals(src, block_start, block_end, String(""))
    for i in range(len(locals_list)):
        if locals_list[i].name == name:
            return True
    return False


def _find_token_occurrences_in_slice(
    src: String,
    line_index: FileLineIndex,
    slice_start: Int,
    slice_end: Int,
    target_name: String,
    member_only: Bool,
    exclude_member_access: Bool,
    dot_offsets: Set[Int],
) -> List[Tuple[LspRange, Int]]:
    var out = List[Tuple[LspRange, Int]]()
    var bs = src.as_bytes()
    var n = min(slice_end, len(bs))
    var target_bs = target_name.as_bytes()
    var tlen = len(target_bs)
    if tlen == 0:
        return out^

    var i = slice_start
    var ls = slice_start
    while ls > 0 and bs[ls - 1] != UInt8(ord("\n")):
        ls -= 1
    while i < n:
        var b = bs[i]
        if b == UInt8(ord("\n")):
            ls = i + 1
            i += 1
            continue
        if b == UInt8(ord("#")):
            while i < n and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        var str_pref = _match_str_prefix_sf(bs, i, n)
        if str_pref[0]:
            i = _skip_string_literal_at(bs, i + str_pref[1], n, str_pref[2])
            continue
        if _is_number_start(bs, i, n):
            i = _skip_number_literal(bs, i, n)
            continue
        if _is_ident_start(b):
            var s = i
            i += 1
            while i < n and _is_ident_char(bs[i]):
                i += 1
            if i - s == tlen:
                var eq = True
                for j in range(tlen):
                    if bs[s + j] != target_bs[j]:
                        eq = False
                        break
                if eq:
                    var is_member = s in dot_offsets
                    if member_only and not is_member:
                        continue
                    if exclude_member_access and is_member:
                        continue
                    var le = i
                    while le < n and bs[le] != UInt8(ord("\n")):
                        le += 1
                    var kind = LSP_HIGHLIGHT_WRITE if _is_write_occurrence(
                        bs, s, i, ls, le
                    ) else LSP_HIGHLIGHT_READ
                    var rng = line_index.utf16_range(src, UInt32(s), UInt32(i))
                    out.append((rng, kind))
            continue
        i += 1
    return out^


def _is_top_level_decl_name(
    item_tree: ItemTree, interner: StringInterner, name: String
) -> Bool:
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if (
            it.parent_idx < 0
            and it.kind != ItemKind.IMPORT
            and interner.resolve(it.name) == name
        ):
            return True
    return False


def _promote_nested_fn_block(
    src: String,
    binfo: Tuple[Int, Int, String, String],
    name: String,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
) -> Tuple[Int, Int, String, String]:
    """If cursor is on a nested `def`/`fn` declaration name, promote block to its enclosing fn.
    """
    if binfo[2].byte_length() == 0 or binfo[2] != name:
        return binfo
    var bs = src.as_bytes()
    var n = len(bs)
    var b_start = binfo[0]
    if b_start <= 0 or b_start >= n:
        return binfo
    var b_le = b_start
    while b_le < n and bs[b_le] != UInt8(ord("\n")):
        b_le += 1
    var b_ind = _line_indent_cols(bs, b_start, b_le)
    if b_ind == 0:
        return binfo
    var eff_ml_spans = ml_spans_opt.value() if ml_spans_opt else FrozenArc[
        MlSpansIndex
    ](build_ml_spans_index(bs, b_start))
    var eff_ml_opt = Optional(eff_ml_spans)
    ref ml_spans = eff_ml_spans.get().spans
    var scan_end = b_start
    while scan_end > 0:
        var ls = scan_end - 1
        while ls > 0 and bs[ls - 1] != UInt8(ord("\n")):
            ls -= 1
        var le = scan_end - 1
        scan_end = ls
        if _is_line_in_or_starts_multiline_string(bs, ls, le, ml_spans):
            continue
        var lp = ls
        while lp < le and (
            bs[lp] == UInt8(ord(" ")) or bs[lp] == UInt8(ord("\t"))
        ):
            lp += 1
        if lp >= le or bs[lp] == UInt8(ord("#")):
            continue
        var ind = _line_indent_cols(bs, ls, le)
        if ind >= b_ind:
            continue
        var hdr = _classify_header_line(src, bs, ls, le)
        if hdr[0] == 1:
            return extract_enclosing_block_slice(
                src, ls, ml_spans_opt=eff_ml_opt
            )
        if hdr[0] == 2:
            return binfo
        if ind == 0:
            var ml_hdr = _match_multiline_fn_header_closing_line(
                src, bs, ls, le, n, ml_spans
            )
            if ml_hdr[0] >= 0:
                return extract_enclosing_block_slice(
                    src, ml_hdr[0], ml_spans_opt=eff_ml_opt
                )
            return binfo
    return binfo


def compute_document_highlight(
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
) -> List[LspDocumentHighlight]:
    """Compute LSP `DocumentHighlight[]` (read/write occurrences) within current file.
    """
    var out = List[LspDocumentHighlight]()
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return out^
    var byte_off = Int(off_opt.value())
    var info = _extract_ident_span_at_byte(src, byte_off)
    var name = info[0]
    var qual = info[3]
    if name.byte_length() == 0 or _is_mojo_keyword(name):
        return out^

    var binfo = _promote_nested_fn_block(
        src, extract_enclosing_block_slice(src, byte_off), name
    )
    var dot_offsets = _collect_dot_preceded_ident_offsets(src)
    var item_offsets = compute_item_byte_offsets(tree, item_tree)
    var member_decl_offsets = Set[Int]()
    var member_decl_ranges = List[LspRange]()
    var is_member_decl = False
    for ii in range(len(item_tree.items)):
        ref it = item_tree.items[ii]
        if (
            it.kind != ItemKind.IMPORT
            and it.parent_idx >= 0
            and Int(it.parent_idx) < len(item_tree.items)
            and interner.resolve(it.name) == name
        ):
            var pk = item_tree.items[Int(it.parent_idx)].kind
            if (
                pk == ItemKind.STRUCT
                or pk == ItemKind.TRAIT
                or pk == ItemKind.ENUM
                or pk == ItemKind.UNION
                or pk == ItemKind.EXTENSION
            ):
                var decl_off = Int(item_offsets[ii] + it.anchor_rel_offset)
                var dr = _item_name_range_with_offset(
                    tree,
                    item_tree,
                    interner,
                    src,
                    line_index,
                    ii,
                    item_offsets[ii],
                )
                member_decl_offsets.add(decl_off)
                member_decl_ranges.append(dr)
                if (
                    dr.start.line == pos.line
                    and pos.col >= dr.start.col
                    and pos.col <= dr.end.col
                ):
                    is_member_decl = True

    var is_member = (
        qual.byte_length() > 0 or is_member_decl or (info[1] in dot_offsets)
    )
    var is_local = (
        not is_member
        and binfo[2].byte_length() > 0
        and _is_fn_local_symbol(src, binfo[0], binfo[1], name)
    )
    var s_start = binfo[0] if is_local else 0
    var s_end = binfo[1] if is_local else src.byte_length()
    var occs = _find_token_occurrences_in_slice(
        src,
        line_index,
        s_start,
        s_end,
        name,
        is_member,
        not is_member,
        dot_offsets,
    )
    for i in range(len(occs)):
        var rng = occs[i][0]
        var occ_off = Int(line_index.byte_offset_from_utf16(src, rng.start))
        if not is_member and (occ_off in member_decl_offsets):
            continue
        if (
            is_member
            and not is_local
            and not (occ_off in dot_offsets or occ_off in member_decl_offsets)
        ):
            continue
        out.append(LspDocumentHighlight(rng, occs[i][1]))
    # If member field/method, also highlight declaration range(s) on enclosing type.
    if is_member:
        for mi in range(len(member_decl_ranges)):
            var dr = member_decl_ranges[mi]
            var dup = False
            for oi in range(len(out)):
                if out[oi].range == dr:
                    dup = True
                    break
            if not dup:
                out.append(LspDocumentHighlight(dr, LSP_HIGHLIGHT_WRITE))
    return out^


def _find_fn_param_binding_offset(
    src: String, bs: Span[UInt8, _], fn_start: Int, n: Int, var_name: String
) -> Tuple[Int, Int]:
    """Return `(param_byte_offset_or_neg1, header_colon_byte_offset)` for a fn header.
    """
    var fn_colon = fn_start
    var open_p = -1
    var close_p = -1
    var pd = 0
    var bd = 0
    while fn_colon < n:
        var ch = bs[fn_colon]
        if ch == UInt8(ord("#")):
            while fn_colon < n and bs[fn_colon] != UInt8(ord("\n")):
                fn_colon += 1
            continue
        if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
            fn_colon = _skip_string_literal(bs, fn_colon, n)
            continue
        if ch == UInt8(ord("(")):
            if open_p < 0 and bd == 0:
                open_p = fn_colon
            pd += 1
        elif ch == UInt8(ord(")")) and pd > 0:
            pd -= 1
            if pd == 0 and open_p >= 0 and close_p < 0:
                close_p = fn_colon
        elif ch == UInt8(ord("[")):
            bd += 1
        elif ch == UInt8(ord("]")) and bd > 0:
            bd -= 1
        elif ch == UInt8(ord(":")) and pd == 0 and bd == 0:
            break
        fn_colon += 1
    var scan_lim = close_p if close_p > open_p else fn_colon
    if open_p >= 0 and scan_lim > open_p:
        var hi = open_p + 1
        var p_depth = 0
        var b_depth = 0
        var brace_depth = 0
        var expect_param = True
        while hi < scan_lim:
            var ch = bs[hi]
            if ch == UInt8(ord("#")):
                while hi < scan_lim and bs[hi] != UInt8(ord("\n")):
                    hi += 1
                continue
            if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
                hi = _skip_string_literal(bs, hi, scan_lim)
                continue
            if (
                ch == UInt8(ord(" "))
                or ch == UInt8(ord("\t"))
                or ch == UInt8(ord("\n"))
                or ch == UInt8(ord("\r"))
            ):
                hi += 1
                continue
            if ch == UInt8(ord("(")):
                p_depth += 1
                hi += 1
                continue
            if ch == UInt8(ord(")")) and p_depth > 0:
                p_depth -= 1
                hi += 1
                continue
            if ch == UInt8(ord("[")):
                b_depth += 1
                hi += 1
                continue
            if ch == UInt8(ord("]")) and b_depth > 0:
                b_depth -= 1
                hi += 1
                continue
            if ch == UInt8(ord("{")):
                brace_depth += 1
                hi += 1
                continue
            if ch == UInt8(ord("}")) and brace_depth > 0:
                brace_depth -= 1
                hi += 1
                continue
            if p_depth == 0 and b_depth == 0 and brace_depth == 0:
                if ch == UInt8(ord(",")):
                    expect_param = True
                    hi += 1
                    continue
                if ch == UInt8(ord(":")) or ch == UInt8(ord("=")):
                    expect_param = False
                    hi += 1
                    continue
                if _is_ident_start(ch):
                    var hs = hi
                    while hi < scan_lim and _is_ident_char(bs[hi]):
                        hi += 1
                    if expect_param:
                        var pkw = String(src[byte=hs:hi])
                        var is_conv = (
                            pkw == "read"
                            or pkw == "mut"
                            or pkw == "owned"
                            or pkw == "out"
                            or pkw == "var"
                            or pkw == "deinit"
                            or pkw == "ref"
                            or pkw == "borrowed"
                            or pkw == "inout"
                        )
                        if not is_conv:
                            if pkw == var_name:
                                return (hs, fn_colon)
                            expect_param = False
                    continue
            hi += 1
    return (-1, fn_colon)


def _find_active_local_binding_offset(
    src: String,
    block_start: Int,
    target_off: Int,
    var_name: String,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
) -> Int:
    """Return the byte offset of the `var`/`comptime`/param binding active at `target_off`.
    """
    var bs = src.as_bytes()
    var n = len(bs)
    var stack_ind = List[Int]()
    var stack_off = List[Int]()

    var outer_hdr = _find_fn_param_binding_offset(
        src, bs, block_start, n, var_name
    )
    var fn_colon = outer_hdr[1]
    if outer_hdr[0] >= 0:
        stack_ind.append(-1)
        stack_off.append(outer_hdr[0])

    var p = min(fn_colon + 1, n)
    var cur_line_end = min(target_off, n)
    while cur_line_end < n and bs[cur_line_end] != UInt8(ord("\n")):
        cur_line_end += 1
    var eff_ml_spans = ml_spans_opt.value() if ml_spans_opt else FrozenArc[
        MlSpansIndex
    ](build_ml_spans_index(bs, cur_line_end))
    ref ml_spans = eff_ml_spans.get().spans
    while p <= cur_line_end and p < n:
        var le = p
        while le < n and bs[le] != UInt8(ord("\n")):
            le += 1
        if _is_line_in_or_starts_multiline_string(bs, p, le, ml_spans):
            p = le + 1
            continue
        var ind = 0
        var lp = p
        while lp < le and (
            bs[lp] == UInt8(ord(" ")) or bs[lp] == UInt8(ord("\t"))
        ):
            ind += 4 if bs[lp] == UInt8(ord("\t")) else 1
            lp += 1
        if lp < le and bs[lp] != UInt8(ord("#")):
            # Pop bindings from deeper scopes when we dedent.
            while len(stack_ind) > 0 and stack_ind[len(stack_ind) - 1] > ind:
                _ = stack_ind.pop()
                _ = stack_off.pop()
            # Track nested `def`/`fn`/`async def`/`async fn` parameters so outer
            # parameter renames never clobber shadowed nested parameters.
            var is_nested_fn = (
                _line_starts_with_ascii_lit(bs, lp, le, "def ")
                or _line_starts_with_ascii_lit(bs, lp, le, "fn ")
                or _line_starts_with_ascii_lit(bs, lp, le, "async def ")
                or _line_starts_with_ascii_lit(bs, lp, le, "async fn ")
            )
            if is_nested_fn:
                var nhdr_cls = _classify_header_line(src, bs, lp, le)
                if nhdr_cls[0] == 1 and nhdr_cls[1] == var_name:
                    var np = lp
                    var kw_skip = 0
                    if _line_starts_with_ascii_lit(bs, np, le, "async "):
                        np += 6
                        while np < le and (
                            bs[np] == UInt8(ord(" "))
                            or bs[np] == UInt8(ord("\t"))
                        ):
                            np += 1
                    if _line_starts_with_ascii_lit(bs, np, le, "def "):
                        kw_skip = 4
                    elif _line_starts_with_ascii_lit(bs, np, le, "fn "):
                        kw_skip = 3
                    np += kw_skip
                    while np < le and (
                        bs[np] == UInt8(ord(" ")) or bs[np] == UInt8(ord("\t"))
                    ):
                        np += 1
                    if np < le and bs[np] == UInt8(ord("`")):
                        np += 1
                    if np <= target_off:
                        # Nested fn name lives in enclosing fn scope (`ind`), not its body (`ind + 1`).
                        stack_ind.append(ind)
                        stack_off.append(np)
                var nhdr = _find_fn_param_binding_offset(
                    src, bs, lp, n, var_name
                )
                if nhdr[0] >= 0 and nhdr[0] <= target_off:
                    # Push `ind + 1` so sibling statements after the nested fn pop it.
                    stack_ind.append(ind + 1)
                    stack_off.append(nhdr[0])
                var ncol = nhdr[1]
                var n_le = ncol
                while n_le < n and bs[n_le] != UInt8(ord("\n")):
                    n_le += 1
                if n_le > le and target_off > n_le:
                    p = n_le + 1
                    continue
                p = le + 1
                continue
            var is_var = _line_starts_with_ascii_lit(bs, lp, le, "var ")
            var is_ct = _line_starts_with_ascii_lit(bs, lp, le, "comptime ")
            if is_var or is_ct:
                var np = lp + (4 if is_var else 9)
                while np < le and bs[np] == UInt8(ord(" ")):
                    np += 1
                var ne = np
                while ne < le and _is_ident_char(bs[ne]):
                    ne += 1
                if (
                    ne > np
                    and String(src[byte=np:ne]) == var_name
                    and np <= target_off
                    and (target_off <= ne or target_off > le)
                ):
                    stack_ind.append(ind)
                    stack_off.append(np)
        p = le + 1
    if len(stack_off) > 0:
        return stack_off[len(stack_off) - 1]
    return -1


def _resolve_member_owner_in_file(
    src: String,
    byte_off: Int,
    qual: String,
    item_tree: ItemTree,
    interner: StringInterner,
    sem_snapshot: Optional[LspSemanticSnapshot],
) -> String:
    if qual.byte_length() == 0:
        return String("")
    var binfo = extract_enclosing_block_slice(src, byte_off)
    if qual == "self" and binfo[3].byte_length() > 0:
        return _unwrap_snap_alias_sem(binfo[3], sem_snapshot)
    var locals_list = scan_block_locals(src, binfo[0], byte_off, binfo[3])
    var lt = _lookup_local_type(locals_list, qual)
    if lt.byte_length() > 0:
        return _unwrap_snap_alias_sem(lt, sem_snapshot)
    if case .some(ref snap) = sem_snapshot:
        if snap.valid:
            var st = snap.lookup_symbol_type(qual)
            if st.byte_length() > 0:
                return _unwrap_snap_alias_sem(st, sem_snapshot)
    # Check if `qual` matches a struct/enum/union/trait/extension declared in this file.
    var clean_q = _unwrap_snap_alias_sem(qual, sem_snapshot)
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if (
            it.kind == ItemKind.STRUCT
            or it.kind == ItemKind.TRAIT
            or it.kind == ItemKind.ENUM
            or it.kind == ItemKind.UNION
            or it.kind == ItemKind.EXTENSION
        ) and _strip_generic_args(interner.resolve(it.name)) == clean_q:
            return clean_q^
    return String("")


def _extract_import_alias_map(src: String, target_name: String) -> List[String]:
    """Return local alias names created by `from ... import <target_name> as <alias>`.
    """
    var aliases = List[String]()
    var bs = src.as_bytes()
    var n = len(bs)
    var p = 0
    while p < n:
        var le = p
        while le < n and bs[le] != UInt8(ord("\n")):
            le += 1
        var line = _trim_ws(String(src[byte=p:le]))
        if line.startswith("from ") and " import " in line:
            if case .some(imp_idx) = line.find(" import "):
                var rhs = String(line[byte = imp_idx + 8 :])
                var parts = rhs.split(",")
                for pi in range(len(parts)):
                    var item = _trim_ws(String(parts[pi]))
                    if case .some(as_idx) = item.find(" as "):
                        var orig = _trim_ws(String(item[byte=0:as_idx]))
                        var ali = _trim_ws(String(item[byte = as_idx + 4 :]))
                        if orig == target_name and ali.byte_length() > 0:
                            aliases.append(ali^)
        p = le + 1
    return aliases^


def _compute_workspace_references_impl(
    cur_uri: String,
    cur_src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    workspace_files: List[WorkspaceFileDoc],
    include_declaration: Bool,
    mentions: Optional[MentionIndexSnapshot],
    candidate_uris_override: List[String],
    include_aliases_in_refs: Bool,
    include_roots: List[String],
    cur_module_name: String,
    sem_snapshot: Optional[LspSemanticSnapshot],
    rctx_opt: Optional[
        MutPointer[ResolverContext, MutUnsafeUntrackedOrigin]
    ] = None,
    cancel: CancelToken = CancelToken.none(),
) -> List[LspLocation]:
    var results = List[LspLocation]()
    var off_opt = line_index.try_byte_offset_from_utf16(cur_src, pos)
    if not off_opt:
        return results^
    var byte_off = Int(off_opt.value())
    var info = _extract_ident_span_at_byte(cur_src, byte_off)
    var name = info[0]
    var qual = info[3]
    if name.byte_length() == 0 or _is_mojo_keyword(name):
        return results^

    var cur_tree = parse_source(cur_src, PARSE_FULL)
    var cur_int = StringInterner()
    var cur_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), cur_tree, cur_int
    )
    var binfo = _promote_nested_fn_block(
        cur_src, extract_enclosing_block_slice(cur_src, byte_off), name
    )

    # Detect if cursor is directly on a member or top-level declaration name.
    var decl_member_owner = String("")
    var is_member_decl = False
    var is_top_level_decl = False
    var cur_offsets = compute_item_byte_offsets(cur_tree, cur_itree)
    for ii in range(len(cur_itree.items)):
        ref it = cur_itree.items[ii]
        if it.kind != ItemKind.IMPORT and cur_int.resolve(it.name) == name:
            var dr = _item_name_range_with_offset(
                cur_tree,
                cur_itree,
                cur_int,
                cur_src,
                line_index,
                ii,
                cur_offsets[ii],
            )
            if (
                dr.start.line == pos.line
                and pos.col >= dr.start.col
                and pos.col <= dr.end.col
            ):
                if it.parent_idx >= 0:
                    is_member_decl = True
                    decl_member_owner = _unwrap_snap_alias_sem(
                        cur_int.resolve(
                            cur_itree.items[Int(it.parent_idx)].name
                        ),
                        sem_snapshot,
                    )
                else:
                    is_top_level_decl = True
                break

    var cur_dot_offsets = _collect_dot_preceded_ident_offsets(cur_src)
    var is_member = (
        qual.byte_length() > 0 or is_member_decl or info[1] in cur_dot_offsets
    )
    var target_member_owner = decl_member_owner.copy()
    if is_member and target_member_owner.byte_length() == 0:
        target_member_owner = _resolve_member_owner_in_file(
            cur_src, byte_off, qual, cur_itree, cur_int, sem_snapshot
        )

    var target_bind_off = -1
    if not is_member and not is_top_level_decl and binfo[2].byte_length() > 0:
        target_bind_off = _find_active_local_binding_offset(
            cur_src, binfo[0], byte_off, name
        )
    var is_local = (
        not is_member
        and not is_top_level_decl
        and binfo[2].byte_length() > 0
        and (
            target_bind_off >= 0
            or (
                _is_fn_local_symbol(cur_src, binfo[0], binfo[1], name)
                and not _is_top_level_decl_name(cur_itree, cur_int, name)
            )
        )
    )

    # Local variable/parameter -> strictly scoped to enclosing function AND active shadowed binding!
    if is_local:
        var occs = _find_token_occurrences_in_slice(
            cur_src,
            line_index,
            binfo[0],
            binfo[1],
            name,
            False,
            True,
            cur_dot_offsets,
        )
        for oi in range(len(occs)):
            var rng = occs[oi][0]
            var off = Int(line_index.byte_offset_from_utf16(cur_src, rng.start))
            if target_bind_off >= 0:
                var obind = _find_active_local_binding_offset(
                    cur_src, binfo[0], off, name
                )
                if obind != target_bind_off:
                    continue
                if not include_declaration and off == target_bind_off:
                    continue
            elif not include_declaration and occs[oi][1] == LSP_HIGHLIGHT_WRITE:
                continue
            results.append(LspLocation(cur_uri, rng))
        return results^

    # Optional canonical resolution via `rctx` for top-level symbols & cross-file re-exports/aliases.
    var has_canon = False
    var canon_is_base = False
    var canon_base_idx = INVALID_RAW_ID
    var canon_path = String("")
    var canon_item_idx: Int32 = -1
    var canon_name = name.copy()
    if not is_member:
        if case .some(rcp) = rctx_opt:
            var mname = (
                cur_module_name if cur_module_name.byte_length()
                > 0 else String(PRELUDE_MODULE_NAME)
            )
            var sres = module_scope(rcp[], mname)
            if sres.is_known():
                var rres = resolve_path(rcp[], sres.value.value(), name)
                if rres.is_known():
                    var syms = rres.value.value().copy()
                    if len(syms) > 0:
                        ref sym0 = syms[0]
                        if (
                            sym0.source_kind == SYMBOL_ORIGIN_BASE
                            and sym0.base_decl_idx != INVALID_RAW_ID
                        ):
                            has_canon = True
                            canon_is_base = True
                            canon_base_idx = sym0.base_decl_idx
                        elif sym0.source_kind == SYMBOL_ORIGIN_SOURCE:
                            if case .some(
                                tp
                            ) = rcp[].state.vfs.path_for_file_id(sym0.file_id):
                                has_canon = True
                                canon_path = _strip_trailing_slash_lsp(tp)
                                canon_item_idx = sym0.item_index
                                var tres = load_module_item_tree(
                                    rcp[], sym0.file_id
                                )
                                if tres.is_known() and sym0.item_index >= 0:
                                    var it_t = tres.value.value().copy()
                                    if Int(sym0.item_index) < len(it_t.items):
                                        canon_name = rcp[].sym_name(
                                            it_t.items[
                                                Int(sym0.item_index)
                                            ].name
                                        )

    # Narrow candidate files via mention index (supports `engine.indices` override).
    var allowed = Set[String]()
    if len(candidate_uris_override) > 0:
        for i in range(len(candidate_uris_override)):
            allowed.add(candidate_uris_override[i].copy())
    elif case .some(midx) = mentions:
        var cands = midx.candidate_uris(canon_name)
        for i in range(len(cands)):
            allowed.add(cands[i].copy())
        if name != canon_name:
            var cands2 = midx.candidate_uris(name)
            for i in range(len(cands2)):
                allowed.add(cands2[i].copy())
    else:
        var auto_idx = build_mention_index_snapshot(workspace_files)
        var cands = auto_idx.candidate_uris(canon_name)
        for i in range(len(cands)):
            allowed.add(cands[i].copy())

    for fi in range(len(workspace_files)):
        if cancel.is_cancelled():
            return List[LspLocation]()
        ref wf = workspace_files[fi]
        if wf.uri not in allowed and wf.uri != cur_uri:
            continue
        var wf_norm_path = _strip_trailing_slash_lsp(wf.path)
        var wf_mod = compute_lsp_module_name(wf.path, include_roots)

        # If we have canonical top-level identity from `rctx`, verify this file actually refers to that symbol!
        var file_matches_canon = True
        if has_canon and not is_member:
            if case .some(rcp) = rctx_opt:
                if wf_norm_path != canon_path and wf_mod.byte_length() > 0:
                    var wsres = module_scope(rcp[], wf_mod)
                    if wsres.is_known():
                        var wr = resolve_path(
                            rcp[], wsres.value.value(), canon_name
                        )
                        var matched = False
                        if wr.is_known():
                            var wsyms = wr.value.value().copy()
                            for wsi in range(len(wsyms)):
                                if canon_is_base:
                                    if (
                                        wsyms[wsi].source_kind
                                        == SYMBOL_ORIGIN_BASE
                                        and wsyms[wsi].base_decl_idx
                                        == canon_base_idx
                                    ):
                                        matched = True
                                        break
                                else:
                                    if (
                                        wsyms[wsi].source_kind
                                        == SYMBOL_ORIGIN_SOURCE
                                    ):
                                        if case .some(
                                            wp
                                        ) = rcp[].state.vfs.path_for_file_id(
                                            wsyms[wsi].file_id
                                        ):
                                            if _strip_trailing_slash_lsp(
                                                wp
                                            ) == canon_path and (
                                                canon_item_idx < 0
                                                or wsyms[wsi].item_index
                                                == canon_item_idx
                                            ):
                                                matched = True
                                                break
                        if not matched:
                            # Also check if file imported it under an alias (`from pkg import foo as alias`).
                            var ali_cands = _extract_import_alias_map(
                                wf.src, canon_name
                            )
                            if len(ali_cands) == 0:
                                file_matches_canon = False
                            else:
                                for ai in range(len(ali_cands)):
                                    var ar = resolve_path(
                                        rcp[],
                                        wsres.value.value(),
                                        ali_cands[ai],
                                    )
                                    if ar.is_known():
                                        var asyms = ar.value.value().copy()
                                        if (
                                            len(asyms) > 0
                                            and asyms[0].source_kind
                                            == SYMBOL_ORIGIN_SOURCE
                                        ):
                                            if case .some(
                                                ap
                                            ) = rcp[].state.vfs.path_for_file_id(
                                                asyms[0].file_id
                                            ):
                                                if (
                                                    _strip_trailing_slash_lsp(
                                                        ap
                                                    )
                                                    == canon_path
                                                ):
                                                    matched = True
                                                    break
                                if not matched:
                                    file_matches_canon = False
        if not file_matches_canon:
            continue

        var wli = FileLineIndex(wf.src)
        var wtree = parse_source(wf.src, PARSE_FULL)
        var wint = StringInterner()
        var witree = extract_item_tree_from_tree(
            FileId(UInt32(fi)), wtree, wint
        )

        var decl_ranges = List[LspRange]()
        var skip_member_decl_ranges = List[LspRange]()
        var w_offsets = compute_item_byte_offsets(wtree, witree)
        for ii in range(len(witree.items)):
            ref it = witree.items[ii]
            if it.kind == ItemKind.IMPORT:
                continue
            if wint.resolve(it.name) == canon_name:
                if is_member and it.parent_idx >= 0:
                    if target_member_owner.byte_length() > 0:
                        var p_owner = _unwrap_snap_alias_sem(
                            wint.resolve(witree.items[Int(it.parent_idx)].name),
                            sem_snapshot.copy() if wf.uri == cur_uri else None,
                        )
                        if p_owner != target_member_owner:
                            continue
                    decl_ranges.append(
                        _item_name_range_with_offset(
                            wtree, witree, wint, wf.src, wli, ii, w_offsets[ii]
                        )
                    )
                elif not is_member and it.parent_idx < 0:
                    if (
                        has_canon
                        and not canon_is_base
                        and wf_norm_path != canon_path
                    ):
                        continue
                    decl_ranges.append(
                        _item_name_range_with_offset(
                            wtree, witree, wint, wf.src, wli, ii, w_offsets[ii]
                        )
                    )
                elif not is_member and it.parent_idx >= 0:
                    skip_member_decl_ranges.append(
                        _item_name_range_with_offset(
                            wtree, witree, wint, wf.src, wli, ii, w_offsets[ii]
                        )
                    )

        var w_dot_offsets = _collect_dot_preceded_ident_offsets(wf.src)
        var occs = _find_token_occurrences_in_slice(
            wf.src,
            wli,
            0,
            wf.src.byte_length(),
            canon_name,
            False,
            False,
            w_dot_offsets,
        )
        for oi in range(len(occs)):
            var rng = occs[oi][0]
            var off = Int(wli.byte_offset_from_utf16(wf.src, rng.start))
            var is_decl = False
            for di in range(len(decl_ranges)):
                if decl_ranges[di] == rng:
                    is_decl = True
                    break
            if is_decl:
                if include_declaration:
                    results.append(LspLocation(wf.uri, rng))
                continue
            var prev_is_dot = off in w_dot_offsets
            if is_member:
                if prev_is_dot:
                    if target_member_owner.byte_length() > 0:
                        var qinfo = _extract_ident_span_at_byte(wf.src, off)
                        var occ_owner = _resolve_member_owner_in_file(
                            wf.src,
                            off,
                            qinfo[3],
                            witree,
                            wint,
                            sem_snapshot.copy() if wf.uri == cur_uri else None,
                        )
                        if (
                            occ_owner.byte_length() > 0
                            and occ_owner != target_member_owner
                        ):
                            continue
                        if occ_owner.byte_length() == 0:
                            continue
                    results.append(LspLocation(wf.uri, rng))
            else:
                if prev_is_dot:
                    continue
                var is_member_decl_rng = False
                for si in range(len(skip_member_decl_ranges)):
                    if skip_member_decl_ranges[si] == rng:
                        is_member_decl_rng = True
                        break
                if is_member_decl_rng:
                    continue
                # Skip occurrences shadowed by an active local parameter/var in another function.
                var ob = extract_enclosing_block_slice(wf.src, off)
                if ob[2].byte_length() > 0 and (
                    _find_active_local_binding_offset(
                        wf.src, ob[0], off, canon_name
                    )
                    >= 0
                    or (
                        _is_fn_local_symbol(wf.src, ob[0], ob[1], canon_name)
                        and not _is_top_level_decl_name(
                            witree, wint, canon_name
                        )
                    )
                ):
                    continue
                results.append(LspLocation(wf.uri, rng))

        # Include local alias usages for `references` when `from pkg import canon_name as alias`.
        if include_aliases_in_refs and not is_member:
            var local_aliases = _extract_import_alias_map(wf.src, canon_name)
            for ai in range(len(local_aliases)):
                var aoccs = _find_token_occurrences_in_slice(
                    wf.src,
                    wli,
                    0,
                    wf.src.byte_length(),
                    local_aliases[ai],
                    False,
                    True,
                    w_dot_offsets,
                )
                for aoi in range(len(aoccs)):
                    results.append(LspLocation(wf.uri, aoccs[aoi][0]))
    return results^


def compute_workspace_references(
    cur_uri: String,
    cur_src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    workspace_files: List[WorkspaceFileDoc],
    include_declaration: Bool = True,
    mentions: Optional[MentionIndexSnapshot] = None,
    candidate_uris_override: List[String] = List[String](),
) -> List[LspLocation]:
    """Workspace-wide references using mention-index narrowing + owner/shadow filtering.
    """
    return _compute_workspace_references_impl(
        cur_uri,
        cur_src,
        line_index,
        pos,
        workspace_files,
        include_declaration,
        mentions,
        candidate_uris_override,
        True,
        List[String](),
        String(""),
        None,
        None,
    )


def compute_workspace_references_with_ctx(
    cur_uri: String,
    cur_src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    workspace_files: List[WorkspaceFileDoc],
    mut rctx: ResolverContext,
    include_roots: List[String],
    cur_module_name: String,
    include_declaration: Bool = True,
    mentions: Optional[MentionIndexSnapshot] = None,
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
    cancel: CancelToken = CancelToken.none(),
) -> List[LspLocation]:
    """Workspace-wide references resolved to canonical `ResolverContext` symbol identity.
    """
    var rctx_ptr = Pointer(to=rctx).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    return _compute_workspace_references_impl(
        cur_uri,
        cur_src,
        line_index,
        pos,
        workspace_files,
        include_declaration,
        mentions,
        List[String](),
        True,
        include_roots,
        cur_module_name,
        sem_snapshot,
        Optional(rctx_ptr),
        cancel,
    )


# ---------------------------------------------------------------------------
# 4. `prepare_rename` & `rename` (with keyword, stdlib & collision guards)
# ---------------------------------------------------------------------------


def _local_type_has_member(
    item_tree: ItemTree,
    interner: StringInterner,
    owner: String,
    member_name: String,
    sem_snapshot: Optional[LspSemanticSnapshot],
) -> Bool:
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if it.parent_idx >= 0 and interner.resolve(it.name) == member_name:
            var p_owner = _unwrap_snap_alias_sem(
                interner.resolve(item_tree.items[Int(it.parent_idx)].name),
                sem_snapshot,
            )
            if p_owner == owner:
                return True
    return False


def _prepare_rename_impl(
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    sem_snapshot: Optional[LspSemanticSnapshot],
    cur_module_name: String,
    rctx_opt: Optional[MutPointer[ResolverContext, MutUnsafeUntrackedOrigin]],
) -> Optional[LspPrepareRenameResult]:
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return None
    var byte_off = Int(off_opt.value())
    var info = _extract_ident_span_at_byte(src, byte_off)
    var name = info[0]
    if name.byte_length() == 0 or _is_mojo_keyword(name):
        return None
    var is_member_access = info[3].byte_length() > 0 or _is_preceded_by_dot(
        src, info[1]
    )
    if is_member_access:
        if info[3].byte_length() == 0:
            return None
        var owner = _resolve_member_owner_in_file(
            src, byte_off, info[3], item_tree, interner, sem_snapshot
        )
        var in_ws_member = False
        if owner.byte_length() > 0:
            if _local_type_has_member(
                item_tree, interner, owner, name, sem_snapshot
            ):
                in_ws_member = True
            elif case .some(rcp) = rctx_opt:
                var mname = (
                    cur_module_name if cur_module_name.byte_length()
                    > 0 else String(PRELUDE_MODULE_NAME)
                )
                var sres = module_scope(rcp[], mname)
                if sres.is_known():
                    var rres = resolve_path(rcp[], sres.value.value(), owner)
                    if rres.is_known():
                        var syms = rres.value.value().copy()
                        for si in range(len(syms)):
                            ref sym = syms[si]
                            if (
                                sym.source_kind == SYMBOL_ORIGIN_SOURCE
                                and sym.item_index >= 0
                            ):
                                var tres = load_module_item_tree(
                                    rcp[], sym.file_id
                                )
                                if tres.is_known():
                                    var tit = tres.value.value().copy()
                                    var tidx = Int(sym.item_index)
                                    if tidx < len(tit.items):
                                        var kids = tit.children_of(tidx)
                                        for ki in range(len(kids)):
                                            if (
                                                rcp[].sym_name(
                                                    tit.items[kids[ki]].name
                                                )
                                                == name
                                            ):
                                                in_ws_member = True
                                                break
                            if in_ws_member:
                                break
            if not in_ws_member:
                if case .some(img) = base_image:
                    if len(img.lookup_decls_by_name_global(owner)) > 0:
                        return None
                    if len(img.lookup_decls_by_name_global(name)) > 0:
                        return None
                return None
        else:
            # Unresolved receiver type: never let top-level/local names mark a member renameable.
            if case .some(img) = base_image:
                if len(img.lookup_decls_by_name_global(name)) > 0:
                    return None
            var has_local_mem = False
            for i in range(len(item_tree.items)):
                ref it = item_tree.items[i]
                if it.parent_idx >= 0 and interner.resolve(it.name) == name:
                    has_local_mem = True
                    break
            if not has_local_mem:
                return None
    else:
        var in_local_or_ws = False
        for i in range(len(item_tree.items)):
            if (
                item_tree.items[i].kind != ItemKind.IMPORT
                and interner.resolve(item_tree.items[i].name) == name
            ):
                in_local_or_ws = True
                break
        var binfo = _promote_nested_fn_block(
            src, extract_enclosing_block_slice(src, byte_off), name
        )
        if not in_local_or_ws and binfo[2].byte_length() > 0:
            if _is_fn_local_symbol(src, binfo[0], binfo[1], name):
                in_local_or_ws = True
        if not in_local_or_ws:
            if case .some(rcp) = rctx_opt:
                var mname = (
                    cur_module_name if cur_module_name.byte_length()
                    > 0 else String(PRELUDE_MODULE_NAME)
                )
                var sres = module_scope(rcp[], mname)
                if sres.is_known():
                    var rres = resolve_path(rcp[], sres.value.value(), name)
                    if rres.is_known():
                        var syms = rres.value.value().copy()
                        for si in range(len(syms)):
                            if syms[si].source_kind == SYMBOL_ORIGIN_SOURCE:
                                in_local_or_ws = True
                                break
        if not in_local_or_ws:
            if case .some(img) = base_image:
                if len(img.lookup_decls_by_name_global(name)) > 0:
                    return None
    var rng = line_index.utf16_range(src, UInt32(info[1]), UInt32(info[2]))
    return Optional(LspPrepareRenameResult(rng, name^))


def prepare_rename(
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage] = None,
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> Optional[LspPrepareRenameResult]:
    """Validate cursor symbol is renameable and return its exact range + placeholder.
    """
    return _prepare_rename_impl(
        src,
        line_index,
        pos,
        tree,
        item_tree,
        interner,
        base_image,
        sem_snapshot,
        String(""),
        None,
    )


def prepare_rename_with_ctx(
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    mut rctx: ResolverContext,
    cur_module_name: String,
    base_image: Optional[FrozenBaseImage] = None,
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> Optional[LspPrepareRenameResult]:
    """Validate cursor symbol is renameable using `ResolverContext` for workspace symbols/members.
    """
    var rctx_ptr = Pointer(to=rctx).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    return _prepare_rename_impl(
        src,
        line_index,
        pos,
        tree,
        item_tree,
        interner,
        base_image,
        sem_snapshot,
        cur_module_name,
        Optional(rctx_ptr),
    )


def _compute_rename_impl(
    cur_uri: String,
    cur_src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    new_name: String,
    workspace_files: List[WorkspaceFileDoc],
    base_image: Optional[FrozenBaseImage],
    mentions: Optional[MentionIndexSnapshot],
    include_roots: List[String],
    cur_module_name: String,
    sem_snapshot: Optional[LspSemanticSnapshot],
    rctx_opt: Optional[
        MutPointer[ResolverContext, MutUnsafeUntrackedOrigin]
    ] = None,
    cancel: CancelToken = CancelToken.none(),
) -> Tuple[Optional[LspWorkspaceEdit], String]:
    if not _is_valid_identifier(new_name):
        return (None, String("invalid identifier name: '", new_name, "'"))
    if _is_mojo_keyword(new_name):
        return (
            None,
            String("cannot rename symbol to Mojo keyword '", new_name, "'"),
        )

    var cur_tree = parse_source(cur_src, PARSE_FULL)
    var cur_int = StringInterner()
    var cur_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), cur_tree, cur_int
    )
    var prep = _prepare_rename_impl(
        cur_src,
        line_index,
        pos,
        cur_tree,
        cur_itree,
        cur_int,
        base_image,
        sem_snapshot,
        cur_module_name,
        rctx_opt,
    )
    if not prep:
        return (None, String("symbol at cursor cannot be renamed"))

    var old_name = prep.value().placeholder
    if old_name == new_name:
        return (Optional(LspWorkspaceEdit()), String(""))

    # Collision guards scoped to the same owner / enclosing function.
    var off_opt = line_index.try_byte_offset_from_utf16(cur_src, pos)
    if not off_opt:
        return (None, String("position out of range"))
    var byte_off = Int(off_opt.value())
    var info = _extract_ident_span_at_byte(cur_src, byte_off)
    var decl_member_owner = String("")
    var is_member_decl = False
    var is_top_level_decl = False
    var cur_offsets = compute_item_byte_offsets(cur_tree, cur_itree)
    for ii in range(len(cur_itree.items)):
        ref it = cur_itree.items[ii]
        if it.kind != ItemKind.IMPORT and cur_int.resolve(it.name) == old_name:
            var dr = _item_name_range_with_offset(
                cur_tree,
                cur_itree,
                cur_int,
                cur_src,
                line_index,
                ii,
                cur_offsets[ii],
            )
            if (
                dr.start.line == pos.line
                and pos.col >= dr.start.col
                and pos.col <= dr.end.col
            ):
                if it.parent_idx >= 0:
                    is_member_decl = True
                    decl_member_owner = _unwrap_snap_alias_sem(
                        cur_int.resolve(
                            cur_itree.items[Int(it.parent_idx)].name
                        ),
                        sem_snapshot,
                    )
                else:
                    is_top_level_decl = True
                break
    var is_member = (
        info[3].byte_length() > 0
        or _is_preceded_by_dot(cur_src, info[1])
        or is_member_decl
    )
    if is_member and not is_member_decl and info[3].byte_length() == 0:
        return (None, String("symbol at cursor cannot be renamed"))
    var target_owner = decl_member_owner.copy()
    if is_member and target_owner.byte_length() == 0:
        target_owner = _resolve_member_owner_in_file(
            cur_src, byte_off, info[3], cur_itree, cur_int, sem_snapshot
        )
    var binfo = _promote_nested_fn_block(
        cur_src, extract_enclosing_block_slice(cur_src, byte_off), old_name
    )
    var target_bind_off = -1
    if not is_member and not is_top_level_decl and binfo[2].byte_length() > 0:
        target_bind_off = _find_active_local_binding_offset(
            cur_src, binfo[0], byte_off, old_name
        )
    var is_local = (
        not is_member
        and not is_top_level_decl
        and binfo[2].byte_length() > 0
        and (
            target_bind_off >= 0
            or (
                _is_fn_local_symbol(cur_src, binfo[0], binfo[1], old_name)
                and not _is_top_level_decl_name(cur_itree, cur_int, old_name)
            )
        )
    )
    if is_local:
        if _is_fn_local_symbol(cur_src, binfo[0], binfo[1], new_name):
            return (
                None,
                String(
                    "name '",
                    new_name,
                    "' collides with an existing local variable or parameter",
                ),
            )
    elif is_member:
        var found_mem_collision = False
        for i in range(len(cur_itree.items)):
            ref it = cur_itree.items[i]
            if it.parent_idx >= 0 and cur_int.resolve(it.name) == new_name:
                if target_owner.byte_length() > 0:
                    var p_owner = _unwrap_snap_alias_sem(
                        cur_int.resolve(
                            cur_itree.items[Int(it.parent_idx)].name
                        ),
                        sem_snapshot,
                    )
                    if p_owner != target_owner:
                        continue
                found_mem_collision = True
                break
        if not found_mem_collision and target_owner.byte_length() > 0:
            # Also check the declaring workspace file (and any extensions) for `target_owner`.
            for fi in range(len(workspace_files)):
                ref wf = workspace_files[fi]
                if wf.uri == cur_uri:
                    continue
                if target_owner not in wf.src or new_name not in wf.src:
                    continue
                var wt = parse_source(wf.src, PARSE_FULL)
                var wi = StringInterner()
                var wit = extract_item_tree_from_tree(
                    FileId(UInt32(fi)), wt, wi
                )
                for i in range(len(wit.items)):
                    ref it = wit.items[i]
                    if it.parent_idx >= 0 and wi.resolve(it.name) == new_name:
                        var p_owner = _strip_generic_args(
                            wi.resolve(wit.items[Int(it.parent_idx)].name)
                        )
                        if p_owner == target_owner:
                            found_mem_collision = True
                            break
                if found_mem_collision:
                    break
        if found_mem_collision:
            return (
                None,
                String(
                    "name '",
                    new_name,
                    "' collides with an existing member declaration",
                ),
            )

    var locs = _compute_workspace_references_impl(
        cur_uri,
        cur_src,
        line_index,
        pos,
        workspace_files,
        True,
        mentions,
        List[String](),
        False,
        include_roots,
        cur_module_name,
        sem_snapshot,
        rctx_opt,
        cancel,
    )
    if cancel.is_cancelled():
        return (None, String("request cancelled"))
    if len(locs) == 0:
        return (None, String("no renameable occurrences found"))

    if not is_local and not is_member:
        # Scope top-level collision checks to the declaring file and files that import/reference it.
        var affected_uris = Set[String]()
        affected_uris.add(cur_uri.copy())
        for i in range(len(locs)):
            affected_uris.add(locs[i].file_path.copy())
        for fi in range(len(workspace_files)):
            ref wf = workspace_files[fi]
            if wf.uri not in affected_uris or new_name not in wf.src:
                continue
            var wt = parse_source(wf.src, PARSE_FULL)
            var wi = StringInterner()
            var wit = extract_item_tree_from_tree(FileId(UInt32(fi)), wt, wi)
            if _is_top_level_decl_name(wit, wi, new_name):
                return (
                    None,
                    String(
                        "name '",
                        new_name,
                        "' collides with an existing top-level declaration",
                    ),
                )

    var edit = LspWorkspaceEdit()
    for i in range(len(locs)):
        edit.add_edit(locs[i].file_path, LspTextEdit(locs[i].range, new_name))
    return (Optional(edit^), String(""))


def compute_rename(
    cur_uri: String,
    cur_src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    new_name: String,
    workspace_files: List[WorkspaceFileDoc],
    base_image: Optional[FrozenBaseImage] = None,
    mentions: Optional[MentionIndexSnapshot] = None,
) -> Tuple[Optional[LspWorkspaceEdit], String]:
    """Compute workspace-wide `LspWorkspaceEdit` with keyword/stdlib/collision guards.

    Returns `(Some(edit), "")` on success, or `(None, error_reason)` on rejection.
    """
    return _compute_rename_impl(
        cur_uri,
        cur_src,
        line_index,
        pos,
        new_name,
        workspace_files,
        base_image,
        mentions,
        List[String](),
        String(""),
        None,
        None,
    )


def compute_rename_with_ctx(
    cur_uri: String,
    cur_src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    new_name: String,
    workspace_files: List[WorkspaceFileDoc],
    mut rctx: ResolverContext,
    include_roots: List[String],
    cur_module_name: String,
    base_image: Optional[FrozenBaseImage] = None,
    mentions: Optional[MentionIndexSnapshot] = None,
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
    cancel: CancelToken = CancelToken.none(),
) -> Tuple[Optional[LspWorkspaceEdit], String]:
    """Compute canonical-identity workspace-wide `LspWorkspaceEdit` via `ResolverContext`.
    """
    var rctx_ptr = Pointer(to=rctx).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    return _compute_rename_impl(
        cur_uri,
        cur_src,
        line_index,
        pos,
        new_name,
        workspace_files,
        base_image,
        mentions,
        include_roots,
        cur_module_name,
        sem_snapshot,
        Optional(rctx_ptr),
        cancel,
    )


# ---------------------------------------------------------------------------
# 5. `type_definition` & `implementation`
# ---------------------------------------------------------------------------


def _resolve_type_decl_target(
    type_name: String,
    workspace_files: List[WorkspaceFileDoc],
    base_image: Optional[FrozenBaseImage],
) -> Optional[LspDefinitionTarget]:
    var clean = _strip_generic_args(type_name)
    if clean.byte_length() == 0:
        return None
    for fi in range(len(workspace_files)):
        ref wf = workspace_files[fi]
        var wtree = parse_source(wf.src, PARSE_LAZY_DECL)
        var wint = StringInterner()
        var witree = extract_item_tree_from_tree(
            FileId(UInt32(fi)), wtree, wint
        )
        var wli = FileLineIndex(wf.src)
        for ii in range(len(witree.items)):
            ref it = witree.items[ii]
            if (
                it.kind == ItemKind.STRUCT
                or it.kind == ItemKind.ENUM
                or it.kind == ItemKind.UNION
                or it.kind == ItemKind.TRAIT
                or it.kind == ItemKind.ALIAS
            ) and wint.resolve(it.name) == clean:
                var rng = _item_name_range(wtree, witree, wint, wf.src, wli, ii)
                return Optional(
                    LspDefinitionTarget(
                        Optional(LspLocation(wf.uri, rng)),
                        None,
                        None,
                        False,
                        DeclId(UInt32(ii)),
                    )
                )
    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(clean)
        if len(matches) > 0:
            var target_idx = _follow_base_alias_chain(img, matches[0].raw)
            var mod_q = String("std")
            var dname = clean.copy()
            if case .some(rec) = img.decl_record(target_idx):
                dname = String(img.get_str(rec.name_sym))
                if case .some(mrec) = img.module_record(rec.module_id):
                    mod_q = String(img.get_str(mrec.qualified_name_sym))
            var sres = build_decl_signature_from_base_image(
                img, DeclId(target_idx)
            )
            var sig_txt = print_decl_signature(
                sres.value.value()
            ) if sres.is_known() else dname
            var vuri = make_mojoc_virtual_uri(mod_q, dname)
            var stub = String(
                "# Synthesized stub for ",
                mod_q,
                ".",
                dname,
                "\n",
                sig_txt,
                "\n",
            )
            return Optional(
                LspDefinitionTarget(
                    None,
                    Optional(vuri^),
                    Optional(stub^),
                    True,
                    DeclId(target_idx),
                )
            )
    return None


def _resolve_type_target_via_rctx(
    mut rctx: ResolverContext,
    module_name: String,
    type_name: String,
    base_image: Optional[FrozenBaseImage],
) -> Optional[LspDefinitionTarget]:
    var clean = _strip_generic_args(type_name)
    if clean.byte_length() == 0:
        return None
    var mname = module_name if module_name.byte_length() > 0 else String(
        PRELUDE_MODULE_NAME
    )
    var sres = module_scope(rctx, mname)
    if not sres.is_known():
        return None
    var rres = resolve_path(rctx, sres.value.value(), clean)
    if not rres.is_known():
        return None
    var syms = rres.value.value().copy()
    if len(syms) == 0:
        return None
    ref sym = syms[0]
    if (
        sym.source_kind == SYMBOL_ORIGIN_BASE
        and sym.base_decl_idx != INVALID_RAW_ID
    ):
        if case .some(img) = base_image:
            var target_idx = _follow_base_alias_chain(img, sym.base_decl_idx)
            var mod_q = String("std")
            var dname = clean.copy()
            if case .some(rec) = img.decl_record(target_idx):
                dname = String(img.get_str(rec.name_sym))
                if case .some(mrec) = img.module_record(rec.module_id):
                    mod_q = String(img.get_str(mrec.qualified_name_sym))
            var sig_txt = dname.copy()
            var sr = build_decl_signature_from_base_image(
                img, DeclId(target_idx)
            )
            if sr.is_known():
                sig_txt = print_decl_signature(sr.value.value())
            var vuri = make_mojoc_virtual_uri(mod_q, dname)
            var stub = String(
                "# Synthesized stub for ",
                mod_q,
                ".",
                dname,
                "\n",
                sig_txt,
                "\n",
            )
            return Optional(
                LspDefinitionTarget(
                    None,
                    Optional(vuri^),
                    Optional(stub^),
                    True,
                    DeclId(target_idx),
                )
            )
    elif sym.source_kind == SYMBOL_ORIGIN_SOURCE and sym.item_index >= 0:
        if case .some(tpath) = rctx.state.vfs.path_for_file_id(sym.file_id):
            var rng = LspRange(
                LspPosition(UInt32(0), UInt32(0)),
                LspPosition(UInt32(0), UInt32(0)),
            )
            var tres = load_module_item_tree(rctx, sym.file_id)
            var gt_opt = rctx.green_tree_for_file(sym.file_id)
            var src_opt = rctx.state.vfs.read(sym.file_id)
            if tres.is_known() and gt_opt and src_opt:
                var it_t = tres.value.value().copy()
                var idx = Int(sym.item_index)
                if idx < len(it_t.items):
                    var tsrc = src_opt.value().get().text()
                    var tli = FileLineIndex(tsrc)
                    var tmp_int = StringInterner()
                    var t_itree = extract_item_tree_from_tree(
                        sym.file_id, gt_opt.value(), tmp_int
                    )
                    if idx < len(t_itree.items):
                        rng = _item_name_range(
                            gt_opt.value(), t_itree, tmp_int, tsrc, tli, idx
                        )
            return Optional(
                LspDefinitionTarget(
                    Optional(LspLocation(tpath, rng)),
                    None,
                    None,
                    False,
                    sym.decl_id,
                )
            )
    return None


def compute_type_definition(
    cur_src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    workspace_files: List[WorkspaceFileDoc],
    base_image: Optional[FrozenBaseImage] = None,
    extra_locals: List[CompletionLocalBinding] = List[CompletionLocalBinding](),
) -> Optional[LspDefinitionTarget]:
    """Resolve `textDocument/typeDefinition` for variable, parameter, field, or call.
    """
    var off_opt = line_index.try_byte_offset_from_utf16(cur_src, pos)
    if not off_opt:
        return None
    var byte_off = Int(off_opt.value())
    var info = _extract_ident_span_at_byte(cur_src, byte_off)
    var name = info[0]
    var qual = info[3]
    if name.byte_length() == 0:
        return None

    var binfo = extract_enclosing_block_slice(cur_src, byte_off)
    var locals_list = scan_block_locals(
        cur_src, binfo[0], binfo[1], binfo[3], extra_locals
    )

    var target_type: String
    if qual.byte_length() > 0:
        var recv_ty = _strip_generic_args(_lookup_local_type(locals_list, qual))
        if recv_ty.byte_length() == 0:
            recv_ty = _strip_generic_args(qual)
        target_type = _lookup_field_type_on_type(
            recv_ty, name, tree, item_tree, interner, base_image
        )
    else:
        target_type = _lookup_local_type(locals_list, name)
        if target_type.byte_length() == 0:
            target_type = _lookup_fn_return_type(
                name, tree, item_tree, interner, base_image
            )
        if target_type.byte_length() == 0:
            target_type = name.copy()

    return _resolve_type_decl_target(target_type, workspace_files, base_image)


def compute_type_definition_with_ctx(
    cur_src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    workspace_files: List[WorkspaceFileDoc],
    mut rctx: ResolverContext,
    module_name: String = "",
    base_image: Optional[FrozenBaseImage] = None,
    extra_locals: List[CompletionLocalBinding] = List[CompletionLocalBinding](),
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> Optional[LspDefinitionTarget]:
    """Resolve `textDocument/typeDefinition` using `LspSemanticSnapshot` and `ResolverContext`.
    """
    var off_opt = line_index.try_byte_offset_from_utf16(cur_src, pos)
    if not off_opt:
        return None
    var byte_off = Int(off_opt.value())
    var info = _extract_ident_span_at_byte(cur_src, byte_off)
    var name = info[0]
    var qual = info[3]
    if name.byte_length() == 0:
        return None

    var binfo = extract_enclosing_block_slice(cur_src, byte_off)
    var locals_list = scan_block_locals(
        cur_src, binfo[0], binfo[1], binfo[3], extra_locals
    )

    var target_type: String
    if qual.byte_length() > 0:
        var recv_ty = _unwrap_snap_alias_sem(
            _lookup_local_type(locals_list, qual), sem_snapshot
        )
        if recv_ty.byte_length() == 0:
            recv_ty = _unwrap_snap_alias_sem(qual, sem_snapshot)
        target_type = _lookup_field_type_on_type(
            recv_ty, name, tree, item_tree, interner, base_image
        )
        if target_type.byte_length() == 0:
            if case .some(ref snap) = sem_snapshot:
                if snap.valid:
                    if case .some(ms) = snap.lookup_member(recv_ty, name):
                        target_type = ms.type_name.copy()
    else:
        target_type = _lookup_local_type(locals_list, name)
        if target_type.byte_length() == 0:
            if case .some(ref snap) = sem_snapshot:
                if snap.valid:
                    target_type = snap.lookup_symbol_type(name)
                    if target_type.byte_length() == 0:
                        if case .some(fsigs) = snap.local_fn_sigs.find(name):
                            if len(fsigs) > 0:
                                target_type = fsigs[0].return_type.copy()
        if target_type.byte_length() == 0:
            target_type = _lookup_fn_return_type(
                name, tree, item_tree, interner, base_image
            )
        if target_type.byte_length() == 0:
            target_type = name.copy()

    var unwrapped = _unwrap_snap_alias_sem(target_type, sem_snapshot)
    var via_ctx = _resolve_type_target_via_rctx(
        rctx, module_name, unwrapped, base_image
    )
    if via_ctx:
        return via_ctx^
    return _resolve_type_decl_target(unwrapped, workspace_files, base_image)


def _dedup_append_impl_target(
    mut out: List[LspDefinitionTarget], var target: LspDefinitionTarget
):
    for i in range(len(out)):
        if out[i].is_mojoc != target.is_mojoc:
            continue
        if target.is_mojoc:
            if out[i].virtual_uri and target.virtual_uri:
                if out[i].virtual_uri.value() == target.virtual_uri.value():
                    return
        elif Bool(out[i].location) and Bool(target.location):
            if (
                out[i].location.value().file_path
                == target.location.value().file_path
                and out[i].location.value().range.start.line
                == target.location.value().range.start.line
            ):
                return
    out.append(target^)


def _compute_implementation_impl(
    cur_src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    workspace_files: List[WorkspaceFileDoc],
    base_image: Optional[FrozenBaseImage],
    include_roots: List[String],
    module_name: String,
    sem_snapshot: Optional[LspSemanticSnapshot],
    rctx_opt: Optional[
        MutPointer[ResolverContext, MutUnsafeUntrackedOrigin]
    ] = None,
    cancel: CancelToken = CancelToken.none(),
) -> List[LspDefinitionTarget]:
    """Find trait conformances (`sema_traits.conforms_by_name`), `__extension` blocks, and overrides.
    """
    var out = List[LspDefinitionTarget]()
    var off_opt = line_index.try_byte_offset_from_utf16(cur_src, pos)
    if not off_opt:
        return out^
    var byte_off = Int(off_opt.value())
    var info = _extract_ident_span_at_byte(cur_src, byte_off)
    var name = info[0]
    if name.byte_length() == 0:
        return out^

    var canon_name = _unwrap_snap_alias_sem(name, sem_snapshot)
    if canon_name.byte_length() == 0:
        canon_name = name.copy()

    # Single `PARSE_LAZY_DECL` pass across workspace files (reused for classification & matching).
    var is_trait = False
    var is_method = False
    var parsed_trees = List[GreenTree](capacity=len(workspace_files))
    var parsed_ints = List[StringInterner](capacity=len(workspace_files))
    var parsed_itrees = List[ItemTree](capacity=len(workspace_files))
    for fi in range(len(workspace_files)):
        if cancel.is_cancelled():
            return out^
        var wt = parse_source(workspace_files[fi].src, PARSE_LAZY_DECL)
        var wi = StringInterner()
        var wit = extract_item_tree_from_tree(FileId(UInt32(fi)), wt, wi)
        for ii in range(len(wit.items)):
            ref it = wit.items[ii]
            if wi.resolve(it.name) == canon_name:
                if it.kind == ItemKind.TRAIT:
                    is_trait = True
                elif it.kind == ItemKind.FUNC and it.parent_idx >= 0:
                    is_method = True
        parsed_trees.append(wt^)
        parsed_ints.append(wi^)
        parsed_itrees.append(wit^)

    if not is_trait:
        if case .some(rcp) = rctx_opt:
            var mname = (
                module_name if module_name.byte_length()
                > 0 else String(PRELUDE_MODULE_NAME)
            )
            var sres = module_scope(rcp[], mname)
            if sres.is_known():
                var rres = resolve_path(rcp[], sres.value.value(), name)
                if rres.is_known():
                    var syms = rres.value.value().copy()
                    if len(syms) > 0:
                        canon_name = rcp[].sym_name(syms[0].name)
                        if (
                            syms[0].source_kind == SYMBOL_ORIGIN_BASE
                            and syms[0].base_decl_idx != INVALID_RAW_ID
                        ):
                            if case .some(img) = base_image:
                                if case .some(rec) = img.decl_record(
                                    syms[0].base_decl_idx
                                ):
                                    if rec.kind == CoreDeclKind.TRAIT.code:
                                        is_trait = True
                        elif (
                            syms[0].source_kind == SYMBOL_ORIGIN_SOURCE
                            and syms[0].item_index >= 0
                        ):
                            var tres = load_module_item_tree(
                                rcp[], syms[0].file_id
                            )
                            if tres.is_known():
                                var it_t = tres.value.value().copy()
                                if Int(syms[0].item_index) < len(it_t.items):
                                    if (
                                        it_t.items[Int(syms[0].item_index)].kind
                                        == ItemKind.TRAIT
                                    ):
                                        is_trait = True

    if not is_trait and base_image:
        var img = base_image.value()
        var bmatches = img.lookup_decls_by_name_global(canon_name)
        for mi in range(len(bmatches)):
            if case .some(rec) = img.decl_record(bmatches[mi].raw):
                if rec.kind == CoreDeclKind.TRAIT.code:
                    is_trait = True
                    break

    for fi in range(len(workspace_files)):
        if cancel.is_cancelled():
            return out^
        ref wf = workspace_files[fi]
        ref wtree = parsed_trees[fi]
        ref wint = parsed_ints[fi]
        ref witree = parsed_itrees[fi]
        var wli = FileLineIndex(wf.src)
        var wf_mod = compute_lsp_module_name(wf.path, include_roots)
        for ii in range(len(witree.items)):
            ref it = witree.items[ii]
            var iname = wint.resolve(it.name)
            if is_trait:
                if (
                    it.kind == ItemKind.STRUCT
                    or it.kind == ItemKind.ENUM
                    or it.kind == ItemKind.UNION
                    or it.kind == ItemKind.EXTENSION
                ):
                    var matched = False
                    var traits = _extract_declared_traits_list(
                        wtree.arena[], it.node_handle
                    )
                    for ti in range(len(traits)):
                        if traits[ti] == canon_name:
                            matched = True
                            break
                    if not matched and it.kind != ItemKind.EXTENSION:
                        if case .some(ref snap) = sem_snapshot:
                            if snap.valid and wf_mod == module_name:
                                if case .some(
                                    st_traits
                                ) = snap.local_struct_traits.find(iname):
                                    for ti in range(len(st_traits)):
                                        if (
                                            _strip_generic_args(st_traits[ti])
                                            == canon_name
                                        ):
                                            matched = True
                                            break
                    if not matched and it.kind != ItemKind.EXTENSION:
                        if case .some(rcp) = rctx_opt:
                            var qmod = (
                                wf_mod if wf_mod.byte_length()
                                > 0 else module_name
                            )
                            if qmod.byte_length() == 0:
                                qmod = String(PRELUDE_MODULE_NAME)
                            var sc_res = module_scope(rcp[], qmod)
                            if sc_res.is_known():
                                var cres = conforms_by_name(
                                    rcp[],
                                    sc_res.value.value(),
                                    _strip_generic_args(iname),
                                    canon_name,
                                    InferenceState(),
                                )
                                if cres.is_conforms():
                                    matched = True
                                else:
                                    # Check subtrait relationship against directly declared traits.
                                    for ti in range(len(traits)):
                                        if is_subtrait_by_name(
                                            rcp[],
                                            sc_res.value.value(),
                                            traits[ti],
                                            canon_name,
                                        ):
                                            matched = True
                                            break
                    if matched:
                        var rng = _item_name_range(
                            wtree, witree, wint, wf.src, wli, ii
                        )
                        _dedup_append_impl_target(
                            out,
                            LspDefinitionTarget(
                                Optional(LspLocation(wf.uri, rng)),
                                None,
                                None,
                                False,
                                DeclId(UInt32(ii)),
                            ),
                        )
            elif is_method:
                if (
                    it.kind == ItemKind.FUNC
                    and it.parent_idx >= 0
                    and iname == canon_name
                ):
                    var rng = _item_name_range(
                        wtree, witree, wint, wf.src, wli, ii
                    )
                    _dedup_append_impl_target(
                        out,
                        LspDefinitionTarget(
                            Optional(LspLocation(wf.uri, rng)),
                            None,
                            None,
                            False,
                            DeclId(UInt32(ii)),
                        ),
                    )
            else:
                if (
                    it.kind == ItemKind.EXTENSION
                    and _strip_generic_args(iname) == canon_name
                ):
                    var rng = _item_name_range(
                        wtree, witree, wint, wf.src, wli, ii
                    )
                    _dedup_append_impl_target(
                        out,
                        LspDefinitionTarget(
                            Optional(LspLocation(wf.uri, rng)),
                            None,
                            None,
                            False,
                            DeclId(UInt32(ii)),
                        ),
                    )

    # Also consult `FrozenBaseImage` conformance index for trait implementors (capped at 64).
    if is_trait:
        if case .some(img) = base_image:
            var tmatches = img.lookup_decls_by_name_global(canon_name)
            var tset = Set[UInt32]()
            for ti in range(len(tmatches)):
                tset.add(_follow_base_alias_chain(img, tmatches[ti].raw))
            if len(tset) > 0:
                var cidx = img.conformance_index()
                var added = 0
                for ci in range(len(cidx)):
                    if added >= 64:
                        break
                    var ent = cidx[ci]
                    if ent.trait_decl in tset:
                        if case .some(srec) = img.decl_record(ent.subject_decl):
                            var sname = String(img.get_str(srec.name_sym))
                            var mq = String("std")
                            if case .some(mrec) = img.module_record(
                                srec.module_id
                            ):
                                mq = String(
                                    img.get_str(mrec.qualified_name_sym)
                                )
                            var vuri = make_mojoc_virtual_uri(mq, sname)
                            var stub = String(
                                "# ", sname, " conforms to ", canon_name, "\n"
                            )
                            _dedup_append_impl_target(
                                out,
                                LspDefinitionTarget(
                                    None,
                                    Optional(vuri^),
                                    Optional(stub^),
                                    True,
                                    DeclId(ent.subject_decl),
                                ),
                            )
                            added += 1
    return out^


def compute_implementation(
    cur_src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    workspace_files: List[WorkspaceFileDoc],
    base_image: Optional[FrozenBaseImage] = None,
) -> List[LspDefinitionTarget]:
    """Find trait conformances, struct `__extension` blocks, and method overrides.
    """
    return _compute_implementation_impl(
        cur_src,
        line_index,
        pos,
        workspace_files,
        base_image,
        List[String](),
        String(""),
        None,
        None,
    )


def compute_implementation_with_ctx(
    cur_src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    workspace_files: List[WorkspaceFileDoc],
    mut rctx: ResolverContext,
    include_roots: List[String],
    module_name: String = "",
    base_image: Optional[FrozenBaseImage] = None,
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
    cancel: CancelToken = CancelToken.none(),
) -> List[LspDefinitionTarget]:
    """Find trait conformances (via `mo_v4.sema_traits.conforms_by_name`), `__extension`s, and overrides.
    """
    var rctx_ptr = Pointer(to=rctx).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    return _compute_implementation_impl(
        cur_src,
        line_index,
        pos,
        workspace_files,
        base_image,
        include_roots,
        module_name,
        sem_snapshot,
        Optional(rctx_ptr),
        cancel,
    )


# ---------------------------------------------------------------------------
# 6. `code_actions` (upstream `--experimental-fixit` quick fixes)
# ---------------------------------------------------------------------------


def _wants_kind(only_kinds: List[String], kind: StaticString) -> Bool:
    if len(only_kinds) == 0:
        return True
    var kstr = String(kind)
    for i in range(len(only_kinds)):
        if only_kinds[i] == kstr or kstr.startswith(only_kinds[i]):
            return True
    return False


def _split_top_level_commas(text: String) -> List[String]:
    var out = List[String]()
    var bs = text.as_bytes()
    var n = len(bs)
    var depth_p = 0
    var depth_b = 0
    var depth_c = 0
    var in_quote: UInt8 = 0
    var start = 0
    for i in range(n):
        var c = bs[i]
        if in_quote != 0:
            if c == in_quote and (i == 0 or bs[i - 1] != UInt8(ord("\\"))):
                in_quote = 0
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            in_quote = c
            continue
        if c == UInt8(ord("#")):
            break
        if c == UInt8(ord("(")):
            depth_p += 1
        elif c == UInt8(ord(")")) and depth_p > 0:
            depth_p -= 1
        elif c == UInt8(ord("[")):
            depth_b += 1
        elif c == UInt8(ord("]")) and depth_b > 0:
            depth_b -= 1
        elif c == UInt8(ord("{")):
            depth_c += 1
        elif c == UInt8(ord("}")) and depth_c > 0:
            depth_c -= 1
        elif (
            c == UInt8(ord(","))
            and depth_p == 0
            and depth_b == 0
            and depth_c == 0
        ):
            var part = _trim_ws(String(text[byte=start:i]))
            if part.byte_length() > 0:
                out.append(part^)
            start = i + 1
    var tail = _trim_ws(String(text[byte=start:n]))
    if tail.byte_length() > 0:
        out.append(tail^)
    return out^


def _find_top_level_colon(text: String) -> Int:
    var bs = text.as_bytes()
    var n = len(bs)
    var dp = 0
    var db = 0
    var dc = 0
    var in_quote: UInt8 = 0
    for i in range(n):
        var c = bs[i]
        if in_quote != 0:
            if c == in_quote and (i == 0 or bs[i - 1] != UInt8(ord("\\"))):
                in_quote = 0
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            in_quote = c
            continue
        if c == UInt8(ord("#")):
            return -1
        if c == UInt8(ord("(")):
            dp += 1
        elif c == UInt8(ord(")")) and dp > 0:
            dp -= 1
        elif c == UInt8(ord("[")):
            db += 1
        elif c == UInt8(ord("]")) and db > 0:
            db -= 1
        elif c == UInt8(ord("{")):
            dc += 1
        elif c == UInt8(ord("}")) and dc > 0:
            dc -= 1
        elif c == UInt8(ord(":")) and dp == 0 and db == 0 and dc == 0:
            return i
    return -1


def _parse_balanced_type_expr(raw: String) -> String:
    var s = _trim_ws(raw)
    var bs = s.as_bytes()
    var n = len(bs)
    var dp = 0
    var db = 0
    var end = 0
    while end < n:
        var c = bs[end]
        if c == UInt8(ord("[")):
            db += 1
        elif c == UInt8(ord("]")) and db > 0:
            db -= 1
        elif c == UInt8(ord("(")):
            dp += 1
        elif c == UInt8(ord(")")) and dp > 0:
            dp -= 1
        elif (
            db == 0
            and dp == 0
            and (
                c == UInt8(ord("="))
                or c == UInt8(ord(","))
                or c == UInt8(ord(")"))
                or c == UInt8(ord("]"))
                or c == UInt8(ord(":"))
                or c == UInt8(ord("#"))
                or c == UInt8(ord("\n"))
            )
        ):
            break
        end += 1
    return _trim_ws(String(s[byte=0:end]))


def _append_params_from_blob(
    param_blob: String, mut out: List[CompletionLocalBinding]
):
    var parts = _split_top_level_commas(param_blob)
    for i in range(len(parts)):
        var pseg = parts[i]
        if pseg.byte_length() == 0 or pseg == "/" or pseg == "*":
            continue
        var ptok = pseg.copy()
        var strip_kws = [
            "read ",
            "mut ",
            "var ",
            "out ",
            "deinit ",
            "ref ",
            "owned ",
            "borrowed ",
            "inout ",
        ]
        for ski in range(len(strip_kws)):
            var sk = String(strip_kws[ski])
            if ptok.startswith(sk):
                ptok = _trim_ws(String(ptok[byte = sk.byte_length() :]))
                break
        if ptok.startswith("**"):
            var r2 = String(ptok[byte=2:])
            ptok = r2^
        elif ptok.startswith("*"):
            var r1 = String(ptok[byte=1:])
            ptok = r1^
        var pbs = ptok.as_bytes()
        var nm_end = 0
        while nm_end < len(pbs) and _is_ident_char(pbs[nm_end]):
            nm_end += 1
        if nm_end == 0:
            continue
        var pname = String(ptok[byte=0:nm_end])
        var col = _find_top_level_colon(ptok)
        if col >= nm_end:
            var ptype = _parse_balanced_type_expr(
                String(ptok[byte = col + 1 :])
            )
            if ptype.byte_length() > 0:
                out.append(CompletionLocalBinding(pname, ptype, is_param=True))


def _find_matching_delim(
    bs: Span[UInt8, _], open_idx: Int, limit: Int, open_b: UInt8, close_b: UInt8
) -> Int:
    var d = 0
    for i in range(open_idx, limit):
        if bs[i] == open_b:
            d += 1
        elif bs[i] == close_b:
            d -= 1
            if d == 0:
                return i
    return -1


def _scan_match_local_types(
    src: String, block_start: Int, match_line_start: Int
) -> List[CompletionLocalBinding]:
    """Scan enclosing function `[...]` comptime params, `(...)` params, and `var` bindings preserving balanced `[...]` type args.
    """
    var out = List[CompletionLocalBinding]()
    var bs = src.as_bytes()
    var end = match_line_start if match_line_start <= len(bs) else len(bs)
    var pos = block_start if block_start >= 0 else 0
    while pos < end:
        var nl = pos
        while nl < end and bs[nl] != UInt8(ord("\n")):
            nl += 1
        var trimmed = _trim_ws(String(src[byte=pos:nl]))
        if (
            trimmed.startswith("def ")
            or trimmed.startswith("fn ")
            or trimmed.startswith("async def ")
            or trimmed.startswith("async fn ")
        ):
            var scan = pos
            while (
                scan < end
                and bs[scan] != UInt8(ord("("))
                and bs[scan] != UInt8(ord("["))
                and bs[scan] != UInt8(ord(":"))
            ):
                scan += 1
            if scan < end and bs[scan] == UInt8(ord("[")):
                var close_b = _find_matching_delim(
                    bs, scan, end, UInt8(ord("[")), UInt8(ord("]"))
                )
                if close_b > scan:
                    _append_params_from_blob(
                        String(src[byte = scan + 1 : close_b]), out
                    )
                    scan = close_b + 1
                    while (
                        scan < end
                        and bs[scan] != UInt8(ord("("))
                        and bs[scan] != UInt8(ord(":"))
                    ):
                        scan += 1
            if scan < end and bs[scan] == UInt8(ord("(")):
                var close_p = _find_matching_delim(
                    bs, scan, end, UInt8(ord("(")), UInt8(ord(")"))
                )
                if close_p > scan:
                    _append_params_from_blob(
                        String(src[byte = scan + 1 : close_p]), out
                    )
                    pos = close_p + 1
                    while pos < end and bs[pos] != UInt8(ord("\n")):
                        pos += 1
                    pos += 1
                    continue
        elif trimmed.startswith("var "):
            var rest = _trim_ws(String(trimmed[byte=4:]))
            var rbs = rest.as_bytes()
            var ne = 0
            while ne < len(rbs) and _is_ident_char(rbs[ne]):
                ne += 1
            if ne > 0:
                var vname = String(rest[byte=0:ne])
                var col = _find_top_level_colon(rest)
                if col >= ne:
                    var vtype = _parse_balanced_type_expr(
                        String(rest[byte = col + 1 :])
                    )
                    if vtype.byte_length() > 0:
                        out.append(CompletionLocalBinding(vname, vtype))
                elif case .some(eq) = rest.find("="):
                    var rhs = _trim_ws(String(rest[byte = eq + 1 :]))
                    if rhs == "True" or rhs == "False":
                        out.append(
                            CompletionLocalBinding(vname, String("Bool"))
                        )
                    else:
                        var h_end = 0
                        var h_bs = rhs.as_bytes()
                        while h_end < len(h_bs) and (
                            _is_ident_char(h_bs[h_end])
                            or h_bs[h_end] == UInt8(ord("["))
                            or h_bs[h_end] == UInt8(ord("]"))
                            or h_bs[h_end] == UInt8(ord(","))
                            or h_bs[h_end] == UInt8(ord(" "))
                        ):
                            if h_bs[h_end] == UInt8(ord("(")):
                                break
                            h_end += 1
                        if h_end < len(h_bs) and h_bs[h_end] == UInt8(ord("(")):
                            var ctor_ty = _trim_ws(String(rhs[byte=0:h_end]))
                            if ctor_ty.byte_length() > 0:
                                out.append(
                                    CompletionLocalBinding(vname, ctor_ty)
                                )
        pos = nl + 1
    return out^


def _strip_optional_type_name(type_str: String) -> String:
    var t = _trim_ws(type_str)
    if t.startswith("Optional[") and t.endswith("]"):
        return String("Optional")
    return t^


def _parse_union_variant_arity(variant_text: String) -> Int:
    var s = _trim_ws(variant_text)
    var bs = s.as_bytes()
    var n = len(bs)
    var lp = -1
    for i in range(n):
        if bs[i] == UInt8(ord("(")):
            lp = i
            break
    if lp < 0:
        return 0
    var rp = _find_matching_delim(bs, lp, n, UInt8(ord("(")), UInt8(ord(")")))
    if rp <= lp + 1:
        return 0
    var inner = _trim_ws(String(s[byte = lp + 1 : rp]))
    if inner.byte_length() == 0:
        return 0
    return len(_split_top_level_commas(inner))


def _resolve_pattern_space_for_type(
    type_str: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    depth: Int = 0,
) -> Tuple[PatternSpace, Bool]:
    """Build a `PatternSpace` for `type_str`; returns `(space, is_finite_known)`.
    """
    if depth > 8:
        return (PatternSpace.too_complex(), False)
    var t = _trim_ws(type_str)
    if t.byte_length() == 0:
        return (PatternSpace.open_space(), False)
    if t == "Bool":
        return (PatternSpace.bool_space(), True)
    if t == "Int":
        return (PatternSpace.int_space(), False)
    if t == "String":
        return (PatternSpace.string_space(), False)
    # upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:2839-2859 — Optional is enum-style (.some/.none).
    if t == "Optional" or (t.startswith("Optional[") and t.endswith("]")):
        var opt_cases = List[String]()
        opt_cases.append(String("some"))
        opt_cases.append(String("none"))
        return (PatternSpace.enum_space(String("Optional"), opt_cases), True)
    if t.startswith("Tuple[") and t.endswith("]"):
        var inner = String(t[byte = 6 : t.byte_length() - 1])
        var parts = _split_top_level_commas(inner)
        var elem_spaces = List[PatternSpace]()
        var all_finite = True
        for pi in range(len(parts)):
            var ep = _resolve_pattern_space_for_type(
                parts[pi], tree, item_tree, interner, depth + 1
            )
            if not ep[1]:
                all_finite = False
            elem_spaces.append(ep[0].copy())
        if all_finite and len(elem_spaces) > 0:
            return (PatternSpace.tuple_space(elem_spaces), True)
        return (PatternSpace.too_complex(), False)

    var base_name = _strip_generic_args(t)
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if interner.resolve(it.name) != base_name:
            continue
        if it.kind == ItemKind.ENUM:
            var cases = List[String]()
            var kids = item_tree.children_of(i)
            for k in range(len(kids)):
                ref kit = item_tree.items[kids[k]]
                if kit.kind == ItemKind.VARIANT:
                    var vnm = interner.resolve(kit.name)
                    if vnm.byte_length() > 0:
                        cases.append(vnm^)
            if len(cases) > 0:
                return (PatternSpace.enum_space(base_name, cases), True)
        elif it.kind == ItemKind.UNION:
            var specs = List[UnionVariantSpec]()
            var kids = item_tree.children_of(i)
            for k in range(len(kids)):
                ref kit = item_tree.items[kids[k]]
                if kit.kind == ItemKind.VARIANT:
                    var vnm = interner.resolve(kit.name)
                    if vnm.byte_length() > 0:
                        var vtxt = tree.arena[].render(kit.node_handle)
                        var arity = _parse_union_variant_arity(vtxt)
                        specs.append(UnionVariantSpec(vnm, arity))
            if len(specs) > 0:
                return (PatternSpace.union_space(base_name, specs), True)
        elif it.kind == ItemKind.STRUCT:
            var fnames = List[String]()
            var fspaces = List[PatternSpace]()
            var all_finite = True
            var kids = item_tree.children_of(i)
            for k in range(len(kids)):
                ref kit = item_tree.items[kids[k]]
                if kit.kind == ItemKind.VAR:
                    var fnm = interner.resolve(kit.name)
                    var ftxt = tree.arena[].render(kit.node_handle)
                    var col = _find_top_level_colon(ftxt)
                    if fnm.byte_length() == 0 or col < 0:
                        all_finite = False
                        break
                    var fty = _parse_balanced_type_expr(
                        String(ftxt[byte = col + 1 :])
                    )
                    var fp = _resolve_pattern_space_for_type(
                        fty, tree, item_tree, interner, depth + 1
                    )
                    if not fp[1]:
                        all_finite = False
                        break
                    fnames.append(fnm^)
                    fspaces.append(fp[0].copy())
            if all_finite and len(fnames) > 0:
                return (
                    PatternSpace.struct_space(base_name, fnames, fspaces),
                    True,
                )
    return (PatternSpace.open_space(base_name), False)


def _strip_case_guard(pat_raw: String) -> Tuple[String, Bool]:
    var s = _trim_ws(pat_raw)
    var bs = s.as_bytes()
    var n = len(bs)
    var dp = 0
    var db = 0
    var in_quote: UInt8 = 0
    for i in range(n):
        var c = bs[i]
        if in_quote != 0:
            if c == in_quote and (i == 0 or bs[i - 1] != UInt8(ord("\\"))):
                in_quote = 0
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            in_quote = c
            continue
        if c == UInt8(ord("(")):
            dp += 1
        elif c == UInt8(ord(")")) and dp > 0:
            dp -= 1
        elif c == UInt8(ord("[")):
            db += 1
        elif c == UInt8(ord("]")) and db > 0:
            db -= 1
        elif dp == 0 and db == 0 and i + 3 <= n:
            if (
                c == UInt8(ord("i"))
                and bs[i + 1] == UInt8(ord("f"))
                and (i == 0 or not _is_ident_char(bs[i - 1]))
                and (i + 2 == n or not _is_ident_char(bs[i + 2]))
            ):
                return (_trim_ws(String(s[byte=0:i])), True)
    return (s^, False)


struct _ParsedMatchStmt(Copyable, Movable):
    var header_range: LspRange
    var match_kw_range: LspRange
    var insert_pos: LspPosition
    var match_indent: Int
    var space: PatternSpace
    var space_finite: Bool
    var cases: List[MatchCaseInput]

    def __init__(
        out self,
        header_range: LspRange,
        match_kw_range: LspRange,
        insert_pos: LspPosition,
        match_indent: Int,
        var space: PatternSpace,
        space_finite: Bool,
        var cases: List[MatchCaseInput],
    ):
        self.header_range = header_range
        self.match_kw_range = match_kw_range
        self.insert_pos = insert_pos
        self.match_indent = match_indent
        self.space = space^
        self.space_finite = space_finite
        self.cases = cases^


def _scan_match_statements(
    src: String,
    line_index: FileLineIndex,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
) -> List[_ParsedMatchStmt]:
    """Parse every `match` / `comptime match` statement (including incomplete empty headers).
    """
    var out = List[_ParsedMatchStmt]()
    var bs = src.as_bytes()
    var n = len(bs)
    var pos = 0
    var line_no: UInt32 = 0
    while pos < n:
        var nl = pos
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        var line = String(src[byte=pos:nl])
        var trimmed = _trim_ws(line)
        var is_comptime = trimmed.startswith("comptime match ")
        var is_plain = trimmed.startswith("match ")
        if (is_comptime or is_plain) and trimmed.endswith(":"):
            var match_ind = _line_indent_cols(bs, pos, nl)
            var prefix_len = 15 if is_comptime else 6
            var subj_raw = _trim_ws(
                String(trimmed[byte = prefix_len : trimmed.byte_length() - 1])
            )
            var kw_rel = line.find("match ").or_else(0)
            var kw_start = UInt32(pos + kw_rel)
            var kw_end = kw_start + UInt32(5)
            var hdr_start = UInt32(pos + match_ind)
            var hdr_end = UInt32(nl)
            while hdr_end > hdr_start and (
                bs[Int(hdr_end) - 1] == UInt8(ord(" "))
                or bs[Int(hdr_end) - 1] == UInt8(ord("\t"))
                or bs[Int(hdr_end) - 1] == UInt8(ord("\r"))
            ):
                hdr_end -= UInt32(1)
            var header_range = line_index.utf16_range(src, hdr_start, hdr_end)
            var match_kw_range = line_index.utf16_range(src, kw_start, kw_end)
            var last_content_end = Int(hdr_end)

            # Scan `case` arms (`case` may align with `match` or be indented deeper).
            var cases = List[MatchCaseInput]()
            var scan = nl + 1
            var cur_case_indent = -1
            var cur_case_body_indent = -1
            var cur_case_same_line = False
            var cur_case_pat = String("")
            var cur_case_guard = False
            var cur_case_start = 0
            var cur_case_end = 0
            var has_pending_case = False
            var scan_line = line_no + UInt32(1)

            while scan < n:
                var snl = scan
                while snl < n and bs[snl] != UInt8(ord("\n")):
                    snl += 1
                var sline = String(src[byte=scan:snl])
                var strim = _trim_ws(sline)
                if strim.byte_length() == 0 or strim.startswith("#"):
                    scan = snl + 1
                    scan_line += UInt32(1)
                    continue
                var sind = _line_indent_cols(bs, scan, snl)
                var is_case = strim.startswith("case ")
                if is_case and sind >= match_ind:
                    if has_pending_case:
                        var b_ind = (
                            cur_case_body_indent if cur_case_body_indent
                            >= 0 else (cur_case_indent + 4)
                        )
                        cases.append(
                            MatchCaseInput.from_text(
                                cur_case_pat,
                                has_guard=cur_case_guard,
                                span=TextSpan(
                                    String(""),
                                    UInt32(cur_case_start),
                                    UInt32(cur_case_end),
                                    UInt32(0),
                                    UInt32(0),
                                ),
                                case_indent=cur_case_indent,
                                body_indent=b_ind,
                                is_same_line_body=cur_case_same_line,
                            )
                        )
                    var after_case = String(strim[byte=5:])
                    var col = _find_top_level_colon(after_case)
                    var pat_part = (
                        String(after_case[byte=0:col]) if col
                        >= 0 else after_case.copy()
                    )
                    var tail_part = _trim_ws(
                        String(after_case[byte = col + 1 :])
                    ) if col >= 0 else String("")
                    var pg = _strip_case_guard(pat_part)
                    cur_case_pat = pg[0].copy()
                    cur_case_guard = pg[1]
                    cur_case_indent = sind
                    cur_case_body_indent = -1
                    cur_case_same_line = tail_part.byte_length() > 0
                    cur_case_start = scan + sind
                    cur_case_end = snl
                    has_pending_case = True
                    last_content_end = snl
                elif has_pending_case and sind > cur_case_indent:
                    if cur_case_body_indent < 0 and not cur_case_same_line:
                        cur_case_body_indent = sind
                    last_content_end = snl
                else:
                    break
                scan = snl + 1
                scan_line += UInt32(1)

            if has_pending_case:
                var b_ind = (
                    cur_case_body_indent if cur_case_body_indent
                    >= 0 else (cur_case_indent + 4)
                )
                cases.append(
                    MatchCaseInput.from_text(
                        cur_case_pat,
                        has_guard=cur_case_guard,
                        span=TextSpan(
                            String(""),
                            UInt32(cur_case_start),
                            UInt32(cur_case_end),
                            UInt32(0),
                            UInt32(0),
                        ),
                        case_indent=cur_case_indent,
                        body_indent=b_ind,
                        is_same_line_body=cur_case_same_line,
                    )
                )

            # Trim trailing '\r' or spaces at insertion point (never cross '\n').
            while last_content_end > Int(hdr_start) and bs[
                last_content_end - 1
            ] == UInt8(ord("\r")):
                last_content_end -= 1
            var ins_pos = line_index.utf16_pos(src, UInt32(last_content_end))

            # Resolve subject `PatternSpace` (supports bare tuple `match a, b:`).
            var binfo = extract_enclosing_block_slice(src, pos)
            var locals_list = _scan_match_local_types(src, binfo[0], pos)
            var subj_parts = _split_top_level_commas(subj_raw)
            var space: PatternSpace
            var is_finite = False
            if len(subj_parts) > 1:
                var elem_spaces = List[PatternSpace]()
                var all_ok = True
                for si in range(len(subj_parts)):
                    var st = _lookup_local_type(locals_list, subj_parts[si])
                    var ep = _resolve_pattern_space_for_type(
                        st, tree, item_tree, interner
                    )
                    if not ep[1]:
                        all_ok = False
                    elem_spaces.append(ep[0].copy())
                if all_ok:
                    space = PatternSpace.tuple_space(elem_spaces)
                    is_finite = True
                else:
                    space = PatternSpace.too_complex()
            else:
                var subj_ty = _lookup_local_type(locals_list, subj_raw)
                if subj_ty.byte_length() == 0:
                    subj_ty = subj_raw.copy()
                var rp = _resolve_pattern_space_for_type(
                    subj_ty, tree, item_tree, interner
                )
                space = rp[0].copy()
                is_finite = rp[1]

            out.append(
                _ParsedMatchStmt(
                    header_range,
                    match_kw_range,
                    ins_pos,
                    match_ind,
                    space^,
                    is_finite,
                    cases^,
                )
            )
        pos = nl + 1
        line_no += UInt32(1)
    return out^


def collect_match_diagnostics(
    file_path: String,
    src: String,
    line_index: FileLineIndex,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
) -> List[LspDiagnostic]:
    """Emit upstream-compatible empty/non-exhaustive `match` diagnostics via `mo_v4.lifetimes`.
    """
    var out = List[LspDiagnostic]()
    var stmts = _scan_match_statements(
        src, line_index, tree, item_tree, interner
    )
    for i in range(len(stmts)):
        ref ms = stmts[i]
        # Skip non-empty open/unknown subjects to avoid false positives; always flag empty match.
        if len(ms.cases) > 0 and not ms.space_finite:
            continue
        var mres = check_match_exhaustiveness(
            ms.space,
            ms.cases,
            match_span=TextSpan(
                file_path,
                UInt32(0),
                UInt32(0),
                ms.match_kw_range.start.line + UInt32(1),
                ms.match_kw_range.start.col + UInt32(1),
            ),
            match_indent=ms.match_indent,
            emit_diagnostics=True,
        )
        for di in range(len(mres.diagnostics)):
            ref d = mres.diagnostics[di]
            if d.code == "E_EMPTY_MATCH":
                out.append(
                    LspDiagnostic(
                        file_path,
                        ms.match_kw_range,
                        Severity.ERROR,
                        d.code,
                        d.message,
                        source=String("mojo"),
                        category=String("Parse Error"),
                    )
                )
            elif d.code == "W_NON_EXHAUSTIVE_MATCH":
                out.append(
                    LspDiagnostic(
                        file_path,
                        ms.match_kw_range,
                        Severity.WARNING,
                        d.code,
                        d.message,
                        source=String("mojo"),
                        category=String("Warning"),
                    )
                )
    return out^


def _add_match_exhaustive_actions(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    req_range: LspRange,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    mut actions: List[LspCodeAction],
):
    """Emit upstream `"Add missing cases"` (`kind: "refactor"`) via `mo_v4.lifetimes` when cursor is on a `match` header.
    """
    var stmts = _scan_match_statements(
        src, line_index, tree, item_tree, interner
    )
    for i in range(len(stmts)):
        ref ms = stmts[i]
        # Upstream MojoServer.cpp:1201-1203: cursor must fall within the match header span.
        if not _ranges_overlap(ms.header_range, req_range):
            continue
        var mres = check_match_exhaustiveness(
            ms.space,
            ms.cases,
            match_indent=ms.match_indent,
            emit_diagnostics=False,
        )
        if mres.fix_it_new_text.byte_length() == 0:
            continue
        var edit = LspWorkspaceEdit()
        edit.add_edit(
            uri,
            LspTextEdit(
                LspRange(ms.insert_pos, ms.insert_pos),
                mres.fix_it_new_text,
            ),
        )
        actions.append(
            LspCodeAction(
                title=String(MATCH_CODE_ACTION_TITLE),
                kind=String(MATCH_CODE_ACTION_KIND),
                is_preferred=False,
                edit=Optional(edit^),
            )
        )


def _suggest_near_miss_ident(
    bad_name: String,
    src: String,
    byte_off: Int,
    item_tree: ItemTree,
    interner: StringInterner,
) -> Optional[String]:
    # upstream: Mojo/lib/MojoParser/ExprNodes.cpp:1036-1040
    if bad_name == "typeof":
        return Optional(String("type_of"))
    if bad_name == "originof":
        return Optional(String("origin_of"))

    var best = String("")
    var best_dist = 3
    var binfo = extract_enclosing_block_slice(src, byte_off)
    var locals_list = scan_block_locals(src, binfo[0], binfo[1], binfo[3])
    for i in range(len(locals_list)):
        var cand = locals_list[i].name
        if cand == bad_name:
            continue
        var d = _levenshtein(bad_name, cand)
        if d > 0 and d < best_dist:
            best_dist = d
            best = cand^
    for i in range(len(item_tree.items)):
        if item_tree.items[i].kind == ItemKind.IMPORT:
            continue
        var cand = interner.resolve(item_tree.items[i].name)
        if cand == bad_name:
            continue
        var d = _levenshtein(bad_name, cand)
        if d > 0 and d < best_dist:
            best_dist = d
            best = cand^
    if best.byte_length() > 0:
        return Optional(best^)
    return None


def _replace_word_on_line(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    line_start: Int,
    line_end: Int,
    word: String,
    replacement: String,
    title: String,
    is_preferred: Bool,
    mut actions: List[LspCodeAction],
    diag_opt: Optional[LspDiagnostic] = None,
):
    var sub = String(src[byte=line_start:line_end])
    if case .some(rel) = sub.find(word):
        var abs_s = line_start + rel
        var abs_e = abs_s + word.byte_length()
        var bs = src.as_bytes()
        var left_ok = abs_s == line_start or not _is_ident_char(bs[abs_s - 1])
        var right_ok = abs_e >= line_end or not _is_ident_char(bs[abs_e])
        if left_ok and right_ok:
            var rng = line_index.utf16_range(src, UInt32(abs_s), UInt32(abs_e))
            var edit = LspWorkspaceEdit()
            edit.add_edit(uri, LspTextEdit(rng, replacement))
            var diags = List[LspDiagnostic]()
            if case .some(d) = diag_opt:
                diags.append(d.copy())
            actions.append(
                LspCodeAction(
                    title=title,
                    kind=String(CODE_ACTION_QUICKFIX),
                    is_preferred=is_preferred,
                    edit=Optional(edit^),
                    diagnostics=diags,
                )
            )


def compute_code_actions(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    req_range: LspRange,
    diagnostics: List[LspDiagnostic],
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    only_kinds: List[String] = List[String](),
    match_client_diags_any_range: Bool = False,
) -> List[LspCodeAction]:
    """Generate LSP quick-fix and refactor code actions matching upstream Mojo 1.3.0.
    """
    var actions = List[LspCodeAction]()
    var want_quickfix = _wants_kind(only_kinds, CODE_ACTION_QUICKFIX)
    var want_refactor = _wants_kind(only_kinds, CODE_ACTION_REFACTOR)
    var bs = src.as_bytes()
    var n = len(bs)

    if want_quickfix:
        # 1. Line-level syntax / migration fix-its mirroring upstream MojoParser FixIts.
        var pos = 0
        var line_no: UInt32 = 0
        while pos < n:
            var nl = pos
            while nl < n and bs[nl] != UInt8(ord("\n")):
                nl += 1
            if (
                line_no >= req_range.start.line
                and line_no <= req_range.end.line
            ):
                var trimmed = _trim_ws(String(src[byte=pos:nl]))
                # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:2294 / ParserExprs.cpp:1427
                if trimmed.startswith("fn "):
                    _replace_word_on_line(
                        uri,
                        src,
                        line_index,
                        pos,
                        nl,
                        String("fn"),
                        String("def"),
                        String("Replace deprecated 'fn' with 'def'"),
                        True,
                        actions,
                    )
                # Mojo 1.3.0: `alias` -> `comptime`
                if trimmed.startswith("alias "):
                    _replace_word_on_line(
                        uri,
                        src,
                        line_index,
                        pos,
                        nl,
                        String("alias"),
                        String("comptime"),
                        String("Replace 'alias' with 'comptime'"),
                        True,
                        actions,
                    )
                # upstream: Mojo/lib/MojoParser/Signatures.cpp:295,301,1597
                if "borrowed " in trimmed:
                    _replace_word_on_line(
                        uri,
                        src,
                        line_index,
                        pos,
                        nl,
                        String("borrowed"),
                        String("read"),
                        String("Replace deprecated 'borrowed' with 'read'"),
                        True,
                        actions,
                    )
                if "owned " in trimmed:
                    _replace_word_on_line(
                        uri,
                        src,
                        line_index,
                        pos,
                        nl,
                        String("owned"),
                        String("var"),
                        String("Replace deprecated 'owned' with 'var'"),
                        True,
                        actions,
                    )
                if "inout " in trimmed:
                    _replace_word_on_line(
                        uri,
                        src,
                        line_index,
                        pos,
                        nl,
                        String("inout"),
                        String("mut"),
                        String("Replace deprecated 'inout' with 'mut'"),
                        True,
                        actions,
                    )
            pos = nl + 1
            line_no += UInt32(1)

        # 2. Diagnostic-driven quick-fix-its.
        for di in range(len(diagnostics)):
            ref d = diagnostics[di]
            if not match_client_diags_any_range and not _ranges_overlap(
                d.range, req_range
            ):
                continue
            var msg = d.message
            var s_off = Int(
                line_index.byte_offset_from_utf16(src, d.range.start)
            )
            var e_off = Int(line_index.byte_offset_from_utf16(src, d.range.end))
            if e_off < s_off:
                e_off = s_off
            if e_off > n:
                e_off = n
            var span_txt = String(src[byte=s_off:e_off])

            # upstream: Mojo/tools/mojo-lsp-server/MojoServer.cpp:1175-1192
            # Exact quickfix for unused expression result: "'T' value is unused; assign to '_' to discard the result".
            if "value is unused; assign to '_' to discard the result" in msg:
                var edit = LspWorkspaceEdit()
                edit.add_edit(
                    uri,
                    LspTextEdit(
                        LspRange(d.range.start, d.range.start), String("_ = ")
                    ),
                )
                var dlist = List[LspDiagnostic]()
                dlist.append(d.copy())
                actions.append(
                    LspCodeAction(
                        title=msg.copy(),
                        kind=String(CODE_ACTION_QUICKFIX),
                        is_preferred=True,
                        edit=Optional(edit^),
                        diagnostics=dlist,
                    )
                )
                continue

            # upstream: Mojo/lib/MojoParser/ExprNodes.cpp:1036-1045 (near-miss typo fixit)
            if (
                "unknown declaration" in msg
                or "use of undefined" in msg
                or "not defined" in msg
                or "has no attribute" in msg
            ):
                var bad = span_txt.copy()
                if bad.byte_length() == 0:
                    bad = _extract_ident_span_at_byte(src, s_off)[0]
                if bad.byte_length() > 0:
                    if case .some(sugg) = _suggest_near_miss_ident(
                        bad, src, s_off, item_tree, interner
                    ):
                        var edit = LspWorkspaceEdit()
                        edit.add_edit(uri, LspTextEdit(d.range, sugg))
                        var dlist = List[LspDiagnostic]()
                        dlist.append(d.copy())
                        actions.append(
                            LspCodeAction(
                                title=String("Did you mean '", sugg, "'?"),
                                kind=String(CODE_ACTION_QUICKFIX),
                                is_preferred=True,
                                edit=Optional(edit^),
                                diagnostics=dlist,
                            )
                        )
                    # upstream: Mojo/lib/MojoParser/ExprNodes.cpp:1481 (insert `var `)
                    if "unknown declaration" in msg:
                        var vedit = LspWorkspaceEdit()
                        vedit.add_edit(
                            uri,
                            LspTextEdit(
                                LspRange(d.range.start, d.range.start),
                                String("var "),
                            ),
                        )
                        actions.append(
                            LspCodeAction(
                                title=String("Declare with 'var'"),
                                kind=String(CODE_ACTION_QUICKFIX),
                                is_preferred=False,
                                edit=Optional(vedit^),
                            )
                        )

            # upstream: Mojo/lib/MojoParser/ParserStmts.cpp:839 (unused variable)
            if "unused" in msg:
                var target_txt = span_txt.copy()
                if target_txt.byte_length() == 0:
                    target_txt = _extract_ident_span_at_byte(src, s_off)[0]
                if target_txt.byte_length() > 0 and not target_txt.startswith(
                    "_"
                ):
                    var edit = LspWorkspaceEdit()
                    edit.add_edit(
                        uri,
                        LspTextEdit(
                            LspRange(d.range.start, d.range.start), String("_")
                        ),
                    )
                    var dlist = List[LspDiagnostic]()
                    dlist.append(d.copy())
                    actions.append(
                        LspCodeAction(
                            title=String(
                                "Prefix unused '", target_txt, "' with '_'"
                            ),
                            kind=String(CODE_ACTION_QUICKFIX),
                            is_preferred=True,
                            edit=Optional(edit^),
                            diagnostics=dlist,
                        )
                    )
                else:
                    var edit = LspWorkspaceEdit()
                    edit.add_edit(
                        uri,
                        LspTextEdit(
                            LspRange(d.range.start, d.range.start),
                            String("_ = "),
                        ),
                    )
                    actions.append(
                        LspCodeAction(
                            title=String("Discard unused value with '_ = '"),
                            kind=String(CODE_ACTION_QUICKFIX),
                            is_preferred=False,
                            edit=Optional(edit^),
                        )
                    )

            # upstream: Mojo/lib/MojoParser/IREmitter.cpp:1278,1287 (insert `^` or `.copy()`)
            if (
                "implicitly copied" in msg
                or "cannot be copied" in msg
                or "transfer" in msg
            ):
                var c_edit = LspWorkspaceEdit()
                c_edit.add_edit(
                    uri,
                    LspTextEdit(
                        LspRange(d.range.end, d.range.end), String(".copy()")
                    ),
                )
                actions.append(
                    LspCodeAction(
                        title=String("Insert '.copy()'"),
                        kind=String(CODE_ACTION_QUICKFIX),
                        is_preferred=True,
                        edit=Optional(c_edit^),
                    )
                )
                var t_edit = LspWorkspaceEdit()
                t_edit.add_edit(
                    uri,
                    LspTextEdit(
                        LspRange(d.range.end, d.range.end), String("^")
                    ),
                )
                actions.append(
                    LspCodeAction(
                        title=String("Transfer ownership with '^'"),
                        kind=String(CODE_ACTION_QUICKFIX),
                        is_preferred=False,
                        edit=Optional(t_edit^),
                    )
                )

            # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1938 (wrap in `comptime(...)`)
            if "comptime" in msg or "compile-time" in msg:
                var comp_edit = LspWorkspaceEdit()
                comp_edit.add_edit(
                    uri,
                    LspTextEdit(
                        LspRange(d.range.start, d.range.start),
                        String("comptime("),
                    ),
                )
                comp_edit.add_edit(
                    uri,
                    LspTextEdit(
                        LspRange(d.range.end, d.range.end), String(")")
                    ),
                )
                actions.append(
                    LspCodeAction(
                        title=String("Wrap expression in 'comptime(...)'"),
                        kind=String(CODE_ACTION_QUICKFIX),
                        is_preferred=False,
                        edit=Optional(comp_edit^),
                    )
                )

    # 3. Exhaustive `match` missing-case scaffold (plain `"refactor"` action, no quickfix duplicate).
    if want_refactor:
        _add_match_exhaustive_actions(
            uri, src, line_index, req_range, tree, item_tree, interner, actions
        )

    return actions^
