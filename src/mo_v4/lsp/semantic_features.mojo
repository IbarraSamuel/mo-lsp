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
from std.os.path import basename, dirname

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
    ArgConvention,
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
    AutoImportCandidate,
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
    build_auto_import_edit,
    extract_enclosing_block_slice,
    scan_block_locals,
)
from mo_v4.lsp.json import (
    JsonSerializable,
    JsonSerializer,
    LSP_JSON_LIMITS,
    json_attr,
    to_json,
    try_from_json,
)
from mo_v4.lsp.protocol import (
    CODE_ACTION_FIX_ALL,
    CODE_ACTION_ORGANIZE_IMPORTS,
    CODE_ACTION_QUICKFIX,
    CODE_ACTION_REFACTOR,
    CODE_ACTION_REFACTOR_EXTRACT,
    CODE_ACTION_REFACTOR_REWRITE,
    LSP_DIAG_TAG_DEPRECATED,
    LSP_DIAG_TAG_UNNECESSARY,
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
    LspInlayHintLabelPart,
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
    extract_declared_traits_from_cst_header,
    find_item_byte_offset,
    make_mojoc_virtual_uri,
)
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.mojoc_base.mpkg import safe_normpath
from mo_v4.vfs import OsFileSystem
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


def _extract_sig_param_slot_labels(label: String) -> List[String]:
    """Split the outer `(...)` parameter list of a printed signature into trimmed slot strings.
    """
    var slots = List[String]()
    var bs = label.as_bytes()
    var n = len(bs)
    var open_p = -1
    var close_p = -1
    var bd = 0
    var q: UInt8 = 0
    var i = 0
    while i < n:
        var b = bs[i]
        if q != 0:
            if b == UInt8(ord("\\")) and i + 1 < n:
                i += 2
                continue
            if b == q:
                q = 0
            i += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            q = b
            i += 1
            continue
        if b == UInt8(ord("[")):
            bd += 1
        elif b == UInt8(ord("]")) and bd > 0:
            bd -= 1
        elif bd == 0 and b == UInt8(ord("(")):
            open_p = i
            break
        i += 1
    if open_p < 0:
        return slots^
    var pd = 1
    q = 0
    i = open_p + 1
    while i < n and pd > 0:
        var b = bs[i]
        if q != 0:
            if b == UInt8(ord("\\")) and i + 1 < n:
                i += 2
                continue
            if b == q:
                q = 0
            i += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            q = b
            i += 1
            continue
        if b == UInt8(ord("(")):
            pd += 1
        elif b == UInt8(ord(")")):
            pd -= 1
            if pd == 0:
                close_p = i
                break
        i += 1
    if close_p <= open_p + 1:
        return slots^
    var seg_s = open_p + 1
    pd = 0
    bd = 0
    var cd = 0
    q = 0
    i = open_p + 1
    while i <= close_p:
        var at_end = i == close_p
        var b: UInt8 = UInt8(ord(",")) if at_end else bs[i]
        if not at_end:
            if q != 0:
                if b == UInt8(ord("\\")) and i + 1 < close_p:
                    i += 2
                    continue
                if b == q:
                    q = 0
                i += 1
                continue
            if b == UInt8(ord('"')) or b == UInt8(ord("'")):
                q = b
                i += 1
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
            var seg = _trim_ws(String(label[byte=seg_s:i]))
            if seg.byte_length() > 0:
                slots.append(seg^)
            seg_s = i + 1
        i += 1
    return slots^


def _slot_matches_param_name(slot: String, name: String) -> Bool:
    if name.byte_length() == 0:
        return False
    var s = _trim_ws(slot)
    if s == "/" or s == "*":
        return False
    while s.startswith("*"):
        var tail_s = String(s[byte=1:])
        s = tail_s^
    # Skip leading Mojo ownership keywords (`read `, `mut `, `var `, `out `, `owned `, `deinit `, `borrowed `, `inout `, `ref[...] `).
    var skipped = True
    while skipped:
        skipped = False
        var kws: List[StaticString] = [
            "read ",
            "mut ",
            "var ",
            "out ",
            "owned ",
            "deinit ",
            "borrowed ",
            "inout ",
        ]
        for ki in range(len(kws)):
            var kw = String(kws[ki])
            if s.startswith(kw):
                s = _trim_ws(String(s[byte = kw.byte_length() :]))
                skipped = True
                break
        if not skipped and s.startswith("ref"):
            var rlen = s.byte_length()
            if rlen > 3 and s.as_bytes()[3] == UInt8(ord("[")):
                var bd = 1
                var p = 4
                while p < rlen and bd > 0:
                    if s.as_bytes()[p] == UInt8(ord("[")):
                        bd += 1
                    elif s.as_bytes()[p] == UInt8(ord("]")):
                        bd -= 1
                    p += 1
                if bd == 0:
                    s = _trim_ws(String(s[byte=p:]))
                    skipped = True
            elif rlen > 3 and s.as_bytes()[3] == UInt8(ord(" ")):
                s = _trim_ws(String(s[byte=4:]))
                skipped = True
    if not s.startswith(name):
        return False
    if s.byte_length() == name.byte_length():
        return True
    var after = s.as_bytes()[name.byte_length()]
    return not _is_ident_char(after)


def _match_slot_label_for_param(
    slots: List[String], mut slot_cursor: Int, param_name: String
) -> Optional[String]:
    for si in range(slot_cursor, len(slots)):
        if _slot_matches_param_name(slots[si], param_name):
            slot_cursor = si + 1
            return Optional(slots[si].copy())
    return None


def _sig_to_lsp_sig_info(
    sig: DeclSignature, strip_self: Bool
) -> LspSignatureInfo:
    var label = print_decl_signature(sig)
    var slots = _extract_sig_param_slot_labels(label)
    var slot_cursor = 0
    var params = List[LspParamInfo]()
    for i in range(len(sig.args)):
        ref a = sig.args[i]
        if a.is_synthetic or a.passing_kind == PassingKind.IMPLICIT:
            continue
        if strip_self and (a.is_self or (i == 0 and a.name == "self")):
            _ = _match_slot_label_for_param(slots, slot_cursor, a.name)
            continue
        var has_def = a.default_expr.byte_length() > 0
        var plabel: String
        if case .some(exact_slot) = _match_slot_label_for_param(
            slots, slot_cursor, a.name
        ):
            plabel = exact_slot.copy()
        else:
            plabel = a.name.copy()
            if a.type_name.byte_length() > 0:
                plabel.write(": ")
                plabel.write(a.type_name)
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
    var np = safe_normpath(p)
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
    var label = fs.signature_text.copy()
    if label.byte_length() == 0:
        label = String("def ", fs.name, "(...)")
        if fs.return_type.byte_length() > 0:
            label.write(" -> ")
            label.write(fs.return_type)
    var slots = _extract_sig_param_slot_labels(label)
    var slot_cursor = 0
    var params = List[LspParamInfo]()
    for i in range(len(fs.arg_names)):
        var nm = fs.arg_names[i]
        if strip_self and i == 0 and nm == "self":
            _ = _match_slot_label_for_param(slots, slot_cursor, nm)
            continue
        var ty = fs.arg_types[i] if i < len(fs.arg_types) else String("")
        var has_def = (
            fs.arg_has_default[i] if i < len(fs.arg_has_default) else False
        )
        var pl: String
        if case .some(exact_slot) = _match_slot_label_for_param(
            slots, slot_cursor, nm
        ):
            pl = exact_slot.copy()
        else:
            pl = nm.copy()
            if ty.byte_length() > 0:
                pl.write(": ")
                pl.write(ty)
        params.append(LspParamInfo(pl^, ty^, has_def))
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
        src, cursor, ml_spans_opt=ml_spans_opt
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
        src, binfo[0], cursor, binfo[3], extra_locals, ml_spans_opt=eff_ml_opt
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


comptime MAX_MULTILINE_CALL_SCAN_LINES: Int = 24


def _subst_self_return_type(
    ret_ty: String, owner_raw: String, owner_base: String
) -> String:
    if _trim_ws(ret_ty) == "Self":
        if owner_raw.byte_length() > 0:
            return owner_raw.copy()
        return owner_base.copy()
    return ret_ty.copy()


def _lookup_method_return_type_on_type(
    owner_type_raw: String,
    method_name: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> String:
    var owner = _strip_generic_args(
        _unwrap_snap_alias_sem(owner_type_raw, sem_snapshot)
    )
    if owner.byte_length() == 0:
        owner = _strip_generic_args(owner_type_raw)
    if owner.byte_length() == 0:
        return String("")

    # 1. Local CST struct/trait/enum/union/extension.
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if (
            it.kind == ItemKind.STRUCT
            or it.kind == ItemKind.TRAIT
            or it.kind == ItemKind.ENUM
            or it.kind == ItemKind.UNION
            or it.kind == ItemKind.EXTENSION
        ) and _strip_generic_args(interner.resolve(it.name)) == owner:
            var kids = item_tree.children_of(i)
            for k in range(len(kids)):
                ref kit = item_tree.items[kids[k]]
                if (
                    kit.kind == ItemKind.FUNC
                    and interner.resolve(kit.name) == method_name
                ):
                    var sres = build_decl_signature_from_cst(
                        tree.arena[],
                        kit,
                        interner,
                        DeclId(UInt32(kids[k])),
                        owner,
                        True,
                    )
                    if (
                        sres.is_known()
                        and sres.value.value().return_type.byte_length() > 0
                    ):
                        return _subst_self_return_type(
                            sres.value.value().return_type,
                            owner_type_raw,
                            owner,
                        )

    # 2. `LspSemanticSnapshot` member / fn_sig fallback.
    if case .some(ref snap) = sem_snapshot:
        if snap.valid:
            if case .some(ms) = snap.lookup_member(owner, method_name):
                if ms.type_name.byte_length() > 0 and not ms.is_method:
                    return _subst_self_return_type(
                        ms.type_name, owner_type_raw, owner
                    )
                if ms.is_method:
                    var fn_key = String(owner, ".", method_name)
                    if case .some(fsigs) = snap.local_fn_sigs.find(fn_key):
                        if (
                            len(fsigs) > 0
                            and fsigs[0].return_type.byte_length() > 0
                        ):
                            return _subst_self_return_type(
                                fsigs[0].return_type, owner_type_raw, owner
                            )
                    if ms.type_name.byte_length() > 0:
                        return _subst_self_return_type(
                            ms.type_name, owner_type_raw, owner
                        )

    # 3. `FrozenBaseImage` method return type.
    if case .some(img) = base_image:
        var omatches = img.lookup_decls_by_name_global(owner)
        for oi in range(len(omatches)):
            var odid = _follow_base_alias_chain(img, omatches[oi].raw)
            if case .some(orec) = img.decl_record(odid):
                var cands = img.lookup_decls_by_name(
                    orec.module_id, method_name
                )
                for ci in range(len(cands)):
                    if case .some(crec) = img.decl_record(cands[ci].raw):
                        if (
                            crec.parent_decl == odid
                            and crec.kind == CoreDeclKind.FN.code
                            and crec.return_type != INVALID_RAW_ID
                        ):
                            return _subst_self_return_type(
                                img.format_type(crec.return_type),
                                owner_type_raw,
                                owner,
                            )
    return String("")


def _split_chained_expr_segments(
    rhs: String,
) -> Tuple[Bool, List[Tuple[String, Bool]]]:
    """Split `a.foo().bar().baz` into `(ok, [(name, is_call), ...])`."""
    var segs = List[Tuple[String, Bool]]()
    var bs = rhs.as_bytes()
    var n = len(bs)
    var i = 0
    while i < n:
        while i < n and (bs[i] == UInt8(ord(" ")) or bs[i] == UInt8(ord("\t"))):
            i += 1
        var ns = i
        while i < n and _is_ident_char(bs[i]):
            i += 1
        if i == ns:
            return (False, List[Tuple[String, Bool]]())
        var nm = String(rhs[byte=ns:i])
        while i < n and (bs[i] == UInt8(ord(" ")) or bs[i] == UInt8(ord("\t"))):
            i += 1
        if i < n and bs[i] == UInt8(ord("[")):
            var bd = 1
            i += 1
            while i < n and bd > 0:
                if bs[i] == UInt8(ord("[")):
                    bd += 1
                elif bs[i] == UInt8(ord("]")):
                    bd -= 1
                i += 1
            if bd != 0:
                return (False, List[Tuple[String, Bool]]())
            while i < n and (
                bs[i] == UInt8(ord(" ")) or bs[i] == UInt8(ord("\t"))
            ):
                i += 1
        var is_call = False
        if i < n and bs[i] == UInt8(ord("(")):
            is_call = True
            var pd = 1
            var q: UInt8 = 0
            i += 1
            while i < n and pd > 0:
                var ch = bs[i]
                if q != 0:
                    if ch == UInt8(ord("\\")) and i + 1 < n:
                        i += 2
                        continue
                    if ch == q:
                        q = 0
                    i += 1
                    continue
                if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
                    q = ch
                elif ch == UInt8(ord("(")):
                    pd += 1
                elif ch == UInt8(ord(")")):
                    pd -= 1
                i += 1
            if pd != 0:
                return (False, List[Tuple[String, Bool]]())
        segs.append((nm^, is_call))
        while i < n and (bs[i] == UInt8(ord(" ")) or bs[i] == UInt8(ord("\t"))):
            i += 1
        if i >= n:
            break
        if bs[i] == UInt8(ord(".")):
            i += 1
            continue
        return (False, List[Tuple[String, Bool]]())
    return (len(segs) > 0, segs^)


def _strip_rhs_comment_and_parens(raw: String) -> String:
    var s = _trim_ws(raw)
    var bs = s.as_bytes()
    var n = len(bs)
    var q: UInt8 = 0
    var code_end = n
    var i = 0
    while i < n:
        var b = bs[i]
        if q != 0:
            if b == UInt8(ord("\\")) and i + 1 < n:
                i += 2
                continue
            if b == q:
                q = 0
            i += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            q = b
            i += 1
            continue
        if b == UInt8(ord("#")):
            code_end = i
            break
        i += 1
    if code_end < n:
        s = _trim_ws(String(s[byte=0:code_end]))
    while s.byte_length() >= 2:
        var sbs = s.as_bytes()
        var sn = len(sbs)
        if sbs[0] != UInt8(ord("(")) or sbs[sn - 1] != UInt8(ord(")")):
            break
        var pd = 0
        var sq: UInt8 = 0
        var j = 0
        var wraps_all = True
        while j < sn:
            var cb = sbs[j]
            if sq != 0:
                if cb == UInt8(ord("\\")) and j + 1 < sn:
                    j += 2
                    continue
                if cb == sq:
                    sq = 0
                j += 1
                continue
            if cb == UInt8(ord('"')) or cb == UInt8(ord("'")):
                sq = cb
                j += 1
                continue
            if cb == UInt8(ord("(")):
                pd += 1
            elif cb == UInt8(ord(")")):
                pd -= 1
                if pd == 0 and j < sn - 1:
                    wraps_all = False
                    break
            j += 1
        if not wraps_all or pd != 0:
            break
        s = _trim_ws(String(s[byte = 1 : sn - 1]))
    return s^


def _is_word_kw_at(
    bs: Span[UInt8, _], pos: Int, n: Int, kw: StaticString
) -> Bool:
    var kbs = kw.as_bytes()
    var kn = len(kbs)
    if pos + kn > n:
        return False
    if pos > 0 and _is_ident_char(bs[pos - 1]):
        return False
    if pos + kn < n and _is_ident_char(bs[pos + kn]):
        return False
    for i in range(kn):
        if bs[pos + i] != kbs[i]:
            return False
    return True


def _is_binary_sign_ctx(bs: Span[UInt8, _], last_nb: Int) -> Bool:
    if last_nb < 0:
        return False
    var pb = bs[last_nb]
    if (
        pb == UInt8(ord("("))
        or pb == UInt8(ord("["))
        or pb == UInt8(ord("{"))
        or pb == UInt8(ord(","))
        or pb == UInt8(ord(":"))
        or pb == UInt8(ord(";"))
        or pb == UInt8(ord("="))
        or pb == UInt8(ord("+"))
        or pb == UInt8(ord("-"))
        or pb == UInt8(ord("*"))
        or pb == UInt8(ord("/"))
        or pb == UInt8(ord("%"))
        or pb == UInt8(ord("<"))
        or pb == UInt8(ord(">"))
        or pb == UInt8(ord("!"))
        or pb == UInt8(ord("&"))
        or pb == UInt8(ord("|"))
        or pb == UInt8(ord("^"))
        or pb == UInt8(ord("~"))
    ):
        return False
    if _is_ident_char(pb):
        var ks = last_nb
        while ks > 0 and _is_ident_char(bs[ks - 1]):
            ks -= 1
        var klen = last_nb - ks + 1
        if (
            klen == 2
            and bs[ks] == UInt8(ord("o"))
            and bs[ks + 1] == UInt8(ord("r"))
        ):
            return False
        if (
            klen == 2
            and bs[ks] == UInt8(ord("i"))
            and (bs[ks + 1] == UInt8(ord("s")) or bs[ks + 1] == UInt8(ord("n")))
        ):
            return False
        if (
            klen == 3
            and bs[ks] == UInt8(ord("a"))
            and bs[ks + 1] == UInt8(ord("n"))
            and bs[ks + 2] == UInt8(ord("d"))
        ):
            return False
        if (
            klen == 3
            and bs[ks] == UInt8(ord("n"))
            and bs[ks + 1] == UInt8(ord("o"))
            and bs[ks + 2] == UInt8(ord("t"))
        ):
            return False
        # Skip scientific-notation exponents such as `1e-5` or `1.0E+3`.
        if klen >= 2 and (pb == UInt8(ord("e")) or pb == UInt8(ord("E"))):
            if bs[ks] >= UInt8(ord("0")) and bs[ks] <= UInt8(ord("9")):
                return False
    return True


def _find_top_level_binop(bs: Span[UInt8, _], n: Int) -> Tuple[Int, Int, Int]:
    """Return `(op_start, op_end, prec)` for lowest-precedence rightmost top-level binop.
    """
    var best_s = -1
    var best_e = -1
    var best_prec = 999
    var pd = 0
    var bd = 0
    var cd = 0
    var q: UInt8 = 0
    var last_nb = -1
    var i = 0
    while i < n:
        var b = bs[i]
        if q != 0:
            if b == UInt8(ord("\\")) and i + 1 < n:
                i += 2
                continue
            if b == q:
                q = 0
                last_nb = i
            i += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            if i + 2 < n and bs[i + 1] == b and bs[i + 2] == b:
                i += 3
                while i + 2 < n:
                    if bs[i] == UInt8(ord("\\")) and i + 1 < n:
                        i += 2
                        continue
                    if bs[i] == b and bs[i + 1] == b and bs[i + 2] == b:
                        last_nb = i + 2
                        i += 3
                        break
                    i += 1
                continue
            q = b
            i += 1
            continue
        if b == UInt8(ord("(")):
            pd += 1
            last_nb = i
            i += 1
            continue
        if b == UInt8(ord(")")):
            if pd > 0:
                pd -= 1
            last_nb = i
            i += 1
            continue
        if b == UInt8(ord("[")):
            bd += 1
            last_nb = i
            i += 1
            continue
        if b == UInt8(ord("]")):
            if bd > 0:
                bd -= 1
            last_nb = i
            i += 1
            continue
        if b == UInt8(ord("{")):
            cd += 1
            last_nb = i
            i += 1
            continue
        if b == UInt8(ord("}")):
            if cd > 0:
                cd -= 1
            last_nb = i
            i += 1
            continue
        if pd == 0 and bd == 0 and cd == 0:
            var op_e = -1
            var prec = 999
            if b == UInt8(ord("o")) and _is_word_kw_at(bs, i, n, "or"):
                op_e = i + 2
                prec = 1
            elif b == UInt8(ord("a")) and _is_word_kw_at(bs, i, n, "and"):
                op_e = i + 3
                prec = 2
            elif b == UInt8(ord("i")) and _is_word_kw_at(bs, i, n, "is"):
                var j = i + 2
                while j < n and (
                    bs[j] == UInt8(ord(" ")) or bs[j] == UInt8(ord("\t"))
                ):
                    j += 1
                if j < n and _is_word_kw_at(bs, j, n, "not"):
                    op_e = j + 3
                else:
                    op_e = i + 2
                prec = 3
            elif b == UInt8(ord("n")) and _is_word_kw_at(bs, i, n, "not"):
                var j = i + 3
                while j < n and (
                    bs[j] == UInt8(ord(" ")) or bs[j] == UInt8(ord("\t"))
                ):
                    j += 1
                if j < n and _is_word_kw_at(bs, j, n, "in"):
                    op_e = j + 2
                    prec = 3
            elif b == UInt8(ord("i")) and _is_word_kw_at(bs, i, n, "in"):
                op_e = i + 2
                prec = 3
            elif (
                b == UInt8(ord("="))
                and i + 1 < n
                and bs[i + 1] == UInt8(ord("="))
            ):
                op_e = i + 2
                prec = 3
            elif (
                b == UInt8(ord("!"))
                and i + 1 < n
                and bs[i + 1] == UInt8(ord("="))
            ):
                op_e = i + 2
                prec = 3
            elif b == UInt8(ord("<")):
                if i + 1 < n and bs[i + 1] == UInt8(ord("<")):
                    op_e = i + 2
                    prec = 7
                elif i + 1 < n and bs[i + 1] == UInt8(ord("=")):
                    op_e = i + 2
                    prec = 3
                else:
                    op_e = i + 1
                    prec = 3
            elif b == UInt8(ord(">")):
                if i + 1 < n and bs[i + 1] == UInt8(ord(">")):
                    op_e = i + 2
                    prec = 7
                elif i + 1 < n and bs[i + 1] == UInt8(ord("=")):
                    op_e = i + 2
                    prec = 3
                else:
                    op_e = i + 1
                    prec = 3
            elif b == UInt8(ord("|")) and not (
                i + 1 < n and bs[i + 1] == UInt8(ord("="))
            ):
                op_e = i + 1
                prec = 4
            elif b == UInt8(ord("^")) and not (
                i + 1 < n and bs[i + 1] == UInt8(ord("="))
            ):
                op_e = i + 1
                prec = 5
            elif b == UInt8(ord("&")) and not (
                i + 1 < n and bs[i + 1] == UInt8(ord("="))
            ):
                op_e = i + 1
                prec = 6
            elif (
                (b == UInt8(ord("+")) or b == UInt8(ord("-")))
                and not (i + 1 < n and bs[i + 1] == UInt8(ord("=")))
                and not (
                    b == UInt8(ord("-"))
                    and i + 1 < n
                    and bs[i + 1] == UInt8(ord(">"))
                )
                and _is_binary_sign_ctx(bs, last_nb)
            ):
                op_e = i + 1
                prec = 8
            elif b == UInt8(ord("*")):
                if i + 1 < n and bs[i + 1] == UInt8(ord("*")):
                    op_e = i + 2
                    prec = 10
                elif not (i + 1 < n and bs[i + 1] == UInt8(ord("="))):
                    op_e = i + 1
                    prec = 9
            elif b == UInt8(ord("/")):
                if i + 1 < n and bs[i + 1] == UInt8(ord("/")):
                    op_e = i + 2
                    prec = 9
                elif not (i + 1 < n and bs[i + 1] == UInt8(ord("="))):
                    op_e = i + 1
                    prec = 9
            elif b == UInt8(ord("%")) and not (
                i + 1 < n and bs[i + 1] == UInt8(ord("="))
            ):
                op_e = i + 1
                prec = 9
            if op_e > i:
                if prec < best_prec or (prec == best_prec and prec != 10):
                    best_s = i
                    best_e = op_e
                    best_prec = prec
                last_nb = op_e - 1
                i = op_e
                continue
        if (
            b != UInt8(ord(" "))
            and b != UInt8(ord("\t"))
            and b != UInt8(ord("\r"))
        ):
            last_nb = i
        i += 1
    return (best_s, best_e, best_prec)


def _is_numeric_literal_hint(bs: Span[UInt8, _], n: Int) -> Tuple[Bool, Bool]:
    """Return `(is_num, is_float)` for a complete numeric literal."""
    var i = 0
    if n == 0:
        return (False, False)
    if bs[0] == UInt8(ord("-")) or bs[0] == UInt8(ord("+")):
        i = 1
    if i >= n or bs[i] < UInt8(ord("0")) or bs[i] > UInt8(ord("9")):
        return (False, False)
    var saw_dot = False
    var saw_exp = False
    if (
        bs[i] == UInt8(ord("0"))
        and i + 1 < n
        and (
            bs[i + 1] == UInt8(ord("x"))
            or bs[i + 1] == UInt8(ord("X"))
            or bs[i + 1] == UInt8(ord("b"))
            or bs[i + 1] == UInt8(ord("B"))
            or bs[i + 1] == UInt8(ord("o"))
            or bs[i + 1] == UInt8(ord("O"))
        )
    ):
        var j = i + 2
        if j >= n:
            return (False, False)
        while j < n:
            var cb = bs[j]
            var ok = (
                (cb >= UInt8(ord("0")) and cb <= UInt8(ord("9")))
                or (cb >= UInt8(ord("a")) and cb <= UInt8(ord("f")))
                or (cb >= UInt8(ord("A")) and cb <= UInt8(ord("F")))
                or cb == UInt8(ord("_"))
            )
            if not ok:
                return (False, False)
            j += 1
        return (True, False)
    while i < n:
        var cb = bs[i]
        if (cb >= UInt8(ord("0")) and cb <= UInt8(ord("9"))) or cb == UInt8(
            ord("_")
        ):
            i += 1
        elif cb == UInt8(ord(".")) and not saw_dot and not saw_exp:
            saw_dot = True
            i += 1
        elif (cb == UInt8(ord("e")) or cb == UInt8(ord("E"))) and not saw_exp:
            saw_exp = True
            i += 1
            if i < n and (bs[i] == UInt8(ord("+")) or bs[i] == UInt8(ord("-"))):
                i += 1
            if i >= n or bs[i] < UInt8(ord("0")) or bs[i] > UInt8(ord("9")):
                return (False, False)
        else:
            return (False, False)
    return (True, saw_dot or saw_exp)


def _combine_binop_types(
    lhs_ty: String, op: String, rhs_ty: String, prec: Int
) -> String:
    if prec >= 1 and prec <= 3:
        return String("Bool")
    if op == "/":
        if (lhs_ty == "Int" or lhs_ty == "Float64") and (
            rhs_ty == "Int" or rhs_ty == "Float64"
        ):
            return String("Float64")
        return String("")
    if op == "+" and lhs_ty == "String" and rhs_ty == "String":
        return String("String")
    if op == "*":
        if (lhs_ty == "String" and rhs_ty == "Int") or (
            lhs_ty == "Int" and rhs_ty == "String"
        ):
            return String("String")
    if prec >= 8:
        if lhs_ty == "Int" and rhs_ty == "Int":
            return String("Int")
        if (lhs_ty == "Float64" or lhs_ty == "Int") and (
            rhs_ty == "Float64" or rhs_ty == "Int"
        ):
            return String("Float64")
        if (
            lhs_ty.byte_length() > 0
            and lhs_ty == rhs_ty
            and (
                lhs_ty == "Float32"
                or lhs_ty == "UInt"
                or lhs_ty == "UInt64"
                or lhs_ty == "UInt32"
                or lhs_ty == "Int64"
                or lhs_ty == "Int32"
            )
        ):
            return lhs_ty.copy()
        return String("")
    if prec >= 4 and prec <= 7:
        if prec <= 6 and lhs_ty == "Bool" and rhs_ty == "Bool":
            return String("Bool")
        if lhs_ty == "Int" and rhs_ty == "Int":
            return String("Int")
    return String("")


def _infer_atom_rhs_type_for_hint(
    rhs_raw: String,
    locals_list: List[CompletionLocalBinding],
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    sem_snapshot: Optional[LspSemanticSnapshot],
    chained_types: Bool,
    extra_fn_rets: Dict[String, String],
) -> String:
    var rhs = _strip_rhs_comment_and_parens(rhs_raw)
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
    if _is_word_kw_at(bs, 0, n, "not") and n > 3:
        return String("Bool")
    var num_info = _is_numeric_literal_hint(bs, n)
    if num_info[0]:
        return String("Float64") if num_info[1] else String("Int")

    # Chained field / method expression (`obj.field`, `a.foo().bar()`, `Outer().get_inner().val()`).
    if chained_types and ("." in rhs):
        var chain = _split_chained_expr_segments(rhs)
        if chain[0] and len(chain[1]) >= 2:
            var cur_ty: String
            var head = chain[1][0][0]
            var head_is_call = chain[1][0][1]
            if head_is_call:
                var h0 = head.as_bytes()[0]
                if h0 >= UInt8(ord("A")) and h0 <= UInt8(ord("Z")):
                    cur_ty = head.copy()
                else:
                    cur_ty = _lookup_fn_return_type(
                        head, tree, item_tree, interner, base_image
                    )
                    if cur_ty.byte_length() == 0:
                        if case .some(ref snap) = sem_snapshot:
                            if snap.valid:
                                if case .some(fsigs) = snap.local_fn_sigs.find(
                                    head
                                ):
                                    if (
                                        len(fsigs) > 0
                                        and fsigs[0].return_type.byte_length()
                                        > 0
                                    ):
                                        cur_ty = fsigs[0].return_type.copy()
                    if cur_ty.byte_length() == 0:
                        if case .some(eret) = extra_fn_rets.find(head):
                            cur_ty = eret.copy()
            else:
                cur_ty = _lookup_local_type(locals_list, head)
                if cur_ty.byte_length() == 0:
                    if case .some(ref snap) = sem_snapshot:
                        if snap.valid:
                            cur_ty = snap.lookup_symbol_type(head)
            for si in range(1, len(chain[1])):
                if cur_ty.byte_length() == 0:
                    break
                var seg_nm = chain[1][si][0]
                var seg_call = chain[1][si][1]
                if seg_call:
                    cur_ty = _lookup_method_return_type_on_type(
                        cur_ty,
                        seg_nm,
                        tree,
                        item_tree,
                        interner,
                        base_image,
                        sem_snapshot,
                    )
                else:
                    var unwrapped = _unwrap_snap_alias_sem(cur_ty, sem_snapshot)
                    var fty = _lookup_field_type_on_type(
                        unwrapped,
                        seg_nm,
                        tree,
                        item_tree,
                        interner,
                        base_image,
                    )
                    if fty.byte_length() == 0:
                        if case .some(ref snap) = sem_snapshot:
                            if snap.valid:
                                if case .some(ms) = snap.lookup_member(
                                    unwrapped, seg_nm
                                ):
                                    fty = ms.type_name.copy()
                    cur_ty = fty^
            if cur_ty.byte_length() > 0:
                return cur_ty^

    # Simple field access `obj.field` fallback (when `chained_types=False`).
    if not chained_types:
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
            if case .some(eret) = extra_fn_rets.find(head):
                if eret.byte_length() > 0:
                    return eret.copy()
    return String("")


struct _BinopEvalFrame(Copyable, Movable):
    var rhs_expr: String
    var op: String
    var prec: Int
    var stage: Int  # 0=eval rhs, 1=combine with lhs_ty
    var lhs_ty: String

    def __init__(
        out self,
        rhs_expr: String,
        op: String,
        prec: Int,
        stage: Int = 0,
        lhs_ty: String = "",
    ):
        self.rhs_expr = rhs_expr.copy()
        self.op = op.copy()
        self.prec = prec
        self.stage = stage
        self.lhs_ty = lhs_ty.copy()

    def __init__(out self, *, copy: Self):
        self.rhs_expr = copy.rhs_expr.copy()
        self.op = copy.op.copy()
        self.prec = copy.prec
        self.stage = copy.stage
        self.lhs_ty = copy.lhs_ty.copy()


def _infer_rhs_type_for_hint(
    rhs_raw: String,
    locals_list: List[CompletionLocalBinding],
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
    chained_types: Bool = True,
    extra_fn_rets: Dict[String, String] = Dict[String, String](),
) -> String:
    var frames = List[_BinopEvalFrame]()
    var cur_expr = _strip_rhs_comment_and_parens(rhs_raw)
    var split_ops = 0
    var cur_ty = String("")
    var evaluating = True
    while True:
        if evaluating:
            if cur_expr.byte_length() == 0:
                cur_ty = String("")
                evaluating = False
                continue
            var ebs = cur_expr.as_bytes()
            var en = len(ebs)
            var bpos = _find_top_level_binop(ebs, en)
            if bpos[0] >= 0:
                if split_ops >= 128 or len(frames) >= 64:
                    return String("")
                split_ops += 1
                var lhs_s = _strip_rhs_comment_and_parens(
                    String(cur_expr[byte = 0 : bpos[0]])
                )
                var op_s = String(cur_expr[byte = bpos[0] : bpos[1]])
                var rhs_s = _strip_rhs_comment_and_parens(
                    String(cur_expr[byte = bpos[1] :])
                )
                frames.append(_BinopEvalFrame(rhs_s, op_s, bpos[2], 0))
                cur_expr = lhs_s^
                continue
            cur_ty = _infer_atom_rhs_type_for_hint(
                cur_expr,
                locals_list,
                tree,
                item_tree,
                interner,
                base_image,
                sem_snapshot,
                chained_types,
                extra_fn_rets,
            )
            evaluating = False
            continue
        if len(frames) == 0:
            return cur_ty^
        var top_i = len(frames) - 1
        if frames[top_i].stage == 0:
            frames[top_i].lhs_ty = cur_ty.copy()
            frames[top_i].stage = 1
            cur_expr = frames[top_i].rhs_expr.copy()
            evaluating = True
        else:
            var op_s = frames[top_i].op.copy()
            var prec_v = frames[top_i].prec
            var lty = frames[top_i].lhs_ty.copy()
            _ = frames.pop()
            cur_ty = _combine_binop_types(lty, op_s, cur_ty, prec_v)
            evaluating = False


def _lookup_callee_param_meta(
    callee_name: String,
    recv_name: String,
    locals_list: List[CompletionLocalBinding],
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> List[Tuple[String, ArgConvention]]:
    """Return `(param_name, ArgConvention)` pairs for a callable or method."""
    var out = List[Tuple[String, ArgConvention]]()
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
                                out.append(
                                    (args[ai].name.copy(), args[ai].convention)
                                )
                            return out^
        if case .some(ref snap) = sem_snapshot:
            if snap.valid:
                if case .some(ms) = snap.lookup_member(recv_type, callee_name):
                    for ai in range(len(ms.arg_names)):
                        if ai == 0 and ms.arg_names[ai] == "self":
                            continue
                        out.append(
                            (ms.arg_names[ai].copy(), ArgConvention.READ)
                        )
                    if len(out) > 0:
                        return out^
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
                        out.append((args[ai].name.copy(), args[ai].convention))
                    return out^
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
                                out.append(
                                    (args[ai].name.copy(), args[ai].convention)
                                )
                            return out^
        if case .some(ref snap) = sem_snapshot:
            if snap.valid:
                if case .some(fsigs) = snap.local_fn_sigs.find(callee_name):
                    if len(fsigs) > 0:
                        for ai in range(len(fsigs[0].arg_names)):
                            out.append(
                                (
                                    fsigs[0].arg_names[ai].copy(),
                                    ArgConvention.READ,
                                )
                            )
                        return out^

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
                            out.append(
                                (
                                    String(img.get_str(args[ai].name_sym)),
                                    ArgConvention(args[ai].convention),
                                )
                            )
                        return out^
    return out^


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
    var meta = _lookup_callee_param_meta(
        callee_name,
        recv_name,
        locals_list,
        tree,
        item_tree,
        interner,
        base_image,
        sem_snapshot,
    )
    var names = List[String](capacity=len(meta))
    for i in range(len(meta)):
        names.append(meta[i][0].copy())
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


def _ownership_hint_prefix(conv: ArgConvention, arg_seg: String) -> String:
    if conv == ArgConvention.MUT or conv == ArgConvention.MUT_REF:
        return String("mut ")
    if (
        conv == ArgConvention.OWNED
        or conv == ArgConvention.VAR
        or conv == ArgConvention.DEINIT
    ) and not arg_seg.endswith("^"):
        return String("^ ")
    return String("")


@fieldwise_init
struct _TypeHintData(Copyable, Movable):
    var kind: String
    var uri: String
    var name: String


@fieldwise_init
struct _ParamHintData(Copyable, JsonSerializable, Movable):
    var kind: String
    var uri: String
    var callee: String
    var recv: String
    var param: String

    def write_json(self, mut out: Some[JsonSerializer]):
        out.begin_object()
        out.write_key("kind")
        out.write_str(self.kind)
        out.write_comma()
        out.write_key("uri")
        out.write_str(self.uri)
        out.write_comma()
        out.write_key("callee")
        out.write_str(self.callee)
        if self.recv.byte_length() > 0:
            out.write_comma()
            out.write_key("recv")
            out.write_str(self.recv)
        out.write_comma()
        out.write_key("param")
        out.write_str(self.param)
        out.end_object()


@fieldwise_init
struct _InlayHintData(Copyable, Movable):
    @__annotation(json_attr.default(String("")))
    var kind: String
    @__annotation(json_attr.default(String("")))
    var uri: String
    @__annotation(json_attr.default(String("")))
    var name: String
    @__annotation(json_attr.default(String("")))
    var callee: String
    @__annotation(json_attr.default(String("")))
    var recv: String
    @__annotation(json_attr.default(String("")))
    var param: String


def _make_type_hint_data_json(doc_uri: String, type_name: String) -> String:
    return to_json(
        _TypeHintData(
            String("type"), doc_uri.copy(), _strip_generic_args(type_name)
        )
    )


def _make_param_hint_data_json(
    doc_uri: String, callee: String, recv: String, param: String
) -> String:
    return to_json(
        _ParamHintData(
            String("param"),
            doc_uri.copy(),
            callee.copy(),
            recv.copy(),
            param.copy(),
        )
    )


def _find_matching_call_close(
    bs: Span[UInt8, _], open_p: Int, limit_end: Int, multiline: Bool
) -> Int:
    var n = len(bs)
    var scan_end = limit_end if not multiline else n
    var pd = 1
    var lines_seen = 0
    var q: UInt8 = 0
    var triple = False
    var j = open_p + 1
    while j < scan_end and pd > 0:
        var jb = bs[j]
        if q != 0:
            if jb == UInt8(ord("\\")) and j + 1 < scan_end:
                j += 2
                continue
            if triple:
                if (
                    jb == q
                    and j + 2 < scan_end
                    and bs[j + 1] == q
                    and bs[j + 2] == q
                ):
                    q = 0
                    triple = False
                    j += 3
                    continue
            elif jb == q:
                q = 0
            if jb == UInt8(ord("\n")):
                lines_seen += 1
                if lines_seen > MAX_MULTILINE_CALL_SCAN_LINES:
                    return -1
            j += 1
            continue
        if jb == UInt8(ord("#")):
            while j < scan_end and bs[j] != UInt8(ord("\n")):
                j += 1
            continue
        if jb == UInt8(ord("\n")):
            if not multiline:
                return -1
            lines_seen += 1
            if lines_seen > MAX_MULTILINE_CALL_SCAN_LINES:
                return -1
            j += 1
            continue
        if jb == UInt8(ord('"')) or jb == UInt8(ord("'")):
            q = jb
            triple = j + 2 < scan_end and bs[j + 1] == jb and bs[j + 2] == jb
            j += 3 if triple else 1
            continue
        if jb == UInt8(ord("(")):
            pd += 1
        elif jb == UInt8(ord(")")):
            pd -= 1
            if pd == 0:
                return j
        j += 1
    return -1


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
    type_hints: Bool = True,
    param_hints: Bool = True,
    ownership_hints: Bool = True,
    chained_types: Bool = True,
    multiline_calls: Bool = True,
    use_label_parts: Bool = False,
    doc_uri: String = "",
    extra_fn_rets: Dict[String, String] = Dict[String, String](),
) -> List[LspInlayHint]:
    """Compute LSP 3.17 `InlayHint[]` for inferred local `var` types (incl. chained calls), multi-line call parameter names, and ownership hints (`mut ` / `^ `).
    """
    var hints = List[LspInlayHint]()
    if not type_hints and not param_hints and not ownership_hints:
        return hints^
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
                                chained_types=chained_types,
                                extra_fn_rets=extra_fn_rets,
                            )
                        if inf_ty.byte_length() > 0:
                            locals_list.append(
                                CompletionLocalBinding(
                                    vname, inf_ty, False, False, UInt32(pos)
                                )
                            )
                            if type_hints and in_range and lead_ind > 0:
                                var hpos = line_index.utf16_pos(
                                    src, UInt32(nm_end)
                                )
                                if _pos_in_range(hpos, range_filter):
                                    var hlabel = String(": ", inf_ty)
                                    var parts = List[LspInlayHintLabelPart]()
                                    if use_label_parts:
                                        parts.append(
                                            LspInlayHintLabelPart(hlabel.copy())
                                        )
                                    var data_j = _make_type_hint_data_json(
                                        doc_uri, inf_ty
                                    )
                                    hints.append(
                                        LspInlayHint(
                                            hpos,
                                            hlabel,
                                            LSP_INLAY_TYPE,
                                            False,
                                            False,
                                            Optional(
                                                String(
                                                    "Inferred type: ", inf_ty
                                                )
                                            ) if not use_label_parts else None,
                                            label_parts=parts,
                                            data_json=data_j,
                                        )
                                    )

            # 2. Call argument parameter-name & ownership hints on non-declaration lines.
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
            if (
                (param_hints or ownership_hints)
                and in_range
                and not is_decl_hdr
            ):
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
                                var close_p = _find_matching_call_close(
                                    bs, i, nl, multiline_calls
                                )
                                if close_p > i + 1:
                                    var pmeta = _lookup_callee_param_meta(
                                        cname,
                                        recv,
                                        locals_list,
                                        tree,
                                        item_tree,
                                        interner,
                                        base_image,
                                        sem_snapshot,
                                    )
                                    if len(pmeta) > 0:
                                        var arg_s = i + 1
                                        var arg_idx = 0
                                        var sub_p = 0
                                        var sub_b = 0
                                        var sub_c = 0
                                        var k = i + 1
                                        while k <= close_p:
                                            var at_c = k == close_p
                                            var kb: UInt8 = UInt8(
                                                ord(",")
                                            ) if at_c else bs[k]
                                            if not at_c:
                                                if kb == UInt8(ord("#")):
                                                    while k < close_p and bs[
                                                        k
                                                    ] != UInt8(ord("\n")):
                                                        k += 1
                                                    continue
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
                                                elif kb == UInt8(ord("{")):
                                                    sub_c += 1
                                                elif (
                                                    kb == UInt8(ord("}"))
                                                    and sub_c > 0
                                                ):
                                                    sub_c -= 1
                                            if (
                                                sub_p == 0
                                                and sub_b == 0
                                                and sub_c == 0
                                                and kb == UInt8(ord(","))
                                            ):
                                                var as_trim = arg_s
                                                while as_trim < k and (
                                                    bs[as_trim]
                                                    == UInt8(ord(" "))
                                                    or bs[as_trim]
                                                    == UInt8(ord("\t"))
                                                    or bs[as_trim]
                                                    == UInt8(ord("\r"))
                                                    or bs[as_trim]
                                                    == UInt8(ord("\n"))
                                                ):
                                                    as_trim += 1
                                                # Skip leading comment lines in multiline calls.
                                                while as_trim < k and bs[
                                                    as_trim
                                                ] == UInt8(ord("#")):
                                                    while as_trim < k and bs[
                                                        as_trim
                                                    ] != UInt8(ord("\n")):
                                                        as_trim += 1
                                                    while as_trim < k and (
                                                        bs[as_trim]
                                                        == UInt8(ord(" "))
                                                        or bs[as_trim]
                                                        == UInt8(ord("\t"))
                                                        or bs[as_trim]
                                                        == UInt8(ord("\r"))
                                                        or bs[as_trim]
                                                        == UInt8(ord("\n"))
                                                    ):
                                                        as_trim += 1
                                                var seg = _trim_ws(
                                                    String(src[byte=as_trim:k])
                                                )
                                                var is_kw = False
                                                var sbs = seg.as_bytes()
                                                var sq: UInt8 = 0
                                                var sq_triple = False
                                                var s_pd = 0
                                                var s_bd = 0
                                                var s_cd = 0
                                                var si = 0
                                                while si < len(sbs):
                                                    var sb_c = sbs[si]
                                                    if sq != 0:
                                                        if sb_c == UInt8(
                                                            ord("\\")
                                                        ) and si + 1 < len(sbs):
                                                            si += 2
                                                            continue
                                                        if sq_triple:
                                                            if (
                                                                sb_c == sq
                                                                and si + 2
                                                                < len(sbs)
                                                                and sbs[si + 1]
                                                                == sq
                                                                and sbs[si + 2]
                                                                == sq
                                                            ):
                                                                sq = 0
                                                                sq_triple = (
                                                                    False
                                                                )
                                                                si += 3
                                                                continue
                                                        elif sb_c == sq:
                                                            sq = 0
                                                        si += 1
                                                        continue
                                                    if sb_c == UInt8(
                                                        ord('"')
                                                    ) or sb_c == UInt8(
                                                        ord("'")
                                                    ):
                                                        sq = sb_c
                                                        sq_triple = (
                                                            si + 2 < len(sbs)
                                                            and sbs[si + 1]
                                                            == sb_c
                                                            and sbs[si + 2]
                                                            == sb_c
                                                        )
                                                        si += (
                                                            3 if sq_triple else 1
                                                        )
                                                        continue
                                                    if sb_c == UInt8(ord("(")):
                                                        s_pd += 1
                                                    elif (
                                                        sb_c == UInt8(ord(")"))
                                                        and s_pd > 0
                                                    ):
                                                        s_pd -= 1
                                                    elif sb_c == UInt8(
                                                        ord("[")
                                                    ):
                                                        s_bd += 1
                                                    elif (
                                                        sb_c == UInt8(ord("]"))
                                                        and s_bd > 0
                                                    ):
                                                        s_bd -= 1
                                                    elif sb_c == UInt8(
                                                        ord("{")
                                                    ):
                                                        s_cd += 1
                                                    elif (
                                                        sb_c == UInt8(ord("}"))
                                                        and s_cd > 0
                                                    ):
                                                        s_cd -= 1
                                                    elif (
                                                        s_pd == 0
                                                        and s_bd == 0
                                                        and s_cd == 0
                                                        and sb_c
                                                        == UInt8(ord("="))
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
                                                    si += 1
                                                if (
                                                    seg.byte_length() > 0
                                                    and not is_kw
                                                    and arg_idx < len(pmeta)
                                                ):
                                                    var pn = pmeta[arg_idx][0]
                                                    var conv = pmeta[arg_idx][1]
                                                    var own_pfx = _ownership_hint_prefix(
                                                        conv, seg
                                                    ) if ownership_hints else String(
                                                        ""
                                                    )
                                                    var emit_nm = (
                                                        param_hints
                                                        and pn.byte_length() > 0
                                                        and seg != pn
                                                    )
                                                    var hlabel = String("")
                                                    if emit_nm:
                                                        hlabel = String(
                                                            own_pfx, pn, ": "
                                                        )
                                                    elif (
                                                        own_pfx.byte_length()
                                                        > 0
                                                    ):
                                                        hlabel = own_pfx.copy()
                                                    if hlabel.byte_length() > 0:
                                                        var apos = line_index.utf16_pos(
                                                            src, UInt32(as_trim)
                                                        )
                                                        if _pos_in_range(
                                                            apos, range_filter
                                                        ):
                                                            var parts = List[
                                                                LspInlayHintLabelPart
                                                            ]()
                                                            if use_label_parts:
                                                                parts.append(
                                                                    LspInlayHintLabelPart(
                                                                        hlabel.copy()
                                                                    )
                                                                )
                                                            var data_j = _make_param_hint_data_json(
                                                                doc_uri,
                                                                cname,
                                                                recv,
                                                                pn,
                                                            )
                                                            hints.append(
                                                                LspInlayHint(
                                                                    apos,
                                                                    hlabel,
                                                                    LSP_INLAY_PARAMETER,
                                                                    False,
                                                                    False,
                                                                    None,
                                                                    label_parts=parts,
                                                                    data_json=data_j,
                                                                )
                                                            )
                                                arg_idx += 1
                                                arg_s = k + 1
                                            k += 1
                    i += 1
        pos = nl + 1
        line_no += UInt32(1)
    return hints^


def resolve_inlay_hint(
    hint: LspInlayHint,
    src: String,
    line_index: FileLineIndex,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    uri: String = "",
    base_image: Optional[FrozenBaseImage] = None,
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> LspInlayHint:
    """Lazily resolve `location` and rich `tooltip` for an `LspInlayHint` using `hint.data_json`.
    """
    var out = LspInlayHint(
        hint.position,
        hint.label,
        hint.kind,
        hint.padding_left,
        hint.padding_right,
        hint.tooltip,
        hint.label_parts,
        hint.data_json,
    )
    if out.data_json.byte_length() == 0:
        return out^
    var res = try_from_json[_InlayHintData](
        out.data_json, limits=LSP_JSON_LIMITS
    )
    if res.is_err():
        var err = res^.unsafe_take_error()
        _ = String(err)
        return out^
    var data = res^.unsafe_take_value()
    var hkind = data.kind.copy()
    var target_uri = data.uri.copy()
    if target_uri.byte_length() == 0:
        target_uri = uri.copy()
    var resolved_loc: Optional[LspLocation] = None
    var resolved_tip = String("")

    if hkind == "type":
        var tname = data.name.copy()
        if tname.byte_length() > 0:
            var offsets = compute_item_byte_offsets(tree, item_tree)
            for i in range(len(item_tree.items)):
                ref it = item_tree.items[i]
                if (
                    it.kind == ItemKind.STRUCT
                    or it.kind == ItemKind.TRAIT
                    or it.kind == ItemKind.ENUM
                    or it.kind == ItemKind.UNION
                    or it.kind == ItemKind.ALIAS
                ) and _strip_generic_args(interner.resolve(it.name)) == tname:
                    var rng = line_index.utf16_range(
                        src,
                        offsets[i] + it.anchor_rel_offset,
                        offsets[i]
                        + it.anchor_rel_offset
                        + UInt32(tname.byte_length()),
                    )
                    if target_uri.byte_length() > 0:
                        resolved_loc = Optional(LspLocation(target_uri, rng))
                    resolved_tip = String("Type `", tname, "`")
                    break
            if not resolved_loc:
                if case .some(img) = base_image:
                    var matches = img.lookup_decls_by_name_global(tname)
                    if len(matches) > 0:
                        var mod_q = String("std")
                        if case .some(rec) = img.decl_record(matches[0].raw):
                            if case .some(mrec) = img.module_record(
                                rec.module_id
                            ):
                                mod_q = String(
                                    img.get_str(mrec.qualified_name_sym)
                                )
                        var vuri = make_mojoc_virtual_uri(mod_q, tname)
                        resolved_loc = Optional(
                            LspLocation(
                                vuri,
                                LspRange(
                                    LspPosition(UInt32(0), UInt32(0)),
                                    LspPosition(UInt32(0), UInt32(0)),
                                ),
                            )
                        )
                        resolved_tip = String(
                            "Type `", tname, "` from `", mod_q, "`"
                        )
            if resolved_tip.byte_length() == 0:
                resolved_tip = String("Inferred type: ", tname)
    elif hkind == "param":
        var callee = data.callee.copy()
        var recv = data.recv.copy()
        var pname = data.param.copy()
        var offsets = compute_item_byte_offsets(tree, item_tree)
        var recv_type = String("")
        if recv.byte_length() > 0:
            for ti in range(len(item_tree.items)):
                ref tit = item_tree.items[ti]
                if (
                    tit.kind == ItemKind.STRUCT
                    or tit.kind == ItemKind.TRAIT
                    or tit.kind == ItemKind.ENUM
                    or tit.kind == ItemKind.UNION
                ) and _strip_generic_args(interner.resolve(tit.name)) == recv:
                    recv_type = recv.copy()
                    break
            if recv_type.byte_length() == 0 and recv != "self":
                var byte_off = Int(
                    line_index.byte_offset_from_utf16(src, hint.position)
                )
                var binfo = extract_enclosing_block_slice(src, byte_off)
                var locals_list = scan_block_locals(
                    src, binfo[0], byte_off, binfo[3]
                )
                recv_type = _strip_generic_args(
                    _lookup_local_type(locals_list, recv)
                )
            elif recv_type.byte_length() == 0 and recv == "self":
                var byte_off = Int(
                    line_index.byte_offset_from_utf16(src, hint.position)
                )
                for ti in range(len(item_tree.items)):
                    ref tit = item_tree.items[ti]
                    if (
                        tit.kind == ItemKind.STRUCT
                        or tit.kind == ItemKind.TRAIT
                        or tit.kind == ItemKind.ENUM
                        or tit.kind == ItemKind.UNION
                    ):
                        var t_s = Int(offsets[ti])
                        var t_e = t_s + Int(
                            tree.arena[].child_text_len(tit.node_handle)
                        )
                        if byte_off >= t_s and byte_off <= t_e:
                            recv_type = _strip_generic_args(
                                interner.resolve(tit.name)
                            )
                            break
        var best_idx = -1
        var first_match = -1
        for i in range(len(item_tree.items)):
            ref it = item_tree.items[i]
            if it.kind == ItemKind.FUNC and interner.resolve(it.name) == callee:
                if first_match < 0:
                    first_match = i
                if recv_type.byte_length() > 0:
                    if it.parent_idx >= 0 and (
                        _strip_generic_args(
                            interner.resolve(
                                item_tree.items[Int(it.parent_idx)].name
                            )
                        )
                        == recv_type
                    ):
                        best_idx = i
                        break
                elif recv.byte_length() == 0 and it.parent_idx < 0:
                    best_idx = i
                    break
        var chosen_idx = best_idx if best_idx >= 0 else (
            first_match if recv.byte_length() == 0 else -1
        )
        if chosen_idx >= 0:
            ref it = item_tree.items[chosen_idx]
            var rng = line_index.utf16_range(
                src,
                offsets[chosen_idx] + it.anchor_rel_offset,
                offsets[chosen_idx]
                + it.anchor_rel_offset
                + UInt32(callee.byte_length()),
            )
            if target_uri.byte_length() > 0:
                resolved_loc = Optional(LspLocation(target_uri, rng))
            var is_method = it.parent_idx >= 0
            var owner_name = _strip_generic_args(
                interner.resolve(item_tree.items[Int(it.parent_idx)].name)
            ) if is_method else String("")
            var sres = build_decl_signature_from_cst(
                tree.arena[],
                it,
                interner,
                DeclId(UInt32(chosen_idx)),
                owner_name,
                is_method,
            )
            if sres.is_known():
                resolved_tip = String(
                    "Parameter `",
                    pname,
                    "` of `",
                    print_decl_signature(sres.value.value()),
                    "`",
                )
            else:
                resolved_tip = String(
                    "Parameter `", pname, "` of `", callee, "`"
                )
        if not resolved_loc and callee.byte_length() > 0:
            if case .some(img) = base_image:
                var matches = img.lookup_decls_by_name_global(callee)
                if len(matches) > 0:
                    var chosen_bid = (
                        matches[0].raw if recv.byte_length()
                        == 0 else INVALID_RAW_ID
                    )
                    var match_owner = (
                        recv_type if recv_type.byte_length() > 0 else recv
                    )
                    if match_owner.byte_length() > 0:
                        for mi in range(len(matches)):
                            if case .some(mrec) = img.decl_record(
                                matches[mi].raw
                            ):
                                if mrec.parent_decl != INVALID_RAW_ID:
                                    if case .some(prec) = img.decl_record(
                                        mrec.parent_decl
                                    ):
                                        if (
                                            String(img.get_str(prec.name_sym))
                                            == match_owner
                                        ):
                                            chosen_bid = matches[mi].raw
                                            break
                    if chosen_bid != INVALID_RAW_ID:
                        var mod_q = String("std")
                        if case .some(rec) = img.decl_record(chosen_bid):
                            if case .some(mrec) = img.module_record(
                                rec.module_id
                            ):
                                mod_q = String(
                                    img.get_str(mrec.qualified_name_sym)
                                )
                        var vuri = make_mojoc_virtual_uri(mod_q, callee)
                        resolved_loc = Optional(
                            LspLocation(
                                vuri,
                                LspRange(
                                    LspPosition(UInt32(0), UInt32(0)),
                                    LspPosition(UInt32(0), UInt32(0)),
                                ),
                            )
                        )
        if resolved_tip.byte_length() == 0:
            if recv.byte_length() > 0:
                resolved_tip = String(
                    "Parameter `", pname, "` of `", recv, ".", callee, "`"
                )
            else:
                resolved_tip = String(
                    "Parameter `", pname, "` of `", callee, "`"
                )

    if resolved_tip.byte_length() > 0:
        out.tooltip = Optional(resolved_tip.copy())
    if len(out.label_parts) > 0:
        if resolved_loc:
            out.label_parts[0].location = resolved_loc.copy()
        if resolved_tip.byte_length() > 0:
            out.label_parts[0].tooltip = Optional(resolved_tip.copy())
    elif resolved_loc or resolved_tip.byte_length() > 0:
        var tip_opt: Optional[String] = None
        if resolved_tip.byte_length() > 0:
            tip_opt = Optional(resolved_tip^)
        out.label_parts.append(
            LspInlayHintLabelPart(
                out.label.copy(),
                tip_opt,
                resolved_loc,
            )
        )
    return out^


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
                src, ls, ml_spans_opt=ml_spans_opt
            )
        if hdr[0] == 2:
            return binfo
        if ind == 0:
            var ml_hdr = _match_multiline_fn_header_closing_line(
                src, bs, ls, le, n, ml_spans
            )
            if ml_hdr[0] >= 0:
                return extract_enclosing_block_slice(
                    src, ml_hdr[0], ml_spans_opt=ml_spans_opt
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


def _is_signature_convention_kw_site(
    bs: Span[UInt8, _],
    line_start: Int,
    abs_s: Int,
    abs_e: Int,
    line_end: Int,
    ml_opt: Optional[FrozenArc[MlSpansIndex]],
) -> Bool:
    if _is_byte_in_string_or_comment(bs, abs_s, ml_spans_opt=ml_opt):
        return False
    var bp = abs_s
    while bp > line_start and (
        bs[bp - 1] == UInt8(ord(" ")) or bs[bp - 1] == UInt8(ord("\t"))
    ):
        bp -= 1
    var prev_e = bp
    while bp > line_start and _is_ident_char(bs[bp - 1]):
        bp -= 1
    if bp < prev_e:
        var pw = String(StringSpan(unsafe_from_utf8=bs[bp:prev_e]))
        if (
            pw == "var"
            or pw == "comptime"
            or pw == "alias"
            or pw == "def"
            or pw == "fn"
            or pw == "struct"
            or pw == "trait"
            or pw == "class"
        ):
            return False
    var np = abs_e
    while np < line_end and (
        bs[np] == UInt8(ord(" ")) or bs[np] == UInt8(ord("\t"))
    ):
        np += 1
    if np >= line_end or not _is_ident_start(bs[np]):
        return False
    var next_s = np
    while np < line_end and _is_ident_char(bs[np]):
        np += 1
    var nw = String(StringSpan(unsafe_from_utf8=bs[next_s:np]))
    if (
        nw == "and"
        or nw == "or"
        or nw == "in"
        or nw == "is"
        or nw == "not"
        or nw == "if"
        or nw == "else"
        or nw == "for"
        or nw == "as"
    ):
        return False
    return True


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
    require_sig_kw: Bool = False,
    ml_opt: Optional[FrozenArc[MlSpansIndex]] = None,
):
    var sub = String(src[byte=line_start:line_end])
    var bs = src.as_bytes()
    var search_from = 0
    while search_from < sub.byte_length():
        var found_opt = String(sub[byte=search_from:]).find(word)
        if not found_opt:
            break
        var rel = search_from + found_opt.value()
        search_from = rel + word.byte_length()
        var abs_s = line_start + rel
        var abs_e = abs_s + word.byte_length()
        var left_ok = abs_s == line_start or not _is_ident_char(bs[abs_s - 1])
        var right_ok = abs_e >= line_end or not _is_ident_char(bs[abs_e])
        if not (left_ok and right_ok):
            continue
        if require_sig_kw and not _is_signature_convention_kw_site(
            bs, line_start, abs_s, abs_e, line_end, ml_opt
        ):
            continue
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
        break


def _ascii_lower_str(s: String) -> String:
    var bs = s.as_bytes()
    var out = List[UInt8](capacity=len(bs))
    for i in range(len(bs)):
        var b = bs[i]
        if b >= UInt8(ord("A")) and b <= UInt8(ord("Z")):
            out.append(b + UInt8(32))
        else:
            out.append(b)
    var res = String()
    res.write(StringSpan(unsafe_from_utf8=Span(out)))
    return res^


def classify_diag_tags(code: String, message: String) -> List[Int]:
    """Map compiler/LSP diagnostic codes and messages to LSP 3.17 `DiagnosticTag[]`.
    """
    var tags = List[Int]()
    var lc = _ascii_lower_str(code)
    var lm = _ascii_lower_str(message)
    var is_err = lc.startswith("e_") or lc == "error"
    var is_dep = (
        lc == "w_deprecated"
        or lc.startswith("w_deprecated_")
        or lc == "w_explicit_destroy_deprecated"
        or lc == "w_explicit_destroy_trait_deprecated"
        or (not is_err and "deprecated" in lc)
        or (
            not is_err
            and "deprecated" in lm
            and not ("not deprecated" in lm)
            and not ("no longer deprecated" in lm)
        )
    )
    var is_unnec = (
        lc == "w_unused"
        or lc.startswith("w_unused_")
        or "unused" in lm
        or "never used" in lm
        or "never read" in lm
    )
    if is_unnec:
        tags.append(LSP_DIAG_TAG_UNNECESSARY)
    if is_dep:
        tags.append(LSP_DIAG_TAG_DEPRECATED)
    return tags^


def _is_init_file_uri(uri: String) -> Bool:
    return (
        uri.endswith("/__init__.mojo")
        or uri.endswith("/__init__.🔥")
        or uri == "__init__.mojo"
        or uri == "__init__.🔥"
    )


def _uri_to_fs_path_local(uri: String) -> String:
    if uri.startswith("file://"):
        return String(uri[byte=7:])
    return uri.copy()


def _collect_ident_tokens_outside_ranges(
    src: String,
    start_byte: Int,
    end_byte: Int,
    skip_start: Int,
    skip_end: Int,
    cancel: CancelToken = CancelToken.none(),
) -> Set[String]:
    """Collect identifier tokens in `[start_byte, end_byte)` skipping strings, comments, and `[skip_start, skip_end)`.
    """
    var out = Set[String]()
    var bs = src.as_bytes()
    var n = len(bs)
    var lo = start_byte if start_byte >= 0 else 0
    var hi = end_byte if end_byte <= n else n
    var i = lo
    var triple_q: UInt8 = 0
    while i < hi:
        if (i & 1023) == 0 and cancel.is_cancelled():
            break
        if i >= skip_start and i < skip_end:
            i = skip_end
            continue
        var b = bs[i]
        if triple_q != 0:
            if b == UInt8(ord("\\")) and i + 1 < hi:
                i += 2
                continue
            if (
                b == triple_q
                and i + 2 < hi
                and bs[i + 1] == triple_q
                and bs[i + 2] == triple_q
            ):
                triple_q = 0
                i += 3
                continue
            i += 1
            continue
        if b == UInt8(ord("#")):
            while i < hi and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            if i + 2 < hi and bs[i + 1] == b and bs[i + 2] == b:
                triple_q = b
                i += 3
                continue
            i = _skip_string_literal(bs, i, hi)
            continue
        if _is_ident_start(b):
            var s = i
            while i < hi and _is_ident_char(bs[i]):
                i += 1
            out.add(String(src[byte=s:i]))
            continue
        i += 1
    return out^


struct _ImportLineEntry(Copyable, Movable):
    var is_from: Bool
    var module_name: String
    var is_wildcard: Bool
    var items: List[Tuple[String, String]]  # (orig_name, alias_or_empty)
    var raw_text: String
    var start_line: UInt32
    var end_line: UInt32
    var start_byte: Int
    var end_byte: Int

    def __init__(
        out self,
        is_from: Bool,
        module_name: String,
        is_wildcard: Bool,
        items: List[Tuple[String, String]],
        raw_text: String,
        start_line: UInt32,
        end_line: UInt32,
        start_byte: Int,
        end_byte: Int,
    ):
        self.is_from = is_from
        self.module_name = module_name.copy()
        self.is_wildcard = is_wildcard
        self.items = items.copy()
        self.raw_text = raw_text.copy()
        self.start_line = start_line
        self.end_line = end_line
        self.start_byte = start_byte
        self.end_byte = end_byte

    def __init__(out self, *, copy: Self):
        self.is_from = copy.is_from
        self.module_name = copy.module_name.copy()
        self.is_wildcard = copy.is_wildcard
        self.items = copy.items.copy()
        self.raw_text = copy.raw_text.copy()
        self.start_line = copy.start_line
        self.end_line = copy.end_line
        self.start_byte = copy.start_byte
        self.end_byte = copy.end_byte


def _parse_top_level_import_entries(
    src: String,
) -> Tuple[List[_ImportLineEntry], Int, Int, UInt32, UInt32]:
    """Parse the leading top-level import block into structured entries.

    Returns `(entries, block_start_byte, block_end_byte, block_start_line, block_end_line)`.
    """
    var entries = List[_ImportLineEntry]()
    var bs = src.as_bytes()
    var n = len(bs)
    var p = 0
    var line_no: UInt32 = 0
    var block_start_b = -1
    var block_end_b = -1
    var block_start_ln: UInt32 = 0
    var block_end_ln: UInt32 = 0
    var saw_doc = False
    var in_triple: UInt8 = 0

    while p < n:
        var nl = p
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        var line = String(src[byte=p:nl])
        var trimmed = _trim_ws(line)
        if in_triple != 0:
            var qpat = String('"""') if in_triple == UInt8(
                ord('"')
            ) else String("'''")
            if qpat in trimmed:
                in_triple = 0
                saw_doc = True
            p = nl + 1 if nl < n else n
            line_no += UInt32(1)
            continue
        if len(entries) == 0:
            if trimmed.byte_length() == 0 or trimmed.startswith("#"):
                p = nl + 1 if nl < n else n
                line_no += UInt32(1)
                continue
            if not saw_doc and (
                trimmed.startswith('"""') or trimmed.startswith("'''")
            ):
                var qch = trimmed.as_bytes()[0]
                var qpat = String('"""') if qch == UInt8(ord('"')) else String(
                    "'''"
                )
                if qpat in String(trimmed[byte=3:]):
                    saw_doc = True
                else:
                    in_triple = qch
                p = nl + 1 if nl < n else n
                line_no += UInt32(1)
                continue
        else:
            if trimmed.byte_length() == 0 or trimmed.startswith("#"):
                p = nl + 1 if nl < n else n
                line_no += UInt32(1)
                continue

        var col0 = (
            p < n and bs[p] != UInt8(ord(" ")) and bs[p] != UInt8(ord("\t"))
        )
        if not col0 or (
            not line.startswith("from ") and not line.startswith("import ")
        ):
            break

        var stmt_sb = p
        var stmt_sl = line_no
        var stmt_el = line_no
        var stmt_eb = nl
        var first_nc = _strip_inline_hash_comment(line)
        var body_acc = first_nc.copy()
        if "(" in first_nc and not (")" in first_nc):
            var scan = nl + 1
            var sl = line_no + UInt32(1)
            while scan < n:
                var snl = scan
                while snl < n and bs[snl] != UInt8(ord("\n")):
                    snl += 1
                var sline_nc = _strip_inline_hash_comment(
                    String(src[byte=scan:snl])
                )
                body_acc.write(" ")
                body_acc.write(sline_nc)
                stmt_el = sl
                stmt_eb = snl
                nl = snl
                line_no = sl
                if ")" in sline_nc:
                    break
                scan = snl + 1
                sl += UInt32(1)

        if block_start_b < 0:
            block_start_b = stmt_sb
            block_start_ln = stmt_sl
        block_end_b = stmt_eb
        block_end_ln = stmt_el

        var no_cmt = body_acc
        var raw_txt = String(src[byte=stmt_sb:stmt_eb])

        if first_nc.startswith("from "):
            if case .some(imp_idx) = no_cmt.find(" import "):
                var mod_nm = _trim_ws(String(no_cmt[byte=5:imp_idx]))
                var rhs = _trim_ws(String(no_cmt[byte = imp_idx + 8 :]))
                var items = List[Tuple[String, String]]()
                var is_wc = False
                if rhs == "*":
                    is_wc = True
                else:
                    rhs = rhs.replace("(", " ").replace(")", " ")
                    var parts = rhs.split(",")
                    for pi in range(len(parts)):
                        var pt = _trim_ws(String(parts[pi]))
                        if pt.byte_length() == 0:
                            continue
                        if pt == "*":
                            is_wc = True
                            continue
                        if case .some(as_idx) = pt.find(" as "):
                            var orig = _trim_ws(String(pt[byte=0:as_idx]))
                            var al = _trim_ws(String(pt[byte = as_idx + 4 :]))
                            items.append((orig^, al^))
                        else:
                            items.append((pt^, String("")))
                entries.append(
                    _ImportLineEntry(
                        True,
                        mod_nm,
                        is_wc,
                        items,
                        raw_txt,
                        stmt_sl,
                        stmt_el,
                        stmt_sb,
                        stmt_eb,
                    )
                )
        else:
            var rhs = _trim_ws(String(no_cmt[byte=7:]))
            var items = List[Tuple[String, String]]()
            var parts = rhs.split(",")
            for pi in range(len(parts)):
                var pt = _trim_ws(String(parts[pi]))
                if pt.byte_length() == 0:
                    continue
                if case .some(as_idx) = pt.find(" as "):
                    var orig = _trim_ws(String(pt[byte=0:as_idx]))
                    var al = _trim_ws(String(pt[byte = as_idx + 4 :]))
                    items.append((orig^, al^))
                else:
                    items.append((pt^, String("")))
            var first_mod = items[0][0] if len(items) > 0 else String("")
            entries.append(
                _ImportLineEntry(
                    False,
                    first_mod,
                    False,
                    items,
                    raw_txt,
                    stmt_sl,
                    stmt_el,
                    stmt_sb,
                    stmt_eb,
                )
            )

        p = nl + 1 if nl < n else n
        line_no += UInt32(1)
    return (entries^, block_start_b, block_end_b, block_start_ln, block_end_ln)


def _import_local_binding_name(
    is_from: Bool, orig: String, alias_nm: String
) -> String:
    if alias_nm.byte_length() > 0:
        return alias_nm.copy()
    if is_from:
        return orig.copy()
    if case .some(dot_idx) = orig.find("."):
        return String(orig[byte=0:dot_idx])
    return orig.copy()


def _sort_strings_insertion(mut items: List[String]):
    for i in range(1, len(items)):
        var key = items[i].copy()
        var j = i - 1
        while j >= 0 and items[j] > key:
            items[j + 1] = items[j].copy()
            j -= 1
        items[j + 1] = key^


def _sort_import_group(mut grp_list: List[Tuple[String, String]]):
    for i in range(1, len(grp_list)):
        var kmod = grp_list[i][0].copy()
        var kline = grp_list[i][1].copy()
        var j = i - 1
        while j >= 0 and (
            grp_list[j][0] > kmod
            or (grp_list[j][0] == kmod and grp_list[j][1] > kline)
        ):
            grp_list[j + 1] = (
                grp_list[j][0].copy(),
                grp_list[j][1].copy(),
            )
            j -= 1
        grp_list[j + 1] = (kmod^, kline^)


def _append_import_group(
    mut out_txt: String, grp_list: List[Tuple[String, String]]
):
    if len(grp_list) == 0:
        return
    if out_txt.byte_length() > 0:
        out_txt.write("\n\n")
    for i in range(len(grp_list)):
        if i > 0:
            out_txt.write("\n")
        out_txt.write(grp_list[i][1])


def _unused_is_line_in_ml_spans(
    spans: List[Tuple[Int, Int]], line_start: Int
) -> Bool:
    var lo = 0
    var hi = len(spans)
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        var sp = spans[mid]
        if line_start <= sp[0]:
            hi = mid
        elif line_start >= sp[1]:
            lo = mid + 1
        else:
            return True
    return False


def _unused_classify_block_header(
    src: String, bs: ImmSpan[UInt8, _], ws_p: Int, nl: Int
) -> Int:
    """Return `1` for `def`/`fn` header, `2` for `struct`/`trait`/`enum`/`union`, else `0`.
    """
    var rem = nl - ws_p
    if rem >= 4:
        if (
            bs[ws_p] == UInt8(ord("d"))
            and String(src[byte = ws_p : ws_p + 4]) == "def "
        ):
            return 1
        if (
            rem >= 3
            and bs[ws_p] == UInt8(ord("f"))
            and String(src[byte = ws_p : ws_p + 3]) == "fn "
        ):
            return 1
        if (
            rem >= 10
            and bs[ws_p] == UInt8(ord("a"))
            and String(src[byte = ws_p : ws_p + 6]) == "async "
        ):
            var p2 = ws_p + 6
            while p2 < nl and (
                bs[p2] == UInt8(ord(" ")) or bs[p2] == UInt8(ord("\t"))
            ):
                p2 += 1
            if (p2 + 4 <= nl and String(src[byte = p2 : p2 + 4]) == "def ") or (
                p2 + 3 <= nl and String(src[byte = p2 : p2 + 3]) == "fn "
            ):
                return 1
        if (
            rem >= 7
            and bs[ws_p] == UInt8(ord("s"))
            and String(src[byte = ws_p : ws_p + 7]) == "struct "
        ):
            return 2
        if (
            rem >= 6
            and bs[ws_p] == UInt8(ord("t"))
            and String(src[byte = ws_p : ws_p + 6]) == "trait "
        ):
            return 2
        if (
            rem >= 5
            and bs[ws_p] == UInt8(ord("e"))
            and String(src[byte = ws_p : ws_p + 5]) == "enum "
        ):
            return 2
        if (
            rem >= 6
            and bs[ws_p] == UInt8(ord("u"))
            and String(src[byte = ws_p : ws_p + 6]) == "union "
        ):
            return 2
    return 0


def _unused_scan_header_line_state(
    bs: ImmSpan[UInt8, _],
    ls: Int,
    le: Int,
    mut pd: Int,
    mut bd: Int,
) -> Bool:
    """Update paren/bracket depth across `bs[ls:le]`; return True if a top-level `:` ends the header.
    """
    var i = ls
    var q: UInt8 = 0
    while i < le:
        var b = bs[i]
        if q != 0:
            if b == UInt8(ord("\\")) and i + 1 < le:
                i += 2
                continue
            if b == q:
                q = 0
            i += 1
            continue
        if b == UInt8(ord("#")):
            break
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            q = b
            i += 1
            continue
        if b == UInt8(ord("(")):
            pd += 1
        elif b == UInt8(ord(")")) and pd > 0:
            pd -= 1
        elif b == UInt8(ord("[")):
            bd += 1
        elif b == UInt8(ord("]")) and bd > 0:
            bd -= 1
        elif b == UInt8(ord(":")) and pd == 0 and bd == 0:
            return True
        i += 1
    return False


def _collect_ident_counts_in_range(
    src: String,
    start_byte: Int,
    end_byte: Int,
    cancel: CancelToken = CancelToken.none(),
) -> Dict[String, Int]:
    """Count identifier occurrences in `[start_byte, end_byte)` skipping strings and comments.
    """
    var out = Dict[String, Int]()
    var bs = src.as_bytes()
    var n = len(bs)
    var lo = start_byte if start_byte >= 0 else 0
    var hi = end_byte if end_byte <= n else n
    var i = lo
    var triple_q: UInt8 = 0
    while i < hi:
        if (i & 1023) == 0 and cancel.is_cancelled():
            break
        var b = bs[i]
        if triple_q != 0:
            if b == UInt8(ord("\\")) and i + 1 < hi:
                i += 2
                continue
            if (
                b == triple_q
                and i + 2 < hi
                and bs[i + 1] == triple_q
                and bs[i + 2] == triple_q
            ):
                triple_q = 0
                i += 3
                continue
            i += 1
            continue
        if b == UInt8(ord("#")):
            while i < hi and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            if i + 2 < hi and bs[i + 1] == b and bs[i + 2] == b:
                triple_q = b
                i += 3
                continue
            i = _skip_string_literal(bs, i, hi)
            continue
        if _is_ident_start(b):
            var s = i
            while i < hi and _is_ident_char(bs[i]):
                i += 1
            var tok = String(src[byte=s:i])
            if case .some(prev) = out.find(tok):
                out[tok] = prev + 1
            else:
                out[tok^] = 1
            continue
        i += 1
    return out^


struct _UnusedFnBlock(Copyable, Movable):
    var start_byte: Int
    var end_byte: Int
    var is_fn: Bool
    var vars: List[Tuple[Int, Int, String]]

    def __init__(out self, start_byte: Int, end_byte: Int, is_fn: Bool):
        self.start_byte = start_byte
        self.end_byte = end_byte
        self.is_fn = is_fn
        self.vars = List[Tuple[Int, Int, String]]()

    def __init__(out self, *, copy: Self):
        self.start_byte = copy.start_byte
        self.end_byte = copy.end_byte
        self.is_fn = copy.is_fn
        self.vars = copy.vars.copy()


def collect_unused_symbol_diagnostics(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    cancel: CancelToken = CancelToken.none(),
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
) -> List[LspDiagnostic]:
    """Detect provably unused imports and local variables with `LSP_DIAG_TAG_UNNECESSARY`.
    """
    var out = List[LspDiagnostic]()
    if cancel.is_cancelled() or src.byte_length() == 0:
        return out^
    var bs = src.as_bytes()
    var n = len(bs)
    var is_init = _is_init_file_uri(uri)

    # 1. Unused imports (skip `__init__.mojo` re-exports, `*`, and `_`-prefixed names).
    if not is_init:
        var parsed = _parse_top_level_import_entries(src)
        ref entries = parsed[0]
        if len(entries) > 0:
            var used = _collect_ident_tokens_outside_ranges(
                src, 0, n, parsed[1], parsed[2], cancel
            )
            if cancel.is_cancelled():
                return out^
            for ei in range(len(entries)):
                ref ent = entries[ei]
                if ent.is_wildcard:
                    continue
                for ii in range(len(ent.items)):
                    var bind_nm = _import_local_binding_name(
                        ent.is_from, ent.items[ii][0], ent.items[ii][1]
                    )
                    if bind_nm.byte_length() == 0 or bind_nm.startswith("_"):
                        continue
                    if bind_nm not in used:
                        var r = line_index.utf16_range(
                            src, UInt32(ent.start_byte), UInt32(ent.end_byte)
                        )
                        var tags = List[Int]()
                        tags.append(LSP_DIAG_TAG_UNNECESSARY)
                        out.append(
                            LspDiagnostic(
                                uri,
                                r,
                                Severity.WARNING,
                                String("W_UNUSED_IMPORT"),
                                String("Unused import '", bind_nm, "'"),
                                source=String("mojo"),
                                category=String("Warning"),
                                tags=tags,
                            )
                        )

    # 2. Reuse cached multiline string spans (or build ONCE for the whole file),
    #    collect enclosing blocks and `var` candidates in a single O(N) pass,
    #    then scan each block containing at least one `var` candidate once.
    var ml_arc = ml_spans_opt.value() if ml_spans_opt else FrozenArc[
        MlSpansIndex
    ](build_ml_spans_index(bs, n, cancel=cancel))
    if cancel.is_cancelled():
        return out^
    ref ml_spans = ml_arc.get().spans

    var blocks = List[_UnusedFnBlock]()
    var stack = List[Tuple[Int, Int]]()  # (indent_cols, block_idx)
    var header_wait_colon = False
    var hdr_pd = 0
    var hdr_bd = 0
    var hdr_indent = 0
    var line_ctr = 0
    var p = 0
    while p < n:
        if (line_ctr & 63) == 0 and cancel.is_cancelled():
            return out^
        line_ctr += 1
        var nl = p
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        if not _unused_is_line_in_ml_spans(ml_spans, p):
            var ws_p = p
            while ws_p < nl and (
                bs[ws_p] == UInt8(ord(" ")) or bs[ws_p] == UInt8(ord("\t"))
            ):
                ws_p += 1
            if (
                ws_p < nl
                and bs[ws_p] != UInt8(ord("#"))
                and bs[ws_p] != UInt8(ord("\r"))
            ):
                var ind = _line_indent_cols(bs, p, nl)
                if header_wait_colon:
                    var hdr_check = _unused_classify_block_header(
                        src, bs, ws_p, nl
                    )
                    if hdr_check != 0 and ind <= hdr_indent:
                        # Recover from malformed header missing `:`.
                        header_wait_colon = False
                        hdr_pd = 0
                        hdr_bd = 0
                    elif (
                        hdr_pd == 0
                        and hdr_bd == 0
                        and bs[ws_p] != UInt8(ord(")"))
                        and bs[ws_p] != UInt8(ord("]"))
                        and bs[ws_p] != UInt8(ord("-"))
                        and not (
                            ws_p + 6 <= nl
                            and String(src[byte = ws_p : ws_p + 6]) == "where "
                        )
                    ):
                        header_wait_colon = False
                    else:
                        if _unused_scan_header_line_state(
                            bs, ws_p, nl, hdr_pd, hdr_bd
                        ):
                            header_wait_colon = False
                        p = nl + 1 if nl < n else n
                        continue
                if not header_wait_colon:
                    while len(stack) > 0 and stack[len(stack) - 1][0] >= ind:
                        var popped = stack.pop()
                        blocks[popped[1]].end_byte = p
                    var hkind = _unused_classify_block_header(src, bs, ws_p, nl)
                    if hkind != 0:
                        var bidx = len(blocks)
                        blocks.append(_UnusedFnBlock(p, n, hkind == 1))
                        stack.append((ind, bidx))
                        hdr_pd = 0
                        hdr_bd = 0
                        hdr_indent = ind
                        if not _unused_scan_header_line_state(
                            bs, ws_p, nl, hdr_pd, hdr_bd
                        ):
                            header_wait_colon = True
                    elif (
                        ind > 0
                        and len(stack) > 0
                        and blocks[stack[len(stack) - 1][1]].is_fn
                        and ws_p + 4 <= nl
                        and bs[ws_p] == UInt8(ord("v"))
                        and String(src[byte = ws_p : ws_p + 4]) == "var "
                    ):
                        var ns = ws_p + 4
                        while ns < nl and (
                            bs[ns] == UInt8(ord(" "))
                            or bs[ns] == UInt8(ord("\t"))
                        ):
                            ns += 1
                        var ne = ns
                        while ne < nl and _is_ident_char(bs[ne]):
                            ne += 1
                        var vname = String(src[byte=ns:ne])
                        if (
                            ne > ns
                            and vname != "self"
                            and not vname.startswith("_")
                        ):
                            var rest = _trim_ws(String(src[byte=ne:nl]))
                            if (
                                rest.startswith("=") or rest.startswith(":")
                            ) and not rest.startswith("=="):
                                var cur_bidx = stack[len(stack) - 1][1]
                                blocks[cur_bidx].vars.append((ns, ne, vname^))
        p = nl + 1 if nl < n else n

    while len(stack) > 0:
        var popped = stack.pop()
        blocks[popped[1]].end_byte = n

    var var_diags = List[LspDiagnostic]()
    for bi in range(len(blocks)):
        ref blk = blocks[bi]
        if not blk.is_fn or len(blk.vars) == 0:
            continue
        if cancel.is_cancelled():
            return out^
        var ident_counts = _collect_ident_counts_in_range(
            src, blk.start_byte, blk.end_byte, cancel
        )
        if cancel.is_cancelled():
            return out^
        var decl_counts = Dict[String, Int]()
        for vi in range(len(blk.vars)):
            ref vname = blk.vars[vi][2]
            if case .some(prev) = decl_counts.find(vname):
                decl_counts[vname] = prev + 1
            else:
                decl_counts[vname] = 1
        for vi in range(len(blk.vars)):
            var ns = blk.vars[vi][0]
            var ne = blk.vars[vi][1]
            ref vname = blk.vars[vi][2]
            var total_cnt = 0
            if case .some(tc) = ident_counts.find(vname):
                total_cnt = tc
            var decl_cnt = 1
            if case .some(dc) = decl_counts.find(vname):
                decl_cnt = dc
            if total_cnt <= decl_cnt:
                var vr = line_index.utf16_range(src, UInt32(ns), UInt32(ne))
                var tags = List[Int]()
                tags.append(LSP_DIAG_TAG_UNNECESSARY)
                var_diags.append(
                    LspDiagnostic(
                        uri,
                        vr,
                        Severity.WARNING,
                        String("W_UNUSED_VARIABLE"),
                        String("Unused local variable '", vname, "'"),
                        source=String("mojo"),
                        category=String("Warning"),
                        tags=tags,
                    )
                )
    # Sort local variable diagnostics in source order when nested blocks interleave.
    for i in range(1, len(var_diags)):
        var key = var_diags[i].copy()
        var kl = key.range.start.line
        var kc = key.range.start.col
        var j = i - 1
        while j >= 0 and (
            var_diags[j].range.start.line > kl
            or (
                var_diags[j].range.start.line == kl
                and var_diags[j].range.start.col > kc
            )
        ):
            var_diags[j + 1] = var_diags[j].copy()
            j -= 1
        var_diags[j + 1] = key^
    for i in range(len(var_diags)):
        out.append(var_diags[i].copy())
    return out^


def _classify_import_group(
    mod_name: String, uri: String, include_roots: List[String]
) -> Int:
    """Return `0` for stdlib (`std.*`), `1` for third-party, `2` for local/relative.
    """
    if mod_name == "std" or mod_name.startswith("std."):
        return 0
    if mod_name.startswith("."):
        return 2
    var top = mod_name
    if case .some(dot_idx) = mod_name.find("."):
        top = String(mod_name[byte=0:dot_idx])
    var osfs = OsFileSystem()
    var fpath = _uri_to_fs_path_local(uri)
    var fdir = dirname(fpath) if fpath.byte_length() > 0 else String("")
    if fdir.byte_length() > 0:
        var in_tp_dir = "/third_party" in fdir or "/vendor" in fdir
        if not in_tp_dir:
            if (
                osfs.exists(String(fdir, "/", top, ".mojo"))
                or osfs.exists(String(fdir, "/", top, "/__init__.mojo"))
                or osfs.exists(String(fdir, "/", top, ".🔥"))
                or osfs.exists(String(fdir, "/", top, "/__init__.🔥"))
            ):
                return 2
        if osfs.exists(String(fdir, "/third_party/", top)) or osfs.exists(
            String(fdir, "/vendor/", top)
        ):
            return 1
    for i in range(len(include_roots)):
        var r = _strip_trailing_slash_lsp(include_roots[i])
        if r.byte_length() == 0:
            continue
        var r_is_tp = r.endswith("/third_party") or r.endswith("/vendor")
        if (
            osfs.exists(String(r, "/", top, ".mojo"))
            or osfs.exists(String(r, "/", top, "/__init__.mojo"))
            or osfs.exists(String(r, "/", top, ".🔥"))
            or osfs.exists(String(r, "/", top, "/__init__.🔥"))
        ):
            return 1 if r_is_tp else 2
        if osfs.exists(String(r, "/third_party/", top)) or osfs.exists(
            String(r, "/vendor/", top)
        ):
            return 1
    return 1


def _add_organize_imports_action(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    include_roots: List[String],
    mut actions: List[LspCodeAction],
):
    var parsed = _parse_top_level_import_entries(src)
    ref entries = parsed[0]
    if len(entries) == 0:
        return
    var is_init = _is_init_file_uri(uri)
    var used = Set[String]()
    if not is_init:
        used = _collect_ident_tokens_outside_ranges(
            src, 0, src.byte_length(), parsed[1], parsed[2]
        )

    var from_map = Dict[String, List[String]]()
    var from_keys = List[String]()
    var wildcard_lines = List[Tuple[String, String]]()  # (mod, line)
    var plain_lines = List[Tuple[String, String]]()  # (mod, line)

    for ei in range(len(entries)):
        ref ent = entries[ei]
        if ent.is_from:
            if ent.is_wildcard:
                var wc_line = String("from ", ent.module_name, " import *")
                var dup_wc = False
                for wi in range(len(wildcard_lines)):
                    if wildcard_lines[wi][1] == wc_line:
                        dup_wc = True
                        break
                if not dup_wc:
                    wildcard_lines.append((ent.module_name.copy(), wc_line^))
                continue
            for ii in range(len(ent.items)):
                var orig = ent.items[ii][0]
                var al = ent.items[ii][1]
                var bind_nm = _import_local_binding_name(True, orig, al)
                if (
                    not is_init
                    and not bind_nm.startswith("_")
                    and bind_nm not in used
                ):
                    continue
                var spec = (
                    String(orig, " as ", al) if al.byte_length() > 0 else orig
                )
                if ent.module_name not in from_map:
                    from_map[ent.module_name] = List[String]()
                    from_keys.append(ent.module_name.copy())
                var dup = False
                if case .some(existing) = from_map.find(ent.module_name):
                    for xi in range(len(existing)):
                        if existing[xi] == spec:
                            dup = True
                            break
                if not dup:
                    if case .some(existing) = from_map.find(ent.module_name):
                        var next_lst = existing.copy()
                        next_lst.append(spec^)
                        from_map[ent.module_name] = next_lst^
        else:
            var kept_items = List[String]()
            var first_kept_mod = ent.module_name.copy()
            for ii in range(len(ent.items)):
                var orig = ent.items[ii][0]
                var al = ent.items[ii][1]
                var bind_nm = _import_local_binding_name(False, orig, al)
                if (
                    not is_init
                    and not bind_nm.startswith("_")
                    and bind_nm not in used
                ):
                    continue
                var spec = (
                    String(orig, " as ", al) if al.byte_length() > 0 else orig
                )
                if len(kept_items) == 0:
                    first_kept_mod = orig.copy()
                kept_items.append(spec^)
            if len(kept_items) > 0:
                _sort_strings_insertion(kept_items)
                var line_s = String("import ")
                for ki in range(len(kept_items)):
                    if ki > 0:
                        line_s.write(", ")
                    line_s.write(kept_items[ki])
                var dup_p = False
                for pi in range(len(plain_lines)):
                    if plain_lines[pi][1] == line_s:
                        dup_p = True
                        break
                if not dup_p:
                    plain_lines.append((first_kept_mod^, line_s^))

    var g0 = List[Tuple[String, String]]()
    var g1 = List[Tuple[String, String]]()
    var g2 = List[Tuple[String, String]]()
    for pi in range(len(plain_lines)):
        var grp = _classify_import_group(plain_lines[pi][0], uri, include_roots)
        var pair = (plain_lines[pi][0].copy(), plain_lines[pi][1].copy())
        if grp == 0:
            g0.append(pair^)
        elif grp == 1:
            g1.append(pair^)
        else:
            g2.append(pair^)
    for fi in range(len(from_keys)):
        var mod_k = from_keys[fi]
        if case .some(items_ref) = from_map.find(mod_k):
            var items_cp = items_ref.copy()
            if len(items_cp) == 0:
                continue
            _sort_strings_insertion(items_cp)
            var ln = String("from ", mod_k, " import ")
            for ii in range(len(items_cp)):
                if ii > 0:
                    ln.write(", ")
                ln.write(items_cp[ii])
            var grp = _classify_import_group(mod_k, uri, include_roots)
            var pair = (mod_k.copy(), ln^)
            if grp == 0:
                g0.append(pair^)
            elif grp == 1:
                g1.append(pair^)
            else:
                g2.append(pair^)
    for wi in range(len(wildcard_lines)):
        var grp = _classify_import_group(
            wildcard_lines[wi][0], uri, include_roots
        )
        var pair = (wildcard_lines[wi][0].copy(), wildcard_lines[wi][1].copy())
        if grp == 0:
            g0.append(pair^)
        elif grp == 1:
            g1.append(pair^)
        else:
            g2.append(pair^)

    _sort_import_group(g0)
    _sort_import_group(g1)
    _sort_import_group(g2)

    var out_txt = String("")
    _append_import_group(out_txt, g0)
    _append_import_group(out_txt, g1)
    _append_import_group(out_txt, g2)

    var orig_rng = line_index.utf16_range(
        src, UInt32(parsed[1]), UInt32(parsed[2])
    )
    var orig_txt = String(src[byte = parsed[1] : parsed[2]])
    if out_txt == orig_txt:
        return
    var edit = LspWorkspaceEdit()
    edit.add_edit(uri, LspTextEdit(orig_rng, out_txt^))
    actions.append(
        LspCodeAction(
            title=String("Organize imports"),
            kind=String(CODE_ACTION_ORGANIZE_IMPORTS),
            is_preferred=True,
            edit=Optional(edit^),
        )
    )


def _extract_quoted_sym_from_msg(msg: String) -> String:
    var bs = msg.as_bytes()
    var n = len(bs)
    var i = 0
    while i < n:
        var b = bs[i]
        if b == UInt8(ord("'")) or b == UInt8(ord("`")):
            var s = i + 1
            var e = s
            while e < n and _is_ident_char(bs[e]):
                e += 1
            if e > s and e < n and bs[e] == b:
                return String(msg[byte=s:e])
        i += 1
    return String("")


def _add_auto_import_quickfixes(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    bad_sym: String,
    diag: LspDiagnostic,
    module_name: String,
    base_image: Optional[FrozenBaseImage],
    ws_symbol_candidates: List[AutoImportCandidate],
    mut actions: List[LspCodeAction],
):
    if bad_sym.byte_length() == 0 or not _is_ident_start(bad_sym.as_bytes()[0]):
        return
    var seen_mods = Set[String]()
    var added = 0
    for i in range(len(ws_symbol_candidates)):
        if added >= 5:
            break
        ref c = ws_symbol_candidates[i]
        if c.name != bad_sym or c.module_name.byte_length() == 0:
            continue
        if module_name.byte_length() > 0 and c.module_name == module_name:
            continue
        if c.module_name in seen_mods:
            continue
        var ed = build_auto_import_edit(src, line_index, c.module_name, bad_sym)
        if ed.new_text.byte_length() == 0:
            continue
        seen_mods.add(c.module_name.copy())
        var wedit = LspWorkspaceEdit()
        wedit.add_edit(uri, ed)
        var dlist = List[LspDiagnostic]()
        dlist.append(diag.copy())
        actions.append(
            LspCodeAction(
                title=String(
                    "Import '", bad_sym, "' from '", c.module_name, "'"
                ),
                kind=String(CODE_ACTION_QUICKFIX),
                is_preferred=False,
                edit=Optional(wedit^),
                diagnostics=dlist,
            )
        )
        added += 1
    if added < 5:
        if case .some(img) = base_image:
            var matches = img.lookup_decls_by_name_global(bad_sym)
            for mi in range(len(matches)):
                if added >= 5:
                    break
                if case .some(rec) = img.decl_record(matches[mi].raw):
                    if rec.parent_decl != INVALID_RAW_ID:
                        if case .some(prec) = img.decl_record(rec.parent_decl):
                            if (
                                prec.kind != CoreDeclKind.MODULE.code
                                and prec.kind != CoreDeclKind.PACKAGE.code
                            ):
                                continue
                    if case .some(mrec) = img.module_record(rec.module_id):
                        var mod_q = String(img.get_str(mrec.qualified_name_sym))
                        if mod_q.endswith(".__init__"):
                            var stripped_mod = String(
                                mod_q[byte = 0 : mod_q.byte_length() - 9]
                            )
                            mod_q = stripped_mod^
                        if (
                            mod_q.byte_length() == 0
                            or "._" in mod_q
                            or mod_q in seen_mods
                        ):
                            continue
                        var ed = build_auto_import_edit(
                            src, line_index, mod_q, bad_sym
                        )
                        if ed.new_text.byte_length() == 0:
                            continue
                        seen_mods.add(mod_q.copy())
                        var wedit = LspWorkspaceEdit()
                        wedit.add_edit(uri, ed)
                        var dlist = List[LspDiagnostic]()
                        dlist.append(diag.copy())
                        actions.append(
                            LspCodeAction(
                                title=String(
                                    "Import '", bad_sym, "' from '", mod_q, "'"
                                ),
                                kind=String(CODE_ACTION_QUICKFIX),
                                is_preferred=False,
                                edit=Optional(wedit^),
                                diagnostics=dlist,
                            )
                        )
                        added += 1


def _strip_inline_hash_comment(line: String) -> String:
    if case .some(hi) = line.find("#"):
        return String(line[byte=0:hi])
    return line.copy()


def _find_header_colon_in_line(bs: Span[UInt8, _], ls: Int, le: Int) -> Int:
    var pd = 0
    var bd = 0
    var cd = 0
    var q: UInt8 = 0
    var i = ls
    while i < le:
        var b = bs[i]
        if q != 0:
            if b == UInt8(ord("\\")) and i + 1 < le:
                i += 2
                continue
            if b == q:
                q = 0
            i += 1
            continue
        if b == UInt8(ord("#")):
            break
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            q = b
        elif b == UInt8(ord("(")):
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
        elif b == UInt8(ord(":")) and pd == 0 and bd == 0 and cd == 0:
            return i
        i += 1
    return -1


def _collect_trait_method_stubs(
    trait_name: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    rctx_opt: Optional[MutPointer[ResolverContext, MutUnsafeUntrackedOrigin]],
    module_name: String,
    existing_methods: Set[String],
) -> List[Tuple[String, String]]:
    """Return `(method_name, signature_line)` pairs required by `trait_name` (and supertraits via iterative BFS) missing from `existing_methods`.
    """
    var stubs = List[Tuple[String, String]]()
    var seen_stubs = Set[String]()
    var queue = List[Tuple[String, String, UInt32]]()
    queue.append((trait_name.copy(), module_name.copy(), INVALID_RAW_ID))
    var q_head = 0
    var visited = Set[String]()
    var visited_base = Set[UInt32]()

    while q_head < len(queue) and len(visited) + len(visited_base) < 64:
        var cur_trait = queue[q_head][0].copy()
        var cur_mod = queue[q_head][1].copy()
        var cur_base_did = queue[q_head][2]
        q_head += 1

        var from_direct_did = cur_base_did != INVALID_RAW_ID
        if from_direct_did:
            if cur_base_did in visited_base:
                continue
            visited_base.add(cur_base_did)
        else:
            var vkey = String(cur_mod, "\x00", cur_trait)
            if vkey in visited:
                continue
            visited.add(vkey^)

        var handled = False

        # 1. Local CST trait.
        if not from_direct_did:
            for i in range(len(item_tree.items)):
                ref it = item_tree.items[i]
                if (
                    it.kind == ItemKind.TRAIT
                    and _strip_generic_args(interner.resolve(it.name))
                    == cur_trait
                ):
                    var parents = extract_declared_traits_from_cst_header(
                        tree.arena[], it.node_handle
                    )
                    for pi in range(len(parents)):
                        queue.append(
                            (
                                parents[pi].copy(),
                                cur_mod.copy(),
                                INVALID_RAW_ID,
                            )
                        )
                    var kids = item_tree.children_of(i)
                    for ki in range(len(kids)):
                        ref kit = item_tree.items[kids[ki]]
                        if kit.kind != ItemKind.FUNC:
                            continue
                        var mname = interner.resolve(kit.name)
                        if mname in existing_methods or mname in seen_stubs:
                            continue
                        var sres = build_decl_signature_from_cst(
                            tree.arena[],
                            kit,
                            interner,
                            DeclId(UInt32(kids[ki])),
                            cur_trait,
                            True,
                        )
                        if sres.is_known():
                            var sig_txt = print_decl_signature(
                                sres.value.value()
                            )
                            if sig_txt.byte_length() > 0:
                                stubs.append((mname.copy(), sig_txt^))
                                seen_stubs.add(mname^)
                    handled = True
                    break

        # 2. Cross-file workspace trait via `rctx_opt`.
        if not handled and not from_direct_did:
            if case .some(rcp) = rctx_opt:
                var try_mods = List[String]()
                var eff_mod = cur_mod if cur_mod.byte_length() > 0 else String(
                    PRELUDE_MODULE_NAME
                )
                try_mods.append(eff_mod.copy())
                if module_name.byte_length() > 0 and eff_mod != module_name:
                    try_mods.append(module_name.copy())
                for tmi in range(len(try_mods)):
                    if handled:
                        break
                    var try_mod = try_mods[tmi].copy()
                    var sres = module_scope(rcp[], try_mod)
                    if not sres.is_known():
                        continue
                    var rres = resolve_path(
                        rcp[], sres.value.value(), cur_trait
                    )
                    if not rres.is_known():
                        continue
                    var syms = rres.value.value().copy()
                    for si in range(len(syms)):
                        ref sym = syms[si]
                        if (
                            sym.source_kind == SYMBOL_ORIGIN_SOURCE
                            and sym.item_index >= 0
                        ):
                            var tres = load_module_item_tree(rcp[], sym.file_id)
                            var gt_opt = rcp[].green_tree_for_file(sym.file_id)
                            if tres.is_known() and gt_opt:
                                var tit = tres.value.value().copy()
                                var gt = gt_opt.value().copy()
                                var tidx = Int(sym.item_index)
                                if tidx < len(tit.items):
                                    var parents = (
                                        extract_declared_traits_from_cst_header(
                                            gt.arena[],
                                            tit.items[tidx].node_handle,
                                        )
                                    )
                                    var next_mod = String("")
                                    if case .some(
                                        def_path
                                    ) = rcp[].state.vfs.path_for_file_id(
                                        sym.file_id
                                    ):
                                        next_mod = compute_lsp_module_name(
                                            def_path,
                                            rcp[].state.include_roots,
                                        )
                                    if next_mod.byte_length() == 0:
                                        next_mod = (
                                            sym.target_module.copy() if sym.target_module.byte_length()
                                            > 0 else try_mod.copy()
                                        )
                                    for pi in range(len(parents)):
                                        queue.append(
                                            (
                                                parents[pi].copy(),
                                                next_mod.copy(),
                                                INVALID_RAW_ID,
                                            )
                                        )
                                var kids = tit.children_of(tidx)
                                for ki in range(len(kids)):
                                    var kcopy = tit.items[kids[ki]].copy()
                                    if kcopy.kind != ItemKind.FUNC:
                                        continue
                                    var mn = rcp[].sym_name(kcopy.name)
                                    if (
                                        mn in existing_methods
                                        or mn in seen_stubs
                                    ):
                                        continue
                                    var tmp_i = StringInterner()
                                    kcopy.name = tmp_i.intern(mn)
                                    var msres = build_decl_signature_from_cst(
                                        gt.arena[],
                                        kcopy,
                                        tmp_i,
                                        DeclId(UInt32(kids[ki])),
                                        cur_trait,
                                        True,
                                    )
                                    if msres.is_known():
                                        var sig_txt = print_decl_signature(
                                            msres.value.value()
                                        )
                                        if sig_txt.byte_length() > 0:
                                            stubs.append((mn.copy(), sig_txt^))
                                            seen_stubs.add(mn^)
                                handled = True
                                break
                        elif (
                            sym.source_kind == SYMBOL_ORIGIN_BASE
                            and sym.base_decl_idx != INVALID_RAW_ID
                        ):
                            cur_base_did = sym.base_decl_idx
                            from_direct_did = True
                            break

        # 3. `FrozenBaseImage` stdlib trait (preserving `__dunder__` methods and walking conformances).
        if not handled:
            if case .some(img) = base_image:
                var cand_ids = List[UInt32]()
                if from_direct_did:
                    cand_ids.append(cur_base_did)
                else:
                    var matches = img.lookup_decls_by_name_global(cur_trait)
                    for mi in range(len(matches)):
                        cand_ids.append(matches[mi].raw)
                for mi in range(len(cand_ids)):
                    var tdid = _follow_base_alias_chain(img, cand_ids[mi])
                    if not from_direct_did and tdid in visited_base:
                        continue
                    if case .some(trec) = img.decl_record(tdid):
                        if trec.kind != CoreDeclKind.TRAIT.code:
                            continue
                        visited_base.add(tdid)
                        var confs = img.conformances_for_subject(tdid)
                        for ci in range(len(confs)):
                            var ptid = _follow_base_alias_chain(
                                img, confs[ci].trait_decl
                            )
                            if ptid in visited_base:
                                continue
                            if case .some(ptrec) = img.decl_record(ptid):
                                if ptrec.kind == CoreDeclKind.TRAIT.code:
                                    queue.append(
                                        (
                                            String(img.get_str(ptrec.name_sym)),
                                            String(""),
                                            ptid,
                                        )
                                    )
                        var all_decls = img.decls()
                        for di in range(len(all_decls)):
                            if (
                                all_decls[di].parent_decl == tdid
                                and all_decls[di].kind == CoreDeclKind.FN.code
                            ):
                                var mn = String(
                                    img.get_str(all_decls[di].name_sym)
                                )
                                if (
                                    mn.byte_length() == 0
                                    or mn in existing_methods
                                    or mn in seen_stubs
                                    or (
                                        mn.startswith("_")
                                        and not (
                                            mn.startswith("__")
                                            and mn.endswith("__")
                                        )
                                    )
                                ):
                                    continue
                                var msres = (
                                    build_decl_signature_from_base_image(
                                        img, DeclId(all_decls[di].decl_id)
                                    )
                                )
                                if msres.is_known():
                                    var sig_txt = print_decl_signature(
                                        msres.value.value()
                                    )
                                    if sig_txt.byte_length() > 0:
                                        stubs.append((mn.copy(), sig_txt^))
                                        seen_stubs.add(mn^)
                        break
    return stubs^


def _add_implement_trait_method_actions(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    req_range: LspRange,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    rctx_opt: Optional[MutPointer[ResolverContext, MutUnsafeUntrackedOrigin]],
    module_name: String,
    mut actions: List[LspCodeAction],
):
    var offsets = compute_item_byte_offsets(tree, item_tree)
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if it.kind != ItemKind.STRUCT:
            continue
        var sb = offsets[i]
        var eb = sb + tree.arena[].child_text_len(it.node_handle)
        var s_rng = line_index.utf16_range(src, sb, eb)
        if not _ranges_overlap(s_rng, req_range):
            continue
        var traits = extract_declared_traits_from_cst_header(
            tree.arena[], it.node_handle
        )
        if len(traits) == 0:
            continue
        var existing = Set[String]()
        var kids = item_tree.children_of(i)
        for ki in range(len(kids)):
            ref kit = item_tree.items[kids[ki]]
            if kit.kind == ItemKind.FUNC:
                existing.add(interner.resolve(kit.name))

        var bs = src.as_bytes()
        var n = len(bs)
        var struct_ls = Int(sb)
        while struct_ls > 0 and bs[struct_ls - 1] != UInt8(ord("\n")):
            struct_ls -= 1
        var struct_le = struct_ls
        while struct_le < n and bs[struct_le] != UInt8(ord("\n")):
            struct_le += 1
        var base_ind = _line_indent_cols(bs, struct_ls, struct_le)
        var indent_m = String("")
        var indent_b = String("")
        for _ in range(base_ind + 4):
            indent_m.write(" ")
        for _ in range(base_ind + 8):
            indent_b.write(" ")

        var ins_byte = Int(eb)
        while ins_byte > Int(sb) and (
            bs[ins_byte - 1] == UInt8(ord(" "))
            or bs[ins_byte - 1] == UInt8(ord("\t"))
            or bs[ins_byte - 1] == UInt8(ord("\n"))
            or bs[ins_byte - 1] == UInt8(ord("\r"))
        ):
            ins_byte -= 1
        var edit_start_b = ins_byte
        var inline_prefix = String("")
        if ins_byte <= struct_le:
            var colon_pos = _find_header_colon_in_line(bs, struct_ls, struct_le)
            if colon_pos >= 0:
                var after_colon = colon_pos + 1
                while after_colon < ins_byte and (
                    bs[after_colon] == UInt8(ord(" "))
                    or bs[after_colon] == UInt8(ord("\t"))
                ):
                    after_colon += 1
                if after_colon < ins_byte:
                    var inline_body = _trim_ws(
                        String(src[byte=after_colon:ins_byte])
                    )
                    edit_start_b = colon_pos + 1
                    if inline_body != "pass" and inline_body != "...":
                        inline_prefix = String("\n", indent_m, inline_body)
        var edit_rng = line_index.utf16_range(
            src, UInt32(edit_start_b), UInt32(ins_byte)
        )

        for ti in range(len(traits)):
            var tname = traits[ti]
            var stubs = _collect_trait_method_stubs(
                tname,
                tree,
                item_tree,
                interner,
                base_image,
                rctx_opt,
                module_name,
                existing,
            )
            if len(stubs) == 0:
                continue
            var stub_txt = inline_prefix.copy()
            for si in range(len(stubs)):
                stub_txt.write("\n")
                stub_txt.write(indent_m)
                stub_txt.write(stubs[si][1])
                stub_txt.write(":\n")
                stub_txt.write(indent_b)
                stub_txt.write("pass")
            var edit = LspWorkspaceEdit()
            edit.add_edit(uri, LspTextEdit(edit_rng, stub_txt^))
            var sname = interner.resolve(it.name)
            actions.append(
                LspCodeAction(
                    title=String(
                        "Implement missing trait methods from '",
                        tname,
                        "' for '",
                        sname,
                        "'",
                    ),
                    kind=String(CODE_ACTION_QUICKFIX),
                    is_preferred=False,
                    edit=Optional(edit^),
                )
            )


def _add_explicit_type_annotation_actions(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    req_range: LspRange,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    sem_snapshot: Optional[LspSemanticSnapshot],
    mut actions: List[LspCodeAction],
):
    var bs = src.as_bytes()
    var n = len(bs)
    var p = 0
    var line_no: UInt32 = 0
    while p < n:
        var nl = p
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        if line_no >= req_range.start.line and line_no <= req_range.end.line:
            var trimmed = _trim_ws(String(src[byte=p:nl]))
            if trimmed.startswith("var ") and not trimmed.startswith(
                "var self"
            ):
                var ws_p = p
                while ws_p < nl and (
                    bs[ws_p] == UInt8(ord(" ")) or bs[ws_p] == UInt8(ord("\t"))
                ):
                    ws_p += 1
                var ns = ws_p + 4
                while ns < nl and (
                    bs[ns] == UInt8(ord(" ")) or bs[ns] == UInt8(ord("\t"))
                ):
                    ns += 1
                var ne = ns
                while ne < nl and _is_ident_char(bs[ne]):
                    ne += 1
                if ne > ns:
                    var after_nm = _trim_ws(String(src[byte=ne:nl]))
                    if after_nm.startswith("=") and not after_nm.startswith(
                        "=="
                    ):
                        var rhs = String(after_nm[byte=1:])
                        var binfo = extract_enclosing_block_slice(src, p)
                        if binfo[2].byte_length() == 0:
                            p = nl + 1 if nl < n else n
                            line_no += UInt32(1)
                            continue
                        var locals_list = scan_block_locals(
                            src, binfo[0], p, binfo[3]
                        )
                        var inf_ty = _infer_rhs_type_for_hint(
                            rhs,
                            locals_list,
                            tree,
                            item_tree,
                            interner,
                            base_image,
                            sem_snapshot,
                            chained_types=True,
                        )
                        if inf_ty.byte_length() > 0:
                            var ins_pos = line_index.utf16_pos(src, UInt32(ne))
                            var edit = LspWorkspaceEdit()
                            edit.add_edit(
                                uri,
                                LspTextEdit(
                                    LspRange(ins_pos, ins_pos),
                                    String(": ", inf_ty),
                                ),
                            )
                            actions.append(
                                LspCodeAction(
                                    title=String(
                                        "Add explicit type annotation ': ",
                                        inf_ty,
                                        "'",
                                    ),
                                    kind=String(CODE_ACTION_REFACTOR_REWRITE),
                                    is_preferred=False,
                                    edit=Optional(edit^),
                                )
                            )
        p = nl + 1 if nl < n else n
        line_no += UInt32(1)


def _add_extract_variable_action(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    req_range: LspRange,
    mut actions: List[LspCodeAction],
):
    if req_range.start.line != req_range.end.line:
        return
    if req_range.end.col <= req_range.start.col:
        return
    var s_off = Int(line_index.byte_offset_from_utf16(src, req_range.start))
    var e_off = Int(line_index.byte_offset_from_utf16(src, req_range.end))
    var bs = src.as_bytes()
    var n = len(bs)
    if s_off < 0 or e_off <= s_off or e_off > n:
        return
    var expr = _trim_ws(String(src[byte=s_off:e_off]))
    if expr.byte_length() == 0 or "\n" in expr or ";" in expr:
        return
    if (
        expr.startswith("var ")
        or expr.startswith("return ")
        or expr.startswith("def ")
        or expr.startswith("fn ")
        or expr.startswith("if ")
        or expr.startswith("elif ")
        or expr.startswith("else:")
        or expr.startswith("for ")
        or expr.startswith("while ")
        or expr.startswith("except ")
        or expr.startswith("finally:")
        or expr.startswith("case ")
        or expr.startswith("match ")
        or expr.startswith("try:")
        or expr.startswith("with ")
        or expr.startswith("struct ")
        or expr.startswith("trait ")
        or expr.startswith("import ")
        or expr.startswith("from ")
        or expr.startswith("assert ")
        or expr.startswith("raise ")
        or expr.startswith("@")
        or expr == "pass"
        or expr.startswith("pass ")
        or expr == "break"
        or expr.startswith("break ")
        or expr == "continue"
        or expr.startswith("continue ")
    ):
        return
    var ls = s_off
    while ls > 0 and bs[ls - 1] != UInt8(ord("\n")):
        ls -= 1
    var le = ls
    while le < n and bs[le] != UInt8(ord("\n")):
        le += 1
    var ws_end = ls
    while ws_end < le and (
        bs[ws_end] == UInt8(ord(" ")) or bs[ws_end] == UInt8(ord("\t"))
    ):
        ws_end += 1
    if ws_end <= ls or ws_end >= le:
        return
    if bs[ws_end] == UInt8(ord("@")):
        return
    var kw_end = ws_end
    while kw_end < le and _is_ident_char(bs[kw_end]):
        kw_end += 1
    var line_kw = String("")
    if kw_end > ws_end:
        line_kw = String(src[byte=ws_end:kw_end])
        if (
            line_kw == "elif"
            or line_kw == "else"
            or line_kw == "except"
            or line_kw == "finally"
            or line_kw == "case"
            or line_kw == "def"
            or line_kw == "fn"
            or line_kw == "struct"
            or line_kw == "trait"
            or line_kw == "enum"
            or line_kw == "union"
            or line_kw == "extension"
            or line_kw == "__extension"
            or line_kw == "import"
            or line_kw == "from"
        ):
            return
    var indent = String(src[byte=ls:ws_end])
    var binfo = extract_enclosing_block_slice(src, ls)
    if binfo[2].byte_length() == 0:
        return

    # Adjust selection range to trimmed expression bounds before string/comment/parse checks.
    var ts = s_off
    while ts < e_off and (
        bs[ts] == UInt8(ord(" ")) or bs[ts] == UInt8(ord("\t"))
    ):
        ts += 1
    var te = e_off
    while te > ts and (
        bs[te - 1] == UInt8(ord(" ")) or bs[te - 1] == UInt8(ord("\t"))
    ):
        te -= 1
    if te <= ts or bs[ts] == UInt8(ord("#")):
        return
    var ml_idx = FrozenArc[MlSpansIndex](build_ml_spans_index(bs, n))
    if _is_byte_in_string_or_comment(
        bs, ts, exclude_open_start=True, ml_spans_opt=Optional(ml_idx)
    ):
        return
    # Reject selections inside an open multiline `def`/`fn` header (e.g. default arg expressions).
    if binfo[0] >= 0 and binfo[0] < ls:
        var h_pd = 0
        var h_bd = 0
        var h_cd = 0
        var h_q: UInt8 = 0
        var h_tq: UInt8 = 0
        var h_saw_colon = False
        ref ml_spans = ml_idx.get().spans
        var ml_si = 0
        var hi = binfo[0]
        while hi < ls:
            while ml_si < len(ml_spans) and ml_spans[ml_si][1] <= hi:
                ml_si += 1
            if (
                h_tq == 0
                and h_q == 0
                and ml_si < len(ml_spans)
                and ml_spans[ml_si][0] <= hi
            ):
                hi = ml_spans[ml_si][1]
                continue
            var hb = bs[hi]
            if h_tq != 0:
                if hb == UInt8(ord("\\")) and hi + 1 < ls:
                    hi += 2
                    continue
                if (
                    hb == h_tq
                    and hi + 2 < ls
                    and bs[hi + 1] == h_tq
                    and bs[hi + 2] == h_tq
                ):
                    h_tq = 0
                    hi += 3
                    continue
                hi += 1
                continue
            if h_q != 0:
                if hb == UInt8(ord("\\")) and hi + 1 < ls:
                    hi += 2
                    continue
                if hb == h_q:
                    h_q = 0
                hi += 1
                continue
            if hb == UInt8(ord("#")):
                while hi < ls and bs[hi] != UInt8(ord("\n")):
                    hi += 1
                continue
            if hb == UInt8(ord('"')) or hb == UInt8(ord("'")):
                if hi + 2 < ls and bs[hi + 1] == hb and bs[hi + 2] == hb:
                    h_tq = hb
                    hi += 3
                    continue
                h_q = hb
                hi += 1
                continue
            elif hb == UInt8(ord("(")):
                h_pd += 1
            elif hb == UInt8(ord(")")) and h_pd > 0:
                h_pd -= 1
            elif hb == UInt8(ord("[")):
                h_bd += 1
            elif hb == UInt8(ord("]")) and h_bd > 0:
                h_bd -= 1
            elif hb == UInt8(ord("{")):
                h_cd += 1
            elif hb == UInt8(ord("}")) and h_cd > 0:
                h_cd -= 1
            elif (
                hb == UInt8(ord(":")) and h_pd == 0 and h_bd == 0 and h_cd == 0
            ):
                h_saw_colon = True
                break
            hi += 1
        if not h_saw_colon:
            return
        # Reject selections inside a multiline `for (...) in ...:` binding target tuple.
        var f_pd = 0
        var f_bd = 0
        var f_cd = 0
        var f_q: UInt8 = 0
        var f_tq: UInt8 = 0
        var f_stmt_start = True
        var f_in_target = False
        var fi_ml = hi + 1
        while fi_ml < ts:
            while ml_si < len(ml_spans) and ml_spans[ml_si][1] <= fi_ml:
                ml_si += 1
            if ml_si < len(ml_spans) and ml_spans[ml_si][0] <= fi_ml:
                fi_ml = ml_spans[ml_si][1]
                continue
            var fb = bs[fi_ml]
            if f_tq != 0:
                if fb == UInt8(ord("\\")) and fi_ml + 1 < ts:
                    fi_ml += 2
                    continue
                if (
                    fb == f_tq
                    and fi_ml + 2 < ts
                    and bs[fi_ml + 1] == f_tq
                    and bs[fi_ml + 2] == f_tq
                ):
                    f_tq = 0
                    fi_ml += 3
                    continue
                fi_ml += 1
                continue
            if f_q != 0:
                if fb == UInt8(ord("\\")) and fi_ml + 1 < ts:
                    fi_ml += 2
                    continue
                if fb == f_q:
                    f_q = 0
                fi_ml += 1
                continue
            if fb == UInt8(ord("#")):
                while fi_ml < ts and bs[fi_ml] != UInt8(ord("\n")):
                    fi_ml += 1
                if fi_ml < ts and f_pd == 0 and f_bd == 0 and f_cd == 0:
                    f_stmt_start = True
                    f_in_target = False
                    fi_ml += 1
                continue
            if fb == UInt8(ord('"')) or fb == UInt8(ord("'")):
                f_stmt_start = False
                if (
                    fi_ml + 2 < ts
                    and bs[fi_ml + 1] == fb
                    and bs[fi_ml + 2] == fb
                ):
                    f_tq = fb
                    fi_ml += 3
                    continue
                f_q = fb
                fi_ml += 1
                continue
            if fb == UInt8(ord("(")):
                f_stmt_start = False
                f_pd += 1
            elif fb == UInt8(ord(")")) and f_pd > 0:
                f_pd -= 1
            elif fb == UInt8(ord("[")):
                f_stmt_start = False
                f_bd += 1
            elif fb == UInt8(ord("]")) and f_bd > 0:
                f_bd -= 1
            elif fb == UInt8(ord("{")):
                f_stmt_start = False
                f_cd += 1
            elif fb == UInt8(ord("}")) and f_cd > 0:
                f_cd -= 1
            elif (
                (fb == UInt8(ord("\n")) or fb == UInt8(ord(";")))
                and f_pd == 0
                and f_bd == 0
                and f_cd == 0
            ):
                var is_line_cont = False
                if fb == UInt8(ord("\n")):
                    var bk = fi_ml
                    while bk > hi + 1 and (
                        bs[bk - 1] == UInt8(ord(" "))
                        or bs[bk - 1] == UInt8(ord("\t"))
                        or bs[bk - 1] == UInt8(ord("\r"))
                    ):
                        bk -= 1
                    if bk > hi + 1 and bs[bk - 1] == UInt8(ord("\\")):
                        is_line_cont = True
                if not is_line_cont:
                    f_stmt_start = True
                    f_in_target = False
            elif (
                fb == UInt8(ord(":")) and f_pd == 0 and f_bd == 0 and f_cd == 0
            ):
                f_stmt_start = True
                f_in_target = False
            elif _is_ident_char(fb):
                var ws_i = fi_ml
                while fi_ml < ts and _is_ident_char(bs[fi_ml]):
                    fi_ml += 1
                if f_pd == 0 and f_bd == 0 and f_cd == 0:
                    var wlen = fi_ml - ws_i
                    if (
                        f_stmt_start
                        and wlen == 3
                        and bs[ws_i] == UInt8(ord("f"))
                        and bs[ws_i + 1] == UInt8(ord("o"))
                        and bs[ws_i + 2] == UInt8(ord("r"))
                    ):
                        f_in_target = True
                    elif (
                        f_in_target
                        and wlen == 2
                        and bs[ws_i] == UInt8(ord("i"))
                        and bs[ws_i + 1] == UInt8(ord("n"))
                    ):
                        f_in_target = False
                    f_stmt_start = False
                continue
            elif (
                fb != UInt8(ord(" "))
                and fb != UInt8(ord("\t"))
                and fb != UInt8(ord("\r"))
            ):
                f_stmt_start = False
            fi_ml += 1
        if f_in_target:
            return
    # Reject `for <target> in <iter>:` binding target selections.
    if line_kw == "for":
        var f_pd = 0
        var f_bd = 0
        var f_cd = 0
        var f_q: UInt8 = 0
        var in_end = -1
        var fi = kw_end
        while fi < le:
            var fb = bs[fi]
            if f_q != 0:
                if fb == UInt8(ord("\\")) and fi + 1 < le:
                    fi += 2
                    continue
                if fb == f_q:
                    f_q = 0
                fi += 1
                continue
            if fb == UInt8(ord("#")):
                break
            if fb == UInt8(ord('"')) or fb == UInt8(ord("'")):
                f_q = fb
            elif fb == UInt8(ord("(")):
                f_pd += 1
            elif fb == UInt8(ord(")")) and f_pd > 0:
                f_pd -= 1
            elif fb == UInt8(ord("[")):
                f_bd += 1
            elif fb == UInt8(ord("]")) and f_bd > 0:
                f_bd -= 1
            elif fb == UInt8(ord("{")):
                f_cd += 1
            elif fb == UInt8(ord("}")) and f_cd > 0:
                f_cd -= 1
            elif (
                f_pd == 0
                and f_bd == 0
                and f_cd == 0
                and fi + 2 <= le
                and fb == UInt8(ord("i"))
                and bs[fi + 1] == UInt8(ord("n"))
                and (fi == kw_end or not _is_ident_char(bs[fi - 1]))
                and (fi + 2 >= le or not _is_ident_char(bs[fi + 2]))
            ):
                in_end = fi + 2
                break
            fi += 1
        if in_end < 0 or ts < in_end:
            return
    var after_p = te
    while after_p < le and (
        bs[after_p] == UInt8(ord(" ")) or bs[after_p] == UInt8(ord("\t"))
    ):
        after_p += 1
    if after_p < le:
        var ab0 = bs[after_p]
        var ab1 = bs[after_p + 1] if after_p + 1 < le else UInt8(0)
        var ab2 = bs[after_p + 2] if after_p + 2 < le else UInt8(0)
        if ab0 == UInt8(ord(":")):
            return
        if ab0 == UInt8(ord("=")) and ab1 != UInt8(ord("=")):
            return
        if ab1 == UInt8(ord("=")) and (
            ab0 == UInt8(ord("+"))
            or ab0 == UInt8(ord("-"))
            or ab0 == UInt8(ord("*"))
            or ab0 == UInt8(ord("/"))
            or ab0 == UInt8(ord("%"))
            or ab0 == UInt8(ord("&"))
            or ab0 == UInt8(ord("|"))
            or ab0 == UInt8(ord("^"))
            or ab0 == UInt8(ord("@"))
        ):
            return
        if ab2 == UInt8(ord("=")) and (
            (ab0 == UInt8(ord("/")) and ab1 == UInt8(ord("/")))
            or (ab0 == UInt8(ord("*")) and ab1 == UInt8(ord("*")))
            or (ab0 == UInt8(ord("<")) and ab1 == UInt8(ord("<")))
            or (ab0 == UInt8(ord(">")) and ab1 == UInt8(ord(">")))
        ):
            return
    var eb = expr.as_bytes()
    var elen = len(eb)
    if elen == 0:
        return
    var first_b = eb[0]
    var last_b = eb[elen - 1]
    if (
        first_b == UInt8(ord("*"))
        or first_b == UInt8(ord("/"))
        or first_b == UInt8(ord("%"))
        or first_b == UInt8(ord("="))
        or first_b == UInt8(ord("<"))
        or first_b == UInt8(ord(">"))
        or first_b == UInt8(ord("&"))
        or first_b == UInt8(ord("|"))
        or first_b == UInt8(ord("^"))
        or first_b == UInt8(ord(","))
        or first_b == UInt8(ord(":"))
        or first_b == UInt8(ord("."))
        or first_b == UInt8(ord("\\"))
        or first_b == UInt8(ord(")"))
        or first_b == UInt8(ord("]"))
        or first_b == UInt8(ord("}"))
    ):
        return
    if (
        last_b == UInt8(ord("+"))
        or last_b == UInt8(ord("-"))
        or last_b == UInt8(ord("*"))
        or last_b == UInt8(ord("/"))
        or last_b == UInt8(ord("%"))
        or last_b == UInt8(ord("="))
        or last_b == UInt8(ord("<"))
        or last_b == UInt8(ord(">"))
        or last_b == UInt8(ord("&"))
        or last_b == UInt8(ord("|"))
        or last_b == UInt8(ord("^"))
        or last_b == UInt8(ord("~"))
        or last_b == UInt8(ord(","))
        or last_b == UInt8(ord(":"))
        or last_b == UInt8(ord("."))
        or last_b == UInt8(ord("\\"))
    ):
        return
    var e_pd = 0
    var e_bd = 0
    var e_cd = 0
    var e_q: UInt8 = 0
    var e_triple = False
    var ei = 0
    while ei < elen:
        var cb = eb[ei]
        if e_q != 0:
            if cb == UInt8(ord("\\")) and ei + 1 < elen:
                ei += 2
                continue
            if e_triple:
                if (
                    cb == e_q
                    and ei + 2 < elen
                    and eb[ei + 1] == e_q
                    and eb[ei + 2] == e_q
                ):
                    e_q = 0
                    e_triple = False
                    ei += 3
                    continue
            elif cb == e_q:
                e_q = 0
            ei += 1
            continue
        if cb == UInt8(ord("#")):
            return
        if cb == UInt8(ord('"')) or cb == UInt8(ord("'")):
            e_q = cb
            e_triple = ei + 2 < elen and eb[ei + 1] == cb and eb[ei + 2] == cb
            ei += 3 if e_triple else 1
            continue
        if cb == UInt8(ord("(")):
            e_pd += 1
        elif cb == UInt8(ord(")")):
            e_pd -= 1
            if e_pd < 0:
                return
        elif cb == UInt8(ord("[")):
            e_bd += 1
        elif cb == UInt8(ord("]")):
            e_bd -= 1
            if e_bd < 0:
                return
        elif cb == UInt8(ord("{")):
            e_cd += 1
        elif cb == UInt8(ord("}")):
            e_cd -= 1
            if e_cd < 0:
                return
        elif (
            cb == UInt8(ord("="))
            and e_pd == 0
            and e_bd == 0
            and e_cd == 0
            and not (
                ei > 0
                and (
                    eb[ei - 1] == UInt8(ord("!"))
                    or eb[ei - 1] == UInt8(ord("<"))
                    or eb[ei - 1] == UInt8(ord(">"))
                    or eb[ei - 1] == UInt8(ord("="))
                )
            )
            and not (ei + 1 < elen and eb[ei + 1] == UInt8(ord("=")))
        ):
            return
        elif cb == UInt8(ord(":")) and e_pd == 0 and e_bd == 0 and e_cd == 0:
            return
        ei += 1
    if e_q != 0 or e_pd != 0 or e_bd != 0 or e_cd != 0:
        return
    if _is_ident_char(last_b):
        var tks = elen
        while tks > 0 and _is_ident_char(eb[tks - 1]):
            tks -= 1
        var tail_kw = String(expr[byte=tks:elen])
        if (
            tail_kw == "and"
            or tail_kw == "or"
            or tail_kw == "in"
            or tail_kw == "is"
            or tail_kw == "not"
            or tail_kw == "if"
            or tail_kw == "else"
            or tail_kw == "as"
        ):
            return
    if _is_ident_start(first_b):
        var hke = 0
        while hke < elen and _is_ident_char(eb[hke]):
            hke += 1
        var head_kw = String(expr[byte=0:hke])
        if (
            head_kw == "and"
            or head_kw == "or"
            or head_kw == "in"
            or head_kw == "is"
            or head_kw == "else"
            or head_kw == "as"
        ):
            return
    var probe_tree = parse_source(
        String("def _p():\n    var _v = ", expr, "\n"), PARSE_FULL
    )
    if probe_tree.has_errors():
        return

    var used = _collect_ident_tokens_outside_ranges(
        src, binfo[0], binfo[1] if binfo[1] > ls else n, -1, -1
    )
    var var_name = String("extracted")
    if var_name in used:
        var suffix = 1
        while suffix <= 64:
            var cand = String("extracted_", suffix)
            if cand not in used:
                var_name = cand^
                break
            suffix += 1

    var rep_rng = line_index.utf16_range(src, UInt32(ts), UInt32(te))
    var ins_pos = LspPosition(req_range.start.line, UInt32(0))
    var edit = LspWorkspaceEdit()
    edit.add_edit(
        uri,
        LspTextEdit(
            LspRange(ins_pos, ins_pos),
            String(indent, "var ", var_name, " = ", expr, "\n"),
        ),
    )
    edit.add_edit(uri, LspTextEdit(rep_rng, var_name.copy()))
    actions.append(
        LspCodeAction(
            title=String("Extract variable '", var_name, "'"),
            kind=String(CODE_ACTION_REFACTOR_EXTRACT),
            is_preferred=False,
            edit=Optional(edit^),
        )
    )


def _byte_range_overlaps_any(
    s: Int, e: Int, existing: List[Tuple[Int, Int]]
) -> Bool:
    for i in range(len(existing)):
        var es = existing[i][0]
        var ee = existing[i][1]
        if s == e and es == ee:
            if s == es:
                return True
        elif s < ee and es < e:
            return True
    return False


def _add_fix_all_action(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    diagnostics: List[LspDiagnostic],
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    mut actions: List[LspCodeAction],
):
    """Aggregate safe non-overlapping preferred migration & diagnostic quickfixes.
    """
    var collected = List[LspTextEdit]()
    var used_ranges = List[Tuple[Int, Int]]()
    var bs = src.as_bytes()
    var n = len(bs)
    var ml_spans = FrozenArc[MlSpansIndex](build_ml_spans_index(bs, n))
    var ml_opt = Optional(ml_spans)
    var p = 0
    while p < n:
        var nl = p
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        var line = String(src[byte=p:nl])
        var words: List[StaticString] = [
            "fn",
            "alias",
            "borrowed",
            "owned",
            "inout",
        ]
        var repls: List[StaticString] = [
            "def",
            "comptime",
            "read",
            "var",
            "mut",
        ]
        var trimmed = _trim_ws(line)
        for wi in range(len(words)):
            var w = String(words[wi])
            var r = String(repls[wi])
            var needle = String(w, " ")
            if wi <= 1:
                if not trimmed.startswith(needle):
                    continue
                if case .some(rel) = line.find(needle):
                    var abs_s = p + rel
                    var abs_e = abs_s + w.byte_length()
                    var left_ok = abs_s == p or not _is_ident_char(
                        bs[abs_s - 1]
                    )
                    var right_ok = abs_e >= nl or not _is_ident_char(bs[abs_e])
                    if (
                        left_ok
                        and right_ok
                        and not _is_byte_in_string_or_comment(
                            bs, abs_s, ml_spans_opt=ml_opt
                        )
                        and not _byte_range_overlaps_any(
                            abs_s, abs_e, used_ranges
                        )
                    ):
                        used_ranges.append((abs_s, abs_e))
                        collected.append(
                            LspTextEdit(
                                line_index.utf16_range(
                                    src, UInt32(abs_s), UInt32(abs_e)
                                ),
                                r.copy(),
                            )
                        )
                continue
            var search_from = 0
            while search_from < line.byte_length():
                var found_opt = String(line[byte=search_from:]).find(needle)
                if not found_opt:
                    break
                var rel = search_from + found_opt.value()
                search_from = rel + w.byte_length()
                var abs_s = p + rel
                var abs_e = abs_s + w.byte_length()
                var left_ok = abs_s == p or not _is_ident_char(bs[abs_s - 1])
                var right_ok = abs_e >= nl or not _is_ident_char(bs[abs_e])
                if (
                    left_ok
                    and right_ok
                    and _is_signature_convention_kw_site(
                        bs, p, abs_s, abs_e, nl, ml_opt
                    )
                    and not _byte_range_overlaps_any(abs_s, abs_e, used_ranges)
                ):
                    used_ranges.append((abs_s, abs_e))
                    collected.append(
                        LspTextEdit(
                            line_index.utf16_range(
                                src, UInt32(abs_s), UInt32(abs_e)
                            ),
                            r.copy(),
                        )
                    )
        p = nl + 1 if nl < n else n

    for di in range(len(diagnostics)):
        ref d = diagnostics[di]
        var s_off = Int(line_index.byte_offset_from_utf16(src, d.range.start))
        var e_off = Int(line_index.byte_offset_from_utf16(src, d.range.end))
        if "value is unused; assign to '_' to discard the result" in d.message:
            if not _byte_range_overlaps_any(s_off, s_off, used_ranges):
                used_ranges.append((s_off, s_off))
                collected.append(
                    LspTextEdit(
                        LspRange(d.range.start, d.range.start), String("_ = ")
                    )
                )
        elif "unused" in d.message:
            var span_txt = (
                String(src[byte=s_off:e_off]) if s_off >= 0
                and e_off >= s_off
                and e_off <= n else String("")
            )
            if span_txt.byte_length() > 0 and not span_txt.startswith("_"):
                var lc_code = _ascii_lower_str(d.code)
                var lm = _ascii_lower_str(d.message)
                var d_ls = s_off if s_off >= 0 and s_off <= n else 0
                while d_ls > 0 and bs[d_ls - 1] != UInt8(ord("\n")):
                    d_ls -= 1
                var d_le = s_off if s_off >= 0 and s_off <= n else 0
                while d_le < n and bs[d_le] != UInt8(ord("\n")):
                    d_le += 1
                var line_trim = _trim_ws(String(src[byte=d_ls:d_le]))
                if (
                    lc_code == "w_unused_import"
                    or lc_code == "unused_import"
                    or "import " in lm
                    or "import'" in lm
                    or line_trim.startswith("from ")
                    or line_trim.startswith("import ")
                    or span_txt.startswith("from ")
                    or span_txt.startswith("import ")
                    or " " in span_txt
                    or "\n" in span_txt
                    or not _is_ident_start(span_txt.as_bytes()[0])
                ):
                    continue
                if not _byte_range_overlaps_any(s_off, s_off, used_ranges):
                    used_ranges.append((s_off, s_off))
                    collected.append(
                        LspTextEdit(
                            LspRange(d.range.start, d.range.start), String("_")
                        )
                    )

    if len(collected) == 0:
        return
    var edit = LspWorkspaceEdit()
    for i in range(len(collected)):
        edit.add_edit(uri, collected[i].copy())
    actions.append(
        LspCodeAction(
            title=String("Fix all auto-fixable issues"),
            kind=String(CODE_ACTION_FIX_ALL),
            is_preferred=True,
            edit=Optional(edit^),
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
    base_image: Optional[FrozenBaseImage] = None,
    rctx_opt: Optional[
        MutPointer[ResolverContext, MutUnsafeUntrackedOrigin]
    ] = None,
    module_name: String = "",
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
    ws_symbol_candidates: List[AutoImportCandidate] = List[
        AutoImportCandidate
    ](),
    include_roots: List[String] = List[String](),
) -> List[LspCodeAction]:
    """Generate LSP quick-fix, refactor, and source code actions matching upstream Mojo 1.3.0.
    """
    var actions = List[LspCodeAction]()
    var want_quickfix = _wants_kind(only_kinds, CODE_ACTION_QUICKFIX)
    var want_refactor = _wants_kind(only_kinds, CODE_ACTION_REFACTOR)
    var want_rewrite = _wants_kind(only_kinds, CODE_ACTION_REFACTOR_REWRITE)
    var want_extract = _wants_kind(only_kinds, CODE_ACTION_REFACTOR_EXTRACT)
    var want_organize = _wants_kind(only_kinds, CODE_ACTION_ORGANIZE_IMPORTS)
    var want_fix_all = _wants_kind(only_kinds, CODE_ACTION_FIX_ALL)
    var bs = src.as_bytes()
    var n = len(bs)

    if want_quickfix:
        # 1. Line-level syntax / migration fix-its mirroring upstream MojoParser FixIts.
        var qa_ml_opt: Optional[FrozenArc[MlSpansIndex]] = None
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
                if (
                    "borrowed " in trimmed
                    or "owned " in trimmed
                    or "inout " in trimmed
                ) and not qa_ml_opt:
                    qa_ml_opt = Optional(
                        FrozenArc[MlSpansIndex](build_ml_spans_index(bs, n))
                    )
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
                        require_sig_kw=True,
                        ml_opt=qa_ml_opt,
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
                        require_sig_kw=True,
                        ml_opt=qa_ml_opt,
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
                        require_sig_kw=True,
                        ml_opt=qa_ml_opt,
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
                if bad.byte_length() == 0 or not _is_ident_start(
                    bad.as_bytes()[0]
                ):
                    bad = _extract_ident_span_at_byte(src, s_off)[0]
                if bad.byte_length() == 0:
                    bad = _extract_quoted_sym_from_msg(msg)
                if bad.byte_length() > 0:
                    if not ("has no attribute" in msg):
                        _add_auto_import_quickfixes(
                            uri,
                            src,
                            line_index,
                            bad,
                            d,
                            module_name,
                            base_image,
                            ws_symbol_candidates,
                            actions,
                        )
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

        # 2b. Implement missing trait methods quickfix.
        _add_implement_trait_method_actions(
            uri,
            src,
            line_index,
            req_range,
            tree,
            item_tree,
            interner,
            base_image,
            rctx_opt,
            module_name,
            actions,
        )

    # 3. Exhaustive `match` missing-case scaffold (plain `"refactor"` action, no quickfix duplicate).
    if want_refactor:
        _add_match_exhaustive_actions(
            uri, src, line_index, req_range, tree, item_tree, interner, actions
        )

    # 4. Add explicit type annotation (`refactor.rewrite`).
    if want_rewrite:
        _add_explicit_type_annotation_actions(
            uri,
            src,
            line_index,
            req_range,
            tree,
            item_tree,
            interner,
            base_image,
            sem_snapshot,
            actions,
        )

    # 5. Extract variable (`refactor.extract`).
    if want_extract:
        _add_extract_variable_action(uri, src, line_index, req_range, actions)

    # 6. `source.organizeImports`.
    if want_organize:
        _add_organize_imports_action(
            uri, src, line_index, include_roots, actions
        )

    # 7. `source.fixAll`.
    if want_fix_all:
        _add_fix_all_action(
            uri,
            src,
            line_index,
            diagnostics,
            tree,
            item_tree,
            interner,
            actions,
        )

    return actions^
