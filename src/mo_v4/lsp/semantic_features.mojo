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
"""

from std.collections import Dict, List, Optional, Set

from mo_v4.base import (
    DeclId,
    FileId,
    FileLineIndex,
    INVALID_RAW_ID,
    LspPosition,
    LspRange,
    Severity,
    StringInterner,
    TextSpan,
)
from mo_v4.core_ir import ARG_SPEC_IMPLICIT, ARG_SPEC_SELF, CoreDeclKind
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
    _find_enclosing_call_context,
    _follow_base_alias_chain,
    _is_ident_char,
    _is_ident_start,
    _is_inside_string_or_comment,
    _line_indent_cols,
    _lookup_field_type_on_type,
    _lookup_fn_return_type,
    _lookup_local_type,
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
    LspInlayHint,
    LspLocation,
    LspParamInfo,
    LspPrepareRenameResult,
    LspSignatureHelp,
    LspSignatureInfo,
    LspTextEdit,
    LspWorkspaceEdit,
)
from mo_v4.lsp.syntax_features import make_mojoc_virtual_uri
from mo_v4.mojoc_base import FrozenBaseImage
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
    SyntaxKind,
    extract_item_tree_from_tree,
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
    """Lightweight identifier -> file-URI mention index for narrowing ref/rename scans."""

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
            if b == UInt8(ord('"')) or b == UInt8(ord("'")):
                i = _skip_string_literal(bs, i, n)
                continue
            if _is_ident_start(b):
                var s = i
                i += 1
                while i < n and _is_ident_char(bs[i]):
                    i += 1
                var tok = String(src[byte = s : i])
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


def _skip_string_literal(bs: Span[UInt8, _], start: Int, n: Int) -> Int:
    var q = bs[start]
    if start + 2 < n and bs[start + 1] == q and bs[start + 2] == q:
        var i = start + 3
        while i + 2 < n:
            if bs[i] == UInt8(ord("\\")):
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
            i += 2
            continue
        if b == q:
            return i + 1
        if b == UInt8(ord("\n")):
            return i + 1
        i += 1
    return n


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
    if a.end.line < b.start.line or (a.end.line == b.start.line and a.end.col < b.start.col):
        return False
    if b.end.line < a.start.line or (b.end.line == a.start.line and b.end.col < a.start.col):
        return False
    return True


def _extract_ident_span_at_byte(
    src: String, byte_off: Int
) -> Tuple[String, Int, Int, String]:
    """Return `(ident, start_byte, end_byte, qualifier_before_dot)` or empty if in comment/string."""
    var bs = src.as_bytes()
    var n = len(bs)
    if n == 0:
        return (String(""), 0, 0, String(""))
    var pos = byte_off
    if pos < 0:
        pos = 0
    if pos >= n:
        pos = n - 1
    var ls = pos
    while ls > 0 and bs[ls - 1] != UInt8(ord("\n")):
        ls -= 1
    if _is_inside_string_or_comment(bs, ls, pos):
        return (String(""), pos, pos, String(""))

    if not _is_ident_char(bs[pos]) and pos > 0 and _is_ident_char(bs[pos - 1]):
        pos -= 1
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
            qual = String(src[byte = qlo : qhi])
    return (String(src[byte = lo : hi]), lo, hi, qual^)


def _find_node_byte_offset(
    arena: GreenArena, cur: GreenHandle, target: GreenHandle, base_off: UInt32
) -> Optional[UInt32]:
    if cur == target:
        return Optional(base_off)
    if not cur.is_node():
        return None
    var nd = arena.node_data(cur)
    var cs = Int(nd.children_start)
    var cl = Int(nd.children_len)
    var off = base_off
    for i in range(cl):
        var ch = arena.children[cs + i]
        if ch == target:
            return Optional(off)
        if ch.is_node():
            var found = _find_node_byte_offset(arena, ch, target, off)
            if found:
                return found
        off += arena.child_text_len(ch)
    return None


def _item_name_range(
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    item_idx: Int,
) -> LspRange:
    ref it = item_tree.items[item_idx]
    var name = interner.resolve(it.name)
    var sb: UInt32 = 0
    if case .some(off) = _find_node_byte_offset(
        tree.arena[], tree.root, it.node_handle, UInt32(0)
    ):
        sb = off
    var sel_s = sb + it.anchor_rel_offset
    var sel_e = sel_s + UInt32(name.byte_length())
    if Int(sel_e) > src.byte_length():
        sel_e = UInt32(src.byte_length())
    return line_index.utf16_range(src, sel_s, sel_e)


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
    var seg = _trim_ws(String(src[byte = p : cursor]))
    if case .some(eq) = seg.find("="):
        if eq > 0:
            return _trim_ws(String(seg[byte = 0 : eq]))
    return String("")


# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:resolveOverload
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
) -> Optional[LspSignatureHelp]:
    """Compute LSP `SignatureHelp` with overload selection and `activeParameter`."""
    var cursor = Int(line_index.byte_offset_from_utf16(src, pos))
    var bs = src.as_bytes()
    if cursor < 0 or cursor > len(bs):
        return None
    var ls = cursor
    while ls > 0 and bs[ls - 1] != UInt8(ord("\n")):
        ls -= 1
    if _is_inside_string_or_comment(bs, ls, cursor):
        return None

    var binfo = extract_enclosing_block_slice(src, cursor)
    var call_ctx = _find_enclosing_call_context(src, bs, binfo[0], cursor)
    if not call_ctx[0]:
        return None

    var callee_name = call_ctx[1]
    var callee_recv = call_ctx[2]
    var pos_count = call_ctx[3]
    var used_kw = call_ctx[4].copy()
    var active_param = pos_count + len(used_kw)
    var cur_kw = _current_arg_kw_name(src, bs, binfo[0], cursor)

    var locals_list = scan_block_locals(src, binfo[0], cursor, binfo[3], extra_locals)
    var is_method = callee_recv.byte_length() > 0
    var recv_type = String("")
    if is_method:
        if receiver_type_override.byte_length() > 0:
            recv_type = _strip_generic_args(receiver_type_override)
        elif callee_recv == "self" and binfo[3].byte_length() > 0:
            recv_type = binfo[3].copy()
        else:
            recv_type = _strip_generic_args(
                _lookup_local_type(locals_list, callee_recv)
            )
            if recv_type.byte_length() == 0:
                recv_type = _strip_generic_args(callee_recv)

    var sigs = List[LspSignatureInfo]()

    if is_method:
        for i in range(len(item_tree.items)):
            ref it = item_tree.items[i]
            if (
                it.kind == ItemKind.STRUCT
                or it.kind == ItemKind.TRAIT
                or it.kind == ItemKind.ENUM
                or it.kind == ItemKind.UNION
                or it.kind == ItemKind.EXTENSION
            ) and interner.resolve(it.name) == recv_type:
                var kids = item_tree.children_of(i)
                for k in range(len(kids)):
                    var kidx = kids[k]
                    ref kit = item_tree.items[kidx]
                    if kit.kind == ItemKind.FUNC and interner.resolve(kit.name) == callee_name:
                        var sres = build_decl_signature_from_cst(
                            tree.arena[], kit, interner, DeclId(UInt32(kidx)), recv_type, True
                        )
                        if sres.is_known():
                            sigs.append(_sig_to_lsp_sig_info(sres.value.value(), True))
        if case .some(img) = base_image:
            var rmatches = img.lookup_decls_by_name_global(recv_type)
            for ri in range(len(rmatches)):
                var owner_idx = _follow_base_alias_chain(img, rmatches[ri].raw)
                if case .some(orec) = img.decl_record(owner_idx):
                    var cands = img.lookup_decls_by_name(orec.module_id, callee_name)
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
                                    sigs.append(
                                        _sig_to_lsp_sig_info(sres.value.value(), True)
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
                    sigs.append(_sig_to_lsp_sig_info(sres.value.value(), False))
            elif it.kind == ItemKind.STRUCT:
                var lres = build_struct_layout_from_cst(
                    tree.arena[], it, interner, DeclId(UInt32(i))
                )
                if lres.is_known():
                    ref layout = lres.value.value()
                    for si in range(len(layout.synthesized_methods)):
                        if layout.synthesized_methods[si].signature.is_init:
                            sigs.append(
                                _sig_to_lsp_sig_info(
                                    layout.synthesized_methods[si].signature, True
                                )
                            )
                var kids = item_tree.children_of(i)
                for k in range(len(kids)):
                    ref kit = item_tree.items[kids[k]]
                    if kit.kind == ItemKind.FUNC and interner.resolve(kit.name) == "__init__":
                        var sres = build_decl_signature_from_cst(
                            tree.arena[], kit, interner, DeclId(UInt32(kids[k])), callee_name, True
                        )
                        if sres.is_known():
                            sigs.append(_sig_to_lsp_sig_info(sres.value.value(), True))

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
                                sigs.append(
                                    _sig_to_lsp_sig_info(sres.value.value(), False)
                                )
                        elif rec.kind == CoreDeclKind.STRUCT.code:
                            var inits = img.lookup_decls_by_name(
                                rec.module_id, "__init__"
                            )
                            for ii in range(len(inits)):
                                if case .some(irec) = img.decl_record(inits[ii].raw):
                                    if irec.parent_decl == did:
                                        var sres = build_decl_signature_from_base_image(
                                            img, inits[ii]
                                        )
                                        if sres.is_known():
                                            sigs.append(
                                                _sig_to_lsp_sig_info(
                                                    sres.value.value(), True
                                                )
                                            )

    if len(sigs) == 0:
        return None

    # Pick active overload: prefer kwarg match, then smallest arity >= active_param + 1.
    var active_sig = 0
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

    if active_param >= len(sigs[active_sig].parameters) and len(sigs[active_sig].parameters) > 0:
        active_param = len(sigs[active_sig].parameters) - 1

    return Optional(LspSignatureHelp(sigs^, active_sig, active_param))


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
        bs[0] == UInt8(ord("-")) and n > 1 and bs[1] >= UInt8(ord("0")) and bs[1] <= UInt8(ord("9"))
    ):
        for i in range(n):
            if bs[i] == UInt8(ord(".")):
                return String("Float64")
        return String("Int")

    # Field access `obj.field`
    if case .some(dot_idx) = rhs.find("."):
        if dot_idx > 0 and dot_idx + 1 < n and not ("(" in rhs):
            var obj_nm = _trim_ws(String(rhs[byte = 0 : dot_idx]))
            var fld_nm = _trim_ws(String(rhs[byte = dot_idx + 1 :]))
            var obj_ty = _strip_generic_args(_lookup_local_type(locals_list, obj_nm))
            if obj_ty.byte_length() > 0:
                var fty = _lookup_field_type_on_type(
                    obj_ty, fld_nm, tree, item_tree, interner, base_image
                )
                if fty.byte_length() > 0:
                    return fty^

    # Call or constructor `foo(...)` or `Type[T](...)`
    var head_end = 0
    while head_end < n and _is_ident_char(bs[head_end]):
        head_end += 1
    if head_end > 0:
        var head = String(rhs[byte = 0 : head_end])
        if head_end == n:
            return _lookup_local_type(locals_list, head)
        var after = head_end
        while after < n and (bs[after] == UInt8(ord(" ")) or bs[after] == UInt8(ord("\t"))):
            after += 1
        if after < n and (bs[after] == UInt8(ord("[")) or bs[after] == UInt8(ord("("))):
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
                    return String(rhs[byte = 0 : close_b])
            var h0 = head.as_bytes()[0]
            if h0 >= UInt8(ord("A")) and h0 <= UInt8(ord("Z")):
                return head^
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
) -> List[String]:
    var names = List[String]()
    var is_method = recv_name.byte_length() > 0
    var recv_type = String("")
    if is_method:
        recv_type = _strip_generic_args(_lookup_local_type(locals_list, recv_name))
        if recv_type.byte_length() == 0:
            recv_type = _strip_generic_args(recv_name)

    if is_method:
        for i in range(len(item_tree.items)):
            ref it = item_tree.items[i]
            if (
                it.kind == ItemKind.STRUCT
                or it.kind == ItemKind.TRAIT
                or it.kind == ItemKind.ENUM
                or it.kind == ItemKind.UNION
                or it.kind == ItemKind.EXTENSION
            ) and interner.resolve(it.name) == recv_type:
                var kids = item_tree.children_of(i)
                for k in range(len(kids)):
                    ref kit = item_tree.items[kids[k]]
                    if kit.kind == ItemKind.FUNC and interner.resolve(kit.name) == callee_name:
                        var sres = build_decl_signature_from_cst(
                            tree.arena[], kit, interner, DeclId(UInt32(kids[k])), recv_type, True
                        )
                        if sres.is_known():
                            ref args = sres.value.value().args
                            for ai in range(len(args)):
                                if args[ai].is_self or (ai == 0 and args[ai].name == "self"):
                                    continue
                                names.append(args[ai].name.copy())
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
                            ref args = layout.synthesized_methods[si].signature.args
                            for ai in range(len(args)):
                                if args[ai].is_self or (ai == 0 and args[ai].name == "self"):
                                    continue
                                names.append(args[ai].name.copy())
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
                            if (
                                (args[ai].flags & ARG_SPEC_SELF) != 0
                                or (args[ai].flags & ARG_SPEC_IMPLICIT) != 0
                            ):
                                continue
                            names.append(String(img.get_str(args[ai].name_sym)))
                        return names^
    return names^


def compute_inlay_hints(
    src: String,
    line_index: FileLineIndex,
    range_filter: LspRange,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage] = None,
    type_hints_override: List[CompletionLocalBinding] = List[CompletionLocalBinding](),
) -> List[LspInlayHint]:
    """Compute LSP `InlayHint[]` for inferred local `var` types and call parameter names."""
    var hints = List[LspInlayHint]()
    var bs = src.as_bytes()
    var n = len(bs)
    var locals_list = List[CompletionLocalBinding]()
    for i in range(len(type_hints_override)):
        locals_list.append(type_hints_override[i].copy())

    var pos = 0
    var line_no: UInt32 = 0
    while pos < n:
        var nl = pos
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        var line = String(src[byte = pos : nl])
        var trimmed = _trim_ws(line)
        var in_range = line_no >= range_filter.start.line and line_no <= range_filter.end.line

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
            if trimmed.startswith("var ") and not trimmed.startswith("var self"):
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
                    var vname = String(src[byte = nm_start : nm_end])
                    var after_nm = _trim_ws(String(src[byte = nm_end : nl]))
                    if after_nm.startswith(":") and lead_ind > 0:
                        var vtype = _parse_type_expr_from_annotation(
                            String(after_nm[byte = 1 :])
                        )
                        locals_list.append(
                            CompletionLocalBinding(vname, vtype, False, False, UInt32(pos))
                        )
                    elif after_nm.startswith("=") and not after_nm.startswith("=="):
                        var rhs = String(after_nm[byte = 1 :])
                        var inf_ty = _lookup_local_type(type_hints_override, vname)
                        if inf_ty.byte_length() == 0:
                            inf_ty = _infer_rhs_type_for_hint(
                                rhs, locals_list, tree, item_tree, interner, base_image
                            )
                        if inf_ty.byte_length() > 0:
                            locals_list.append(
                                CompletionLocalBinding(
                                    vname, inf_ty, False, False, UInt32(pos)
                                )
                            )
                            if in_range and lead_ind > 0:
                                var hpos = line_index.utf16_pos(src, UInt32(nm_end))
                                if _pos_in_range(hpos, range_filter):
                                    hints.append(
                                        LspInlayHint(
                                            hpos,
                                            String(": ", inf_ty),
                                            LSP_INLAY_TYPE,
                                            False,
                                            False,
                                            Optional(String("Inferred type: ", inf_ty)),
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
                        while cal_start > pos and _is_ident_char(bs[cal_start - 1]):
                            cal_start -= 1
                        if cal_end > cal_start:
                            var cname = String(src[byte = cal_start : cal_end])
                            if not _is_mojo_keyword(cname) and cname != "print":
                                var recv = String("")
                                if cal_start > pos and bs[cal_start - 1] == UInt8(ord(".")):
                                    var re = cal_start - 1
                                    var rs = re
                                    while rs > pos and _is_ident_char(bs[rs - 1]):
                                        rs -= 1
                                    if rs < re:
                                        recv = String(src[byte = rs : re])
                                var close_p = -1
                                var pd = 1
                                var j = i + 1
                                while j < nl and pd > 0:
                                    var jb = bs[j]
                                    if jb == UInt8(ord('"')) or jb == UInt8(ord("'")):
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
                                        cname, recv, locals_list, tree, item_tree, interner, base_image
                                    )
                                    if len(pnames) > 0:
                                        var arg_s = i + 1
                                        var arg_idx = 0
                                        var sub_p = 0
                                        var sub_b = 0
                                        var k = i + 1
                                        while k <= close_p:
                                            var at_c = k == close_p
                                            var kb: UInt8 = UInt8(ord(",")) if at_c else bs[k]
                                            if not at_c:
                                                if kb == UInt8(ord('"')) or kb == UInt8(ord("'")):
                                                    k = _skip_string_literal(bs, k, close_p)
                                                    continue
                                                if kb == UInt8(ord("(")):
                                                    sub_p += 1
                                                elif kb == UInt8(ord(")")) and sub_p > 0:
                                                    sub_p -= 1
                                                elif kb == UInt8(ord("[")):
                                                    sub_b += 1
                                                elif kb == UInt8(ord("]")) and sub_b > 0:
                                                    sub_b -= 1
                                            if sub_p == 0 and sub_b == 0 and kb == UInt8(ord(",")):
                                                var as_trim = arg_s
                                                while as_trim < k and (
                                                    bs[as_trim] == UInt8(ord(" "))
                                                    or bs[as_trim] == UInt8(ord("\t"))
                                                ):
                                                    as_trim += 1
                                                var seg = _trim_ws(String(src[byte = as_trim : k]))
                                                var is_kw = False
                                                var sbs = seg.as_bytes()
                                                for si in range(len(sbs)):
                                                    if sbs[si] == UInt8(ord("=")):
                                                        var is_cmp = (
                                                            si > 0 and (
                                                                sbs[si - 1] == UInt8(ord("!"))
                                                                or sbs[si - 1] == UInt8(ord("<"))
                                                                or sbs[si - 1] == UInt8(ord(">"))
                                                                or sbs[si - 1] == UInt8(ord("="))
                                                            )
                                                        ) or (
                                                            si + 1 < len(sbs) and sbs[si + 1] == UInt8(ord("="))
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
                                                    if pn.byte_length() > 0 and seg != pn:
                                                        var apos = line_index.utf16_pos(
                                                            src, UInt32(as_trim)
                                                        )
                                                        if _pos_in_range(apos, range_filter):
                                                            hints.append(
                                                                LspInlayHint(
                                                                    apos,
                                                                    String(pn, ": "),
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
    bs: Span[UInt8, _], tok_start: Int, tok_end: Int, line_start: Int, line_end: Int
) -> Bool:
    """Classify identifier token occurrence as WRITE vs READ."""
    # Check declaration keyword immediately preceding token (`var`, `def`, `fn`, `struct`, etc.).
    var p = tok_start
    while p > line_start and (bs[p - 1] == UInt8(ord(" ")) or bs[p - 1] == UInt8(ord("\t"))):
        p -= 1
    var kw_e = p
    while p > line_start and _is_ident_char(bs[p - 1]):
        p -= 1
    if kw_e > p:
        var prev_len = kw_e - p
        if (
            (prev_len == 3 and bs[p] == UInt8(ord("v")) and bs[p + 1] == UInt8(ord("a")) and bs[p + 2] == UInt8(ord("r")))
            or (prev_len == 3 and bs[p] == UInt8(ord("d")) and bs[p + 1] == UInt8(ord("e")) and bs[p + 2] == UInt8(ord("f")))
            or (prev_len == 2 and bs[p] == UInt8(ord("f")) and bs[p + 1] == UInt8(ord("n")))
            or (prev_len == 3 and bs[p] == UInt8(ord("f")) and bs[p + 1] == UInt8(ord("o")) and bs[p + 2] == UInt8(ord("r")))
            or (prev_len == 2 and bs[p] == UInt8(ord("a")) and bs[p + 1] == UInt8(ord("s")))
            or (prev_len == 5 and bs[p] == UInt8(ord("a")) and bs[p + 1] == UInt8(ord("l")) and bs[p + 2] == UInt8(ord("i")) and bs[p + 3] == UInt8(ord("a")) and bs[p + 4] == UInt8(ord("s")))
            or (prev_len == 6 and bs[p] == UInt8(ord("s")) and bs[p + 1] == UInt8(ord("t")) and bs[p + 2] == UInt8(ord("r")) and bs[p + 3] == UInt8(ord("u")) and bs[p + 4] == UInt8(ord("c")) and bs[p + 5] == UInt8(ord("t")))
            or (prev_len == 5 and bs[p] == UInt8(ord("t")) and bs[p + 1] == UInt8(ord("r")) and bs[p + 2] == UInt8(ord("a")) and bs[p + 3] == UInt8(ord("i")) and bs[p + 4] == UInt8(ord("t")))
            or (prev_len == 4 and bs[p] == UInt8(ord("e")) and bs[p + 1] == UInt8(ord("n")) and bs[p + 2] == UInt8(ord("u")) and bs[p + 3] == UInt8(ord("m")))
            or (prev_len == 5 and bs[p] == UInt8(ord("u")) and bs[p + 1] == UInt8(ord("n")) and bs[p + 2] == UInt8(ord("i")) and bs[p + 3] == UInt8(ord("o")) and bs[p + 4] == UInt8(ord("n")))
            or (prev_len == 8 and bs[p] == UInt8(ord("c")) and bs[p + 1] == UInt8(ord("o")) and bs[p + 2] == UInt8(ord("m")) and bs[p + 3] == UInt8(ord("p")) and bs[p + 4] == UInt8(ord("t")) and bs[p + 5] == UInt8(ord("i")) and bs[p + 6] == UInt8(ord("m")) and bs[p + 7] == UInt8(ord("e")))
        ):
            return True

    # Check assignment operator immediately after token (`=`, `+=`, `-=`, etc., NOT `==`).
    var q = tok_end
    while q < line_end and (bs[q] == UInt8(ord(" ")) or bs[q] == UInt8(ord("\t"))):
        q += 1
    if q < line_end:
        var c = bs[q]
        if c == UInt8(ord("=")):
            var is_eq_eq = q + 1 < line_end and bs[q + 1] == UInt8(ord("="))
            if not is_eq_eq:
                return True
        if (
            (c == UInt8(ord("+")) or c == UInt8(ord("-")) or c == UInt8(ord("*")) or c == UInt8(ord("/")) or c == UInt8(ord("%")) or c == UInt8(ord("&")) or c == UInt8(ord("|")) or c == UInt8(ord("^")))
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
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            i = _skip_string_literal(bs, i, n)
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
                    var is_member = s > 0 and bs[s - 1] == UInt8(ord("."))
                    if member_only and not is_member:
                        continue
                    if exclude_member_access and is_member:
                        continue
                    var le = i
                    while le < n and bs[le] != UInt8(ord("\n")):
                        le += 1
                    var kind = (
                        LSP_HIGHLIGHT_WRITE
                        if _is_write_occurrence(bs, s, i, ls, le)
                        else LSP_HIGHLIGHT_READ
                    )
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
        if it.parent_idx < 0 and it.kind != ItemKind.IMPORT and interner.resolve(it.name) == name:
            return True
    return False


def compute_document_highlight(
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
) -> List[LspDocumentHighlight]:
    """Compute LSP `DocumentHighlight[]` (read/write occurrences) within current file."""
    var out = List[LspDocumentHighlight]()
    var byte_off = Int(line_index.byte_offset_from_utf16(src, pos))
    var info = _extract_ident_span_at_byte(src, byte_off)
    var name = info[0]
    var qual = info[3]
    if name.byte_length() == 0 or _is_mojo_keyword(name):
        return out^

    var binfo = extract_enclosing_block_slice(src, byte_off)
    var is_member = qual.byte_length() > 0
    var is_local = (
        not is_member
        and binfo[2].byte_length() > 0
        and _is_fn_local_symbol(src, binfo[0], binfo[1], name)
    )
    var s_start = binfo[0] if is_local else 0
    var s_end = binfo[1] if is_local else src.byte_length()
    var occs = _find_token_occurrences_in_slice(
        src, line_index, s_start, s_end, name, is_member, is_local
    )
    for i in range(len(occs)):
        out.append(LspDocumentHighlight(occs[i][0], occs[i][1]))
    # If member field `self.x`, also highlight `var x:` field declaration on enclosing struct!
    if is_member:
        for i in range(len(item_tree.items)):
            ref it = item_tree.items[i]
            if it.parent_idx >= 0 and interner.resolve(it.name) == name:
                var dr = _item_name_range(tree, item_tree, interner, src, line_index, i)
                var dup = False
                for oi in range(len(out)):
                    if out[oi].range == dr:
                        dup = True
                        break
                if not dup:
                    out.append(LspDocumentHighlight(dr, LSP_HIGHLIGHT_WRITE))
    return out^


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
    """Workspace-wide references using mention-index candidate narrowing + per-file resolution."""
    var results = List[LspLocation]()
    var byte_off = Int(line_index.byte_offset_from_utf16(cur_src, pos))
    var info = _extract_ident_span_at_byte(cur_src, byte_off)
    var name = info[0]
    var qual = info[3]
    if name.byte_length() == 0 or _is_mojo_keyword(name):
        return results^

    var cur_tree = parse_source(cur_src, PARSE_FULL)
    var cur_int = StringInterner()
    var cur_itree = extract_item_tree_from_tree(FileId(UInt32(0)), cur_tree, cur_int)
    var binfo = extract_enclosing_block_slice(cur_src, byte_off)

    var is_member = qual.byte_length() > 0
    var is_local = (
        not is_member
        and binfo[2].byte_length() > 0
        and _is_fn_local_symbol(cur_src, binfo[0], binfo[1], name)
        and not _is_top_level_decl_name(cur_itree, cur_int, name)
    )

    # Local variable/parameter -> strictly scoped to enclosing function!
    if is_local:
        var occs = _find_token_occurrences_in_slice(
            cur_src, line_index, binfo[0], binfo[1], name, False, True
        )
        var decl_range: Optional[LspRange] = None
        var locals_list = scan_block_locals(cur_src, binfo[0], binfo[1], binfo[3])
        for li in range(len(locals_list)):
            if locals_list[li].name == name:
                for oi in range(len(occs)):
                    if occs[oi][1] == LSP_HIGHLIGHT_WRITE:
                        decl_range = Optional(occs[oi][0])
                        break
                break
        for oi in range(len(occs)):
            if not include_declaration:
                if case .some(dr) = decl_range:
                    if occs[oi][0] == dr:
                        continue
            results.append(LspLocation(cur_uri, occs[oi][0]))
        return results^

    # Narrow candidate files via mention index (supports `engine.indices` override).
    var allowed = Set[String]()
    if len(candidate_uris_override) > 0:
        for i in range(len(candidate_uris_override)):
            allowed.add(candidate_uris_override[i].copy())
    elif case .some(midx) = mentions:
        var cands = midx.candidate_uris(name)
        for i in range(len(cands)):
            allowed.add(cands[i].copy())
    else:
        # Build transient mention filter over `workspace_files`.
        var auto_idx = build_mention_index_snapshot(workspace_files)
        var cands = auto_idx.candidate_uris(name)
        for i in range(len(cands)):
            allowed.add(cands[i].copy())

    for fi in range(len(workspace_files)):
        ref wf = workspace_files[fi]
        if wf.uri not in allowed and wf.uri != cur_uri:
            continue
        var wli = FileLineIndex(wf.src)
        var wtree = parse_source(wf.src, PARSE_FULL)
        var wint = StringInterner()
        var witree = extract_item_tree_from_tree(FileId(UInt32(fi)), wtree, wint)

        var decl_ranges = List[LspRange]()
        for ii in range(len(witree.items)):
            ref it = witree.items[ii]
            if it.kind == ItemKind.IMPORT:
                continue
            if wint.resolve(it.name) == name:
                if is_member and it.parent_idx >= 0:
                    decl_ranges.append(
                        _item_name_range(wtree, witree, wint, wf.src, wli, ii)
                    )
                elif not is_member and it.parent_idx < 0:
                    decl_ranges.append(
                        _item_name_range(wtree, witree, wint, wf.src, wli, ii)
                    )

        var occs = _find_token_occurrences_in_slice(
            wf.src, wli, 0, wf.src.byte_length(), name, False, False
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
            var prev_is_dot = off > 0 and wf.src.as_bytes()[off - 1] == UInt8(ord("."))
            if is_member:
                if prev_is_dot:
                    results.append(LspLocation(wf.uri, rng))
            else:
                if prev_is_dot:
                    continue
                # Skip occurrences shadowed by a local parameter/var in another function.
                var ob = extract_enclosing_block_slice(wf.src, off)
                if ob[2].byte_length() > 0 and _is_fn_local_symbol(wf.src, ob[0], ob[1], name):
                    continue
                results.append(LspLocation(wf.uri, rng))
    return results^


# ---------------------------------------------------------------------------
# 4. `prepare_rename` & `rename` (with keyword, stdlib & collision guards)
# ---------------------------------------------------------------------------


def prepare_rename(
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage] = None,
) -> Optional[LspPrepareRenameResult]:
    """Validate cursor symbol is renameable and return its exact range + placeholder."""
    var byte_off = Int(line_index.byte_offset_from_utf16(src, pos))
    var info = _extract_ident_span_at_byte(src, byte_off)
    var name = info[0]
    if name.byte_length() == 0 or _is_mojo_keyword(name):
        return None
    var in_local_or_ws = False
    for i in range(len(item_tree.items)):
        if item_tree.items[i].kind != ItemKind.IMPORT and interner.resolve(item_tree.items[i].name) == name:
            in_local_or_ws = True
            break
    var binfo = extract_enclosing_block_slice(src, byte_off)
    if not in_local_or_ws and binfo[2].byte_length() > 0:
        if _is_fn_local_symbol(src, binfo[0], binfo[1], name):
            in_local_or_ws = True
    if not in_local_or_ws:
        if case .some(img) = base_image:
            if len(img.lookup_decls_by_name_global(name)) > 0:
                return None
    var rng = line_index.utf16_range(src, UInt32(info[1]), UInt32(info[2]))
    return Optional(LspPrepareRenameResult(rng, name^))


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
    if not _is_valid_identifier(new_name):
        return (None, String("invalid identifier name: '", new_name, "'"))
    if _is_mojo_keyword(new_name):
        return (None, String("cannot rename symbol to Mojo keyword '", new_name, "'"))

    var cur_tree = parse_source(cur_src, PARSE_FULL)
    var cur_int = StringInterner()
    var cur_itree = extract_item_tree_from_tree(FileId(UInt32(0)), cur_tree, cur_int)
    var prep = prepare_rename(
        cur_src, line_index, pos, cur_tree, cur_itree, cur_int, base_image
    )
    if not prep:
        return (None, String("symbol at cursor cannot be renamed"))

    var old_name = prep.value().placeholder
    if old_name == new_name:
        return (Optional(LspWorkspaceEdit()), String(""))

    # Collision guards against same-scope bindings.
    var byte_off = Int(line_index.byte_offset_from_utf16(cur_src, pos))
    var info = _extract_ident_span_at_byte(cur_src, byte_off)
    var is_member = info[3].byte_length() > 0
    var binfo = extract_enclosing_block_slice(cur_src, byte_off)
    var is_local = (
        not is_member
        and binfo[2].byte_length() > 0
        and _is_fn_local_symbol(cur_src, binfo[0], binfo[1], old_name)
        and not _is_top_level_decl_name(cur_itree, cur_int, old_name)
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
        for i in range(len(cur_itree.items)):
            ref it = cur_itree.items[i]
            if it.parent_idx >= 0 and cur_int.resolve(it.name) == new_name:
                return (
                    None,
                    String(
                        "name '",
                        new_name,
                        "' collides with an existing member declaration",
                    ),
                )
    else:
        for fi in range(len(workspace_files)):
            var wt = parse_source(workspace_files[fi].src, PARSE_FULL)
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

    var locs = compute_workspace_references(
        cur_uri, cur_src, line_index, pos, workspace_files, True, mentions
    )
    if len(locs) == 0:
        return (None, String("no renameable occurrences found"))

    var edit = LspWorkspaceEdit()
    for i in range(len(locs)):
        edit.add_edit(locs[i].file_path, LspTextEdit(locs[i].range, new_name))
    return (Optional(edit^), String(""))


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
        var wtree = parse_source(wf.src, PARSE_FULL)
        var wint = StringInterner()
        var witree = extract_item_tree_from_tree(FileId(UInt32(fi)), wtree, wint)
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
            var sres = build_decl_signature_from_base_image(img, DeclId(target_idx))
            var sig_txt = (
                print_decl_signature(sres.value.value())
                if sres.is_known()
                else dname
            )
            var vuri = make_mojoc_virtual_uri(mod_q, dname)
            var stub = String("# Synthesized stub for ", mod_q, ".", dname, "\n", sig_txt, "\n")
            return Optional(
                LspDefinitionTarget(
                    None, Optional(vuri^), Optional(stub^), True, DeclId(target_idx)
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
    """Resolve `textDocument/typeDefinition` for variable, parameter, field, or call."""
    var byte_off = Int(line_index.byte_offset_from_utf16(cur_src, pos))
    var info = _extract_ident_span_at_byte(cur_src, byte_off)
    var name = info[0]
    var qual = info[3]
    if name.byte_length() == 0:
        return None

    var binfo = extract_enclosing_block_slice(cur_src, byte_off)
    var locals_list = scan_block_locals(cur_src, binfo[0], binfo[1], binfo[3], extra_locals)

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


def compute_implementation(
    cur_src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    workspace_files: List[WorkspaceFileDoc],
    base_image: Optional[FrozenBaseImage] = None,
) -> List[LspDefinitionTarget]:
    """Find trait conformances, struct `__extension` blocks, and method overrides."""
    var out = List[LspDefinitionTarget]()
    var byte_off = Int(line_index.byte_offset_from_utf16(cur_src, pos))
    var info = _extract_ident_span_at_byte(cur_src, byte_off)
    var name = info[0]
    if name.byte_length() == 0:
        return out^

    # Classify target across workspace files.
    var is_trait = False
    var is_method = False
    for fi in range(len(workspace_files)):
        var wt = parse_source(workspace_files[fi].src, PARSE_FULL)
        var wi = StringInterner()
        var wit = extract_item_tree_from_tree(FileId(UInt32(fi)), wt, wi)
        for ii in range(len(wit.items)):
            ref it = wit.items[ii]
            if wi.resolve(it.name) == name:
                if it.kind == ItemKind.TRAIT:
                    is_trait = True
                elif it.kind == ItemKind.FUNC and it.parent_idx >= 0:
                    is_method = True

    if not is_trait and base_image:
        var img = base_image.value()
        var bmatches = img.lookup_decls_by_name_global(name)
        for mi in range(len(bmatches)):
            if case .some(rec) = img.decl_record(bmatches[mi].raw):
                if rec.kind == CoreDeclKind.TRAIT.code:
                    is_trait = True
                    break

    for fi in range(len(workspace_files)):
        ref wf = workspace_files[fi]
        var wtree = parse_source(wf.src, PARSE_FULL)
        var wint = StringInterner()
        var witree = extract_item_tree_from_tree(FileId(UInt32(fi)), wtree, wint)
        var wli = FileLineIndex(wf.src)
        for ii in range(len(witree.items)):
            ref it = witree.items[ii]
            var iname = wint.resolve(it.name)
            if is_trait:
                if (
                    it.kind == ItemKind.STRUCT
                    or it.kind == ItemKind.ENUM
                    or it.kind == ItemKind.UNION
                ):
                    var traits = _extract_declared_traits_list(
                        wtree.arena[], it.node_handle
                    )
                    for ti in range(len(traits)):
                        if traits[ti] == name:
                            var rng = _item_name_range(
                                wtree, witree, wint, wf.src, wli, ii
                            )
                            out.append(
                                LspDefinitionTarget(
                                    Optional(LspLocation(wf.uri, rng)),
                                    None,
                                    None,
                                    False,
                                    DeclId(UInt32(ii)),
                                )
                            )
                            break
            elif is_method:
                if it.kind == ItemKind.FUNC and it.parent_idx >= 0 and iname == name:
                    var rng = _item_name_range(wtree, witree, wint, wf.src, wli, ii)
                    out.append(
                        LspDefinitionTarget(
                            Optional(LspLocation(wf.uri, rng)),
                            None,
                            None,
                            False,
                            DeclId(UInt32(ii)),
                        )
                    )
            else:
                if it.kind == ItemKind.EXTENSION and _strip_generic_args(iname) == name:
                    var rng = _item_name_range(wtree, witree, wint, wf.src, wli, ii)
                    out.append(
                        LspDefinitionTarget(
                            Optional(LspLocation(wf.uri, rng)),
                            None,
                            None,
                            False,
                            DeclId(UInt32(ii)),
                        )
                    )

    # Also consult `FrozenBaseImage` conformance index for trait implementors (capped at 64).
    if is_trait:
        if case .some(img) = base_image:
            var tmatches = img.lookup_decls_by_name_global(name)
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
                            if case .some(mrec) = img.module_record(srec.module_id):
                                mq = String(img.get_str(mrec.qualified_name_sym))
                            var vuri = make_mojoc_virtual_uri(mq, sname)
                            var stub = String(
                                "# ", sname, " conforms to ", name, "\n"
                            )
                            out.append(
                                LspDefinitionTarget(
                                    None,
                                    Optional(vuri^),
                                    Optional(stub^),
                                    True,
                                    DeclId(ent.subject_decl),
                                )
                            )
                            added += 1
    return out^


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
            var part = _trim_ws(String(text[byte = start : i]))
            if part.byte_length() > 0:
                out.append(part^)
            start = i + 1
    var tail = _trim_ws(String(text[byte = start : n]))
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
        elif db == 0 and dp == 0 and (
            c == UInt8(ord("="))
            or c == UInt8(ord(","))
            or c == UInt8(ord(")"))
            or c == UInt8(ord("]"))
            or c == UInt8(ord(":"))
            or c == UInt8(ord("#"))
            or c == UInt8(ord("\n"))
        ):
            break
        end += 1
    return _trim_ws(String(s[byte = 0 : end]))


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
            "read ", "mut ", "var ", "out ",
            "deinit ", "ref ", "owned ", "borrowed ", "inout ",
        ]
        for ski in range(len(strip_kws)):
            var sk = String(strip_kws[ski])
            if ptok.startswith(sk):
                ptok = _trim_ws(String(ptok[byte = sk.byte_length() :]))
                break
        if ptok.startswith("**"):
            var r2 = String(ptok[byte = 2 :])
            ptok = r2^
        elif ptok.startswith("*"):
            var r1 = String(ptok[byte = 1 :])
            ptok = r1^
        var pbs = ptok.as_bytes()
        var nm_end = 0
        while nm_end < len(pbs) and _is_ident_char(pbs[nm_end]):
            nm_end += 1
        if nm_end == 0:
            continue
        var pname = String(ptok[byte = 0 : nm_end])
        var col = _find_top_level_colon(ptok)
        if col >= nm_end:
            var ptype = _parse_balanced_type_expr(
                String(ptok[byte = col + 1 :])
            )
            if ptype.byte_length() > 0:
                out.append(
                    CompletionLocalBinding(pname, ptype, is_param=True)
                )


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
    """Scan enclosing function `[...]` comptime params, `(...)` params, and `var` bindings preserving balanced `[...]` type args."""
    var out = List[CompletionLocalBinding]()
    var bs = src.as_bytes()
    var end = match_line_start if match_line_start <= len(bs) else len(bs)
    var pos = block_start if block_start >= 0 else 0
    while pos < end:
        var nl = pos
        while nl < end and bs[nl] != UInt8(ord("\n")):
            nl += 1
        var trimmed = _trim_ws(String(src[byte = pos : nl]))
        if (
            trimmed.startswith("def ")
            or trimmed.startswith("fn ")
            or trimmed.startswith("async def ")
            or trimmed.startswith("async fn ")
        ):
            var scan = pos
            while scan < end and bs[scan] != UInt8(ord("(")) and bs[scan] != UInt8(ord("[")) and bs[scan] != UInt8(ord(":")):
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
                    while scan < end and bs[scan] != UInt8(ord("(")) and bs[scan] != UInt8(ord(":")):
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
            var rest = _trim_ws(String(trimmed[byte = 4 :]))
            var rbs = rest.as_bytes()
            var ne = 0
            while ne < len(rbs) and _is_ident_char(rbs[ne]):
                ne += 1
            if ne > 0:
                var vname = String(rest[byte = 0 : ne])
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
                            var ctor_ty = _trim_ws(String(rhs[byte = 0 : h_end]))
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
    var rp = _find_matching_delim(
        bs, lp, n, UInt8(ord("(")), UInt8(ord(")"))
    )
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
    """Build a `PatternSpace` for `type_str`; returns `(space, is_finite_known)`."""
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
                return (_trim_ws(String(s[byte = 0 : i])), True)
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
    """Parse every `match` / `comptime match` statement (including incomplete empty headers)."""
    var out = List[_ParsedMatchStmt]()
    var bs = src.as_bytes()
    var n = len(bs)
    var pos = 0
    var line_no: UInt32 = 0
    while pos < n:
        var nl = pos
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        var line = String(src[byte = pos : nl])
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
                var sline = String(src[byte = scan : snl])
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
                            cur_case_body_indent
                            if cur_case_body_indent >= 0
                            else (cur_case_indent + 4)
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
                    var after_case = String(strim[byte = 5 :])
                    var col = _find_top_level_colon(after_case)
                    var pat_part = (
                        String(after_case[byte = 0 : col])
                        if col >= 0
                        else after_case.copy()
                    )
                    var tail_part = (
                        _trim_ws(String(after_case[byte = col + 1 :]))
                        if col >= 0
                        else String("")
                    )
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
                    cur_case_body_indent
                    if cur_case_body_indent >= 0
                    else (cur_case_indent + 4)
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
            while last_content_end > Int(hdr_start) and bs[last_content_end - 1] == UInt8(ord("\r")):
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
    """Emit upstream-compatible empty/non-exhaustive `match` diagnostics via `mo_v4.lifetimes`."""
    var out = List[LspDiagnostic]()
    var stmts = _scan_match_statements(src, line_index, tree, item_tree, interner)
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
    """Emit upstream `"Add missing cases"` (`kind: "refactor"`) via `mo_v4.lifetimes` when cursor is on a `match` header."""
    var stmts = _scan_match_statements(src, line_index, tree, item_tree, interner)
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
    var sub = String(src[byte = line_start : line_end])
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
    """Generate LSP quick-fix and refactor code actions matching upstream Mojo 1.3.0."""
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
            if line_no >= req_range.start.line and line_no <= req_range.end.line:
                var trimmed = _trim_ws(String(src[byte = pos : nl]))
                # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:2294 / ParserExprs.cpp:1427
                if trimmed.startswith("fn "):
                    _replace_word_on_line(
                        uri, src, line_index, pos, nl, String("fn"), String("def"),
                        String("Replace deprecated 'fn' with 'def'"), True, actions,
                    )
                # Mojo 1.3.0: `alias` -> `comptime`
                if trimmed.startswith("alias "):
                    _replace_word_on_line(
                        uri, src, line_index, pos, nl, String("alias"), String("comptime"),
                        String("Replace 'alias' with 'comptime'"), True, actions,
                    )
                # upstream: Mojo/lib/MojoParser/Signatures.cpp:295,301,1597
                if "borrowed " in trimmed:
                    _replace_word_on_line(
                        uri, src, line_index, pos, nl, String("borrowed"), String("read"),
                        String("Replace deprecated 'borrowed' with 'read'"), True, actions,
                    )
                if "owned " in trimmed:
                    _replace_word_on_line(
                        uri, src, line_index, pos, nl, String("owned"), String("var"),
                        String("Replace deprecated 'owned' with 'var'"), True, actions,
                    )
                if "inout " in trimmed:
                    _replace_word_on_line(
                        uri, src, line_index, pos, nl, String("inout"), String("mut"),
                        String("Replace deprecated 'inout' with 'mut'"), True, actions,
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
            var s_off = Int(line_index.byte_offset_from_utf16(src, d.range.start))
            var e_off = Int(line_index.byte_offset_from_utf16(src, d.range.end))
            if e_off < s_off:
                e_off = s_off
            if e_off > n:
                e_off = n
            var span_txt = String(src[byte = s_off : e_off])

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
                            LspTextEdit(LspRange(d.range.start, d.range.start), String("var ")),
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
                if target_txt.byte_length() > 0 and not target_txt.startswith("_"):
                    var edit = LspWorkspaceEdit()
                    edit.add_edit(
                        uri,
                        LspTextEdit(LspRange(d.range.start, d.range.start), String("_")),
                    )
                    var dlist = List[LspDiagnostic]()
                    dlist.append(d.copy())
                    actions.append(
                        LspCodeAction(
                            title=String("Prefix unused '", target_txt, "' with '_'"),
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
                        LspTextEdit(LspRange(d.range.start, d.range.start), String("_ = ")),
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
            if "implicitly copied" in msg or "cannot be copied" in msg or "transfer" in msg:
                var c_edit = LspWorkspaceEdit()
                c_edit.add_edit(
                    uri, LspTextEdit(LspRange(d.range.end, d.range.end), String(".copy()"))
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
                    uri, LspTextEdit(LspRange(d.range.end, d.range.end), String("^"))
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
                    LspTextEdit(LspRange(d.range.start, d.range.start), String("comptime(")),
                )
                comp_edit.add_edit(
                    uri,
                    LspTextEdit(LspRange(d.range.end, d.range.end), String(")")),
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
