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
"""

from std.collections import Dict, List, Optional
from std.sys import stderr

from mo_v4.base import (
    DeclId,
    FNV1A_64_OFFSET_BASIS,
    FileId,
    FileLineIndex,
    INVALID_RAW_ID,
    LspPosition,
    LspRange,
    Severity,
    StringInterner,
    fnv1a_64_extend,
    fnv1a_64_str,
    fnv1a_64_u32,
    fnv1a_64_u64,
)
from mo_v4.core_ir import CoreDeclKind, FlatDeclRecord
from mo_v4.lsp.protocol import (
    DocumentSymbolTree,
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
    return String(s[byte = lo : hi])


def _extract_ident_at_byte(
    src: String, byte_off: Int
) -> Tuple[String, Int, Int, String]:
    """Return `(ident, start_byte, end_byte, qualifier_before_dot)` at `byte_off`."""
    var bs = src.as_bytes()
    var n = len(bs)
    if n == 0:
        return (String(""), 0, 0, String(""))
    var pos = byte_off
    if pos < 0:
        pos = 0
    if pos >= n:
        pos = n - 1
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

    var qualifier = String("")
    if lo >= 2 and bs[lo - 1] == UInt8(ord(".")):
        var qhi = lo - 1
        var qlo = qhi
        while qlo > 0 and _is_ident_char(bs[qlo - 1]):
            qlo -= 1
        if qlo < qhi:
            qualifier = String(src[byte = qlo : qhi])

    return (String(src[byte = lo : hi]), lo, hi, qualifier^)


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
    """Split `std.builtin.int` -> `("std", "builtin/int")` for `mojoc://` URIs."""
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
    var archive = String(mod_qname[byte = 0 : dot])
    var rest = _replace_dots_with_slashes(String(mod_qname[byte = dot + 1 : n]))
    return (archive^, rest^)


def make_mojoc_virtual_uri(module_qname: String, decl_name: String) -> String:
    """Build canonical RFC 3986 `mojoc://<archive>/<mount_path>/<decl_name>.mojo` URI."""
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


def _base_decl_module_qname(img: FrozenBaseImage, rec: FlatDeclRecord) -> String:
    if case .some(mrec) = img.module_record(rec.module_id):
        var mn = String(img.get_str(mrec.qualified_name_sym))
        if mn.byte_length() > 0:
            return mn^
    return String("std")


def _print_base_decl_signature(
    img: FrozenBaseImage, decl_idx: UInt32
) -> Tuple[String, String, String]:
    """Return `(decl_name, signature_text, module_qname)` via `mo_v4.sig.DeclSignaturePrinter`."""
    var decl_name = String("")
    var mod_qname = String("std")
    if case .some(rec) = img.decl_record(decl_idx):
        decl_name = String(img.get_str(rec.name_sym))
        mod_qname = _base_decl_module_qname(img, rec)
    var sres = build_decl_signature_from_base_image(img, DeclId(decl_idx))
    if sres.is_known():
        var rendered = print_decl_signature(sres.value.value())
        if rendered.byte_length() > 0:
            return (decl_name^, rendered^, mod_qname^)
    return (decl_name^, decl_name, mod_qname^)


def _print_cst_item_signature(
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    item_idx: Int,
) -> String:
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
        var rendered = print_decl_signature(sres.value.value())
        if rendered.byte_length() > 0:
            return rendered^
    return _node_header_summary(tree.arena[], it.node_handle)


def _item_selection_range(
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    item_idx: Int,
) -> Tuple[LspRange, LspRange]:
    """Return `(full_decl_range, name_selection_range)` for `item_tree.items[item_idx]`."""
    ref it = item_tree.items[item_idx]
    var name = interner.resolve(it.name)
    var start_byte: UInt32 = 0
    if case .some(off) = _find_node_byte_offset(
        tree.arena[], tree.root, it.node_handle, UInt32(0)
    ):
        start_byte = off
    var end_byte = start_byte + tree.arena[].child_text_len(it.node_handle)
    var full_r = line_index.utf16_range(src, start_byte, end_byte)
    var sel_start = start_byte + it.anchor_rel_offset
    var sel_end = sel_start + UInt32(name.byte_length())
    if sel_end > end_byte:
        sel_end = end_byte
    var sel_r = line_index.utf16_range(src, sel_start, sel_end)
    return (full_r, sel_r)


# ---------------------------------------------------------------------------
# `documentSymbol` (`DocumentSymbolTree` from `ItemTree` + CST)
# ---------------------------------------------------------------------------


def _add_doc_symbol_recursive(
    tree: GreenTree,
    item_tree: ItemTree,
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
    var spans = _item_selection_range(
        tree, item_tree, interner, src, line_index, item_idx
    )
    var sym_idx = out.add_symbol(
        name, kind, spans[0], spans[1], detail, False, parent_sym_idx
    )
    var kids = item_tree.children_of(item_idx)
    for k in range(len(kids)):
        _add_doc_symbol_recursive(
            tree, item_tree, interner, src, line_index, kids[k], sym_idx, out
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
    var tops = item_tree.top_level_indices()
    for i in range(len(tops)):
        _add_doc_symbol_recursive(
            tree, item_tree, interner, src, line_index, tops[i], -1, out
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
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if it.kind == ItemKind.IMPORT:
            continue
        var name = interner.resolve(it.name)
        if name.byte_length() == 0:
            continue
        var spans = _item_selection_range(
            tree, item_tree, interner, src, line_index, i
        )
        var container = String("")
        if it.parent_idx >= 0:
            container = interner.resolve(item_tree.items[Int(it.parent_idx)].name)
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
    """Case-insensitive substring match across indexed workspace files and `FrozenBaseImage`."""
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
            var eline = line_index.utf16_pos(
                src, start_byte + td.text_len
            ).line
            if eline > sline:
                out.append(
                    LspFoldingRange(sline, eline, None, None, String("region"))
                )
        return

    var nd = arena.node_data(node)
    var nk = SyntaxKind(nd.kind)
    var cs = Int(nd.children_start)
    var cl = Int(nd.children_len)

    if nk != SyntaxKind.MODULE and nk != SyntaxKind.BLOCK:
        var hdr_line: Optional[UInt32] = None
        var child_off = start_byte
        for i in range(cl):
            var ch = arena.children[cs + i]
            var ck = arena.child_kind(ch)
            if ck == SyntaxKind.HEADER and not hdr_line:
                hdr_line = Optional(line_index.utf16_pos(src, child_off).line)
            elif ck == SyntaxKind.BLOCK:
                var sline = (
                    hdr_line.value()
                    if hdr_line
                    else line_index.utf16_pos(src, start_byte).line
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
        var ch = arena.children[cs + i]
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
    """Compute LSP `FoldingRange[]` for blocks, multiline strings, comments, and imports."""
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
    var cs = Int(nd.children_start)
    var cl = Int(nd.children_len)
    var off = start_byte
    for i in range(cl):
        var ch = arena.children[cs + i]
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
    """Compute nested ancestor CST `LspRange` chains (innermost -> outermost) per cursor."""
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
        var length = (
            e_pos.col - s_pos.col if e_pos.col > s_pos.col else UInt32(0)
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
            out.append(_RawSemToken(UInt32(line), sc, ec - sc, tok_type, tok_mods))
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
            elif prev_sig_kind == SyntaxKind.KW_DEF or prev_sig_kind == SyntaxKind.KW_FN:
                tok_type = Optional(
                    SEM_TOK_METHOD if in_type_decl else SEM_TOK_FUNCTION
                )
                tok_mods = SEM_MOD_DECLARATION | SEM_MOD_DEFINITION
                if is_async_decl:
                    tok_mods |= SEM_MOD_ASYNC
            elif prev_sig_kind == SyntaxKind.KW_STRUCT or prev_sig_kind == SyntaxKind.KW_CLASS:
                tok_type = Optional(SEM_TOK_STRUCT)
                tok_mods = SEM_MOD_DECLARATION | SEM_MOD_DEFINITION
            elif prev_sig_kind == SyntaxKind.KW_ENUM:
                tok_type = Optional(SEM_TOK_ENUM)
                tok_mods = SEM_MOD_DECLARATION | SEM_MOD_DEFINITION
            elif prev_sig_kind == SyntaxKind.KW_TRAIT or prev_sig_kind == SyntaxKind.KW_ALIAS:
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
            elif prev_sig_kind == SyntaxKind.KW_IMPORT or prev_sig_kind == SyntaxKind.KW_FROM:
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
    var cs = Int(nd.children_start)
    var cl = Int(nd.children_len)
    var next_in_type = in_type_decl or nk.is_type_decl_node()
    var next_in_dec = in_decorator or nk == SyntaxKind.DECORATOR
    var next_in_param = in_param_list or nk == SyntaxKind.PARAM_LIST
    var off = start_byte
    var last_sig = SyntaxKind.TOK_EOF
    var saw_async = is_async_decl
    for i in range(cl):
        var ch = arena.children[cs + i]
        var ck = arena.child_kind(ch)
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
        )
        if not ck.is_trivia():
            if ck == SyntaxKind.KW_ASYNC:
                saw_async = True
            last_sig = ck
        off += arena.child_text_len(ch)


def _encode_raw_semantic_tokens(raw: List[_RawSemToken]) -> List[UInt32]:
    var data = List[UInt32](capacity=len(raw) * 5)
    var prev_line: UInt32 = 0
    var prev_char: UInt32 = 0
    for i in range(len(raw)):
        ref t = raw[i]
        var dline = t.line - prev_line if t.line >= prev_line else UInt32(0)
        var dchar = (
            t.start_char - prev_char
            if dline == 0 and t.start_char >= prev_char
            else t.start_char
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
    if case .some(r) = filter_range:
        var filtered = List[_RawSemToken]()
        for i in range(len(raw)):
            ref t = raw[i]
            if _token_intersects_range(t.line, t.start_char, t.length, r):
                filtered.append(t.copy())
        return _encode_raw_semantic_tokens(filtered)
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
        "[mo-lsp-v4] level=warn method=syntax_features.",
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
        while len(self._uri_order) >= self._max_uris and len(self._uri_order) > 0:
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
        var data = _compute_semantic_data(tree, src, line_index, Optional(range))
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
        out.append(LspDiagnostic(file_path, r, Severity.ERROR, sd.code, sd.message))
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
    """Build `LspDiagnosticsResult` with deterministic content-hashed `resultId`."""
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


def _resolve_symbol_for_cursor(
    mut rctx: ResolverContext,
    module_name: String,
    name: String,
    qualifier: String,
) -> Optional[ResolvedSymbol]:
    var scope_res = module_scope(rctx, module_name)
    if not scope_res.is_known():
        scope_res = module_scope(rctx, String(PRELUDE_MODULE_NAME))
    if not scope_res.is_known():
        return None
    var scope = scope_res.value.value().copy()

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
                        return Optional(msyms[0].copy())

    var res = resolve_path(rctx, scope, name)
    if res.is_known():
        var syms = res.value.value().copy()
        if len(syms) > 0:
            return Optional(syms[0].copy())
    return None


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
    var byte_off = Int(line_index.byte_offset_from_utf16(src, pos))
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
            var sig = _print_cst_item_signature(tree, item_tree, interner, i)
            var md = String("```mojo\n", sig, "\n```\nDeclared in `", uri, "`")
            return Optional(
                LspHover(
                    sig, None, None, md^, Optional(tok_range), DeclId(UInt32(i))
                )
            )

    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(name)
        if len(matches) > 0:
            var info = _print_base_decl_signature(img, matches[0].raw)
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
            return Optional(
                LspHover(
                    info[1], None, None, md^, Optional(tok_range), matches[0]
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
) -> Optional[LspHover]:
    """L1 hover resolving via `mo_v4.resolve` and printing via `mo_v4.sig.DeclSignaturePrinter`."""
    var local = compute_hover_local(
        uri, tree, item_tree, interner, src, line_index, pos, None
    )
    if local:
        return local^

    var byte_off = Int(line_index.byte_offset_from_utf16(src, pos))
    var ident_info = _extract_ident_at_byte(src, byte_off)
    var name = ident_info[0]
    if name.byte_length() == 0:
        return None
    var tok_range = line_index.utf16_range(
        src, UInt32(ident_info[1]), UInt32(ident_info[2])
    )
    var qualifier = ident_info[3]

    var mname = (
        module_name
        if module_name.byte_length() > 0
        else String(PRELUDE_MODULE_NAME)
    )
    if case .some(sym) = _resolve_symbol_for_cursor(rctx, mname, name, qualifier):
        if (
            sym.source_kind == SYMBOL_ORIGIN_BASE
            and sym.base_decl_idx != INVALID_RAW_ID
        ):
            if case .some(img) = base_image:
                var info = _print_base_decl_signature(img, sym.base_decl_idx)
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
                            False,
                        )
                        var sig_txt = (
                            print_decl_signature(sres.value.value())
                            if sres.is_known()
                            else _node_header_summary(
                                gt.arena[], item_copy.node_handle
                            )
                        )
                        if sig_txt.byte_length() == 0:
                            sig_txt = sym_text
                        var tpath = file_path
                        if case .some(vp) = rctx.state.vfs.path_for_file_id(
                            sym.file_id
                        ):
                            tpath = vp
                        var md = String(
                            "```mojo\n",
                            sig_txt,
                            "\n```\nDefined in `",
                            tpath,
                            "`",
                        )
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

    return compute_hover_local(
        uri, tree, item_tree, interner, src, line_index, pos, base_image
    )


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
    """L1 goto-definition over local `ItemTree` and optional `FrozenBaseImage`."""
    var byte_off = Int(line_index.byte_offset_from_utf16(src, pos))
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
) -> Optional[LspDefinitionTarget]:
    """L1 goto-definition via `mo_v4.resolve` returning `.mojo` span or `mojoc://` URI."""
    var local = compute_definition_local(
        uri, tree, item_tree, interner, src, line_index, pos, None
    )
    if local:
        return local^

    var byte_off = Int(line_index.byte_offset_from_utf16(src, pos))
    var ident_info = _extract_ident_at_byte(src, byte_off)
    var name = ident_info[0]
    if name.byte_length() == 0:
        return None
    var qualifier = ident_info[3]

    var mname = (
        module_name
        if module_name.byte_length() > 0
        else String(PRELUDE_MODULE_NAME)
    )
    if case .some(sym) = _resolve_symbol_for_cursor(rctx, mname, name, qualifier):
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
                        if case .some(gt) = gt_opt:
                            if case .some(ft) = src_opt:
                                var tsrc = ft.get().text()
                                var tli = FileLineIndex(tsrc)
                                var start_b: UInt32 = 0
                                if case .some(off) = _find_node_byte_offset(
                                    gt.arena[],
                                    gt.root,
                                    it_tree.items[idx].node_handle,
                                    UInt32(0),
                                ):
                                    start_b = off
                                var sel_s = (
                                    start_b
                                    + it_tree.items[idx].anchor_rel_offset
                                )
                                var sel_e = sel_s + UInt32(name.byte_length())
                                target_range = tli.utf16_range(
                                    tsrc, sel_s, sel_e
                                )
                return Optional(
                    LspDefinitionTarget(
                        Optional(LspLocation(tpath, target_range)),
                        None,
                        None,
                        False,
                        sym.decl_id,
                    )
                )

    return compute_definition_local(
        uri, tree, item_tree, interner, src, line_index, pos, base_image
    )

