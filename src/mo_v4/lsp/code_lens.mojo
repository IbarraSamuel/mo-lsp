"""LSP 3.17 Code Lens (`textDocument/codeLens`, `codeLens/resolve`) & Document Links (`textDocument/documentLink`).

- `compute_code_lenses`: sub-millisecond `ItemTree`-only pass (no body parse, no `rctx`, no disk walk).
- `resolve_code_lens`: lazy reference / implementation count resolution honoring `CancelToken` and version freshness.
- `compute_document_links`: CST `IMPORT_STMT` token span extraction + `resolve_relative_module_name`/`resolve_module_spec` (`file://` or `mojoc://`) plus bounded `http://`/`https://` URL scanner over `TOK_COMMENT` and string literals.

# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp
"""

from std.collections import Dict, ImmSpan, List, Optional
from std.os.path import basename
from std.sys import stderr

from mo_v4.base import (
    CancelToken,
    FileLineIndex,
    LspPosition,
    LspRange,
    StringInterner,
)
from mo_v4.lsp.hierarchy import compute_type_subtypes
from mo_v4.lsp.json import (
    LSP_JSON_LIMITS,
    json_attr,
    to_json,
    try_from_json,
)
from mo_v4.lsp.protocol import (
    LSP_SYM_INTERFACE,
    LspCodeLens,
    LspCommand,
    LspDocumentLink,
    LspSemanticSnapshot,
    LspTypeHierarchyItem,
    fs_path_to_uri,
    is_mojoc_uri,
    uri_to_fs_path,
)
from mo_v4.lsp.semantic_features import (
    MentionIndexSnapshot,
    WorkspaceFileDoc,
    compute_workspace_references_with_ctx,
)
from mo_v4.lsp.syntax_features import (
    compute_item_byte_offsets,
    make_mojoc_virtual_uri,
)
from mo_v4.lsp.workspace_config import CodeLensSettings
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.mojoc_base.mpkg import safe_normpath
from mo_v4.resolve import (
    ImportPath,
    ResolverContext,
    resolve_module_spec,
    resolve_relative_module_name,
)
from mo_v4.syntax import (
    GreenArena,
    GreenHandle,
    GreenTree,
    ItemKind,
    ItemTree,
    SyntaxKind,
)


comptime MAX_CODE_LENSES: Int = 512
comptime MAX_DOCUMENT_LINKS: Int = 256
comptime MAX_URL_SCAN_BYTES: Int = 1048576  # 1 MiB cap for URL scanning


def _log_codelens_warn(op: StaticString, detail: String):
    print(
        "[mo-lsp] level=warn method=code_lens.",
        op,
        " id=- detail=",
        detail,
        sep="",
        file=stderr,
        flush=True,
    )


def _cl_norm_uri_key(uri: String) -> String:
    if is_mojoc_uri(uri):
        return uri.copy()
    if case .some(p) = uri_to_fs_path(uri):
        return safe_normpath(p)
    if uri.byte_length() > 0 and uri.as_bytes()[0] == UInt8(ord("/")):
        return safe_normpath(uri)
    return uri.copy()


def _cl_same_uri(a: String, b: String) -> Bool:
    if a == b:
        return True
    return _cl_norm_uri_key(a) == _cl_norm_uri_key(b)


def _cl_strip_ext(name: String) -> String:
    if name.endswith(".mojo"):
        return String(name[byte = 0 : name.byte_length() - 5])
    if name.endswith(".🔥"):
        return String(name[byte = 0 : name.byte_length() - 5])
    return name.copy()


def _cl_module_name_for_path(
    path: String, include_roots: List[String]
) -> String:
    var norm_p = safe_normpath(_cl_norm_uri_key(path))
    var best_rel = String("")
    var best_root_len = -1
    for i in range(len(include_roots)):
        var r = safe_normpath(include_roots[i])
        if r.byte_length() == 0:
            continue
        var prefix = r.copy()
        if not prefix.endswith("/"):
            prefix.write("/")
        if norm_p.startswith(prefix) and r.byte_length() > best_root_len:
            best_root_len = r.byte_length()
            best_rel = String(norm_p[byte = prefix.byte_length() :])
    if best_rel.byte_length() == 0:
        return _cl_strip_ext(basename(norm_p))
    var bs = best_rel.as_bytes()
    var n = len(bs)
    var parts = List[String]()
    var s = 0
    while s <= n:
        var e = s
        while e < n and bs[e] != UInt8(ord("/")):
            e += 1
        if e > s:
            parts.append(String(best_rel[byte=s:e]))
        s = e + 1
    var pn = len(parts)
    if pn == 0:
        return _cl_strip_ext(basename(norm_p))
    var last = parts[pn - 1]
    if last == "__init__.mojo" or last == "__init__.🔥":
        pn -= 1
    else:
        parts[pn - 1] = _cl_strip_ext(last)
    var out = String("")
    for i in range(pn):
        if i > 0:
            out.write(".")
        out.write(parts[i])
    return out^


def _cl_is_package_uri(uri: String) -> Bool:
    var norm = _cl_norm_uri_key(uri)
    var base = basename(norm)
    return base == "__init__.mojo" or base == "__init__.🔥"


@fieldwise_init
struct _CodeLensData(Copyable, Movable):
    @__annotation(json_attr.default(Int64(-1)))
    var char: Int64
    @__annotation(json_attr.default(String("")))
    var kind: String
    @__annotation(json_attr.default(Int64(-1)))
    var line: Int64
    @__annotation(json_attr.default(String("")))
    var name: String
    @__annotation(json_attr.default(String("")))
    var uri: String
    var version: Optional[Int64]


def _cl_make_lens_data(
    kind: StaticString,
    uri: String,
    pos: LspPosition,
    name: String,
    version: Int64,
) -> String:
    return to_json(
        _CodeLensData(
            Int64(pos.col),
            String(kind),
            Int64(pos.line),
            name.copy(),
            uri.copy(),
            Optional(version),
        )
    )


def _cl_make_run_args(uri: String, fn_name: String) -> String:
    var args = List[String](capacity=2)
    args.append(uri.copy())
    args.append(fn_name.copy())
    return to_json(args)


def _cl_is_dunder(name: String) -> Bool:
    return (
        name.byte_length() >= 4
        and name.startswith("__")
        and name.endswith("__")
    )


# ---------------------------------------------------------------------------
# 1. Code Lens Public API
# ---------------------------------------------------------------------------


def compute_code_lenses(
    uri: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    src: String,
    line_index: FileLineIndex,
    cfg: CodeLensSettings,
    version: Int64 = Int64(0),
) -> List[LspCodeLens]:
    """Sub-millisecond `ItemTree`-only Code Lens pass (no body parse, no `rctx`, no disk walk).
    """
    var out = List[LspCodeLens]()
    if not cfg.enabled or is_mojoc_uri(uri):
        return out^

    var offsets = compute_item_byte_offsets(tree, item_tree)
    var src_len = UInt32(src.byte_length())
    for i in range(len(item_tree.items)):
        if len(out) >= MAX_CODE_LENSES:
            break
        ref it = item_tree.items[i]
        if (
            it.kind != ItemKind.TRAIT
            and it.kind != ItemKind.STRUCT
            and it.kind != ItemKind.ENUM
            and it.kind != ItemKind.UNION
            and it.kind != ItemKind.FUNC
        ):
            continue
        var name = interner.resolve(it.name)
        if name.byte_length() == 0:
            continue
        var sel_s = offsets[i] + it.anchor_rel_offset
        if sel_s > src_len:
            continue
        var sel_e = sel_s + UInt32(name.byte_length())
        if sel_e > src_len:
            sel_e = src_len
        var rng = line_index.utf16_range(src, sel_s, sel_e)

        if it.kind == ItemKind.TRAIT:
            if cfg.implementations:
                out.append(
                    LspCodeLens(
                        rng,
                        None,
                        _cl_make_lens_data(
                            "impls", uri, rng.start, name, version
                        ),
                    )
                )
        elif it.kind == ItemKind.FUNC:
            if it.parent_idx < 0 and name == "main":
                if cfg.run_main:
                    out.append(
                        LspCodeLens(
                            rng,
                            Optional(
                                LspCommand(
                                    String("Run"),
                                    String("mo-lsp.run"),
                                    _cl_make_run_args(uri, name),
                                )
                            ),
                        )
                    )
            elif it.parent_idx < 0 and name.startswith("test_"):
                if cfg.run_tests:
                    out.append(
                        LspCodeLens(
                            rng,
                            Optional(
                                LspCommand(
                                    String("Run Test"),
                                    String("mo-lsp.test"),
                                    _cl_make_run_args(uri, name),
                                )
                            ),
                        )
                    )
            elif cfg.references and not _cl_is_dunder(name):
                out.append(
                    LspCodeLens(
                        rng,
                        None,
                        _cl_make_lens_data(
                            "refs", uri, rng.start, name, version
                        ),
                    )
                )
        else:
            # STRUCT / ENUM / UNION
            if cfg.references and not _cl_is_dunder(name):
                out.append(
                    LspCodeLens(
                        rng,
                        None,
                        _cl_make_lens_data(
                            "refs", uri, rng.start, name, version
                        ),
                    )
                )
    return out^


def resolve_code_lens(
    lens: LspCodeLens,
    workspace_files: List[WorkspaceFileDoc],
    mentions: Optional[MentionIndexSnapshot],
    mut rctx: ResolverContext,
    include_roots: List[String],
    module_name: String = "",
    base_image: Optional[FrozenBaseImage] = None,
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
    current_version: Int64 = Int64(-1),
    cancel: CancelToken = CancelToken.none(),
) -> LspCodeLens:
    """Resolve an unresolved Code Lens (`refs` or `impls`) with `CancelToken` and stale-version guard.
    """
    if lens.command:
        return lens.copy()
    if cancel.is_cancelled() or lens.data_json.byte_length() == 0:
        return lens.copy()

    var res = try_from_json[_CodeLensData](
        lens.data_json, limits=LSP_JSON_LIMITS
    )
    if res.is_err():
        var err = res^.unsafe_take_error()
        _log_codelens_warn(
            "resolve",
            String("invalid codeLens data JSON: ", String(err)),
        )
        return lens.copy()
    var data = res^.unsafe_take_value()

    var kind = data.kind.copy()
    var uri = data.uri.copy()
    var name = data.name.copy()
    var line_i64 = data.line
    var char_i64 = data.char
    var data_ver = data.version.or_else(Int64(-1))
    if (
        uri.byte_length() == 0
        or line_i64 < Int64(0)
        or char_i64 < Int64(0)
        or line_i64 > Int64(0xFFFFFFFF)
        or char_i64 > Int64(0xFFFFFFFF)
    ):
        return lens.copy()
    if (
        current_version >= Int64(0)
        and data_ver >= Int64(0)
        and data_ver != current_version
    ):
        return lens.copy()

    var cur_idx = -1
    for i in range(len(workspace_files)):
        if _cl_same_uri(workspace_files[i].uri, uri):
            cur_idx = i
            break
    if cur_idx < 0:
        return lens.copy()

    ref cur_src = workspace_files[cur_idx].src
    var li = FileLineIndex(cur_src)
    var pos = LspPosition(UInt32(line_i64), UInt32(char_i64))
    var eff_mod = (
        module_name.copy() if module_name.byte_length()
        > 0 else _cl_module_name_for_path(uri, include_roots)
    )

    if kind == "refs":
        var refs = compute_workspace_references_with_ctx(
            uri,
            cur_src,
            li,
            pos,
            workspace_files,
            rctx,
            include_roots,
            eff_mod,
            include_declaration=False,
            mentions=mentions,
            sem_snapshot=sem_snapshot,
            cancel=cancel,
        )
        if cancel.is_cancelled():
            return lens.copy()
        var cnt = len(refs)
        var title = String("1 reference") if cnt == 1 else String(
            cnt, " references"
        )
        return LspCodeLens(
            lens.range,
            Optional(LspCommand(title, String("mo-lsp.showReferences"))),
        )

    if kind == "impls":
        var item = LspTypeHierarchyItem(
            name=name.copy(),
            kind=LSP_SYM_INTERFACE,
            uri=uri.copy(),
            range=lens.range,
            selection_range=lens.range,
            detail=eff_mod.copy(),
        )
        var subs = compute_type_subtypes(
            item,
            workspace_files,
            mentions,
            rctx,
            include_roots,
            base_image=base_image,
            cancel=cancel,
        )
        if cancel.is_cancelled():
            return lens.copy()
        var cnt = len(subs)
        var title = String("1 implementation") if cnt == 1 else String(
            cnt, " implementations"
        )
        return LspCodeLens(
            lens.range,
            Optional(LspCommand(title, String("mo-lsp.showImplementations"))),
        )

    return lens.copy()


# ---------------------------------------------------------------------------
# 2. Document Links Public API (CST Imports + Bounded URL Scanner)
# ---------------------------------------------------------------------------


@fieldwise_init
struct _SpanTok(Copyable, Movable):
    var kind: SyntaxKind
    var text: String
    var start_byte: UInt32
    var end_byte: UInt32


@fieldwise_init
struct _ImportLinkSpan(Copyable, Movable):
    var path: ImportPath
    var start_byte: UInt32
    var end_byte: UInt32


def _cl_strip_backticks(raw: String) -> String:
    var n = raw.byte_length()
    if (
        n >= 2
        and raw.as_bytes()[0] == UInt8(ord("`"))
        and raw.as_bytes()[n - 1] == UInt8(ord("`"))
    ):
        return String(raw[byte = 1 : n - 1])
    return raw.copy()


def _cl_collect_header_span_tokens(
    arena: GreenArena, header_node: GreenHandle, header_start: UInt32
) -> List[_SpanTok]:
    """Iterative pre-order token collector recording exact byte spans in `HEADER`.
    """
    var out = List[_SpanTok]()
    var stack = List[Tuple[GreenHandle, UInt32]]()
    stack.append((header_node, header_start))
    while len(stack) > 0:
        var cur = stack.pop()
        var node = cur[0]
        var off = cur[1]
        if node.is_token():
            var td = arena.token_data(node)
            var k = SyntaxKind(td.kind)
            if not k.is_trivia():
                var tlen = arena.child_text_len(node)
                out.append(_SpanTok(k, arena.token_text(node), off, off + tlen))
            continue
        var n = arena.node_child_count(node)
        var child_offs = List[UInt32](capacity=n)
        var running = off
        for i in range(n):
            child_offs.append(running)
            running += arena.child_text_len(arena.node_child_at(node, i))
        var j = n
        while j > 0:
            j -= 1
            stack.append((arena.node_child_at(node, j), child_offs[j]))
    return out^


def _cl_extract_import_link_spans(
    arena: GreenArena, root: GreenHandle
) -> List[_ImportLinkSpan]:
    """Extract exact byte spans of module paths from top-level `IMPORT_STMT` headers.
    """
    var out = List[_ImportLinkSpan]()
    if not root.is_node():
        return out^
    var n = arena.node_child_count(root)
    var off: UInt32 = 0
    for i in range(n):
        var ch = arena.node_child_at(root, i)
        var tlen = arena.child_text_len(ch)
        if ch.is_node() and arena.child_kind(ch) == SyntaxKind.IMPORT_STMT:
            var cn = arena.node_child_count(ch)
            var sub_off = off
            for j in range(cn):
                var sub = arena.node_child_at(ch, j)
                var slen = arena.child_text_len(sub)
                if sub.is_node() and arena.child_kind(sub) == SyntaxKind.HEADER:
                    var toks = _cl_collect_header_span_tokens(
                        arena, sub, sub_off
                    )
                    var tn = len(toks)
                    if tn > 0 and toks[0].kind == SyntaxKind.KW_FROM:
                        var ti = 1
                        var rel = 0
                        var comps = List[String]()
                        var has_span = False
                        var span_s: UInt32 = 0
                        var span_e: UInt32 = 0
                        while ti < tn:
                            if toks[ti].kind == SyntaxKind.DOT:
                                if not has_span:
                                    span_s = toks[ti].start_byte
                                    has_span = True
                                span_e = toks[ti].end_byte
                                rel += 1
                                ti += 1
                            elif (
                                toks[ti].kind == SyntaxKind.ELLIPSIS
                                or toks[ti].text == "..."
                            ):
                                if not has_span:
                                    span_s = toks[ti].start_byte
                                    has_span = True
                                span_e = toks[ti].end_byte
                                rel += 3
                                ti += 1
                            else:
                                break
                        while ti < tn and toks[ti].kind != SyntaxKind.KW_IMPORT:
                            if toks[ti].kind.is_ident_like():
                                if not has_span:
                                    span_s = toks[ti].start_byte
                                    has_span = True
                                span_e = toks[ti].end_byte
                                comps.append(_cl_strip_backticks(toks[ti].text))
                            elif toks[ti].kind == SyntaxKind.DOT and has_span:
                                span_e = toks[ti].end_byte
                            ti += 1
                        if (
                            has_span
                            and ti < tn
                            and toks[ti].kind == SyntaxKind.KW_IMPORT
                            and (rel > 0 or len(comps) > 0)
                        ):
                            out.append(
                                _ImportLinkSpan(
                                    ImportPath(rel, comps^), span_s, span_e
                                )
                            )
                    elif tn > 0 and toks[0].kind == SyntaxKind.KW_IMPORT:
                        var ti = 1
                        while ti < tn:
                            if toks[ti].kind == SyntaxKind.COMMA:
                                ti += 1
                                continue
                            if not toks[ti].kind.is_ident_like():
                                break
                            var comps = List[String]()
                            var span_s = toks[ti].start_byte
                            var span_e = toks[ti].end_byte
                            comps.append(_cl_strip_backticks(toks[ti].text))
                            ti += 1
                            while (
                                ti + 1 < tn
                                and toks[ti].kind == SyntaxKind.DOT
                                and toks[ti + 1].kind.is_ident_like()
                            ):
                                comps.append(
                                    _cl_strip_backticks(toks[ti + 1].text)
                                )
                                span_e = toks[ti + 1].end_byte
                                ti += 2
                            out.append(
                                _ImportLinkSpan(
                                    ImportPath(0, comps^), span_s, span_e
                                )
                            )
                            if (
                                ti + 1 < tn
                                and toks[ti].kind == SyntaxKind.KW_AS
                                and toks[ti + 1].kind.is_ident_like()
                            ):
                                ti += 2
                    break
                sub_off += slen
        off += tlen
    return out^


def _cl_lookup_base_module_uri(
    abs_qname: String,
    base_image: Optional[FrozenBaseImage],
    base_mod_name_to_id: Optional[Dict[String, UInt32]],
) -> Optional[String]:
    if not base_image:
        return None
    var img = base_image.value()
    var alt_qname = String(abs_qname[byte=4:]) if abs_qname.startswith(
        "std."
    ) else String("")
    if case .some(ref mod_map) = base_mod_name_to_id:
        if mod_map.find(abs_qname):
            return Optional(
                make_mojoc_virtual_uri(abs_qname, String("__init__"))
            )
        if alt_qname.byte_length() > 0 and mod_map.find(alt_qname):
            return Optional(
                make_mojoc_virtual_uri(
                    String("std.", alt_qname), String("__init__")
                )
            )
    var mods = img.modules()
    var prefix_match = String("")
    var dot_pref = String(abs_qname, ".")
    var alt_dot_pref = String(
        alt_qname, "."
    ) if alt_qname.byte_length() > 0 else String("")
    for i in range(len(mods)):
        var mq = String(img.get_str(mods[i].qualified_name_sym))
        if mq == abs_qname:
            return Optional(make_mojoc_virtual_uri(mq, String("__init__")))
        if alt_qname.byte_length() > 0 and mq == alt_qname:
            return Optional(
                make_mojoc_virtual_uri(
                    String("std.", mq) if not mq.startswith("std.") else mq,
                    String("__init__"),
                )
            )
        if prefix_match.byte_length() == 0:
            if mq.startswith(dot_pref):
                prefix_match = abs_qname.copy()
            elif alt_dot_pref.byte_length() > 0 and mq.startswith(alt_dot_pref):
                prefix_match = abs_qname.copy()
    if prefix_match.byte_length() > 0:
        return Optional(
            make_mojoc_virtual_uri(prefix_match, String("__init__"))
        )
    return None


@always_inline
def _cl_is_url_boundary_before(b: UInt8) -> Bool:
    var is_alnum = (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or b == UInt8(ord("_"))
        or b == UInt8(ord("/"))
    )
    return not is_alnum


@always_inline
def _cl_is_url_char(b: UInt8) -> Bool:
    if b <= UInt8(0x20) or b == UInt8(0x7F):
        return False
    return (
        b != UInt8(ord('"'))
        and b != UInt8(ord("'"))
        and b != UInt8(ord("`"))
        and b != UInt8(ord("<"))
        and b != UInt8(ord(">"))
        and b != UInt8(ord("("))
        and b != UInt8(ord(")"))
        and b != UInt8(ord("["))
        and b != UInt8(ord("]"))
        and b != UInt8(ord("{"))
        and b != UInt8(ord("}"))
        and b != UInt8(ord(","))
        and b != UInt8(ord(";"))
        and b != UInt8(ord("\\"))
    )


def _cl_scan_urls_in_token(
    tbs: ImmSpan[UInt8, _],
    tok_start_byte: UInt32,
    src: String,
    line_index: FileLineIndex,
    mut out: List[LspDocumentLink],
):
    var n = len(tbs)
    var i = 0
    while i + 7 < n and len(out) < MAX_DOCUMENT_LINKS:
        if tbs[i] != UInt8(ord("h")):
            i += 1
            continue
        var scheme_len = 0
        if (
            i + 8 <= n
            and tbs[i + 1] == UInt8(ord("t"))
            and tbs[i + 2] == UInt8(ord("t"))
            and tbs[i + 3] == UInt8(ord("p"))
            and tbs[i + 4] == UInt8(ord("s"))
            and tbs[i + 5] == UInt8(ord(":"))
            and tbs[i + 6] == UInt8(ord("/"))
            and tbs[i + 7] == UInt8(ord("/"))
        ):
            scheme_len = 8
        elif (
            i + 7 <= n
            and tbs[i + 1] == UInt8(ord("t"))
            and tbs[i + 2] == UInt8(ord("t"))
            and tbs[i + 3] == UInt8(ord("p"))
            and tbs[i + 4] == UInt8(ord(":"))
            and tbs[i + 5] == UInt8(ord("/"))
            and tbs[i + 6] == UInt8(ord("/"))
        ):
            scheme_len = 7
        if scheme_len == 0:
            i += 1
            continue
        if i > 0 and not _cl_is_url_boundary_before(tbs[i - 1]):
            i += 1
            continue
        var host_s = i + scheme_len
        var e = host_s
        var paren_depth = 0
        var last_balanced_e = e
        while e < n:
            var cb = tbs[e]
            if cb == UInt8(ord("(")):
                paren_depth += 1
                e += 1
                continue
            if cb == UInt8(ord(")")):
                if paren_depth == 0:
                    break
                paren_depth -= 1
                e += 1
                if paren_depth == 0:
                    last_balanced_e = e
                continue
            if not _cl_is_url_char(cb):
                break
            e += 1
            if paren_depth == 0:
                last_balanced_e = e
        if paren_depth > 0:
            e = last_balanced_e
        while e > host_s:
            var tail = tbs[e - 1]
            if (
                tail == UInt8(ord("."))
                or tail == UInt8(ord(","))
                or tail == UInt8(ord(":"))
                or tail == UInt8(ord("!"))
                or tail == UInt8(ord("?"))
            ):
                e -= 1
            else:
                break
        var host_valid = e > host_s
        if host_valid:
            var host_end = host_s
            while host_end < e:
                var hb = tbs[host_end]
                if (
                    hb == UInt8(ord("/"))
                    or hb == UInt8(ord("?"))
                    or hb == UInt8(ord("#"))
                ):
                    break
                host_end += 1
            if (
                host_end == host_s
                or tbs[host_s] == UInt8(ord("."))
                or tbs[host_s] == UInt8(ord(":"))
                or tbs[host_end - 1] == UInt8(ord("."))
                or tbs[host_end - 1] == UInt8(ord(":"))
            ):
                host_valid = False
            else:
                var hi = host_s
                while hi + 1 < host_end:
                    if tbs[hi] == UInt8(ord(".")) and tbs[hi + 1] == UInt8(
                        ord(".")
                    ):
                        host_valid = False
                        break
                    hi += 1
                if host_valid:
                    var chk_end = min(e, host_end + 2)
                    hi = host_s
                    while hi + 2 < chk_end:
                        if (
                            tbs[hi] == UInt8(ord(":"))
                            and tbs[hi + 1] == UInt8(ord("/"))
                            and tbs[hi + 2] == UInt8(ord("/"))
                        ):
                            host_valid = False
                            break
                        hi += 1
        if not host_valid:
            i = host_s
            continue
        var url_s = tok_start_byte + UInt32(i)
        var url_e = tok_start_byte + UInt32(e)
        var url_str = String(StringSpan(unsafe_from_utf8=tbs[i:e]))
        var rng = line_index.utf16_range(src, url_s, url_e)
        out.append(LspDocumentLink(rng, url_str, String("Open URL")))
        i = e if e > i else i + 1


def compute_document_links(
    uri: String,
    tree: GreenTree,
    item_tree: ItemTree,
    src: String,
    line_index: FileLineIndex,
    module_name: String,
    include_roots: List[String],
    mut rctx: ResolverContext,
    base_image: Optional[FrozenBaseImage] = None,
    base_mod_name_to_id: Optional[Dict[String, UInt32]] = None,
    disable_prebuilt: Bool = False,
    cancel: CancelToken = CancelToken.none(),
) -> List[LspDocumentLink]:
    """Extract clickable import module links (`file://` or `mojoc://`) and bounded comment/string URLs.
    """
    _ = item_tree
    var out = List[LspDocumentLink]()
    if cancel.is_cancelled():
        return out^

    var is_virtual = is_mojoc_uri(uri)
    var eff_mod = (
        module_name.copy() if module_name.byte_length()
        > 0 else _cl_module_name_for_path(uri, include_roots)
    )
    var cur_is_pkg = _cl_is_package_uri(uri)

    # Phase 1: Always emit all import links (never truncated by URL byte cap).
    if not is_virtual:
        var import_spans = _cl_extract_import_link_spans(
            tree.arena[], tree.root
        )
        var resolved_cache = Dict[String, Tuple[String, String]]()
        for ii in range(len(import_spans)):
            if cancel.is_cancelled() or len(out) >= MAX_DOCUMENT_LINKS:
                break
            ref isp = import_spans[ii]
            var abs_qname: String
            try:
                abs_qname = resolve_relative_module_name(
                    eff_mod, cur_is_pkg, isp.path
                )
            except err:
                _log_codelens_warn(
                    "document_links.relative",
                    String("relative import resolution failed: ", err),
                )
                continue
            if abs_qname.byte_length() == 0:
                continue

            var target_uri = String("")
            var tooltip = String("")
            if case .some(cached) = resolved_cache.find(abs_qname):
                target_uri = cached[0].copy()
                tooltip = cached[1].copy()
            else:
                if case .some(spec) = resolve_module_spec(
                    rctx.state.vfs,
                    abs_qname,
                    include_roots,
                    working_dir="",
                    disable_prebuilt=disable_prebuilt,
                ):
                    if (
                        spec.path.byte_length() > 0
                        and not spec.is_precompiled()
                    ):
                        target_uri = fs_path_to_uri(safe_normpath(spec.path))
                        tooltip = String("Open ", abs_qname)
                if target_uri.byte_length() == 0:
                    if case .some(vuri) = _cl_lookup_base_module_uri(
                        abs_qname, base_image, base_mod_name_to_id
                    ):
                        target_uri = vuri.copy()
                        tooltip = String("Open stdlib ", abs_qname)
                resolved_cache[abs_qname] = (target_uri.copy(), tooltip.copy())

            if target_uri.byte_length() > 0:
                var rng = line_index.utf16_range(
                    src, isp.start_byte, isp.end_byte
                )
                out.append(LspDocumentLink(rng, target_uri, tooltip))

    # Phase 2: Bounded iterative scan for `http://`/`https://` URLs in comments & strings.
    if len(out) >= MAX_DOCUMENT_LINKS or not tree.root.is_node():
        return out^

    var arena_ptr = tree.arena
    var stack = List[Tuple[GreenHandle, UInt32]]()
    stack.append((tree.root, UInt32(0)))
    var steps = 0
    while len(stack) > 0 and len(out) < MAX_DOCUMENT_LINKS:
        if (steps & 127) == 0 and cancel.is_cancelled():
            return out^
        steps += 1
        var cur = stack.pop()
        var node = cur[0]
        var off = cur[1]
        if Int(off) >= MAX_URL_SCAN_BYTES:
            continue
        if node.is_token():
            var k = SyntaxKind(arena_ptr[].token_data(node).kind)
            if k == SyntaxKind.TOK_COMMENT or k.is_string_literal():
                var tbs = arena_ptr[].token_bytes_span(node)
                _cl_scan_urls_in_token(tbs, off, src, line_index, out)
            continue
        var n = arena_ptr[].node_child_count(node)
        var child_offs = List[UInt32](capacity=n)
        var running = off
        for i in range(n):
            child_offs.append(running)
            running += arena_ptr[].child_text_len(
                arena_ptr[].node_child_at(node, i)
            )
        var j = n
        while j > 0:
            j -= 1
            if Int(child_offs[j]) < MAX_URL_SCAN_BYTES:
                stack.append(
                    (arena_ptr[].node_child_at(node, j), child_offs[j])
                )
    return out^
