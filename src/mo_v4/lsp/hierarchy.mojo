"""LSP 3.17 Call Hierarchy & Type Hierarchy over lossless CST, `ItemTree`, `ResolverContext`, `sema_traits`, and `FrozenBaseImage`.

Implements:
- `prepare_call_hierarchy` / `prepare_call_hierarchy_with_stubs`
- `compute_incoming_calls`
- `compute_outgoing_calls` / `compute_outgoing_calls_with_stubs`
- `prepare_type_hierarchy` / `prepare_type_hierarchy_with_stubs`
- `compute_type_supertypes` / `compute_type_supertypes_with_stubs`
- `compute_type_subtypes` / `compute_type_subtypes_with_stubs`
- `parse_nominal_direct_bases` (shared helper reusing `sema_traits.parse_nominal_info_from_cst`)

# upstream: Mojo/lib/MojoParser/DeclResolution.cpp
# upstream: Mojo/lib/MojoParser/Traits.cpp
"""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.os.path import basename
from std.sys import stderr

from mo_v4.base import (
    CancelToken,
    DeclId,
    FileId,
    FileLineIndex,
    FrozenArc,
    INVALID_RAW_ID,
    LspPosition,
    LspRange,
    StringInterner,
)
from mo_v4.core_ir import (
    CONF_CONDITIONAL,
    CONF_IMPLEMENTS,
    CONF_PARENT_TRAIT,
    CoreDeclKind,
    CoreTypeKind,
    FlatDeclRecord,
)
from mo_v4.lsp.completion import scan_block_locals
from mo_v4.lsp.json import (
    CaseStyle,
    JsonSerializable,
    JsonSerializer,
    LSP_JSON_LIMITS,
    json_attr,
    to_json,
    try_from_json,
)
from mo_v4.lsp.protocol import (
    LSP_SYM_ENUM,
    LSP_SYM_FUNCTION,
    LSP_SYM_INTERFACE,
    LSP_SYM_METHOD,
    LSP_SYM_NAMESPACE,
    LSP_SYM_STRUCT,
    LspCallHierarchyIncomingCall,
    LspCallHierarchyItem,
    LspCallHierarchyOutgoingCall,
    LspTypeHierarchyItem,
    fs_path_to_uri,
    is_mojoc_uri,
    parse_mojoc_uri,
    percent_decode,
    uri_to_fs_path,
)
from mo_v4.lsp.semantic_features import (
    MentionIndexSnapshot,
    WorkspaceFileDoc,
)
from mo_v4.lsp.syntax_features import (
    MlSpansIndex,
    build_ml_spans_index,
    compute_item_byte_offsets,
    find_item_byte_offset,
    make_mojoc_virtual_uri,
)
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.mojoc_base.mpkg import safe_normpath
from mo_v4.resolve import (
    ModuleScope,
    PRELUDE_MODULE_NAME,
    ResolverContext,
    ResolvedSymbol,
    SYMBOL_ORIGIN_BASE,
    SYMBOL_ORIGIN_MODULE,
    SYMBOL_ORIGIN_SOURCE,
    load_module_item_tree,
    lookup_member,
    module_scope,
    parse_imports_from_cst,
    resolve_path,
)
from mo_v4.sema_traits import parse_nominal_info_from_cst
from mo_v4.sig.builder import build_decl_signature_from_base_image
from mo_v4.sig.printer import print_decl_signature
from mo_v4.syntax import (
    GreenArena,
    GreenHandle,
    GreenTree,
    ItemEntry,
    ItemKind,
    ItemTree,
    PARSE_LAZY_DECL,
    SyntaxKind,
    extract_item_tree_from_tree,
    lookup_keyword,
    parse_source,
)


comptime MAX_HIERARCHY_FILES: Int = 512
comptime MAX_HIERARCHY_RESULTS: Int = 64
comptime MAX_INCOMING_CALLS: Int = 128
comptime MAX_OUTGOING_CALLS: Int = 128
comptime MAX_ALIAS_UNWRAP_HOPS: Int = 8
comptime MAX_PARAM_BRACKET_SCAN: Int = 16384


def _log_hierarchy_warn(op: StaticString, detail: String):
    print(
        "[mo-lsp] level=warn method=hierarchy.",
        op,
        " id=- detail=",
        detail,
        sep="",
        file=stderr,
        flush=True,
    )


# ---------------------------------------------------------------------------
# Internal Byte, Lexing & Path Helpers (Zero Whole-File Re-lex)
# ---------------------------------------------------------------------------


@always_inline
def _hi_ascii_lower(b: UInt8) -> UInt8:
    if b >= UInt8(ord("A")) and b <= UInt8(ord("Z")):
        return b + UInt8(32)
    return b


@always_inline
def _hi_is_ident_start(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or b == UInt8(ord("_"))
        or b >= UInt8(0x80)
    )


@always_inline
def _hi_is_ident_char(b: UInt8) -> Bool:
    return _hi_is_ident_start(b) or (
        b >= UInt8(ord("0")) and b <= UInt8(ord("9"))
    )


@always_inline
def _hi_is_hws(b: UInt8) -> Bool:
    return b == UInt8(ord(" ")) or b == UInt8(ord("\t"))


@always_inline
def _hi_is_eol(b: UInt8) -> Bool:
    return b == UInt8(ord("\n")) or b == UInt8(ord("\r"))


@always_inline
def _hi_is_digit(b: UInt8) -> Bool:
    return b >= UInt8(ord("0")) and b <= UInt8(ord("9"))


@always_inline
def _hi_is_quote(b: UInt8) -> Bool:
    return b == UInt8(ord('"')) or b == UInt8(ord("'"))


def _hi_is_mojo_keyword(name: String) -> Bool:
    var k = lookup_keyword(name.as_bytes(), 0, name.byte_length())
    return k != SyntaxKind.TOK_IDENT


def _hi_match_str_prefix(
    bs: Span[UInt8, _], pos: Int, n: Int
) -> Tuple[Bool, Int, Bool]:
    """Return `(matched, prefix_len, is_raw)` for string literals starting at `pos`.
    """
    if pos >= n:
        return (False, 0, False)
    var b = bs[pos]
    if _hi_is_quote(b):
        return (True, 0, False)
    if pos > 0 and _hi_is_ident_char(bs[pos - 1]):
        return (False, 0, False)
    var l0 = _hi_ascii_lower(b)
    var is_p0 = (
        l0 == UInt8(ord("r"))
        or l0 == UInt8(ord("b"))
        or l0 == UInt8(ord("f"))
        or l0 == UInt8(ord("t"))
    )
    if is_p0 and pos + 1 < n and _hi_is_quote(bs[pos + 1]):
        return (True, 1, l0 == UInt8(ord("r")))
    if is_p0 and pos + 2 < n and _hi_is_quote(bs[pos + 2]):
        var l1 = _hi_ascii_lower(bs[pos + 1])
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
        if (r0 and o1) or (o0 and r1):
            return (True, 2, True)
    return (False, 0, False)


def _hi_skip_string_literal(
    bs: Span[UInt8, _], quote_pos: Int, n: Int, is_raw: Bool
) -> Int:
    if quote_pos >= n:
        return n
    var q = bs[quote_pos]
    var is_triple = (
        quote_pos + 2 < n and bs[quote_pos + 1] == q and bs[quote_pos + 2] == q
    )
    var i = quote_pos + (3 if is_triple else 1)
    while i < n:
        var c = bs[i]
        if c == UInt8(ord("\\")):
            if is_raw:
                if i + 1 < n and (
                    bs[i + 1] == q or bs[i + 1] == UInt8(ord("\\"))
                ):
                    i += 2
                elif not is_triple and i + 1 < n and _hi_is_eol(bs[i + 1]):
                    i += 2 if (
                        bs[i + 1] == UInt8(ord("\r"))
                        and i + 2 < n
                        and bs[i + 2] == UInt8(ord("\n"))
                    ) else 1
                else:
                    i += 1
            else:
                if i + 1 < n:
                    if (
                        bs[i + 1] == UInt8(ord("\r"))
                        and i + 2 < n
                        and bs[i + 2] == UInt8(ord("\n"))
                    ):
                        i += 3
                    else:
                        i += 2
                else:
                    i += 1
            continue
        if is_triple:
            if c == q and i + 2 < n and bs[i + 1] == q and bs[i + 2] == q:
                return i + 3
            i += 1
        else:
            if c == q:
                return i + 1
            if _hi_is_eol(c):
                return i
            i += 1
    return n


def _hi_is_number_start(bs: Span[UInt8, _], pos: Int, n: Int) -> Bool:
    if pos >= n:
        return False
    return _hi_is_digit(bs[pos])


def _hi_skip_number_literal(bs: Span[UInt8, _], start: Int, n: Int) -> Int:
    var i = start + 1
    while i < n:
        var c = bs[i]
        if _hi_is_ident_char(c):
            i += 1
        elif (
            c == UInt8(ord("."))
            and i + 1 < n
            and bs[i + 1] != UInt8(ord("."))
            and (
                _hi_is_digit(bs[i + 1])
                or _hi_ascii_lower(bs[i + 1]) == UInt8(ord("e"))
            )
        ):
            i += 1
        elif (
            (c == UInt8(ord("+")) or c == UInt8(ord("-")))
            and i > start
            and _hi_ascii_lower(bs[i - 1]) == UInt8(ord("e"))
        ):
            i += 1
        else:
            break
    return i


def _hi_is_byte_in_ml_spans(spans: List[Tuple[Int, Int]], pos: Int) -> Bool:
    var lo = 0
    var hi = len(spans)
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        var sp = spans[mid]
        if pos < sp[0]:
            hi = mid
        elif pos >= sp[1]:
            lo = mid + 1
        else:
            return True
    return False


def _hi_is_byte_in_string_or_comment(
    bs: Span[UInt8, _],
    pos: Int,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]],
) -> Bool:
    var n = len(bs)
    if pos < 0 or pos >= n:
        return False
    if case .some(ref arc) = ml_spans_opt:
        if _hi_is_byte_in_ml_spans(arc.get().spans, pos):
            return True
    else:
        var built = build_ml_spans_index(bs, min(n, pos + 3))
        if _hi_is_byte_in_ml_spans(built.spans, pos):
            return True
    var ls = pos
    while ls > 0 and not _hi_is_eol(bs[ls - 1]):
        ls -= 1
    var i = ls
    while i <= pos and i < n:
        var b = bs[i]
        if b == UInt8(ord("#")):
            return True
        var sp = _hi_match_str_prefix(bs, i, n)
        if sp[0]:
            var end = _hi_skip_string_literal(bs, i + sp[1], n, sp[2])
            if pos >= i and pos < end:
                return True
            i = end
            continue
        i += 1
    return False


def _hi_extract_ident_at_byte(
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
        if not _hi_is_ident_char(bs[n - 1]):
            return (String(""), pos, pos, String(""))
        pos = n - 1
    var ls = pos
    while ls > 0 and not _hi_is_eol(bs[ls - 1]):
        ls -= 1
    if _hi_is_byte_in_string_or_comment(bs, pos, ml_spans_opt):
        return (String(""), pos, pos, String(""))
    if (
        not _hi_is_ident_char(bs[pos])
        and pos > ls
        and _hi_is_ident_char(bs[pos - 1])
    ):
        pos -= 1
        if _hi_is_byte_in_string_or_comment(bs, pos, ml_spans_opt):
            return (String(""), pos, pos, String(""))
    if not _hi_is_ident_char(bs[pos]):
        return (String(""), pos, pos, String(""))

    var lo = pos
    while lo > 0 and _hi_is_ident_char(bs[lo - 1]):
        lo -= 1
    var hi = pos + 1
    while hi < n and _hi_is_ident_char(bs[hi]):
        hi += 1
    if not _hi_is_ident_start(bs[lo]):
        return (String(""), lo, hi, String(""))

    var qual = String("")
    if lo >= 2 and bs[lo - 1] == UInt8(ord(".")):
        var prev_b = bs[lo - 2]
        if prev_b != UInt8(ord(".")):
            var qhi = lo - 1
            var qlo = qhi
            while qlo > 0 and _hi_is_ident_char(bs[qlo - 1]):
                qlo -= 1
            if qlo < qhi and _hi_is_ident_start(bs[qlo]):
                qual = String(src[byte=qlo:qhi])
            elif prev_b == UInt8(ord(")")) or prev_b == UInt8(ord("]")):
                qual = String(".")
    return (String(src[byte=lo:hi]), lo, hi, qual^)


def _hi_norm_uri_key(uri: String) -> String:
    if is_mojoc_uri(uri):
        return uri.copy()
    if case .some(p) = uri_to_fs_path(uri):
        return safe_normpath(p)
    if uri.byte_length() > 0 and uri.as_bytes()[0] == UInt8(ord("/")):
        return safe_normpath(uri)
    return uri.copy()


def _hi_same_uri(a: String, b: String) -> Bool:
    if a == b:
        return True
    return _hi_norm_uri_key(a) == _hi_norm_uri_key(b)


def _hi_strip_generic_args(raw: String) -> String:
    var bs = raw.as_bytes()
    var n = len(bs)
    var s = 0
    while s < n and _hi_is_hws(bs[s]):
        s += 1
    var e = n
    while e > s and _hi_is_hws(bs[e - 1]):
        e -= 1
    for i in range(s, e):
        if bs[i] == UInt8(ord("[")):
            var pe = i
            while pe > s and _hi_is_hws(bs[pe - 1]):
                pe -= 1
            return String(raw[byte=s:pe])
    return String(raw[byte=s:e])


def _hi_strip_ext(name: String) -> String:
    if name.endswith(".mojo"):
        return String(name[byte = 0 : name.byte_length() - 5])
    if name.endswith(".🔥"):
        return String(name[byte = 0 : name.byte_length() - 5])
    return name.copy()


def _hi_module_name_for_path(
    path: String, include_roots: List[String]
) -> String:
    var norm_p = safe_normpath(_hi_norm_uri_key(path))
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
        return _hi_strip_ext(basename(norm_p))
    var bs = best_rel.as_bytes()
    var n = len(bs)
    var out = String("")
    var s = 0
    var parts = List[String]()
    while s <= n:
        var e = s
        while e < n and bs[e] != UInt8(ord("/")):
            e += 1
        if e > s:
            parts.append(String(best_rel[byte=s:e]))
        s = e + 1
    var pn = len(parts)
    if pn == 0:
        return _hi_strip_ext(basename(norm_p))
    var last = parts[pn - 1]
    if last == "__init__.mojo" or last == "__init__.🔥":
        pn -= 1
    else:
        parts[pn - 1] = _hi_strip_ext(last)
    for i in range(pn):
        if i > 0:
            out.write(".")
        out.write(parts[i])
    return out^


def _hi_zero_range() -> LspRange:
    return LspRange(
        LspPosition(UInt32(0), UInt32(0)), LspPosition(UInt32(0), UInt32(0))
    )


def _hi_item_kind_to_lsp_sym_kind(ik: ItemKind, is_member: Bool) -> Int:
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
    return LSP_SYM_NAMESPACE


def _hi_core_decl_kind_to_lsp_sym_kind(dk: UInt8) -> Int:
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
    return LSP_SYM_NAMESPACE


def _hi_is_type_decl_item(ik: ItemKind) -> Bool:
    return (
        ik == ItemKind.STRUCT
        or ik == ItemKind.TRAIT
        or ik == ItemKind.ENUM
        or ik == ItemKind.UNION
        or ik == ItemKind.EXTENSION
    )


def _hi_is_type_decl_core(dk: UInt8) -> Bool:
    return (
        dk == CoreDeclKind.STRUCT.code
        or dk == CoreDeclKind.TRAIT.code
        or dk == CoreDeclKind.ENUM.code
        or dk == CoreDeclKind.UNION.code
    )


def _hi_is_callable_core(dk: UInt8) -> Bool:
    return (
        dk == CoreDeclKind.FN.code
        or dk == CoreDeclKind.STRUCT.code
        or dk == CoreDeclKind.ENUM.code
        or dk == CoreDeclKind.UNION.code
    )


def _hi_base_decl_mod_qname(
    img: FrozenBaseImage, rec: FlatDeclRecord
) -> String:
    if case .some(mrec) = img.module_record(rec.module_id):
        var mn = String(img.get_str(mrec.qualified_name_sym))
        if mn.byte_length() > 0:
            return mn^
    return String("std")


def _hi_follow_base_alias_chain(
    img: FrozenBaseImage, start_decl_idx: UInt32
) -> UInt32:
    var target = start_decl_idx
    var hops = 0
    while hops < MAX_ALIAS_UNWRAP_HOPS:
        var d_opt = img.decl_record(target)
        if not d_opt:
            break
        var drec = d_opt.value()
        if drec.kind != CoreDeclKind.ALIAS.code:
            break
        var cur_tid = drec.type_id
        var resolved_next = INVALID_RAW_ID
        var ty_hops = 0
        while cur_tid != INVALID_RAW_ID and ty_hops < MAX_ALIAS_UNWRAP_HOPS:
            var ty_opt = img.type_record(cur_tid)
            if not ty_opt:
                break
            var trec = ty_opt.value()
            var tk = CoreTypeKind(trec.kind)
            if tk == CoreTypeKind.META_TYPE:
                if trec.primary_type == cur_tid:
                    break
                cur_tid = trec.primary_type
                ty_hops += 1
                continue
            if tk == CoreTypeKind.SIMD and trec.decl_id == INVALID_RAW_ID:
                var sm = img.lookup_decls_by_name_global("SIMD")
                for si in range(len(sm)):
                    if case .some(srec) = img.decl_record(sm[si].raw):
                        if srec.kind == CoreDeclKind.STRUCT.code:
                            resolved_next = sm[si].raw
                            break
                break
            if (
                tk == CoreTypeKind.STRUCT
                or tk == CoreTypeKind.TRAIT
                or tk == CoreTypeKind.ENUM
                or tk == CoreTypeKind.UNION
            ) and trec.decl_id != INVALID_RAW_ID:
                resolved_next = trec.decl_id
                break
            if tk == CoreTypeKind.ALIAS_REF:
                if trec.decl_id != INVALID_RAW_ID and trec.decl_id != target:
                    resolved_next = trec.decl_id
                    break
                if (
                    trec.primary_type != INVALID_RAW_ID
                    and trec.primary_type != cur_tid
                ):
                    cur_tid = trec.primary_type
                    ty_hops += 1
                    continue
            if tk == CoreTypeKind.SIMD and trec.decl_id != INVALID_RAW_ID:
                resolved_next = trec.decl_id
                break
            break
        if resolved_next == INVALID_RAW_ID or resolved_next == target:
            break
        target = resolved_next
        hops += 1
    return target


def _hi_build_base_stub(
    img: FrozenBaseImage, decl_idx: UInt32
) -> Tuple[String, String, String, String, UInt8]:
    """Return `(decl_name, mod_qname, virtual_uri, stub_text, core_decl_kind)`.
    """
    var decl_name = String("")
    var mod_qname = String("std")
    var dkind: UInt8 = CoreDeclKind.FN.code
    if case .some(rec) = img.decl_record(decl_idx):
        decl_name = String(img.get_str(rec.name_sym))
        mod_qname = _hi_base_decl_mod_qname(img, rec)
        dkind = rec.kind
    var rendered = decl_name.copy()
    var sres = build_decl_signature_from_base_image(img, DeclId(decl_idx))
    if sres.is_known():
        var sig_copy = sres.value.value().copy()
        var txt = print_decl_signature(sig_copy)
        if txt.byte_length() > 0:
            rendered = txt^
    var vuri = make_mojoc_virtual_uri(mod_qname, decl_name)
    var stub = String(
        "# Synthesized stub for ",
        mod_qname,
        ".",
        decl_name,
        "\n",
        rendered,
        "\n",
    )
    return (decl_name^, mod_qname^, vuri^, stub^, dkind)


def _hi_append_unique_stub(
    mut stubs: List[Tuple[String, String]], vuri: String, content: String
):
    for i in range(len(stubs)):
        if stubs[i][0] == vuri:
            return
    stubs.append((vuri.copy(), content.copy()))


def _hi_append_unique_range(mut ranges: List[LspRange], rng: LspRange):
    for i in range(len(ranges)):
        if ranges[i] == rng:
            return
    ranges.append(rng)


# ---------------------------------------------------------------------------
# Hierarchy `data` JSON Payload Codecs
# ---------------------------------------------------------------------------


@__annotation(json_attr.rename_all(CaseStyle.camel))
@fieldwise_init
struct _HierarchyData(Copyable, JsonSerializable, Movable):
    @__annotation(json_attr.default(Int64(-1)))
    var decl_id: Int64
    @__annotation(json_attr.default(False))
    var is_mojoc: Bool
    @__annotation(json_attr.default(-1))
    var item_idx: Int
    @__annotation(json_attr.default(String("")))
    var mod_name: String
    @__annotation(json_attr.default(String("")))
    var owner: String

    def write_json(self, mut out: Some[JsonSerializer]):
        out.begin_object()
        out.write_key("declId")
        out.write_i64(self.decl_id)
        out.write_comma()
        out.write_key("isMojoc")
        out.write_bool(self.is_mojoc)
        out.write_comma()
        out.write_key("itemIdx")
        out.write_i64(Int64(self.item_idx))
        if self.mod_name.byte_length() > 0:
            out.write_comma()
            out.write_key("modName")
            out.write_str(self.mod_name)
        if self.owner.byte_length() > 0:
            out.write_comma()
            out.write_key("owner")
            out.write_str(self.owner)
        out.end_object()


def _hi_make_data_json(
    mod_name: String,
    owner: String,
    is_mojoc: Bool,
    decl_id: UInt32,
    item_idx: Int,
) -> String:
    return to_json(
        _HierarchyData(
            Int64(decl_id),
            is_mojoc,
            item_idx,
            mod_name.copy(),
            owner.copy(),
        )
    )


def _hi_parse_data_json(
    data_json: String,
) -> Tuple[String, String, Bool, UInt32, Int]:
    if data_json.byte_length() == 0:
        return (String(""), String(""), False, INVALID_RAW_ID, -1)
    var res = try_from_json[_HierarchyData](data_json, limits=LSP_JSON_LIMITS)
    if res.is_err():
        var err = res^.unsafe_take_error()
        _log_hierarchy_warn(
            "parse_data",
            String("invalid hierarchy data JSON: ", String(err)),
        )
        return (String(""), String(""), False, INVALID_RAW_ID, -1)
    var data = res^.unsafe_take_value()
    var decl_id = (
        UInt32(data.decl_id)
        if data.decl_id >= Int64(0) and data.decl_id <= Int64(0xFFFFFFFF)
        else INVALID_RAW_ID
    )
    return (
        data.mod_name.copy(),
        data.owner.copy(),
        data.is_mojoc,
        decl_id,
        data.item_idx,
    )


# ---------------------------------------------------------------------------
# Item Span, Enclosing Function & Direct Base Helpers
# ---------------------------------------------------------------------------


def _hi_item_ranges_with_offsets(
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    offsets: List[UInt32],
    src: String,
    line_index: FileLineIndex,
    item_idx: Int,
) -> Tuple[LspRange, LspRange]:
    ref it = item_tree.items[item_idx]
    var name = interner.resolve(it.name)
    var start_b = offsets[item_idx]
    var end_b = start_b + tree.arena[].child_text_len(it.node_handle)
    var src_len = UInt32(src.byte_length())
    if end_b > src_len:
        end_b = src_len
    var sel_s = start_b + it.anchor_rel_offset
    if sel_s > end_b:
        sel_s = start_b
    var sel_e = sel_s + UInt32(name.byte_length())
    if sel_e > end_b:
        sel_e = end_b
    return (
        line_index.utf16_range(src, start_b, end_b),
        line_index.utf16_range(src, sel_s, sel_e),
    )


def _hi_find_enclosing_func_idx(
    tree: GreenTree,
    item_tree: ItemTree,
    offsets: List[UInt32],
    byte_off: Int,
) -> Int:
    var best_idx = -1
    var best_len = -1
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if it.kind != ItemKind.FUNC:
            continue
        var s = Int(offsets[i])
        var tlen = Int(tree.arena[].child_text_len(it.node_handle))
        var e = s + tlen
        if byte_off >= s and byte_off <= e:
            if best_idx < 0 or tlen <= best_len:
                best_idx = i
                best_len = tlen
    return best_idx


def _hi_find_func_body_span(
    arena: GreenArena, func_node: GreenHandle, func_start: UInt32
) -> Tuple[Int, Int]:
    if not func_node.is_node():
        return (Int(func_start), Int(func_start))
    var n = arena.node_child_count(func_node)
    var off = func_start
    for i in range(n):
        var ch = arena.node_child_at(func_node, i)
        var tlen = arena.child_text_len(ch)
        if ch.is_node() and arena.child_kind(ch) == SyntaxKind.BLOCK:
            return (Int(off), Int(off + tlen))
        off += tlen
    return (Int(func_start), Int(func_start))


def _hi_item_parent_name(
    item_tree: ItemTree, interner: StringInterner, item_idx: Int
) -> String:
    var pidx = Int(item_tree.items[item_idx].parent_idx)
    if pidx >= 0 and pidx < len(item_tree.items):
        return _hi_strip_generic_args(
            interner.resolve(item_tree.items[pidx].name)
        )
    return String("")


def _hi_make_call_item_from_local(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    offsets: List[UInt32],
    item_idx: Int,
    mod_name: String,
) -> LspCallHierarchyItem:
    ref it = item_tree.items[item_idx]
    var name = interner.resolve(it.name)
    var is_member = it.parent_idx >= 0
    var owner = _hi_item_parent_name(item_tree, interner, item_idx)
    var rngs = _hi_item_ranges_with_offsets(
        tree, item_tree, interner, offsets, src, line_index, item_idx
    )
    var detail = owner.copy() if owner.byte_length() > 0 else mod_name.copy()
    var data = _hi_make_data_json(
        mod_name, owner, False, UInt32(item_idx), item_idx
    )
    return LspCallHierarchyItem(
        name=name,
        kind=_hi_item_kind_to_lsp_sym_kind(it.kind, is_member),
        uri=uri.copy(),
        range=rngs[0],
        selection_range=rngs[1],
        detail=detail,
        data_json=data,
    )


def _hi_make_type_item_from_local(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    offsets: List[UInt32],
    item_idx: Int,
    mod_name: String,
) -> LspTypeHierarchyItem:
    ref it = item_tree.items[item_idx]
    var raw_name = interner.resolve(it.name)
    var canon_name = _hi_strip_generic_args(raw_name)
    if it.kind == ItemKind.EXTENSION:
        var info = parse_nominal_info_from_cst(
            tree.arena[],
            it,
            raw_name,
            DeclId(UInt32(item_idx)),
            item_tree.file_id,
            offsets[item_idx],
        )
        if info.name.byte_length() > 0:
            canon_name = _hi_strip_generic_args(info.name)
    var rngs = _hi_item_ranges_with_offsets(
        tree, item_tree, interner, offsets, src, line_index, item_idx
    )
    var data = _hi_make_data_json(
        mod_name, canon_name, False, UInt32(item_idx), item_idx
    )
    return LspTypeHierarchyItem(
        name=canon_name,
        kind=_hi_item_kind_to_lsp_sym_kind(it.kind, False),
        uri=uri.copy(),
        range=rngs[0],
        selection_range=rngs[1],
        detail=mod_name.copy(),
        data_json=data,
    )


def _hi_make_call_item_from_base(
    img: FrozenBaseImage,
    decl_idx: UInt32,
    mut stubs: List[Tuple[String, String]],
) -> LspCallHierarchyItem:
    var info = _hi_build_base_stub(img, decl_idx)
    _hi_append_unique_stub(stubs, info[2], info[3])
    var z = _hi_zero_range()
    var data = _hi_make_data_json(info[1], String(""), True, decl_idx, -1)
    return LspCallHierarchyItem(
        name=info[0].copy(),
        kind=_hi_core_decl_kind_to_lsp_sym_kind(info[4]),
        uri=info[2].copy(),
        range=z,
        selection_range=z,
        detail=info[1].copy(),
        data_json=data,
    )


def _hi_make_type_item_from_base(
    img: FrozenBaseImage,
    decl_idx: UInt32,
    mut stubs: List[Tuple[String, String]],
) -> LspTypeHierarchyItem:
    var info = _hi_build_base_stub(img, decl_idx)
    _hi_append_unique_stub(stubs, info[2], info[3])
    var z = _hi_zero_range()
    var data = _hi_make_data_json(info[1], info[0], True, decl_idx, -1)
    return LspTypeHierarchyItem(
        name=info[0].copy(),
        kind=_hi_core_decl_kind_to_lsp_sym_kind(info[4]),
        uri=info[2].copy(),
        range=z,
        selection_range=z,
        detail=info[1].copy(),
        data_json=data,
    )


def parse_nominal_direct_bases(
    arena: GreenArena, item: ItemEntry, name: String
) -> List[String]:
    """Extract unique direct base traits / supertraits using `sema_traits.parse_nominal_info_from_cst`.
    """
    var out = List[String]()
    var seen = Set[String]()
    var info = parse_nominal_info_from_cst(arena, item, name)
    for i in range(len(info.conformances)):
        ref cf = info.conformances[i]
        if cf.is_negated:
            continue
        var base_name = _hi_strip_generic_args(cf.trait_name)
        if base_name.byte_length() == 0:
            continue
        if base_name not in seen:
            seen.add(base_name.copy())
            out.append(base_name^)
    return out^


# ---------------------------------------------------------------------------
# Body Call-Site Scanner (Free, Member & Parametric Calls)
# ---------------------------------------------------------------------------


@fieldwise_init
struct _CallSite(Copyable, Movable):
    var callee_name: String
    var qualifier: String
    var start_b: Int
    var end_b: Int


def _hi_prev_word_on_line(
    bs: ImmSpan[UInt8, _], ident_start: Int
) -> Tuple[String, Bool]:
    """Return `(prev_word, preceded_by_at)` for header/decorator filtering."""
    var p = ident_start
    while p > 0 and _hi_is_hws(bs[p - 1]):
        p -= 1
    if p > 0 and bs[p - 1] == UInt8(ord("@")):
        return (String(""), True)
    if p == 0 or not _hi_is_ident_char(bs[p - 1]):
        return (String(""), False)
    var qhi = p
    var qlo = qhi
    while qlo > 0 and _hi_is_ident_char(bs[qlo - 1]):
        qlo -= 1
    if not _hi_is_ident_start(bs[qlo]):
        return (String(""), False)
    return (String(StringSpan(unsafe_from_utf8=bs[qlo:qhi])), False)


def _hi_is_decl_header_kw(word: String) -> Bool:
    if word.byte_length() == 0:
        return False
    var k = lookup_keyword(word.as_bytes(), 0, word.byte_length())
    return (
        k == SyntaxKind.KW_DEF
        or k == SyntaxKind.KW_FN
        or k == SyntaxKind.KW_STRUCT
        or k == SyntaxKind.KW_TRAIT
        or k == SyntaxKind.KW_ENUM
        or k == SyntaxKind.KW_UNION
        or k == SyntaxKind.KW_ALIAS
        or k == SyntaxKind.KW_COMPTIME
        or k == SyntaxKind.KW_VAR
        or k == SyntaxKind.KW_IMPORT
        or k == SyntaxKind.KW_FROM
    )


def _hi_skip_parametric_brackets(
    bs: Span[UInt8, _], open_pos: Int, end_limit: Int
) -> Int:
    """Given `bs[open_pos] == '['`, return index right after matching `]`, or -1.
    """
    var limit = min(end_limit, open_pos + MAX_PARAM_BRACKET_SCAN)
    var i = open_pos + 1
    var depth = 1
    while i < limit and depth > 0:
        var b = bs[i]
        if b == UInt8(ord("#")):
            while i < limit and not _hi_is_eol(bs[i]):
                i += 1
            continue
        var sp = _hi_match_str_prefix(bs, i, limit)
        if sp[0]:
            i = _hi_skip_string_literal(bs, i + sp[1], limit, sp[2])
            continue
        if b == UInt8(ord("[")) or b == UInt8(ord("(")) or b == UInt8(ord("{")):
            depth += 1
        elif (
            b == UInt8(ord("]")) or b == UInt8(ord(")")) or b == UInt8(ord("}"))
        ):
            depth -= 1
            if depth == 0:
                if b == UInt8(ord("]")):
                    return i + 1
                return -1
        i += 1
    if depth > 0 and limit < end_limit:
        _log_hierarchy_warn(
            "skip_parametric_brackets",
            String(
                "scan cap hit at offset=",
                open_pos,
                " limit=",
                MAX_PARAM_BRACKET_SCAN,
            ),
        )
    return -1


def _scan_calls_in_span(
    src: String,
    start_b: Int,
    end_b: Int,
    cancel: CancelToken,
    target_filter: String = "",
) -> List[_CallSite]:
    """Scan `[start_b, end_b)` for direct, method, and parametric `foo[T](...)` calls.
    """
    var out = List[_CallSite]()
    var bs = src.as_bytes()
    var n = min(end_b, len(bs))
    var i = max(0, start_b)
    var filter_bs = target_filter.as_bytes()
    var filter_len = len(filter_bs)
    var steps = 0

    while i < n:
        if (steps & 255) == 0 and cancel.is_cancelled():
            return out^
        steps += 1
        var b = bs[i]
        if b == UInt8(ord("#")):
            while i < n and not _hi_is_eol(bs[i]):
                i += 1
            continue
        var sp = _hi_match_str_prefix(bs, i, n)
        if sp[0]:
            i = _hi_skip_string_literal(bs, i + sp[1], n, sp[2])
            continue
        if _hi_is_number_start(bs, i, n):
            i = _hi_skip_number_literal(bs, i, n)
            continue
        if _hi_is_ident_start(b):
            var s = i
            i += 1
            while i < n and _hi_is_ident_char(bs[i]):
                i += 1
            var e = i
            if filter_len > 0:
                if e - s != filter_len:
                    continue
                var eq = True
                for fj in range(filter_len):
                    if bs[s + fj] != filter_bs[fj]:
                        eq = False
                        break
                if not eq:
                    continue
            var ident = String(src[byte=s:e])
            if _hi_is_mojo_keyword(ident):
                continue
            var prev_info = _hi_prev_word_on_line(bs, s)
            if prev_info[1] or _hi_is_decl_header_kw(prev_info[0]):
                continue
            # Check call opener: optional horizontal whitespace + `(` or `[...](`
            var p = e
            while p < n and _hi_is_hws(bs[p]):
                p += 1
            var is_call = False
            if p < n and bs[p] == UInt8(ord("(")):
                is_call = True
            elif p < n and bs[p] == UInt8(ord("[")):
                var close_br = _hi_skip_parametric_brackets(bs, p, n)
                if close_br >= 0:
                    var p2 = close_br
                    while p2 < n and _hi_is_hws(bs[p2]):
                        p2 += 1
                    if p2 < n and bs[p2] == UInt8(ord("(")):
                        is_call = True
            if not is_call:
                continue
            var qual = String("")
            if s >= 2 and bs[s - 1] == UInt8(ord(".")):
                if bs[s - 2] != UInt8(ord(".")):
                    var qhi = s - 1
                    var seg_hi = qhi
                    var chain_lo = -1
                    var ok_chain = False
                    while seg_hi > 0:
                        var seg_lo = seg_hi
                        while seg_lo > 0 and _hi_is_ident_char(bs[seg_lo - 1]):
                            seg_lo -= 1
                        if seg_lo < seg_hi and _hi_is_ident_start(bs[seg_lo]):
                            chain_lo = seg_lo
                            ok_chain = True
                            if seg_lo >= 2 and bs[seg_lo - 1] == UInt8(
                                ord(".")
                            ):
                                if bs[seg_lo - 2] != UInt8(ord(".")):
                                    seg_hi = seg_lo - 1
                                    continue
                                break
                            if seg_lo >= 1 and (
                                bs[seg_lo - 1] == UInt8(ord(")"))
                                or bs[seg_lo - 1] == UInt8(ord("]"))
                            ):
                                ok_chain = False
                                qual = String(".")
                            break
                        elif bs[seg_hi - 1] == UInt8(ord(")")) or bs[
                            seg_hi - 1
                        ] == UInt8(ord("]")):
                            ok_chain = False
                            qual = String(".")
                            break
                        break
                    if ok_chain and chain_lo >= 0 and chain_lo < qhi:
                        qual = String(src[byte=chain_lo:qhi])
            out.append(_CallSite(ident^, qual^, s, e))
            continue
        i += 1
    return out^


# ---------------------------------------------------------------------------
# Import Alias & Source Resolution Helpers
# ---------------------------------------------------------------------------


def _hi_extract_import_aliases(
    arena: GreenArena, root: GreenHandle
) -> Tuple[Dict[String, String], Dict[String, String], List[String]]:
    """Return `(local_to_source_name, local_to_module_qname, wildcard_modules)`.
    """
    var local_to_src = Dict[String, String]()
    var local_to_mod = Dict[String, String]()
    var wildcards = List[String]()
    var imps = parse_imports_from_cst(arena, root)
    for i in range(len(imps)):
        ref imp = imps[i]
        var mod_q = imp.module_path.to_dotted_string()
        if imp.is_wildcard:
            wildcards.append(mod_q^)
            continue
        for j in range(len(imp.items)):
            ref it = imp.items[j]
            local_to_src[it.alias_name] = it.source_name.copy()
            local_to_mod[it.alias_name] = mod_q.copy()
    return (local_to_src^, local_to_mod^, wildcards^)


def _hi_call_item_for_resolved_symbol(
    mut rctx: ResolverContext,
    sym: ResolvedSymbol,
    fallback_name: String,
    include_roots: List[String],
    base_image: Optional[FrozenBaseImage],
    mut stubs: List[Tuple[String, String]],
) -> Optional[LspCallHierarchyItem]:
    if (
        sym.source_kind == SYMBOL_ORIGIN_BASE
        and sym.base_decl_idx != INVALID_RAW_ID
    ):
        if case .some(img) = base_image:
            if case .some(rec) = img.decl_record(sym.base_decl_idx):
                if _hi_is_callable_core(rec.kind):
                    return Optional(
                        _hi_make_call_item_from_base(
                            img, sym.base_decl_idx, stubs
                        )
                    )
        return None
    if sym.source_kind == SYMBOL_ORIGIN_SOURCE:
        if case .some(tpath) = rctx.state.vfs.path_for_file_id(sym.file_id):
            var norm_path = safe_normpath(tpath)
            var turi = fs_path_to_uri(norm_path)
            var tmod = _hi_module_name_for_path(norm_path, include_roots)
            var tres = load_module_item_tree(rctx, sym.file_id)
            if tres.is_known() and sym.item_index >= 0:
                var it_tree = tres.value.value().copy()
                var idx = Int(sym.item_index)
                if idx < len(it_tree.items):
                    ref it = it_tree.items[idx]
                    if it.kind == ItemKind.FUNC or _hi_is_type_decl_item(
                        it.kind
                    ):
                        var tname = rctx.sym_name(it.name)
                        if tname.byte_length() == 0:
                            tname = fallback_name.copy()
                        var full_r = _hi_zero_range()
                        var sel_r = _hi_zero_range()
                        var owner = String("")
                        if it.parent_idx >= 0 and Int(it.parent_idx) < len(
                            it_tree.items
                        ):
                            owner = _hi_strip_generic_args(
                                rctx.sym_name(
                                    it_tree.items[Int(it.parent_idx)].name
                                )
                            )
                        var gt_opt = rctx.green_tree_for_file(sym.file_id)
                        var src_opt = rctx.state.vfs.read(sym.file_id)
                        if case .some(gt) = gt_opt:
                            if case .some(ft) = src_opt:
                                var tsrc = ft.get().text()
                                var tli = FileLineIndex(tsrc)
                                var sb = find_item_byte_offset(gt, it_tree, idx)
                                var eb = sb + gt.arena[].child_text_len(
                                    it.node_handle
                                )
                                var sl = UInt32(tsrc.byte_length())
                                if eb > sl:
                                    eb = sl
                                var sel_s = sb + it.anchor_rel_offset
                                var sel_e = sel_s + UInt32(tname.byte_length())
                                if sel_e > eb:
                                    sel_e = eb
                                full_r = tli.utf16_range(tsrc, sb, eb)
                                sel_r = tli.utf16_range(tsrc, sel_s, sel_e)
                        var detail = (
                            owner.copy() if owner.byte_length()
                            > 0 else tmod.copy()
                        )
                        var data = _hi_make_data_json(
                            tmod, owner, False, UInt32(idx), idx
                        )
                        return Optional(
                            LspCallHierarchyItem(
                                name=tname,
                                kind=_hi_item_kind_to_lsp_sym_kind(
                                    it.kind, it.parent_idx >= 0
                                ),
                                uri=turi,
                                range=full_r,
                                selection_range=sel_r,
                                detail=detail,
                                data_json=data,
                            )
                        )
    return None


def _hi_type_item_for_resolved_symbol(
    mut rctx: ResolverContext,
    sym: ResolvedSymbol,
    fallback_name: String,
    include_roots: List[String],
    base_image: Optional[FrozenBaseImage],
    mut stubs: List[Tuple[String, String]],
) -> Optional[LspTypeHierarchyItem]:
    if (
        sym.source_kind == SYMBOL_ORIGIN_BASE
        and sym.base_decl_idx != INVALID_RAW_ID
    ):
        if case .some(img) = base_image:
            var target_idx = _hi_follow_base_alias_chain(img, sym.base_decl_idx)
            if case .some(rec) = img.decl_record(target_idx):
                if _hi_is_type_decl_core(rec.kind):
                    return Optional(
                        _hi_make_type_item_from_base(img, target_idx, stubs)
                    )
        return None
    if sym.source_kind == SYMBOL_ORIGIN_SOURCE:
        if case .some(tpath) = rctx.state.vfs.path_for_file_id(sym.file_id):
            var norm_path = safe_normpath(tpath)
            var turi = fs_path_to_uri(norm_path)
            var tmod = _hi_module_name_for_path(norm_path, include_roots)
            var tres = load_module_item_tree(rctx, sym.file_id)
            if tres.is_known() and sym.item_index >= 0:
                var it_tree = tres.value.value().copy()
                var idx = Int(sym.item_index)
                if idx < len(it_tree.items):
                    ref it = it_tree.items[idx]
                    if _hi_is_type_decl_item(it.kind):
                        var tname = _hi_strip_generic_args(
                            rctx.sym_name(it.name)
                        )
                        if tname.byte_length() == 0:
                            tname = _hi_strip_generic_args(fallback_name)
                        var full_r = _hi_zero_range()
                        var sel_r = _hi_zero_range()
                        var gt_opt = rctx.green_tree_for_file(sym.file_id)
                        var src_opt = rctx.state.vfs.read(sym.file_id)
                        if case .some(gt) = gt_opt:
                            if case .some(ft) = src_opt:
                                var tsrc = ft.get().text()
                                var tli = FileLineIndex(tsrc)
                                var sb = find_item_byte_offset(gt, it_tree, idx)
                                var eb = sb + gt.arena[].child_text_len(
                                    it.node_handle
                                )
                                var sl = UInt32(tsrc.byte_length())
                                if eb > sl:
                                    eb = sl
                                var sel_s = sb + it.anchor_rel_offset
                                var sel_e = sel_s + UInt32(tname.byte_length())
                                if sel_e > eb:
                                    sel_e = eb
                                full_r = tli.utf16_range(tsrc, sb, eb)
                                sel_r = tli.utf16_range(tsrc, sel_s, sel_e)
                        var data = _hi_make_data_json(
                            tmod, tname, False, UInt32(idx), idx
                        )
                        return Optional(
                            LspTypeHierarchyItem(
                                name=tname,
                                kind=_hi_item_kind_to_lsp_sym_kind(
                                    it.kind, False
                                ),
                                uri=turi,
                                range=full_r,
                                selection_range=sel_r,
                                detail=tmod,
                                data_json=data,
                            )
                        )
    return None


def _hi_narrow_candidates(
    workspace_files: List[WorkspaceFileDoc],
    mentions: Optional[MentionIndexSnapshot],
    symbol_name: String,
    always_include_uri: String,
) -> List[Int]:
    var out = List[Int]()
    var total = len(workspace_files)
    if case .some(ref snap) = mentions:
        var cands = snap.candidate_uris(symbol_name)
        if len(cands) > 0:
            var cand_set = Set[String]()
            for ci in range(len(cands)):
                cand_set.add(_hi_norm_uri_key(cands[ci]))
            if always_include_uri.byte_length() > 0:
                cand_set.add(_hi_norm_uri_key(always_include_uri))
            for fi in range(total):
                if len(out) >= MAX_HIERARCHY_FILES:
                    break
                if _hi_norm_uri_key(workspace_files[fi].uri) in cand_set:
                    out.append(fi)
            if len(out) > 0:
                return out^
    var cap = min(total, MAX_HIERARCHY_FILES)
    out.reserve(cap)
    for fi in range(cap):
        out.append(fi)
    return out^


# ---------------------------------------------------------------------------
# 1. Call Hierarchy Public API
# ---------------------------------------------------------------------------


def prepare_call_hierarchy_with_stubs(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    pos: LspPosition,
    mut rctx: ResolverContext,
    include_roots: List[String],
    module_name: String = "",
    base_image: Optional[FrozenBaseImage] = None,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
    cancel: CancelToken = CancelToken.none(),
) -> Tuple[List[LspCallHierarchyItem], List[Tuple[String, String]]]:
    """Prepare `CallHierarchyItem[]` at `pos` plus synthesized `mojoc://` virtual stubs.
    """
    var items = List[LspCallHierarchyItem]()
    var stubs = List[Tuple[String, String]]()
    if cancel.is_cancelled():
        return (items^, stubs^)
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return (items^, stubs^)
    var byte_off = Int(off_opt.value())
    var ident_info = _hi_extract_ident_at_byte(src, byte_off, ml_spans_opt)
    var name = ident_info[0]
    var qual = ident_info[3]
    if name.byte_length() == 0 or _hi_is_mojo_keyword(name):
        return (items^, stubs^)

    var eff_mod = (
        module_name.copy() if module_name.byte_length()
        > 0 else _hi_module_name_for_path(uri, include_roots)
    )
    var offsets = compute_item_byte_offsets(tree, item_tree)

    # 1. Direct match on declaration name or local callable item.
    if qual.byte_length() == 0:
        for i in range(len(item_tree.items)):
            ref it = item_tree.items[i]
            if it.kind != ItemKind.FUNC and not _hi_is_type_decl_item(it.kind):
                continue
            if it.kind == ItemKind.EXTENSION or it.kind == ItemKind.TRAIT:
                continue
            var iname = interner.resolve(it.name)
            if iname == name:
                var sel_s = Int(offsets[i] + it.anchor_rel_offset)
                var sel_e = sel_s + name.byte_length()
                if byte_off >= sel_s and byte_off <= sel_e:
                    items.append(
                        _hi_make_call_item_from_local(
                            uri,
                            src,
                            line_index,
                            tree,
                            item_tree,
                            interner,
                            offsets,
                            i,
                            eff_mod,
                        )
                    )
                    return (items^, stubs^)
        for i in range(len(item_tree.items)):
            ref it = item_tree.items[i]
            if it.kind == ItemKind.FUNC and it.parent_idx < 0:
                if interner.resolve(it.name) == name:
                    items.append(
                        _hi_make_call_item_from_local(
                            uri,
                            src,
                            line_index,
                            tree,
                            item_tree,
                            interner,
                            offsets,
                            i,
                            eff_mod,
                        )
                    )
                    return (items^, stubs^)
    elif qual == "self":
        var enc_fn = _hi_find_enclosing_func_idx(
            tree, item_tree, offsets, byte_off
        )
        var enc_parent = (
            Int(item_tree.items[enc_fn].parent_idx) if enc_fn >= 0 else -1
        )
        if enc_parent >= 0:
            for i in range(len(item_tree.items)):
                ref it = item_tree.items[i]
                if (
                    it.kind == ItemKind.FUNC
                    and Int(it.parent_idx) == enc_parent
                    and interner.resolve(it.name) == name
                ):
                    items.append(
                        _hi_make_call_item_from_local(
                            uri,
                            src,
                            line_index,
                            tree,
                            item_tree,
                            interner,
                            offsets,
                            i,
                            eff_mod,
                        )
                    )
                    return (items^, stubs^)

    # 2. Resolve call-site via `ResolverContext` (cross-file & stdlib).
    var scope_mod = eff_mod.copy() if eff_mod.byte_length() > 0 else String(
        PRELUDE_MODULE_NAME
    )
    var sres = module_scope(rctx, scope_mod)
    if sres.is_known():
        var scope = sres.value.value().copy()
        if qual.byte_length() > 0 and qual != ".":
            var qres = resolve_path(rctx, scope, qual)
            if qres.is_known():
                var qsyms = qres.value.value().copy()
                if len(qsyms) > 0:
                    var mres = lookup_member(rctx, qsyms[0].decl_id, name)
                    if mres.is_known():
                        var msyms = mres.value.value().copy()
                        for mi in range(len(msyms)):
                            if case .some(
                                ci
                            ) = _hi_call_item_for_resolved_symbol(
                                rctx,
                                msyms[mi],
                                name,
                                include_roots,
                                base_image,
                                stubs,
                            ):
                                items.append(ci.copy())
                                return (items^, stubs^)
        else:
            var rres = resolve_path(rctx, scope, name)
            if rres.is_known():
                var syms = rres.value.value().copy()
                for si in range(len(syms)):
                    if case .some(ci) = _hi_call_item_for_resolved_symbol(
                        rctx, syms[si], name, include_roots, base_image, stubs
                    ):
                        items.append(ci.copy())
                        return (items^, stubs^)

    # 3. Fallback: `FrozenBaseImage` direct global lookup for stdlib builtins.
    if qual.byte_length() == 0:
        if case .some(img) = base_image:
            var matches = img.lookup_decls_by_name_global(name)
            for mi in range(len(matches)):
                var did = _hi_follow_base_alias_chain(img, matches[mi].raw)
                if case .some(rec) = img.decl_record(did):
                    if _hi_is_callable_core(rec.kind):
                        items.append(
                            _hi_make_call_item_from_base(img, did, stubs)
                        )
                        return (items^, stubs^)

    return (items^, stubs^)


def prepare_call_hierarchy(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    pos: LspPosition,
    mut rctx: ResolverContext,
    include_roots: List[String],
    module_name: String = "",
    base_image: Optional[FrozenBaseImage] = None,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
    cancel: CancelToken = CancelToken.none(),
) -> List[LspCallHierarchyItem]:
    """Prepare `CallHierarchyItem[]` at `pos`."""
    return prepare_call_hierarchy_with_stubs(
        uri,
        src,
        line_index,
        tree,
        item_tree,
        interner,
        pos,
        rctx,
        include_roots,
        module_name,
        base_image,
        ml_spans_opt,
        cancel,
    )[0].copy()


def _hi_parse_mojoc_uri_mod(uri: String) -> Tuple[String, String]:
    """Parse `mojoc://...` into `(mount_mod, decl_stem)`, handling 1-slash URIs and skipping empty segments.
    """
    if not uri.startswith("mojoc://"):
        return (String(""), String(""))
    var raw_segs = List[String]()
    if case .some(parts) = parse_mojoc_uri(uri):
        if parts[0].byte_length() > 0:
            raw_segs.append(parts[0].copy())
        var mbs = parts[1].as_bytes()
        var seg_s = 0
        for i in range(len(mbs)):
            if mbs[i] == UInt8(ord("/")):
                if i > seg_s:
                    raw_segs.append(String(parts[1][byte=seg_s:i]))
                seg_s = i + 1
        if seg_s < len(mbs):
            raw_segs.append(String(parts[1][byte = seg_s : len(mbs)]))
        var decl = parts[2].copy()
        var mount_mod = String("")
        for si in range(len(raw_segs)):
            if mount_mod.byte_length() > 0:
                mount_mod.write(".")
            mount_mod.write(raw_segs[si])
        return (mount_mod^, decl^)
    # Handle 1-slash `mojoc://<archive>/<decl>.mojo` (or repeated slashes) where `parse_mojoc_uri` returns None.
    var rest = String(uri[byte=8:])
    var rbs = rest.as_bytes()
    var seg_s = 0
    for i in range(len(rbs)):
        if rbs[i] == UInt8(ord("/")):
            if i > seg_s:
                raw_segs.append(percent_decode(String(rest[byte=seg_s:i])))
            seg_s = i + 1
    if seg_s < len(rbs):
        raw_segs.append(percent_decode(String(rest[byte = seg_s : len(rbs)])))
    if len(raw_segs) == 0:
        return (String(""), String(""))
    var decl_stem = raw_segs[len(raw_segs) - 1].copy()
    if decl_stem.endswith(".mojo") and decl_stem.byte_length() >= 5:
        var trimmed = String(decl_stem[byte = 0 : decl_stem.byte_length() - 5])
        decl_stem = trimmed^
    var mount_mod = String("")
    for si in range(len(raw_segs) - 1):
        if raw_segs[si].byte_length() == 0:
            continue
        if mount_mod.byte_length() > 0:
            mount_mod.write(".")
        mount_mod.write(raw_segs[si])
    return (mount_mod^, decl_stem^)


def _hi_module_name_for_mojoc_uri(uri: String) -> String:
    return _hi_parse_mojoc_uri_mod(uri)[0]


def _hi_split_dotted(s: String) -> List[String]:
    var out = List[String]()
    var bs = s.as_bytes()
    var seg_s = 0
    for i in range(len(bs)):
        if bs[i] == UInt8(ord(".")):
            if i > seg_s:
                out.append(String(s[byte=seg_s:i]))
            seg_s = i + 1
    if seg_s < len(bs):
        out.append(String(s[byte = seg_s : len(bs)]))
    return out^


def _hi_sym_matches_target_decl(
    mut rctx: ResolverContext,
    sym: ResolvedSymbol,
    target_uri: String,
    expected_name: String,
) -> Bool:
    """Verify `sym` points to the canonical declaration `expected_name` in `target_uri` (not an alias).
    """
    if sym.source_kind != SYMBOL_ORIGIN_SOURCE or sym.item_index < 0:
        return False
    if case .some(tp) = rctx.state.vfs.path_for_file_id(sym.file_id):
        if not _hi_same_uri(tp, target_uri):
            return False
    else:
        return False
    var tres = load_module_item_tree(rctx, sym.file_id)
    if not tres.is_known():
        return False
    var it_tree = tres.value.value().copy()
    var idx = Int(sym.item_index)
    if idx >= len(it_tree.items):
        return False
    var canon_name = _hi_strip_generic_args(
        rctx.sym_name(it_tree.items[idx].name)
    )
    return canon_name == expected_name


def _hi_body_shadows_name(
    src: String,
    body_start: Int,
    body_end: Int,
    call_start: Int,
    target_name: String,
) -> Bool:
    """Return True if a nested decl in `[body_start, call_start)` shadows `target_name` at the call scope.
    """
    var bs = src.as_bytes()
    var limit = min(call_start, min(body_end, len(bs)))
    var p = max(0, body_start)
    if p >= limit or target_name.byte_length() == 0:
        return False
    # Each entry: `(header_indent, is_type_scope)`.
    var fn_stack = List[Tuple[Int, Bool]]()
    # Enclosing `len(fn_stack)` depth where each shadowing decl is bound.
    var shadows = List[Int]()
    var paren_depth = 0
    while p < limit:
        var ind = 0
        var ws_e = p
        while ws_e < limit and (
            bs[ws_e] == UInt8(ord(" ")) or bs[ws_e] == UInt8(ord("\t"))
        ):
            ind += 4 if bs[ws_e] == UInt8(ord("\t")) else 1
            ws_e += 1
        if ws_e >= limit:
            if ws_e == limit and paren_depth == 0:
                while (
                    len(fn_stack) > 0 and ind <= fn_stack[len(fn_stack) - 1][0]
                ):
                    _ = fn_stack.pop()
                    while len(shadows) > 0 and shadows[len(shadows) - 1] > len(
                        fn_stack
                    ):
                        _ = shadows.pop()
            break
        if _hi_is_eol(bs[ws_e]) or bs[ws_e] == UInt8(ord("#")):
            while p < limit and not _hi_is_eol(bs[p]):
                p += 1
            while p < limit and _hi_is_eol(bs[p]):
                p += 1
            continue
        if paren_depth == 0:
            while len(fn_stack) > 0 and ind <= fn_stack[len(fn_stack) - 1][0]:
                _ = fn_stack.pop()
                while len(shadows) > 0 and shadows[len(shadows) - 1] > len(
                    fn_stack
                ):
                    _ = shadows.pop()
        if paren_depth == 0 and _hi_is_ident_start(bs[ws_e]):
            var kw_e = ws_e + 1
            while kw_e < limit and _hi_is_ident_char(bs[kw_e]):
                kw_e += 1
            var kw = String(src[byte=ws_e:kw_e])
            var is_fn_decl = kw == "def" or kw == "fn"
            var is_type_decl = (
                kw == "struct" or kw == "trait" or kw == "enum" or kw == "union"
            )
            var is_alias_decl = kw == "alias" or kw == "comptime" or kw == "var"
            var is_block_hdr = (
                kw == "if"
                or kw == "elif"
                or kw == "else"
                or kw == "for"
                or kw == "while"
                or kw == "with"
                or kw == "try"
                or kw == "except"
                or kw == "finally"
                or kw == "match"
                or kw == "case"
            )
            if is_fn_decl or is_type_decl or is_alias_decl:
                var np = kw_e
                while np < limit and _hi_is_hws(bs[np]):
                    np += 1
                if np < limit and _hi_is_ident_start(bs[np]):
                    var ne = np + 1
                    while ne < limit and _hi_is_ident_char(bs[ne]):
                        ne += 1
                    var dname = String(src[byte=np:ne])
                    if is_alias_decl and (
                        kw == "comptime" and (dname == "if" or dname == "for")
                    ):
                        fn_stack.append((ind, False))
                    else:
                        var in_type_scope = (
                            len(fn_stack) > 0 and fn_stack[len(fn_stack) - 1][1]
                        )
                        if dname == target_name and not in_type_scope:
                            shadows.append(len(fn_stack))
                        if is_fn_decl or is_type_decl:
                            fn_stack.append((ind, is_type_decl))
            elif is_block_hdr:
                fn_stack.append((ind, False))
        # Advance to next line while skipping strings (including multiline triple quotes) and comments.
        p = ws_e
        while p < limit:
            var cb = bs[p]
            if _hi_is_eol(cb):
                while p < limit and _hi_is_eol(bs[p]):
                    p += 1
                break
            if cb == UInt8(ord("#")):
                while p < limit and not _hi_is_eol(bs[p]):
                    p += 1
                continue
            var sp = _hi_match_str_prefix(bs, p, min(body_end, len(bs)))
            if sp[0]:
                p = _hi_skip_string_literal(
                    bs, p + sp[1], min(body_end, len(bs)), sp[2]
                )
                continue
            if (
                cb == UInt8(ord("("))
                or cb == UInt8(ord("["))
                or cb == UInt8(ord("{"))
            ):
                paren_depth += 1
            elif (
                cb == UInt8(ord(")"))
                or cb == UInt8(ord("]"))
                or cb == UInt8(ord("}"))
            ):
                if paren_depth > 0:
                    paren_depth -= 1
            p += 1
    return len(shadows) > 0


def _hi_resolve_local_receiver_type(
    src: String,
    fn_start: Int,
    call_start: Int,
    recv_name: String,
    owner_name: String,
) -> String:
    if fn_start < 0 or call_start <= fn_start or recv_name.byte_length() == 0:
        return String("")
    var locals_list = scan_block_locals(src, fn_start, call_start, owner_name)
    var i = len(locals_list) - 1
    while i >= 0:
        if (
            locals_list[i].name == recv_name
            and locals_list[i].type_name.byte_length() > 0
        ):
            return _hi_strip_generic_args(locals_list[i].type_name)
        i -= 1
    return String("")


def _hi_caller_matches_target(
    target_name: String,
    target_uri: String,
    target_mod: String,
    target_owner: String,
    target_is_mojoc: Bool,
    caller_uri: String,
    caller_mod: String,
    caller_owner: String,
    cs: _CallSite,
    caller_itree: ItemTree,
    caller_int: StringInterner,
    local_to_src: Dict[String, String],
    local_to_mod: Dict[String, String],
    wildcards: List[String],
    mut rctx: ResolverContext,
    include_roots: List[String],
    caller_fn_idx: Int = -1,
    caller_src: String = "",
    caller_body_start: Int = -1,
    caller_body_end: Int = -1,
    caller_fn_start: Int = -1,
) -> Bool:
    if cs.callee_name != target_name:
        if target_is_mojoc or target_owner.byte_length() > 0:
            return False
        if cs.qualifier.byte_length() > 0:
            return False
        if cs.callee_name not in local_to_src:
            return False

    # Same file direct match.
    if not target_is_mojoc and _hi_same_uri(caller_uri, target_uri):
        if target_owner.byte_length() > 0:
            if cs.qualifier == "self" and caller_owner == target_owner:
                return True
            if cs.qualifier == target_owner:
                return True
            if (
                cs.qualifier.byte_length() > 0
                and cs.qualifier != "."
                and caller_fn_start >= 0
            ):
                var recv_ty = _hi_resolve_local_receiver_type(
                    caller_src,
                    caller_fn_start,
                    cs.start_b,
                    cs.qualifier,
                    caller_owner,
                )
                if recv_ty == target_owner:
                    return True
            return False
        if cs.qualifier.byte_length() > 0:
            return False
        if (
            caller_body_start >= 0
            and caller_body_end > caller_body_start
            and _hi_body_shadows_name(
                caller_src,
                caller_body_start,
                caller_body_end,
                cs.start_b,
                cs.callee_name,
            )
        ):
            return False
        if cs.callee_name == target_name:
            return True
        # Fall through to `ResolverContext` for same-file renamed imports.

    # `mojoc://` target: accept free calls (or method calls) unless shadowed locally.
    if target_is_mojoc:
        if target_owner.byte_length() == 0 and cs.qualifier.byte_length() > 0:
            return False
        for i in range(len(caller_itree.items)):
            ref it = caller_itree.items[i]
            if (
                it.kind != ItemKind.IMPORT
                and caller_int.resolve(it.name) == target_name
            ):
                var shadows = it.parent_idx < 0
                if not shadows and caller_fn_idx >= 0:
                    var p_scope = caller_fn_idx
                    var p_depth = 0
                    while (
                        p_scope >= 0
                        and p_scope < len(caller_itree.items)
                        and p_depth < 64
                    ):
                        if caller_itree.items[p_scope].kind != ItemKind.FUNC:
                            break
                        if Int(it.parent_idx) == p_scope:
                            shadows = True
                            break
                        p_scope = Int(caller_itree.items[p_scope].parent_idx)
                        p_depth += 1
                if shadows:
                    return False
        if (
            cs.qualifier.byte_length() == 0
            and caller_body_start >= 0
            and caller_body_end > caller_body_start
            and _hi_body_shadows_name(
                caller_src,
                caller_body_start,
                caller_body_end,
                cs.start_b,
                target_name,
            )
        ):
            return False
        if cs.qualifier.byte_length() == 0:
            var mojoc_parts = _hi_parse_mojoc_uri_mod(target_uri)
            var eff_mod = (
                target_mod.copy() if target_mod.byte_length()
                > 0 else mojoc_parts[0]
            )
            var decl_stem = mojoc_parts[1]
            if case .some(src_name) = local_to_src.find(cs.callee_name):
                if src_name != target_name:
                    return False
                if case .some(imod) = local_to_mod.find(cs.callee_name):
                    if eff_mod.byte_length() > 0:
                        var ok_mod = (
                            imod == eff_mod
                            or eff_mod.startswith(String(imod, "."))
                            or (
                                decl_stem.byte_length() > 0
                                and imod == String(eff_mod, ".", decl_stem)
                            )
                        )
                        if not ok_mod:
                            return False
                    else:
                        if not (imod == "std" or imod.startswith("std.")):
                            return False
                else:
                    return False
            if caller_mod.byte_length() > 0:
                var sres_m = module_scope(rctx, caller_mod)
                if sres_m.is_known():
                    var rres_m = resolve_path(
                        rctx, sres_m.value.value(), cs.callee_name
                    )
                    if rres_m.is_known():
                        var m_syms = rres_m.value.value().copy()
                        for msi in range(len(m_syms)):
                            if m_syms[msi].source_kind == SYMBOL_ORIGIN_SOURCE:
                                return False
        return True

    # Cross-file workspace target: reject chained calls and locally shadowed free-fn calls.
    if cs.qualifier == ".":
        return False
    if (
        target_owner.byte_length() == 0
        and cs.qualifier.byte_length() == 0
        and caller_body_start >= 0
        and caller_body_end > caller_body_start
        and _hi_body_shadows_name(
            caller_src,
            caller_body_start,
            caller_body_end,
            cs.start_b,
            cs.callee_name,
        )
    ):
        return False
    var qual_segs = List[String]()
    if cs.qualifier.byte_length() > 0:
        qual_segs = _hi_split_dotted(cs.qualifier)
        if len(qual_segs) == 1:
            if case .some(src_name) = local_to_src.find(cs.qualifier):
                if case .some(qmod) = local_to_mod.find(cs.qualifier):
                    if target_owner.byte_length() > 0:
                        if src_name != target_owner:
                            if (
                                target_mod.byte_length() == 0
                                or qmod == target_mod
                            ):
                                return False
                        elif (
                            target_mod.byte_length() > 0 and qmod == target_mod
                        ):
                            return True
                        # Fall through to `ResolverContext` for re-exports / renamed aliases.
                    else:
                        # Fall through to `ResolverContext` to verify `SYMBOL_ORIGIN_MODULE`
                        # and reject structs shadowing submodules or static methods.
                        pass
                else:
                    return False
            elif (
                target_owner.byte_length() > 0 and cs.qualifier == target_owner
            ):
                var shadowed = False
                for ii in range(len(caller_itree.items)):
                    ref it = caller_itree.items[ii]
                    if (
                        it.parent_idx < 0
                        and it.kind != ItemKind.IMPORT
                        and caller_int.resolve(it.name) == target_owner
                    ):
                        shadowed = True
                        break
                if shadowed:
                    return False
                for wi in range(len(wildcards)):
                    if (
                        target_mod.byte_length() > 0
                        and wildcards[wi] == target_mod
                    ):
                        return True
            elif (
                target_owner.byte_length() > 0
                and cs.qualifier.byte_length() > 0
                and cs.qualifier != "."
                and cs.qualifier != "self"
                and caller_fn_start >= 0
            ):
                var recv_ty = _hi_resolve_local_receiver_type(
                    caller_src,
                    caller_fn_start,
                    cs.start_b,
                    cs.qualifier,
                    caller_owner,
                )
                if recv_ty.byte_length() > 0:
                    var recv_shadowed = False
                    for ii in range(len(caller_itree.items)):
                        ref it = caller_itree.items[ii]
                        if (
                            it.parent_idx < 0
                            and it.kind != ItemKind.IMPORT
                            and caller_int.resolve(it.name) == recv_ty
                        ):
                            recv_shadowed = True
                            break
                    if recv_shadowed:
                        return False
                    if case .some(rsrc) = local_to_src.find(recv_ty):
                        if case .some(rmod) = local_to_mod.find(recv_ty):
                            if (
                                rsrc == target_owner
                                and target_mod.byte_length() > 0
                                and rmod == target_mod
                            ):
                                return True
                    elif recv_ty == target_owner:
                        for wi in range(len(wildcards)):
                            if (
                                target_mod.byte_length() > 0
                                and wildcards[wi] == target_mod
                            ):
                                return True
                    if caller_mod.byte_length() > 0:
                        var sres_r = module_scope(rctx, caller_mod)
                        if sres_r.is_known():
                            var rres_r = resolve_path(
                                rctx, sres_r.value.value().copy(), recv_ty
                            )
                            if rres_r.is_known():
                                var rsyms = rres_r.value.value().copy()
                                for rsi in range(len(rsyms)):
                                    if (
                                        not _hi_sym_matches_target_decl(
                                            rctx,
                                            rsyms[rsi],
                                            target_uri,
                                            target_owner,
                                        )
                                        or not rsyms[rsi].decl_id.is_valid()
                                    ):
                                        continue
                                    var mres_r = lookup_member(
                                        rctx,
                                        rsyms[rsi].decl_id,
                                        cs.callee_name,
                                    )
                                    if mres_r.is_known():
                                        var msyms_r = (
                                            mres_r.value.value().copy()
                                        )
                                        for msi_r in range(len(msyms_r)):
                                            if _hi_sym_matches_target_decl(
                                                rctx,
                                                msyms_r[msi_r],
                                                target_uri,
                                                target_name,
                                            ):
                                                return True
    else:
        if target_owner.byte_length() > 0:
            return False
        if case .some(src_name) = local_to_src.find(cs.callee_name):
            if src_name != target_name:
                if target_mod.byte_length() == 0 or _hi_opt_str_eq(
                    local_to_mod.find(cs.callee_name), target_mod
                ):
                    return False
            elif case .some(imod) = local_to_mod.find(cs.callee_name):
                if target_mod.byte_length() == 0 or imod == target_mod:
                    var shadowed = False
                    for ii in range(len(caller_itree.items)):
                        ref it = caller_itree.items[ii]
                        if (
                            it.parent_idx < 0
                            and it.kind != ItemKind.IMPORT
                            and caller_int.resolve(it.name) == cs.callee_name
                        ):
                            shadowed = True
                            break
                    if shadowed:
                        return False
                    return True
                # Fall through to `ResolverContext` for re-exports / renamed aliases.
            else:
                return False
        else:
            var shadowed = False
            for ii in range(len(caller_itree.items)):
                ref it = caller_itree.items[ii]
                if (
                    it.parent_idx < 0
                    and it.kind != ItemKind.IMPORT
                    and caller_int.resolve(it.name) == target_name
                ):
                    shadowed = True
                    break
            if shadowed:
                return False
            for wi in range(len(wildcards)):
                if (
                    target_owner.byte_length() == 0
                    and target_mod.byte_length() > 0
                    and wildcards[wi] == target_mod
                ):
                    return True

    # Authoritative check via `ResolverContext` when import syntax wasn't enough.
    if caller_mod.byte_length() > 0:
        var sres = module_scope(rctx, caller_mod)
        if sres.is_known():
            var scope = sres.value.value().copy()
            if cs.qualifier.byte_length() == 0:
                if target_owner.byte_length() == 0:
                    var rres = resolve_path(rctx, scope, cs.callee_name)
                    if rres.is_known():
                        var syms = rres.value.value().copy()
                        for si in range(len(syms)):
                            if _hi_sym_matches_target_decl(
                                rctx, syms[si], target_uri, target_name
                            ):
                                return True
            elif cs.qualifier != "." and len(qual_segs) > 0:
                var rres0 = resolve_path(rctx, scope, qual_segs[0])
                if rres0.is_known():
                    var cur_syms = rres0.value.value().copy()
                    for qs_i in range(1, len(qual_segs)):
                        if len(cur_syms) == 0:
                            break
                        var next_syms = List[ResolvedSymbol]()
                        for si in range(len(cur_syms)):
                            if (
                                cur_syms[si].source_kind == SYMBOL_ORIGIN_MODULE
                                and cur_syms[si].target_module.byte_length() > 0
                            ):
                                var msres = module_scope(
                                    rctx, cur_syms[si].target_module
                                )
                                if msres.is_known():
                                    var sstep = resolve_path(
                                        rctx,
                                        msres.value.value().copy(),
                                        qual_segs[qs_i],
                                    )
                                    if sstep.is_known():
                                        var slist = sstep.value.value().copy()
                                        for li in range(len(slist)):
                                            next_syms.append(slist[li].copy())
                            elif cur_syms[si].decl_id.is_valid():
                                var lres = lookup_member(
                                    rctx, cur_syms[si].decl_id, qual_segs[qs_i]
                                )
                                if lres.is_known():
                                    var llist = lres.value.value().copy()
                                    for li in range(len(llist)):
                                        next_syms.append(llist[li].copy())
                        cur_syms = next_syms^
                    if len(cur_syms) > 0:
                        if target_owner.byte_length() > 0:
                            for si in range(len(cur_syms)):
                                if not _hi_sym_matches_target_decl(
                                    rctx,
                                    cur_syms[si],
                                    target_uri,
                                    target_owner,
                                ):
                                    continue
                                if not cur_syms[si].decl_id.is_valid():
                                    continue
                                var mres = lookup_member(
                                    rctx, cur_syms[si].decl_id, cs.callee_name
                                )
                                if mres.is_known():
                                    var msyms = mres.value.value().copy()
                                    for mi in range(len(msyms)):
                                        if _hi_sym_matches_target_decl(
                                            rctx,
                                            msyms[mi],
                                            target_uri,
                                            target_name,
                                        ):
                                            return True
                        else:
                            for si in range(len(cur_syms)):
                                if (
                                    cur_syms[si].source_kind
                                    == SYMBOL_ORIGIN_MODULE
                                    and cur_syms[si].target_module.byte_length()
                                    > 0
                                ):
                                    var msres = module_scope(
                                        rctx, cur_syms[si].target_module
                                    )
                                    if msres.is_known():
                                        var mres = resolve_path(
                                            rctx,
                                            msres.value.value().copy(),
                                            cs.callee_name,
                                        )
                                        if mres.is_known():
                                            var msyms = (
                                                mres.value.value().copy()
                                            )
                                            for mi in range(len(msyms)):
                                                if _hi_sym_matches_target_decl(
                                                    rctx,
                                                    msyms[mi],
                                                    target_uri,
                                                    target_name,
                                                ):
                                                    return True
    _ = include_roots
    return False


def _hi_opt_str_eq(opt: Optional[String], target: String) -> Bool:
    if case .some(s) = opt:
        return s == target
    return False


def _hi_skip_import_ws(bs: Span[UInt8, _], mut p: Int, n: Int, in_paren: Bool):
    while p < n:
        var b = bs[p]
        if _hi_is_hws(b):
            p += 1
        elif b == UInt8(ord("\\")) and p + 1 < n and _hi_is_eol(bs[p + 1]):
            p += 1
            while p < n and _hi_is_eol(bs[p]):
                p += 1
        elif in_paren and _hi_is_eol(b):
            p += 1
        elif in_paren and b == UInt8(ord("#")):
            while p < n and not _hi_is_eol(bs[p]):
                p += 1
        else:
            break


def _hi_scan_from_imports(src: String) -> List[Tuple[String, String, String]]:
    """Lightweight scanner returning `(mod_qname, source_name, alias_name)` for `from` imports.
    """
    var out = List[Tuple[String, String, String]]()
    var bs = src.as_bytes()
    var n = len(bs)
    var i = 0
    while i < n:
        var b = bs[i]
        if b == UInt8(ord("#")):
            while i < n and not _hi_is_eol(bs[i]):
                i += 1
            continue
        var sp = _hi_match_str_prefix(bs, i, n)
        if sp[0]:
            i = _hi_skip_string_literal(bs, i + sp[1], n, sp[2])
            continue
        if _hi_is_ident_start(b):
            var s = i
            i += 1
            while i < n and _hi_is_ident_char(bs[i]):
                i += 1
            var e = i
            if (
                e - s != 4
                or bs[s] != UInt8(ord("f"))
                or bs[s + 1] != UInt8(ord("r"))
                or bs[s + 2] != UInt8(ord("o"))
                or bs[s + 3] != UInt8(ord("m"))
            ):
                continue
            if s > 0 and (
                _hi_is_ident_char(bs[s - 1]) or bs[s - 1] == UInt8(ord("."))
            ):
                continue
            var p = e
            _hi_skip_import_ws(bs, p, n, False)
            var mod_s = p
            while p < n and (
                _hi_is_ident_char(bs[p]) or bs[p] == UInt8(ord("."))
            ):
                p += 1
            if p == mod_s:
                if p > e:
                    i = p
                continue
            var mod_q = String(src[byte=mod_s:p])
            _hi_skip_import_ws(bs, p, n, False)
            if (
                p + 6 > n
                or bs[p] != UInt8(ord("i"))
                or bs[p + 1] != UInt8(ord("m"))
                or bs[p + 2] != UInt8(ord("p"))
                or bs[p + 3] != UInt8(ord("o"))
                or bs[p + 4] != UInt8(ord("r"))
                or bs[p + 5] != UInt8(ord("t"))
                or (p + 6 < n and _hi_is_ident_char(bs[p + 6]))
            ):
                if p > e:
                    i = p
                continue
            p += 6
            _hi_skip_import_ws(bs, p, n, False)
            var in_paren = False
            if p < n and bs[p] == UInt8(ord("(")):
                in_paren = True
                p += 1
            while p < n:
                _hi_skip_import_ws(bs, p, n, in_paren)
                if p >= n:
                    break
                if in_paren and bs[p] == UInt8(ord(")")):
                    p += 1
                    break
                if bs[p] == UInt8(ord("*")):
                    p += 1
                    _hi_skip_import_ws(bs, p, n, in_paren)
                    if p < n and bs[p] == UInt8(ord(",")):
                        p += 1
                        continue
                    break
                if not _hi_is_ident_start(bs[p]):
                    break
                var ns = p
                p += 1
                while p < n and _hi_is_ident_char(bs[p]):
                    p += 1
                var src_name = String(src[byte=ns:p])
                var alias_name = src_name.copy()
                _hi_skip_import_ws(bs, p, n, in_paren)
                if (
                    p + 2 <= n
                    and bs[p] == UInt8(ord("a"))
                    and bs[p + 1] == UInt8(ord("s"))
                    and (p + 2 == n or not _hi_is_ident_char(bs[p + 2]))
                ):
                    p += 2
                    _hi_skip_import_ws(bs, p, n, in_paren)
                    if p < n and _hi_is_ident_start(bs[p]):
                        var as_s = p
                        p += 1
                        while p < n and _hi_is_ident_char(bs[p]):
                            p += 1
                        alias_name = String(src[byte=as_s:p])
                    _hi_skip_import_ws(bs, p, n, in_paren)
                out.append((mod_q.copy(), src_name^, alias_name^))
                if p < n and bs[p] == UInt8(ord(",")):
                    p += 1
                    continue
                if in_paren and p < n and bs[p] == UInt8(ord(")")):
                    p += 1
                break
            if p > e:
                i = p
            continue
        i += 1
    return out^


def _hi_mod_sym_matches_target(
    mut rctx: ResolverContext,
    mod_q: String,
    src_name: String,
    target_uri: String,
    target_name: String,
    mut cache: Dict[String, Bool],
) -> Bool:
    if (
        mod_q.byte_length() == 0
        or src_name.byte_length() == 0
        or mod_q == "std"
        or mod_q.startswith("std.")
        or mod_q.startswith(".")
    ):
        return False
    var key = String(mod_q, "::", src_name)
    if case .some(cached) = cache.find(key):
        return cached
    var matched = False
    var msres = module_scope(rctx, mod_q)
    if msres.is_known():
        var rres = resolve_path(rctx, msres.value.value().copy(), src_name)
        if rres.is_known():
            var syms = rres.value.value().copy()
            for si in range(len(syms)):
                if _hi_sym_matches_target_decl(
                    rctx, syms[si], target_uri, target_name
                ):
                    matched = True
                    break
    cache[key] = matched
    return matched


def _hi_rel_sym_matches_target(
    mut rctx: ResolverContext,
    caller_mod: String,
    local_name: String,
    target_uri: String,
    target_name: String,
) -> Bool:
    if caller_mod.byte_length() == 0 or local_name.byte_length() == 0:
        return False
    var sres = module_scope(rctx, caller_mod)
    if not sres.is_known():
        return False
    var rres = resolve_path(rctx, sres.value.value().copy(), local_name)
    if not rres.is_known():
        return False
    var syms = rres.value.value().copy()
    for si in range(len(syms)):
        if _hi_sym_matches_target_decl(rctx, syms[si], target_uri, target_name):
            return True
    return False


def compute_incoming_calls(
    item: LspCallHierarchyItem,
    workspace_files: List[WorkspaceFileDoc],
    mentions: Optional[MentionIndexSnapshot],
    mut rctx: ResolverContext,
    include_roots: List[String],
    base_image: Optional[FrozenBaseImage] = None,
    cancel: CancelToken = CancelToken.none(),
) -> List[LspCallHierarchyIncomingCall]:
    """Compute workspace callers of `item`, grouped by enclosing `ItemKind.FUNC`.
    """
    _ = base_image
    var out = List[LspCallHierarchyIncomingCall]()
    if cancel.is_cancelled() or item.name.byte_length() == 0:
        return out^

    var meta = _hi_parse_data_json(item.data_json)
    var target_mod = meta[0]
    var target_owner = meta[1]
    var target_is_mojoc = meta[2] or is_mojoc_uri(item.uri)
    if target_mod.byte_length() == 0:
        if target_is_mojoc:
            target_mod = _hi_module_name_for_mojoc_uri(item.uri)
        else:
            target_mod = _hi_module_name_for_path(item.uri, include_roots)

    var cand_indices = _hi_narrow_candidates(
        workspace_files,
        mentions,
        item.name,
        String("") if target_is_mojoc else item.uri,
    )
    var mod_sym_cache = Dict[String, Bool]()
    if not target_is_mojoc and target_owner.byte_length() == 0:
        var max_cands = min(len(workspace_files), MAX_HIERARCHY_FILES)
        if len(cand_indices) < max_cands:
            var in_cands = Set[Int]()
            for ci in range(len(cand_indices)):
                in_cands.add(cand_indices[ci])
            for fi in range(len(workspace_files)):
                if len(cand_indices) >= MAX_HIERARCHY_FILES:
                    break
                if (fi & 31) == 0 and cancel.is_cancelled():
                    return out^
                if fi in in_cands:
                    continue
                ref cand_wf = workspace_files[fi]
                if not ("from" in cand_wf.src):
                    continue
                var from_imps = _hi_scan_from_imports(cand_wf.src)
                var wmod_lazy = String("")
                var wmod_init = False
                var matched_alias = False
                for ii in range(len(from_imps)):
                    ref fimp = from_imps[ii]
                    if fimp[1].byte_length() == 0 or fimp[1] == "*":
                        continue
                    if (
                        target_mod.byte_length() > 0
                        and fimp[0] == target_mod
                        and fimp[1] == item.name
                    ):
                        matched_alias = True
                        break
                    if fimp[0].startswith("."):
                        if not wmod_init:
                            wmod_lazy = _hi_module_name_for_path(
                                cand_wf.path, include_roots
                            )
                            wmod_init = True
                        if _hi_rel_sym_matches_target(
                            rctx, wmod_lazy, fimp[2], item.uri, item.name
                        ):
                            matched_alias = True
                            break
                    elif _hi_mod_sym_matches_target(
                        rctx,
                        fimp[0],
                        fimp[1],
                        item.uri,
                        item.name,
                        mod_sym_cache,
                    ):
                        matched_alias = True
                        break
                if matched_alias:
                    in_cands.add(fi)
                    cand_indices.append(fi)

    for ci in range(len(cand_indices)):
        if cancel.is_cancelled() or len(out) >= MAX_INCOMING_CALLS:
            break
        var fi = cand_indices[ci]
        ref wf = workspace_files[fi]
        var wtree = parse_source(wf.src, PARSE_LAZY_DECL)
        var wint = StringInterner()
        var witree = extract_item_tree_from_tree(
            FileId(UInt32(fi)), wtree, wint
        )
        var offsets = compute_item_byte_offsets(wtree, witree)
        var wli = FileLineIndex(wf.src)
        var wmod = _hi_module_name_for_path(wf.path, include_roots)
        var imp_info = _hi_extract_import_aliases(wtree.arena[], wtree.root)

        var allowed_callees = Set[String]()
        allowed_callees.add(item.name.copy())
        if not target_is_mojoc and target_owner.byte_length() == 0:
            for kv in imp_info[0].items():
                if kv.key == item.name:
                    continue
                if case .some(qmod) = imp_info[1].find(kv.key):
                    if (
                        target_mod.byte_length() > 0
                        and kv.value == item.name
                        and qmod == target_mod
                    ):
                        allowed_callees.add(kv.key.copy())
                    elif qmod.startswith("."):
                        if _hi_rel_sym_matches_target(
                            rctx, wmod, kv.key, item.uri, item.name
                        ):
                            allowed_callees.add(kv.key.copy())
                    elif _hi_mod_sym_matches_target(
                        rctx,
                        qmod,
                        kv.value,
                        item.uri,
                        item.name,
                        mod_sym_cache,
                    ):
                        allowed_callees.add(kv.key.copy())
        var scan_filter = item.name.copy() if len(
            allowed_callees
        ) == 1 else String("")

        var caller_idx_to_out = Dict[Int, Int]()
        for ii in range(len(witree.items)):
            if cancel.is_cancelled():
                return out^
            ref it = witree.items[ii]
            if it.kind != ItemKind.FUNC:
                continue
            var body_span = _hi_find_func_body_span(
                wtree.arena[], it.node_handle, offsets[ii]
            )
            if body_span[1] <= body_span[0]:
                continue
            var calls = _scan_calls_in_span(
                wf.src, body_span[0], body_span[1], cancel, scan_filter
            )
            if len(calls) == 0:
                continue
            var caller_owner = _hi_item_parent_name(witree, wint, ii)
            for ki in range(len(calls)):
                ref cs = calls[ki]
                if (
                    len(allowed_callees) > 1
                    and cs.callee_name not in allowed_callees
                ):
                    continue
                if not _hi_caller_matches_target(
                    item.name,
                    item.uri,
                    target_mod,
                    target_owner,
                    target_is_mojoc,
                    wf.uri,
                    wmod,
                    caller_owner,
                    cs,
                    witree,
                    wint,
                    imp_info[0],
                    imp_info[1],
                    imp_info[2],
                    rctx,
                    include_roots,
                    caller_fn_idx=ii,
                    caller_src=wf.src,
                    caller_body_start=body_span[0],
                    caller_body_end=body_span[1],
                    caller_fn_start=Int(offsets[ii]),
                ):
                    continue
                var call_rng = wli.utf16_range(
                    wf.src, UInt32(cs.start_b), UInt32(cs.end_b)
                )
                if case .some(existing_pos) = caller_idx_to_out.find(ii):
                    _hi_append_unique_range(
                        out[existing_pos].from_ranges, call_rng
                    )
                else:
                    if len(out) >= MAX_INCOMING_CALLS:
                        break
                    var from_item = _hi_make_call_item_from_local(
                        wf.uri,
                        wf.src,
                        wli,
                        wtree,
                        witree,
                        wint,
                        offsets,
                        ii,
                        wmod,
                    )
                    var rngs = List[LspRange]()
                    rngs.append(call_rng)
                    caller_idx_to_out[ii] = len(out)
                    out.append(LspCallHierarchyIncomingCall(from_item^, rngs^))
    return out^


def compute_outgoing_calls_with_stubs(
    item: LspCallHierarchyItem,
    src: String,
    line_index: FileLineIndex,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    mut rctx: ResolverContext,
    include_roots: List[String],
    module_name: String = "",
    base_image: Optional[FrozenBaseImage] = None,
    cancel: CancelToken = CancelToken.none(),
) -> Tuple[List[LspCallHierarchyOutgoingCall], List[Tuple[String, String]]]:
    """Compute callees invoked by `item`'s body plus synthesized `mojoc://` virtual stubs.
    """
    var out = List[LspCallHierarchyOutgoingCall]()
    var stubs = List[Tuple[String, String]]()
    if cancel.is_cancelled():
        return (out^, stubs^)

    var meta = _hi_parse_data_json(item.data_json)
    var is_mojoc = meta[2] or is_mojoc_uri(item.uri)
    if is_mojoc:
        # Synthesized `.mojoc` stubs have no source body.
        return (out^, stubs^)

    var offsets = compute_item_byte_offsets(tree, item_tree)
    var func_idx = meta[4]
    if (
        func_idx < 0
        or func_idx >= len(item_tree.items)
        or item_tree.items[func_idx].kind != ItemKind.FUNC
        or interner.resolve(item_tree.items[func_idx].name) != item.name
    ):
        func_idx = -1
        var sel_off_opt = line_index.try_byte_offset_from_utf16(
            src, item.selection_range.start
        )
        if sel_off_opt:
            func_idx = _hi_find_enclosing_func_idx(
                tree, item_tree, offsets, Int(sel_off_opt.value())
            )
        if func_idx < 0:
            for i in range(len(item_tree.items)):
                if (
                    item_tree.items[i].kind == ItemKind.FUNC
                    and interner.resolve(item_tree.items[i].name) == item.name
                ):
                    func_idx = i
                    break
    if func_idx < 0:
        return (out^, stubs^)

    var body_span = _hi_find_func_body_span(
        tree.arena[], item_tree.items[func_idx].node_handle, offsets[func_idx]
    )
    if body_span[1] <= body_span[0]:
        return (out^, stubs^)

    var calls = _scan_calls_in_span(src, body_span[0], body_span[1], cancel)
    if len(calls) == 0 or cancel.is_cancelled():
        return (out^, stubs^)

    var eff_mod = (
        module_name.copy() if module_name.byte_length()
        > 0 else _hi_module_name_for_path(item.uri, include_roots)
    )
    var enc_parent = Int(item_tree.items[func_idx].parent_idx)
    var key_to_out = Dict[String, Int]()
    var scope_opt: Optional[ModuleScope] = None
    var scope_mod = eff_mod.copy() if eff_mod.byte_length() > 0 else String(
        PRELUDE_MODULE_NAME
    )
    var sres = module_scope(rctx, scope_mod)
    if sres.is_known():
        scope_opt = Optional(sres.value.value().copy())

    for ci in range(len(calls)):
        if cancel.is_cancelled() or len(out) >= MAX_OUTGOING_CALLS:
            break
        ref cs = calls[ci]
        var call_rng = line_index.utf16_range(
            src, UInt32(cs.start_b), UInt32(cs.end_b)
        )
        var dedup_key = String(cs.qualifier, "::", cs.callee_name)
        if case .some(existing_idx) = key_to_out.find(dedup_key):
            _hi_append_unique_range(out[existing_idx].from_ranges, call_rng)
            continue

        var target_item: Optional[LspCallHierarchyItem] = None

        # 1. Local file match (free function/type or `self.method`).
        if cs.qualifier.byte_length() == 0:
            for i in range(len(item_tree.items)):
                ref it = item_tree.items[i]
                if (
                    it.parent_idx < 0
                    and (
                        it.kind == ItemKind.FUNC
                        or it.kind == ItemKind.STRUCT
                        or it.kind == ItemKind.ENUM
                        or it.kind == ItemKind.UNION
                    )
                    and interner.resolve(it.name) == cs.callee_name
                ):
                    target_item = Optional(
                        _hi_make_call_item_from_local(
                            item.uri,
                            src,
                            line_index,
                            tree,
                            item_tree,
                            interner,
                            offsets,
                            i,
                            eff_mod,
                        )
                    )
                    break
        elif cs.qualifier == "self" and enc_parent >= 0:
            for i in range(len(item_tree.items)):
                ref it = item_tree.items[i]
                if (
                    Int(it.parent_idx) == enc_parent
                    and it.kind == ItemKind.FUNC
                    and interner.resolve(it.name) == cs.callee_name
                ):
                    target_item = Optional(
                        _hi_make_call_item_from_local(
                            item.uri,
                            src,
                            line_index,
                            tree,
                            item_tree,
                            interner,
                            offsets,
                            i,
                            eff_mod,
                        )
                    )
                    break

        # 1b. Local typed non-`self` receiver (`a: NbImpl; a.run_nb()`).
        if (
            not target_item
            and cs.qualifier.byte_length() > 0
            and cs.qualifier != "self"
            and cs.qualifier != "."
        ):
            var enc_owner = _hi_item_parent_name(item_tree, interner, func_idx)
            var recv_ty = _hi_resolve_local_receiver_type(
                src, Int(offsets[func_idx]), cs.start_b, cs.qualifier, enc_owner
            )
            if recv_ty.byte_length() > 0:
                for i in range(len(item_tree.items)):
                    ref it = item_tree.items[i]
                    if (
                        it.kind == ItemKind.STRUCT
                        or it.kind == ItemKind.TRAIT
                        or it.kind == ItemKind.ENUM
                        or it.kind == ItemKind.UNION
                        or it.kind == ItemKind.EXTENSION
                    ) and _hi_strip_generic_args(
                        interner.resolve(it.name)
                    ) == recv_ty:
                        for j in range(len(item_tree.items)):
                            ref mt = item_tree.items[j]
                            if (
                                Int(mt.parent_idx) == i
                                and mt.kind == ItemKind.FUNC
                                and interner.resolve(mt.name) == cs.callee_name
                            ):
                                target_item = Optional(
                                    _hi_make_call_item_from_local(
                                        item.uri,
                                        src,
                                        line_index,
                                        tree,
                                        item_tree,
                                        interner,
                                        offsets,
                                        j,
                                        eff_mod,
                                    )
                                )
                                break
                        if target_item:
                            break
                if not target_item:
                    if case .some(ref scope) = scope_opt:
                        var qres_r = resolve_path(rctx, scope, recv_ty)
                        if qres_r.is_known():
                            var qsyms_r = qres_r.value.value().copy()
                            if (
                                len(qsyms_r) > 0
                                and qsyms_r[0].decl_id.is_valid()
                            ):
                                var mres_r = lookup_member(
                                    rctx, qsyms_r[0].decl_id, cs.callee_name
                                )
                                if mres_r.is_known():
                                    var msyms_r = mres_r.value.value().copy()
                                    for mi in range(len(msyms_r)):
                                        target_item = (
                                            _hi_call_item_for_resolved_symbol(
                                                rctx,
                                                msyms_r[mi],
                                                cs.callee_name,
                                                include_roots,
                                                base_image,
                                                stubs,
                                            )
                                        )
                                        if target_item:
                                            break

        # 2. Cross-file & stdlib resolution via `ResolverContext`.
        if not target_item:
            if case .some(ref scope) = scope_opt:
                if cs.qualifier.byte_length() > 0 and cs.qualifier != ".":
                    var qres = resolve_path(rctx, scope, cs.qualifier)
                    if qres.is_known():
                        var qsyms = qres.value.value().copy()
                        if len(qsyms) > 0:
                            var mres = lookup_member(
                                rctx, qsyms[0].decl_id, cs.callee_name
                            )
                            if mres.is_known():
                                var msyms = mres.value.value().copy()
                                for mi in range(len(msyms)):
                                    target_item = (
                                        _hi_call_item_for_resolved_symbol(
                                            rctx,
                                            msyms[mi],
                                            cs.callee_name,
                                            include_roots,
                                            base_image,
                                            stubs,
                                        )
                                    )
                                    if target_item:
                                        break
                elif cs.qualifier.byte_length() == 0:
                    var rres = resolve_path(rctx, scope, cs.callee_name)
                    if rres.is_known():
                        var syms = rres.value.value().copy()
                        for si in range(len(syms)):
                            target_item = _hi_call_item_for_resolved_symbol(
                                rctx,
                                syms[si],
                                cs.callee_name,
                                include_roots,
                                base_image,
                                stubs,
                            )
                            if target_item:
                                break

        # 3. Fallback global lookup in `FrozenBaseImage` (for prelude builtins like `len`).
        if not target_item and cs.qualifier.byte_length() == 0:
            if case .some(img) = base_image:
                var matches = img.lookup_decls_by_name_global(cs.callee_name)
                for mi in range(len(matches)):
                    var did = _hi_follow_base_alias_chain(img, matches[mi].raw)
                    if case .some(rec) = img.decl_record(did):
                        if _hi_is_callable_core(rec.kind):
                            target_item = Optional(
                                _hi_make_call_item_from_base(img, did, stubs)
                            )
                            break

        if case .some(t_it) = target_item:
            # Merge by canonical target `(uri, name, sel_line)` too.
            var canon_key = String(
                t_it.uri,
                "|",
                t_it.name,
                "|",
                t_it.selection_range.start.line,
            )
            if case .some(existing_pos) = key_to_out.find(canon_key):
                _hi_append_unique_range(out[existing_pos].from_ranges, call_rng)
                key_to_out[dedup_key] = existing_pos
            else:
                var rngs = List[LspRange]()
                rngs.append(call_rng)
                var pos_idx = len(out)
                key_to_out[dedup_key] = pos_idx
                key_to_out[canon_key] = pos_idx
                out.append(LspCallHierarchyOutgoingCall(t_it.copy(), rngs^))

    return (out^, stubs^)


def compute_outgoing_calls(
    item: LspCallHierarchyItem,
    src: String,
    line_index: FileLineIndex,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    mut rctx: ResolverContext,
    include_roots: List[String],
    module_name: String = "",
    base_image: Optional[FrozenBaseImage] = None,
    cancel: CancelToken = CancelToken.none(),
) -> List[LspCallHierarchyOutgoingCall]:
    """Compute callees invoked by `item`'s body."""
    return compute_outgoing_calls_with_stubs(
        item,
        src,
        line_index,
        tree,
        item_tree,
        interner,
        rctx,
        include_roots,
        module_name,
        base_image,
        cancel,
    )[0].copy()


# ---------------------------------------------------------------------------
# 2. Type Hierarchy Public API
# ---------------------------------------------------------------------------


def _hi_append_unique_type_item(
    mut out: List[LspTypeHierarchyItem], item: LspTypeHierarchyItem
):
    for i in range(len(out)):
        if (
            out[i].name == item.name
            and _hi_same_uri(out[i].uri, item.uri)
            and out[i].selection_range.start.line
            == item.selection_range.start.line
        ):
            return
    out.append(item.copy())


def prepare_type_hierarchy_with_stubs(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    pos: LspPosition,
    mut rctx: ResolverContext,
    include_roots: List[String],
    module_name: String = "",
    base_image: Optional[FrozenBaseImage] = None,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
    cancel: CancelToken = CancelToken.none(),
) -> Tuple[List[LspTypeHierarchyItem], List[Tuple[String, String]]]:
    """Prepare `TypeHierarchyItem[]` at `pos` plus synthesized `mojoc://` virtual stubs.
    """
    var items = List[LspTypeHierarchyItem]()
    var stubs = List[Tuple[String, String]]()
    if cancel.is_cancelled():
        return (items^, stubs^)
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return (items^, stubs^)
    var byte_off = Int(off_opt.value())
    var ident_info = _hi_extract_ident_at_byte(src, byte_off, ml_spans_opt)
    var name = _hi_strip_generic_args(ident_info[0])
    if name.byte_length() == 0 or _hi_is_mojo_keyword(name):
        return (items^, stubs^)

    var eff_mod = (
        module_name.copy() if module_name.byte_length()
        > 0 else _hi_module_name_for_path(uri, include_roots)
    )
    var offsets = compute_item_byte_offsets(tree, item_tree)

    # 1. Local declaration match.
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if not _hi_is_type_decl_item(it.kind):
            continue
        var iname = _hi_strip_generic_args(interner.resolve(it.name))
        if iname == name:
            items.append(
                _hi_make_type_item_from_local(
                    uri,
                    src,
                    line_index,
                    tree,
                    item_tree,
                    interner,
                    offsets,
                    i,
                    eff_mod,
                )
            )
            return (items^, stubs^)

    # 2. Resolve via `ResolverContext` (imported workspace type or stdlib type/trait).
    var scope_mod = eff_mod.copy() if eff_mod.byte_length() > 0 else String(
        PRELUDE_MODULE_NAME
    )
    var sres = module_scope(rctx, scope_mod)
    if sres.is_known():
        var rres = resolve_path(rctx, sres.value.value(), name)
        if rres.is_known():
            var syms = rres.value.value().copy()
            for si in range(len(syms)):
                if case .some(ti) = _hi_type_item_for_resolved_symbol(
                    rctx, syms[si], name, include_roots, base_image, stubs
                ):
                    items.append(ti.copy())
                    return (items^, stubs^)

    # 3. Fallback: `FrozenBaseImage` nominal type/trait lookup.
    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(name)
        for mi in range(len(matches)):
            var did = _hi_follow_base_alias_chain(img, matches[mi].raw)
            if case .some(rec) = img.decl_record(did):
                if _hi_is_type_decl_core(rec.kind):
                    items.append(_hi_make_type_item_from_base(img, did, stubs))
                    return (items^, stubs^)

    return (items^, stubs^)


def prepare_type_hierarchy(
    uri: String,
    src: String,
    line_index: FileLineIndex,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    pos: LspPosition,
    mut rctx: ResolverContext,
    include_roots: List[String],
    module_name: String = "",
    base_image: Optional[FrozenBaseImage] = None,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
    cancel: CancelToken = CancelToken.none(),
) -> List[LspTypeHierarchyItem]:
    """Prepare `TypeHierarchyItem[]` at `pos`."""
    return prepare_type_hierarchy_with_stubs(
        uri,
        src,
        line_index,
        tree,
        item_tree,
        interner,
        pos,
        rctx,
        include_roots,
        module_name,
        base_image,
        ml_spans_opt,
        cancel,
    )[0].copy()


def _hi_resolve_base_type_item(
    base_name: String,
    cur_uri: String,
    cur_mod: String,
    workspace_files: List[WorkspaceFileDoc],
    mut rctx: ResolverContext,
    include_roots: List[String],
    base_image: Optional[FrozenBaseImage],
    local_to_src: Dict[String, String],
    mut stubs: List[Tuple[String, String]],
) -> Optional[LspTypeHierarchyItem]:
    var resolved_name = base_name.copy()
    if case .some(src_nm) = local_to_src.find(base_name):
        resolved_name = src_nm.copy()

    # 1. Check same file first.
    for fi in range(len(workspace_files)):
        ref wf = workspace_files[fi]
        if not _hi_same_uri(wf.uri, cur_uri):
            continue
        var wt = parse_source(wf.src, PARSE_LAZY_DECL)
        var wi = StringInterner()
        var wit = extract_item_tree_from_tree(FileId(UInt32(fi)), wt, wi)
        var offs = compute_item_byte_offsets(wt, wit)
        var wli = FileLineIndex(wf.src)
        for ii in range(len(wit.items)):
            ref it = wit.items[ii]
            if (
                not _hi_is_type_decl_item(it.kind)
                or it.kind == ItemKind.EXTENSION
            ):
                continue
            if _hi_strip_generic_args(wi.resolve(it.name)) == base_name:
                return Optional(
                    _hi_make_type_item_from_local(
                        wf.uri, wf.src, wli, wt, wit, wi, offs, ii, cur_mod
                    )
                )
        break

    # 2. Resolve via `ResolverContext`.
    var scope_mod = cur_mod.copy() if cur_mod.byte_length() > 0 else String(
        PRELUDE_MODULE_NAME
    )
    var sres = module_scope(rctx, scope_mod)
    if sres.is_known():
        var rres = resolve_path(rctx, sres.value.value(), base_name)
        if rres.is_known():
            var syms = rres.value.value().copy()
            for si in range(len(syms)):
                if case .some(ti) = _hi_type_item_for_resolved_symbol(
                    rctx,
                    syms[si],
                    resolved_name,
                    include_roots,
                    base_image,
                    stubs,
                ):
                    return Optional(ti.copy())

    # 3. Fallback: search workspace files for declaration matching `resolved_name`.
    for fi in range(len(workspace_files)):
        ref wf = workspace_files[fi]
        if _hi_same_uri(wf.uri, cur_uri):
            continue
        var wt = parse_source(wf.src, PARSE_LAZY_DECL)
        var wi = StringInterner()
        var wit = extract_item_tree_from_tree(FileId(UInt32(fi)), wt, wi)
        var offs = compute_item_byte_offsets(wt, wit)
        var wli = FileLineIndex(wf.src)
        var wmod = _hi_module_name_for_path(wf.path, include_roots)
        for ii in range(len(wit.items)):
            ref it = wit.items[ii]
            if (
                not _hi_is_type_decl_item(it.kind)
                or it.kind == ItemKind.EXTENSION
            ):
                continue
            if _hi_strip_generic_args(wi.resolve(it.name)) == resolved_name:
                return Optional(
                    _hi_make_type_item_from_local(
                        wf.uri, wf.src, wli, wt, wit, wi, offs, ii, wmod
                    )
                )

    # 4. Fallback: `FrozenBaseImage` preferring `TRAIT`.
    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(resolved_name)
        for mi in range(len(matches)):
            var did = _hi_follow_base_alias_chain(img, matches[mi].raw)
            if case .some(rec) = img.decl_record(did):
                if rec.kind == CoreDeclKind.TRAIT.code:
                    return Optional(
                        _hi_make_type_item_from_base(img, did, stubs)
                    )
        for mi in range(len(matches)):
            var did = _hi_follow_base_alias_chain(img, matches[mi].raw)
            if case .some(rec) = img.decl_record(did):
                if _hi_is_type_decl_core(rec.kind):
                    return Optional(
                        _hi_make_type_item_from_base(img, did, stubs)
                    )
    return None


def compute_type_supertypes_with_stubs(
    item: LspTypeHierarchyItem,
    workspace_files: List[WorkspaceFileDoc],
    mentions: Optional[MentionIndexSnapshot],
    mut rctx: ResolverContext,
    include_roots: List[String],
    base_image: Optional[FrozenBaseImage] = None,
    cancel: CancelToken = CancelToken.none(),
) -> Tuple[List[LspTypeHierarchyItem], List[Tuple[String, String]]]:
    """Compute direct supertypes / parent traits of `item` plus `mojoc://` virtual stubs.
    """
    var out = List[LspTypeHierarchyItem]()
    var stubs = List[Tuple[String, String]]()
    if cancel.is_cancelled() or item.name.byte_length() == 0:
        return (out^, stubs^)

    var meta = _hi_parse_data_json(item.data_json)
    var cur_mod = meta[0]
    var canon_name = _hi_strip_generic_args(
        meta[1] if meta[1].byte_length() > 0 else item.name
    )
    var is_mojoc = meta[2] or is_mojoc_uri(item.uri)

    # `mojoc://` item: O(log N) lookup via `FrozenBaseImage.conformances_for_subject`.
    if is_mojoc:
        if case .some(img) = base_image:
            var subject_id = meta[3]
            if subject_id == INVALID_RAW_ID:
                var found = img.lookup_decls_by_name_global(canon_name)
                if len(found) > 0:
                    subject_id = found[0].raw
            if subject_id != INVALID_RAW_ID:
                subject_id = _hi_follow_base_alias_chain(img, subject_id)
                var cfs = img.conformances_for_subject(subject_id)
                var seen_traits = Set[UInt32]()
                for ci in range(len(cfs)):
                    if (
                        cancel.is_cancelled()
                        or len(out) >= MAX_HIERARCHY_RESULTS
                    ):
                        break
                    var ent = cfs[ci]
                    if (
                        ent.kind != UInt32(CONF_PARENT_TRAIT)
                        and ent.kind != UInt32(CONF_IMPLEMENTS)
                        and ent.kind != UInt32(CONF_CONDITIONAL)
                    ):
                        continue
                    var tid = _hi_follow_base_alias_chain(img, ent.trait_decl)
                    if tid in seen_traits:
                        continue
                    seen_traits.add(tid)
                    if case .some(trec) = img.decl_record(tid):
                        if _hi_is_type_decl_core(trec.kind):
                            _hi_append_unique_type_item(
                                out,
                                _hi_make_type_item_from_base(img, tid, stubs),
                            )
                # Also check `extension:<subject_name>` records in `FrozenBaseImage`.
                var ext_name = String("extension:", canon_name)
                var ext_cands = img.lookup_decls_by_name_global(ext_name)
                for ei in range(len(ext_cands)):
                    if (
                        cancel.is_cancelled()
                        or len(out) >= MAX_HIERARCHY_RESULTS
                    ):
                        break
                    if case .some(erec) = img.decl_record(ext_cands[ei].raw):
                        if erec.kind != CoreDeclKind.EXTENSION.code:
                            continue
                        var ecfs = img.decl_conformances(ext_cands[ei].raw)
                        for ci in range(len(ecfs)):
                            if len(out) >= MAX_HIERARCHY_RESULTS:
                                break
                            var tid = _hi_follow_base_alias_chain(
                                img, ecfs[ci].trait_decl
                            )
                            if tid in seen_traits:
                                continue
                            seen_traits.add(tid)
                            if case .some(trec) = img.decl_record(tid):
                                if _hi_is_type_decl_core(trec.kind):
                                    _hi_append_unique_type_item(
                                        out,
                                        _hi_make_type_item_from_base(
                                            img, tid, stubs
                                        ),
                                    )
        return (out^, stubs^)

    # Workspace type: extract direct bases via `parse_nominal_info_from_cst`.
    if cur_mod.byte_length() == 0:
        cur_mod = _hi_module_name_for_path(item.uri, include_roots)

    var base_names = List[String]()
    var seen_bases = Set[String]()
    var local_to_src = Dict[String, String]()

    for fi in range(len(workspace_files)):
        if cancel.is_cancelled():
            return (out^, stubs^)
        ref wf = workspace_files[fi]
        if not _hi_same_uri(wf.uri, item.uri):
            continue
        var wt = parse_source(wf.src, PARSE_LAZY_DECL)
        var wi = StringInterner()
        var wit = extract_item_tree_from_tree(FileId(UInt32(fi)), wt, wi)
        var imp_info = _hi_extract_import_aliases(wt.arena[], wt.root)
        local_to_src = imp_info[0].copy()
        for ii in range(len(wit.items)):
            ref it = wit.items[ii]
            if (
                not _hi_is_type_decl_item(it.kind)
                or it.kind == ItemKind.EXTENSION
            ):
                continue
            var iname = _hi_strip_generic_args(wi.resolve(it.name))
            if iname != canon_name:
                continue
            var bases = parse_nominal_direct_bases(wt.arena[], it, iname)
            for bi in range(len(bases)):
                if bases[bi] not in seen_bases:
                    seen_bases.add(bases[bi].copy())
                    base_names.append(bases[bi].copy())
        break

    # Also collect direct conformances declared via `__extension <Type>(...)` in workspace.
    var ext_cands = _hi_narrow_candidates(
        workspace_files, mentions, canon_name, item.uri
    )
    for ci in range(len(ext_cands)):
        if cancel.is_cancelled():
            return (out^, stubs^)
        var fi = ext_cands[ci]
        ref wf = workspace_files[fi]
        var wt = parse_source(wf.src, PARSE_LAZY_DECL)
        var wi = StringInterner()
        var wit = extract_item_tree_from_tree(FileId(UInt32(fi)), wt, wi)
        for ii in range(len(wit.items)):
            ref it = wit.items[ii]
            if it.kind != ItemKind.EXTENSION:
                continue
            var raw_nm = wi.resolve(it.name)
            var info = parse_nominal_info_from_cst(wt.arena[], it, raw_nm)
            if _hi_strip_generic_args(info.name) != canon_name:
                continue
            for bi in range(len(info.conformances)):
                ref cf = info.conformances[bi]
                if cf.is_negated:
                    continue
                var bn = _hi_strip_generic_args(cf.trait_name)
                if bn.byte_length() > 0 and bn not in seen_bases:
                    seen_bases.add(bn.copy())
                    base_names.append(bn^)

    for bi in range(len(base_names)):
        if cancel.is_cancelled() or len(out) >= MAX_HIERARCHY_RESULTS:
            break
        if case .some(ti) = _hi_resolve_base_type_item(
            base_names[bi],
            item.uri,
            cur_mod,
            workspace_files,
            rctx,
            include_roots,
            base_image,
            local_to_src,
            stubs,
        ):
            _hi_append_unique_type_item(out, ti)

    return (out^, stubs^)


def compute_type_supertypes(
    item: LspTypeHierarchyItem,
    workspace_files: List[WorkspaceFileDoc],
    mentions: Optional[MentionIndexSnapshot],
    mut rctx: ResolverContext,
    include_roots: List[String],
    base_image: Optional[FrozenBaseImage] = None,
    cancel: CancelToken = CancelToken.none(),
) -> List[LspTypeHierarchyItem]:
    """Compute direct supertypes / parent traits of `item`."""
    return compute_type_supertypes_with_stubs(
        item,
        workspace_files,
        mentions,
        rctx,
        include_roots,
        base_image,
        cancel,
    )[0].copy()


def compute_type_subtypes_with_stubs(
    item: LspTypeHierarchyItem,
    workspace_files: List[WorkspaceFileDoc],
    mentions: Optional[MentionIndexSnapshot],
    mut rctx: ResolverContext,
    include_roots: List[String],
    base_image: Optional[FrozenBaseImage] = None,
    cancel: CancelToken = CancelToken.none(),
) -> Tuple[List[LspTypeHierarchyItem], List[Tuple[String, String]]]:
    """Compute workspace subtypes (structs, traits, enums, unions, extensions) and capped `FrozenBaseImage` subtypes.
    """
    var out = List[LspTypeHierarchyItem]()
    var stubs = List[Tuple[String, String]]()
    if cancel.is_cancelled() or item.name.byte_length() == 0:
        return (out^, stubs^)

    var meta = _hi_parse_data_json(item.data_json)
    var canon_name = _hi_strip_generic_args(
        meta[1] if meta[1].byte_length() > 0 else item.name
    )
    var is_mojoc = meta[2] or is_mojoc_uri(item.uri)

    # 1. Workspace subtypes FIRST so user types are never evicted by the stdlib cap.
    var cand_indices = _hi_narrow_candidates(
        workspace_files,
        mentions,
        canon_name,
        String("") if is_mojoc else item.uri,
    )
    for ci in range(len(cand_indices)):
        if cancel.is_cancelled():
            return (out^, stubs^)
        var fi = cand_indices[ci]
        ref wf = workspace_files[fi]
        var wt = parse_source(wf.src, PARSE_LAZY_DECL)
        var wi = StringInterner()
        var wit = extract_item_tree_from_tree(FileId(UInt32(fi)), wt, wi)
        var offs = compute_item_byte_offsets(wt, wit)
        var wli = FileLineIndex(wf.src)
        var wmod = _hi_module_name_for_path(wf.path, include_roots)
        var imp_info = _hi_extract_import_aliases(wt.arena[], wt.root)
        ref local_to_src = imp_info[0]
        for ii in range(len(wit.items)):
            if cancel.is_cancelled():
                return (out^, stubs^)
            ref it = wit.items[ii]
            if not _hi_is_type_decl_item(it.kind):
                continue
            var raw_name = wi.resolve(it.name)
            var bases = parse_nominal_direct_bases(wt.arena[], it, raw_name)
            var matched = False
            for bi in range(len(bases)):
                var bn = bases[bi]
                if bn == canon_name:
                    matched = True
                    break
                if case .some(src_nm) = local_to_src.find(bn):
                    if _hi_strip_generic_args(src_nm) == canon_name:
                        matched = True
                        break
            if matched:
                _hi_append_unique_type_item(
                    out,
                    _hi_make_type_item_from_local(
                        wf.uri, wf.src, wli, wt, wit, wi, offs, ii, wmod
                    ),
                )

    # 2. `FrozenBaseImage` conformance linear scan (capped at MAX_HIERARCHY_RESULTS).
    var check_base = is_mojoc
    if not check_base:
        if base_image:
            var ws_mod = meta[0].copy() if meta[
                0
            ].byte_length() > 0 else _hi_module_name_for_path(
                item.uri, include_roots
            )
            if ws_mod.byte_length() > 0:
                var sres = module_scope(rctx, ws_mod)
                if sres.is_known():
                    var rres = resolve_path(
                        rctx, sres.value.value(), canon_name
                    )
                    if rres.is_known():
                        var syms = rres.value.value().copy()
                        for si in range(len(syms)):
                            if syms[si].source_kind == SYMBOL_ORIGIN_BASE:
                                check_base = True
                                break

    if check_base:
        if case .some(img) = base_image:
            var tset = Set[UInt32]()
            if meta[3] != INVALID_RAW_ID and is_mojoc:
                tset.add(_hi_follow_base_alias_chain(img, meta[3]))
            var tmatches = img.lookup_decls_by_name_global(canon_name)
            for ti in range(len(tmatches)):
                var did = _hi_follow_base_alias_chain(img, tmatches[ti].raw)
                if case .some(rec) = img.decl_record(did):
                    if rec.kind == CoreDeclKind.TRAIT.code:
                        tset.add(did)
            if len(tset) > 0:
                var cidx = img.conformance_index()
                var base_added = 0
                for ci in range(len(cidx)):
                    if (ci & 63) == 0 and cancel.is_cancelled():
                        return (out^, stubs^)
                    if base_added >= MAX_HIERARCHY_RESULTS:
                        break
                    var ent = cidx[ci]
                    if ent.trait_decl not in tset:
                        continue
                    if (
                        ent.kind != UInt32(CONF_PARENT_TRAIT)
                        and ent.kind != UInt32(CONF_IMPLEMENTS)
                        and ent.kind != UInt32(CONF_CONDITIONAL)
                    ):
                        continue
                    var sid = ent.subject_decl
                    if case .some(srec) = img.decl_record(sid):
                        if _hi_is_type_decl_core(srec.kind):
                            var before = len(out)
                            _hi_append_unique_type_item(
                                out,
                                _hi_make_type_item_from_base(img, sid, stubs),
                            )
                            if len(out) > before:
                                base_added += 1

    return (out^, stubs^)


def compute_type_subtypes(
    item: LspTypeHierarchyItem,
    workspace_files: List[WorkspaceFileDoc],
    mentions: Optional[MentionIndexSnapshot],
    mut rctx: ResolverContext,
    include_roots: List[String],
    base_image: Optional[FrozenBaseImage] = None,
    cancel: CancelToken = CancelToken.none(),
) -> List[LspTypeHierarchyItem]:
    """Compute subtypes of `item` across workspace and `FrozenBaseImage`."""
    return compute_type_subtypes_with_stubs(
        item,
        workspace_files,
        mentions,
        rctx,
        include_roots,
        base_image,
        cancel,
    )[0].copy()
