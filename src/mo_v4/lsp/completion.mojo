"""Fast L2 LSP completion engine (`p99 <= 10 ms`) with lazy `completionItem/resolve`.

Layer: `mo_v4.lsp` (depends on `base`, `syntax`, `vfs`, `query_db`, `core_ir`,
`mojoc_base`, `resolve`, `sig`, and `lsp.{json,protocol,syntax_features}`).

Architecture:
1. Incremental enclosing-block extraction & prefix reparse up to the cursor
   completion-point marker (avoids re-parsing unrelated declarations).
2. 5-way completion candidate engine:
   - Mode 1: Member access (`foo.`, `self.`, `a.b.`, `make_x().`) from local
     `ItemTree` structs/enums/unions/traits/`__extension`, trait conformances,
     modules, and `FrozenBaseImage` decls (alias-unwrapping `Int -> SIMD[...]`).
   - Mode 2: Contextual enum/union variant (`.Variant`) from `var x: T = .`,
     `return .`, `match subj: case .`, `x == .`, and call-argument expected type.
   - Mode 3: Imports (`import std.col...`, `from std.col... import ...`,
     including multiline parenthesized imports) over `FrozenBaseImage` modules
     and VFS directories.
   - Mode 4: Keyword arguments (`fn_name(arg=`, `obj.method(arg=`) skipping
     pos-only, already-supplied positional, and already-used keyword arguments.
   - Mode 5: Lexical locals + parameters + module scope + prelude + Mojo 1.3.0
     keywords (shadowing deduplicated, innermost wins).
3. Lazy `resolve_completion_item` (`completionItem/resolve`) parses compact
   `data_json` and attaches full `DeclSignaturePrinter` signature, deprecation
   notes, and docstrings only for the selected item.

Optional hooks (`local_types`, `receiver_type_override`,
`expected_type_override`, `callee_arg_types_override`) allow `sema_expr` and
`engine.indices` to plug in exact typed results with zero API churn.

# upstream: Mojo/lib/MojoParser/DeclResolver.cpp
# upstream: Mojo/lib/MojoParser/OverloadSet.cpp
# upstream: Mojo/lib/MojoParser/ExprNodes.cpp
"""

from std.collections import Dict, List, Optional, Set
from std.memory import MutPointer, Pointer
from std.os.path import dirname, join
from std.sys import stderr

from mo_v4.base import (
    DeclId,
    FNV1A_64_OFFSET_BASIS,
    FileId,
    FileLineIndex,
    INVALID_RAW_ID,
    LspPosition,
    StringInterner,
    fnv1a_64_u64,
)
from mo_v4.core_ir import (
    ARG_SPEC_IMPLICIT,
    ARG_SPEC_KWONLY,
    ARG_SPEC_POSONLY,
    ARG_SPEC_SELF,
    ARG_SPEC_VARIADIC,
    CoreDeclKind,
    CoreTypeKind,
    FlatDeclRecord,
    IMPORT_FLAG_NESTED,
    IMPORT_FLAG_PRIVATE,
    IMPORT_FLAG_WILDCARD,
)
from mo_v4.lsp.json import JsonDoc, JsonWriter
from mo_v4.lsp.protocol import (
    LspCompletionItem,
    LspCompletionKind,
    LspCompletionList,
    LspSemanticSnapshot,
    fs_path_to_uri,
)
from mo_v4.lsp.syntax_features import (
    _is_byte_in_string_or_comment,
    make_mojoc_virtual_uri,
)
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.resolve import (
    PRELUDE_MODULE_NAME,
    ResolverContext,
    SYMBOL_ORIGIN_BASE,
    SYMBOL_ORIGIN_SOURCE,
    load_module_item_tree,
    module_scope,
    resolve_path,
)
from mo_v4.sig.builder import (
    build_decl_signature_from_base_image,
    build_decl_signature_from_cst,
    build_struct_layout_from_cst,
)
from mo_v4.sig.model import PassingKind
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
    is_col0_top_level_decl_starter,
    lookup_keyword,
    parse_source,
    reparse_edit,
)
from mo_v4.vfs import OsFileSystem, VfsStore


comptime DEFAULT_COMPLETION_LIMIT: Int = 200
comptime MAX_ALIAS_UNWRAP_HOPS: Int = 8
comptime MAX_IMPORTED_MEMBER_CACHE: Int = 128


def _log_completion_warn(ctx: String, err: Error):
    print("mo-lsp completion warn [", ctx, "]: ", err, file=stderr)


# ---------------------------------------------------------------------------
# Public Hook & Context Types
# ---------------------------------------------------------------------------


enum CompletionContextKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Classification of the 5-way completion cursor context."""

    case member_access
    case contextual_dot
    case import_module
    case import_symbol
    case keyword_arg
    case lexical_scope


struct CompletionLocalBinding(Copyable, Movable):
    """Local variable/parameter binding (from block prefix scan or `sema_expr`).
    """

    var name: String
    var type_name: String
    var is_param: Bool
    var is_comptime: Bool
    var decl_offset: UInt32
    var is_func: Bool

    def __init__(
        out self,
        name: String,
        type_name: String = "",
        is_param: Bool = False,
        is_comptime: Bool = False,
        decl_offset: UInt32 = UInt32(0),
        is_func: Bool = False,
    ):
        self.name = name.copy()
        self.type_name = type_name.copy()
        self.is_param = is_param
        self.is_comptime = is_comptime
        self.decl_offset = decl_offset
        self.is_func = is_func

    def __init__(out self, *, copy: Self):
        self.name = copy.name.copy()
        self.type_name = copy.type_name.copy()
        self.is_param = copy.is_param
        self.is_comptime = copy.is_comptime
        self.decl_offset = copy.decl_offset
        self.is_func = copy.is_func


struct CompletionHooks(Copyable, Movable):
    """Optional semantic hooks supplied by `sema_expr` / `engine.indices`."""

    var local_types: List[CompletionLocalBinding]
    var receiver_type_override: String
    var expected_type_override: String
    var include_roots: List[String]

    def __init__(out self):
        self.local_types = List[CompletionLocalBinding]()
        self.receiver_type_override = String("")
        self.expected_type_override = String("")
        self.include_roots = List[String]()

    def __init__(out self, *, copy: Self):
        self.local_types = copy.local_types.copy()
        self.receiver_type_override = copy.receiver_type_override.copy()
        self.expected_type_override = copy.expected_type_override.copy()
        self.include_roots = copy.include_roots.copy()


struct CompletionCursorContext(Copyable, Movable):
    """Parsed completion-point context extracted from the enclosing block prefix.
    """

    var kind: CompletionContextKind
    var prefix: String
    var receiver_name: String
    var receiver_chain: List[String]
    var module_path: String
    var callee_name: String
    var callee_receiver: String
    var used_kwargs: List[String]
    var pos_arg_count: Int
    var block_start_byte: UInt32
    var block_end_byte: UInt32
    var enclosing_fn_name: String
    var enclosing_type_name: String
    var expected_type_hint: String
    var line_prefix: String
    var in_comment_or_string: Bool

    def __init__(out self):
        self.kind = CompletionContextKind.lexical_scope
        self.prefix = String("")
        self.receiver_name = String("")
        self.receiver_chain = List[String]()
        self.module_path = String("")
        self.callee_name = String("")
        self.callee_receiver = String("")
        self.used_kwargs = List[String]()
        self.pos_arg_count = 0
        self.block_start_byte = UInt32(0)
        self.block_end_byte = UInt32(0)
        self.enclosing_fn_name = String("")
        self.enclosing_type_name = String("")
        self.expected_type_hint = String("")
        self.line_prefix = String("")
        self.in_comment_or_string = False

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.prefix = copy.prefix.copy()
        self.receiver_name = copy.receiver_name.copy()
        self.receiver_chain = copy.receiver_chain.copy()
        self.module_path = copy.module_path.copy()
        self.callee_name = copy.callee_name.copy()
        self.callee_receiver = copy.callee_receiver.copy()
        self.used_kwargs = copy.used_kwargs.copy()
        self.pos_arg_count = copy.pos_arg_count
        self.block_start_byte = copy.block_start_byte
        self.block_end_byte = copy.block_end_byte
        self.enclosing_fn_name = copy.enclosing_fn_name.copy()
        self.enclosing_type_name = copy.enclosing_type_name.copy()
        self.expected_type_hint = copy.expected_type_hint.copy()
        self.line_prefix = copy.line_prefix.copy()
        self.in_comment_or_string = copy.in_comment_or_string


struct _ImportedMemberEntry(Copyable, Movable):
    var name: String
    var kind: LspCompletionKind
    var detail: String
    var prio: UInt8
    var item_idx: Int
    var source_file_id: FileId
    var source_uri: String

    def __init__(
        out self,
        name: String,
        kind: LspCompletionKind,
        detail: String,
        prio: UInt8,
        item_idx: Int = -1,
        source_file_id: FileId = FileId.INVALID,
        source_uri: String = "",
    ):
        self.name = name.copy()
        self.kind = kind
        self.detail = detail.copy()
        self.prio = prio
        self.item_idx = item_idx
        self.source_file_id = source_file_id
        self.source_uri = source_uri.copy()

    def __init__(out self, *, copy: Self):
        self.name = copy.name.copy()
        self.kind = copy.kind
        self.detail = copy.detail.copy()
        self.prio = copy.prio
        self.item_idx = copy.item_idx
        self.source_file_id = copy.source_file_id
        self.source_uri = copy.source_uri.copy()


struct _CachedImportedTypeMembers(Copyable, Movable):
    var valid: Bool
    var owner_file_id: FileId
    var import_sig: UInt64
    var base_checksum: UInt64
    var source_file_ids: List[FileId]
    var source_file_vers: List[UInt64]
    var base_decl_ids: List[UInt32]
    var members: List[_ImportedMemberEntry]

    def __init__(
        out self,
        owner_file_id: FileId = FileId.INVALID,
        import_sig: UInt64 = UInt64(0),
        base_checksum: UInt64 = UInt64(0),
    ):
        self.valid = True
        self.owner_file_id = owner_file_id
        self.import_sig = import_sig
        self.base_checksum = base_checksum
        self.source_file_ids = List[FileId]()
        self.source_file_vers = List[UInt64]()
        self.base_decl_ids = List[UInt32]()
        self.members = List[_ImportedMemberEntry]()

    def __init__(out self, *, copy: Self):
        self.valid = copy.valid
        self.owner_file_id = copy.owner_file_id
        self.import_sig = copy.import_sig
        self.base_checksum = copy.base_checksum
        self.source_file_ids = copy.source_file_ids.copy()
        self.source_file_vers = copy.source_file_vers.copy()
        self.base_decl_ids = copy.base_decl_ids.copy()
        self.members = copy.members.copy()


struct CompletionCache(Copyable, Movable):
    """Lightweight reusable BaseImage & imported-member caches for sub-ms completion queries.
    """

    var _indexed_checksum: UInt64
    var _base_ready: Bool
    var _prelude_names: List[String]
    var _prelude_modules: Dict[String, String]
    var _module_names: List[String]
    var _module_ids_by_qname: Dict[String, UInt32]
    var _child_modules: Dict[String, List[String]]
    var _decls_by_parent: Dict[UInt32, List[UInt32]]
    var _decls_by_module: Dict[UInt32, List[UInt32]]
    var _imported_members: Dict[String, _CachedImportedTypeMembers]
    var _imported_order: List[String]

    def __init__(out self):
        self._indexed_checksum = UInt64(0)
        self._base_ready = False
        self._prelude_names = List[String]()
        self._prelude_modules = Dict[String, String]()
        self._module_names = List[String]()
        self._module_ids_by_qname = Dict[String, UInt32]()
        self._child_modules = Dict[String, List[String]]()
        self._decls_by_parent = Dict[UInt32, List[UInt32]]()
        self._decls_by_module = Dict[UInt32, List[UInt32]]()
        self._imported_members = Dict[String, _CachedImportedTypeMembers]()
        self._imported_order = List[String]()

    def __init__(out self, *, copy: Self):
        self._indexed_checksum = copy._indexed_checksum
        self._base_ready = copy._base_ready
        self._prelude_names = copy._prelude_names.copy()
        self._prelude_modules = copy._prelude_modules.copy()
        self._module_names = copy._module_names.copy()
        self._module_ids_by_qname = copy._module_ids_by_qname.copy()
        self._child_modules = copy._child_modules.copy()
        self._decls_by_parent = copy._decls_by_parent.copy()
        self._decls_by_module = copy._decls_by_module.copy()
        self._imported_members = copy._imported_members.copy()
        self._imported_order = copy._imported_order.copy()

    def clear_imported_members(mut self):
        self._imported_members.clear()
        self._imported_order.clear()

    def _touch_imported_key(mut self, key: String):
        for i in range(len(self._imported_order)):
            if self._imported_order[i] == key:
                return
        self._imported_order.append(key.copy())

    def _evict_oldest_half_imported(mut self):
        var n = len(self._imported_order)
        if n == 0:
            self._imported_members.clear()
            return
        var drop_n = n // 2
        if drop_n == 0:
            drop_n = 1
        var kept_order = List[String](capacity=n - drop_n)
        for i in range(n):
            var k = self._imported_order[i]
            if i < drop_n:
                if k in self._imported_members:
                    try:
                        _ = self._imported_members.pop(k)
                    except err:
                        print(
                            "[mo-lsp] level=warn method=completion detail=",
                            err,
                            sep="",
                            file=stderr,
                            flush=True,
                        )
            else:
                kept_order.append(k.copy())
        self._imported_order = kept_order^

    def invalidate_imported_for_file(
        mut self, file_id: FileId, include_owner: Bool = False
    ):
        if len(self._imported_members) == 0:
            return
        var has_match = False
        for kv in self._imported_members.items():
            ref entry = kv.value
            if entry.owner_file_id == file_id:
                if include_owner:
                    has_match = True
                    break
                continue
            for si in range(len(entry.source_file_ids)):
                if entry.source_file_ids[si] == file_id:
                    has_match = True
                    break
            if has_match:
                break
        if not has_match:
            return
        var kept = Dict[String, _CachedImportedTypeMembers]()
        var kept_order = List[String](capacity=len(self._imported_order))
        for oi in range(len(self._imported_order)):
            var k = self._imported_order[oi]
            if case .some(entry) = self._imported_members.find(k):
                var drop = False
                if entry.owner_file_id == file_id:
                    drop = include_owner
                else:
                    for si in range(len(entry.source_file_ids)):
                        if entry.source_file_ids[si] == file_id:
                            drop = True
                            break
                if not drop:
                    kept[k] = entry.copy()
                    kept_order.append(k.copy())
        self._imported_members = kept^
        self._imported_order = kept_order^

    def ensure_base_modules(mut self, img: FrozenBaseImage):
        var csum = img.header().payload_checksum
        if self._base_ready and self._indexed_checksum == csum:
            return
        self._indexed_checksum = csum
        self._base_ready = True
        self._prelude_names.clear()
        self._prelude_modules.clear()
        self._module_names.clear()
        self._module_ids_by_qname.clear()
        self._child_modules.clear()
        self._decls_by_parent.clear()
        self._decls_by_module.clear()

        var mods = img.modules()
        for i in range(len(mods)):
            var m = mods[i]
            var qname = String(img.get_str(m.qualified_name_sym))
            if qname.byte_length() == 0:
                continue
            self._module_names.append(qname.copy())
            self._module_ids_by_qname[qname] = m.module_id
            var parent_key = String("")
            var child_seg = qname.copy()
            if case .some(dot) = qname.rfind("."):
                parent_key = String(qname[byte=0:dot])
                child_seg = String(qname[byte = dot + 1 : qname.byte_length()])
            if child_seg.byte_length() == 0:
                continue
            try:
                if parent_key in self._child_modules:
                    var dup = False
                    for j in range(len(self._child_modules[parent_key])):
                        if self._child_modules[parent_key][j] == child_seg:
                            dup = True
                            break
                    if not dup:
                        self._child_modules[parent_key].append(child_seg^)
                else:
                    var fresh = List[String]()
                    fresh.append(child_seg^)
                    self._child_modules[parent_key] = fresh^
            except err:
                print(
                    "[mo-lsp] level=warn method=completion detail=",
                    err,
                    sep="",
                    file=stderr,
                    flush=True,
                )

        var all_decls = img.decls()
        for di in range(len(all_decls)):
            var rec = all_decls[di]
            if (
                rec.kind == CoreDeclKind.MODULE.code
                or rec.kind == CoreDeclKind.PACKAGE.code
            ):
                continue
            try:
                if rec.parent_decl != INVALID_RAW_ID:
                    if rec.parent_decl not in self._decls_by_parent:
                        self._decls_by_parent[rec.parent_decl] = List[UInt32]()
                    self._decls_by_parent[rec.parent_decl].append(rec.decl_id)
                var is_top = rec.parent_decl == INVALID_RAW_ID
                if not is_top:
                    if case .some(prec) = img.decl_record(rec.parent_decl):
                        is_top = (
                            prec.kind == CoreDeclKind.MODULE.code
                            or prec.kind == CoreDeclKind.PACKAGE.code
                        )
                if is_top and rec.module_id != INVALID_RAW_ID:
                    if rec.module_id not in self._decls_by_module:
                        self._decls_by_module[rec.module_id] = List[UInt32]()
                    self._decls_by_module[rec.module_id].append(rec.decl_id)
            except err:
                print(
                    "[mo-lsp] level=warn method=completion detail=",
                    err,
                    sep="",
                    file=stderr,
                    flush=True,
                )

        # Populate prelude symbol names from `FrozenBaseImage` direct public decls
        # and non-internal `SEC_IMPORTS` entries on `std.prelude` / `std.prelude.__init__`.
        var direct_roots = List[String]()
        direct_roots.append(String("std.prelude"))
        direct_roots.append(String("std.prelude.__init__"))
        direct_roots.append(String("std.builtin"))
        direct_roots.append(String("std.builtin.__init__"))
        for ri in range(len(direct_roots)):
            var rname = direct_roots[ri]
            if case .some(rmid) = self._module_ids_by_qname.find(rname):
                if case .some(dids) = self._decls_by_module.find(rmid):
                    for j in range(len(dids)):
                        if case .some(drec) = img.decl_record(dids[j]):
                            if drec.kind == CoreDeclKind.EXTENSION.code:
                                continue
                            var nm = String(img.get_str(drec.name_sym))
                            if nm.byte_length() == 0 or nm.as_bytes()[
                                0
                            ] == UInt8(ord("_")):
                                continue
                            if nm not in self._prelude_modules:
                                self._prelude_names.append(nm.copy())
                                self._prelude_modules[nm] = rname.copy()

        var import_roots = List[String]()
        import_roots.append(String("std.prelude"))
        import_roots.append(String("std.prelude.__init__"))
        for ri in range(len(import_roots)):
            var rname = import_roots[ri]
            if case .some(rmid) = self._module_ids_by_qname.find(rname):
                var imps = img.imports_for_module(rmid)
                for ii in range(len(imps)):
                    var irec = imps[ii]
                    if (
                        (irec.flags & IMPORT_FLAG_NESTED) != UInt16(0)
                        or (irec.flags & IMPORT_FLAG_PRIVATE) != UInt16(0)
                        or (irec.flags & IMPORT_FLAG_WILDCARD) != UInt16(0)
                    ):
                        continue
                    var exp_nm = String(img.get_str(irec.export_name_sym))
                    if exp_nm.byte_length() == 0 or exp_nm.as_bytes()[
                        0
                    ] == UInt8(ord("_")):
                        continue
                    var src_mod = String(img.get_str(irec.source_module_sym))
                    if src_mod == "std" and exp_nm == "std":
                        continue
                    if irec.relative_level > UInt16(0):
                        var base_q = String(PRELUDE_MODULE_NAME)
                        var parts = List[String]()
                        var bs = base_q.as_bytes()
                        var st = 0
                        for bi in range(len(bs)):
                            if bs[bi] == UInt8(ord(".")):
                                if bi > st:
                                    parts.append(String(base_q[byte=st:bi]))
                                st = bi + 1
                        if st < len(bs):
                            parts.append(String(base_q[byte = st : len(bs)]))
                        var keep = len(parts) - (Int(irec.relative_level) - 1)
                        if keep > 0:
                            var resolved = String("")
                            for ki in range(keep):
                                if ki > 0:
                                    resolved.write(".")
                                resolved.write(parts[ki])
                            if src_mod.byte_length() > 0:
                                resolved.write(".")
                                resolved.write(src_mod)
                            src_mod = resolved^
                    if exp_nm not in self._prelude_modules:
                        self._prelude_names.append(exp_nm.copy())
                        self._prelude_modules[exp_nm] = src_mod^


# ---------------------------------------------------------------------------
# Fast Byte / String Utilities
# ---------------------------------------------------------------------------


@always_inline
def _is_ident_start(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or b == UInt8(ord("_"))
    )


@always_inline
def _is_ident_char(b: UInt8) -> Bool:
    return _is_ident_start(b) or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))


@always_inline
def _ascii_lower(b: UInt8) -> UInt8:
    if b >= UInt8(ord("A")) and b <= UInt8(ord("Z")):
        return b + UInt8(32)
    return b


def _trim_ws(s: String) -> String:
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
    if lo >= hi:
        return String("")
    return String(s[byte=lo:hi])


def _matches_prefix(label: String, prefix: String) -> Tuple[Bool, Bool]:
    """Return `(matches, is_exact_case_match)`."""
    var pb = prefix.as_bytes()
    var pn = len(pb)
    if pn == 0:
        return (True, True)
    var lb = label.as_bytes()
    if len(lb) < pn:
        return (False, False)
    var exact = True
    for i in range(pn):
        if lb[i] != pb[i]:
            exact = False
            if _ascii_lower(lb[i]) != _ascii_lower(pb[i]):
                return (False, False)
    return (True, exact)


def _is_private_name(name: String) -> Bool:
    if name.byte_length() == 0:
        return True
    if name.startswith("__") and name.endswith("__"):
        return False
    return name.startswith("_")


def _is_dunder_name(name: String) -> Bool:
    return (
        name.byte_length() >= 4
        and name.startswith("__")
        and name.endswith("__")
    )


def _strip_generic_args(type_name: String) -> String:
    """Strip `[...]` generic parameters and qualifiers from a type annotation.
    """
    var t = _trim_ws(type_name)
    var bs = t.as_bytes()
    var end = len(bs)
    for i in range(len(bs)):
        if (
            bs[i] == UInt8(ord("["))
            or bs[i] == UInt8(ord("("))
            or bs[i] == UInt8(ord(" "))
            or bs[i] == UInt8(ord("\t"))
        ):
            end = i
            break
    if end == 0:
        return String("")
    var out = String(t[byte=0:end])
    if case .some(dot) = out.rfind("."):
        if dot + 1 < out.byte_length():
            return String(out[byte = dot + 1 : out.byte_length()])
    return out^


def _strip_mojo_suffix(name: String) -> String:
    if name.endswith(".mojo"):
        return String(name[byte = 0 : name.byte_length() - 5])
    if name.endswith(".🔥"):
        return String(name[byte = 0 : name.byte_length() - 4])
    return String("")


def _split_dots(s: String) -> List[String]:
    var out = List[String]()
    var bs = s.as_bytes()
    var start = 0
    for i in range(len(bs)):
        if bs[i] == UInt8(ord(".")):
            if i > start:
                out.append(String(s[byte=start:i]))
            start = i + 1
    if start < len(bs):
        out.append(String(s[byte = start : len(bs)]))
    return out^


def _line_indent_cols(
    bs: Span[UInt8, _], line_start: Int, line_end: Int
) -> Int:
    var p = line_start
    var cols = 0
    while p < line_end:
        var b = bs[p]
        if b == UInt8(ord(" ")):
            cols += 1
        elif b == UInt8(ord("\t")):
            cols += 4
        else:
            break
        p += 1
    return cols


def _is_blank_or_comment_line(
    bs: Span[UInt8, _], line_start: Int, line_end: Int
) -> Bool:
    var p = line_start
    while p < line_end and (
        bs[p] == UInt8(ord(" ")) or bs[p] == UInt8(ord("\t"))
    ):
        p += 1
    return (
        p >= line_end or bs[p] == UInt8(ord("\r")) or bs[p] == UInt8(ord("#"))
    )


def _extract_leading_keyword(
    src: String, bs: Span[UInt8, _], line_start: Int, line_end: Int
) -> Tuple[String, Int]:
    var p = line_start
    while p < line_end and (
        bs[p] == UInt8(ord(" ")) or bs[p] == UInt8(ord("\t"))
    ):
        p += 1
    var ks = p
    while p < line_end and _is_ident_char(bs[p]):
        p += 1
    if p == ks:
        return (String(""), p)
    return (String(src[byte=ks:p]), p)


def _extract_decl_name_after_kw(
    src: String, bs: Span[UInt8, _], after_kw: Int, line_end: Int
) -> String:
    var p = after_kw
    while p < line_end and (
        bs[p] == UInt8(ord(" ")) or bs[p] == UInt8(ord("\t"))
    ):
        p += 1
    if p < line_end and bs[p] == UInt8(ord("`")):
        var ns = p + 1
        var q = ns
        while q < line_end and _is_ident_char(bs[q]):
            q += 1
        if q > ns and q < line_end and bs[q] == UInt8(ord("`")):
            return String(src[byte=ns:q])
        return String("")
    var ns = p
    while p < line_end and _is_ident_char(bs[p]):
        p += 1
    if p == ns:
        return String("")
    return String(src[byte=ns:p])


def _is_inside_string_or_comment(
    bs: Span[UInt8, _], line_start: Int, cursor: Int
) -> Bool:
    """Fast single-line lexical scan returning True iff `cursor` is in a string or comment.
    """
    var i = line_start
    var quote: UInt8 = 0
    while i < cursor:
        var b = bs[i]
        if quote != 0:
            if b == UInt8(ord("\\")) and i + 1 < cursor:
                i += 2
                continue
            if b == quote:
                quote = 0
        else:
            if b == UInt8(ord("#")):
                return True
            if b == UInt8(ord('"')) or b == UInt8(ord("'")):
                # Skip triple-quote opening cleanly on same line.
                if i + 2 < cursor and bs[i + 1] == b and bs[i + 2] == b:
                    i += 3
                    var closed = False
                    while i + 2 < cursor:
                        if bs[i] == UInt8(ord("\\")):
                            i += 2
                            continue
                        if bs[i] == b and bs[i + 1] == b and bs[i + 2] == b:
                            i += 3
                            closed = True
                            break
                        i += 1
                    if not closed:
                        return True
                    continue
                quote = b
        i += 1
    return quote != 0


def _item_kind_to_completion_kind(
    ik: ItemKind, is_member: Bool
) -> LspCompletionKind:
    if ik == ItemKind.FUNC:
        return (
            LspCompletionKind.method if is_member else LspCompletionKind.function
        )
    if ik == ItemKind.STRUCT:
        return LspCompletionKind.struct_type
    if ik == ItemKind.TRAIT:
        return LspCompletionKind.trait_type
    if ik == ItemKind.ENUM:
        return LspCompletionKind.enum_type
    if ik == ItemKind.UNION:
        return LspCompletionKind.struct_type
    if ik == ItemKind.ALIAS or ik == ItemKind.COMPTIME:
        return LspCompletionKind.constant
    if ik == ItemKind.VAR:
        return (
            LspCompletionKind.field if is_member else LspCompletionKind.variable
        )
    if ik == ItemKind.VARIANT:
        return LspCompletionKind.enum_member
    return LspCompletionKind.module


def _core_kind_to_completion_kind(
    dk: UInt8, is_member: Bool
) -> LspCompletionKind:
    if dk == CoreDeclKind.FN.code:
        return (
            LspCompletionKind.method if is_member else LspCompletionKind.function
        )
    if dk == CoreDeclKind.STRUCT.code or dk == CoreDeclKind.UNION.code:
        return LspCompletionKind.struct_type
    if dk == CoreDeclKind.TRAIT.code:
        return LspCompletionKind.trait_type
    if dk == CoreDeclKind.ENUM.code:
        return LspCompletionKind.enum_type
    if dk == CoreDeclKind.FIELD.code:
        return LspCompletionKind.field
    if dk == CoreDeclKind.ALIAS.code or dk == CoreDeclKind.GLOBAL.code:
        return LspCompletionKind.constant
    return LspCompletionKind.module


def _make_base_data_json(decl_idx: UInt32) -> String:
    var w = JsonWriter(capacity=32)
    w.write_raw_lit('{"src":"base","id":')
    w.write_uint(decl_idx)
    w.write_raw_lit("}")
    return w^.take()


def _make_base_field_data_json(
    owner_decl_idx: UInt32, field_name: String, type_name: String
) -> String:
    var w = JsonWriter(
        capacity=field_name.byte_length() + type_name.byte_length() + 56
    )
    w.write_raw_lit('{"src":"field","id":')
    w.write_uint(owner_decl_idx)
    w.write_raw_lit(',"name":')
    w.write_str(field_name)
    w.write_raw_lit(',"type":')
    w.write_str(type_name)
    w.write_raw_lit("}")
    return w^.take()


def _make_cst_data_json(
    item_idx: Int,
    name: String,
    uri: String = "",
    version: Optional[Int64] = None,
) -> String:
    var w = JsonWriter(capacity=name.byte_length() + uri.byte_length() + 64)
    w.write_raw_lit('{"src":"cst","item":')
    w.write_int_val(item_idx)
    w.write_raw_lit(',"name":')
    w.write_str(name)
    if uri.byte_length() > 0:
        w.write_raw_lit(',"uri":')
        w.write_str(uri)
        if case .some(ver) = version:
            w.write_raw_lit(',"ver":')
            w.write_int(ver)
    w.write_raw_lit("}")
    return w^.take()


def _make_mod_data_json(mod_qname: String) -> String:
    var w = JsonWriter(capacity=mod_qname.byte_length() + 28)
    w.write_raw_lit('{"src":"mod","mod":')
    w.write_str(mod_qname)
    w.write_raw_lit("}")
    return w^.take()


# ---------------------------------------------------------------------------
# Incremental Enclosing Block Extraction & Prefix Reparse
# ---------------------------------------------------------------------------


def _classify_header_line(
    src: String, bs: Span[UInt8, _], ls: Int, le: Int
) -> Tuple[Int, String]:
    """Return `(0=other, 1=fn, 2=type)` and declared name for header line `ls..le`.
    """
    var kw_info = _extract_leading_keyword(src, bs, ls, le)
    var kw = kw_info[0]
    if kw == "def" or kw == "fn":
        return (1, _extract_decl_name_after_kw(src, bs, kw_info[1], le))
    if kw == "async":
        var kw2 = _extract_leading_keyword(src, bs, kw_info[1], le)
        if kw2[0] == "def" or kw2[0] == "fn":
            return (1, _extract_decl_name_after_kw(src, bs, kw2[1], le))
    if (
        kw == "struct"
        or kw == "enum"
        or kw == "union"
        or kw == "trait"
        or kw == "__extension"
    ):
        return (2, _extract_decl_name_after_kw(src, bs, kw_info[1], le))
    return (0, String(""))


@always_inline
def _cm_ascii_lower(b: UInt8) -> UInt8:
    if b >= UInt8(ord("A")) and b <= UInt8(ord("Z")):
        return b + UInt8(32)
    return b


@always_inline
def _cm_is_quote(b: UInt8) -> Bool:
    return b == UInt8(ord('"')) or b == UInt8(ord("'"))


@always_inline
def _cm_is_triple_at(
    bs: Span[UInt8, _], pos: Int, end: Int, quote: UInt8
) -> Bool:
    return (
        pos + 2 < end
        and bs[pos] == quote
        and bs[pos + 1] == quote
        and bs[pos + 2] == quote
    )


def _cm_match_str_prefix(
    bs: Span[UInt8, _], pos: Int, end: Int
) -> Tuple[Bool, Int, Bool, UInt8, Bool]:
    """Return `(matched, pref_len, is_raw, quote, is_triple)` at `pos`."""
    var b = bs[pos]
    if _cm_is_quote(b):
        return (True, 0, False, b, _cm_is_triple_at(bs, pos, end, b))
    if pos > 0 and _is_ident_char(bs[pos - 1]):
        return (False, 0, False, UInt8(0), False)
    var l0 = _cm_ascii_lower(b)
    var is_p0 = (
        l0 == UInt8(ord("r"))
        or l0 == UInt8(ord("b"))
        or l0 == UInt8(ord("f"))
        or l0 == UInt8(ord("t"))
    )
    if not is_p0:
        return (False, 0, False, UInt8(0), False)
    if pos + 1 < end and _cm_is_quote(bs[pos + 1]):
        var q = bs[pos + 1]
        return (
            True,
            1,
            l0 == UInt8(ord("r")),
            q,
            _cm_is_triple_at(bs, pos + 1, end, q),
        )
    if pos + 2 < end and _cm_is_quote(bs[pos + 2]):
        var l1 = _cm_ascii_lower(bs[pos + 1])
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
            var q = bs[pos + 2]
            return (True, 2, True, q, _cm_is_triple_at(bs, pos + 2, end, q))
    return (False, 0, False, UInt8(0), False)


def _advance_line_triple_state(
    bs: Span[UInt8, _],
    ls: Int,
    le: Int,
    mut triple_q: UInt8,
    mut triple_raw: Bool,
    mut is_single_cont: Bool,
):
    """Advance triple-quoted and backslash-continued string state across `bs[ls:le]`."""
    var content_le = le
    if content_le > ls and bs[content_le - 1] == UInt8(ord("\r")):
        content_le -= 1
    var i = ls
    while i < content_le:
        var b = bs[i]
        if triple_q != 0:
            if is_single_cont:
                var closed = False
                while i < content_le:
                    var c = bs[i]
                    if c == UInt8(ord("\\")):
                        if i + 1 == content_le:
                            return
                        if triple_raw:
                            if (
                                bs[i + 1] == triple_q
                                or bs[i + 1] == UInt8(ord("\\"))
                            ):
                                i += 2
                            else:
                                i += 1
                        else:
                            i += 2
                        continue
                    if c == triple_q:
                        triple_q = UInt8(0)
                        triple_raw = False
                        is_single_cont = False
                        i += 1
                        closed = True
                        break
                    i += 1
                if not closed:
                    triple_q = UInt8(0)
                    triple_raw = False
                    is_single_cont = False
                continue
            if b == UInt8(ord("\\")):
                if triple_raw:
                    if i + 1 < content_le and (
                        bs[i + 1] == triple_q
                        or bs[i + 1] == UInt8(ord("\\"))
                    ):
                        i += 2
                    else:
                        i += 1
                else:
                    i += 2 if i + 1 < content_le else 1
                continue
            if _cm_is_triple_at(bs, i, content_le, triple_q):
                triple_q = UInt8(0)
                triple_raw = False
                is_single_cont = False
                i += 3
                continue
            i += 1
            continue
        if b == UInt8(ord("#")):
            break
        if b == UInt8(ord("`")):
            i += 1
            while i < content_le and bs[i] != UInt8(ord("`")):
                i += 1
            if i < content_le:
                i += 1
            continue
        var mp = _cm_match_str_prefix(bs, i, content_le)
        if mp[0]:
            var pref_len = mp[1]
            var is_raw = mp[2]
            var q = mp[3]
            var is_triple = mp[4]
            i += pref_len + (3 if is_triple else 1)
            if is_triple:
                triple_q = q
                triple_raw = is_raw
                is_single_cont = False
            else:
                while i < content_le:
                    var c = bs[i]
                    if c == UInt8(ord("\\")):
                        if i + 1 == content_le:
                            triple_q = q
                            triple_raw = is_raw
                            is_single_cont = True
                            return
                        if is_raw:
                            if (
                                bs[i + 1] == q
                                or bs[i + 1] == UInt8(ord("\\"))
                            ):
                                i += 2
                            else:
                                i += 1
                        else:
                            i += 2
                        continue
                    if c == q:
                        i += 1
                        break
                    i += 1
            continue
        i += 1
    if triple_q != 0 and is_single_cont:
        triple_q = UInt8(0)
        triple_raw = False
        is_single_cont = False


def _collect_multiline_string_spans(
    bs: Span[UInt8, _], limit: Int
) -> List[Tuple[Int, Int]]:
    """Collect `[open_start, close_end)` byte spans of multiline/continued strings in `bs[0:limit]`."""
    var out = List[Tuple[Int, Int]]()
    var end = min(limit, len(bs))
    var i = 0
    while i < end:
        var b = bs[i]
        if b == UInt8(ord("#")):
            while i < end and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if b == UInt8(ord("`")):
            i += 1
            while (
                i < end
                and bs[i] != UInt8(ord("`"))
                and bs[i] != UInt8(ord("\n"))
            ):
                i += 1
            if i < end and bs[i] == UInt8(ord("`")):
                i += 1
            continue
        var mp = _cm_match_str_prefix(bs, i, end)
        if mp[0]:
            var open_start = i
            var pref_len = mp[1]
            var is_raw = mp[2]
            var q = mp[3]
            var is_triple = mp[4]
            i += pref_len + (3 if is_triple else 1)
            var saw_nl = False
            while i < end:
                var c = bs[i]
                if c == UInt8(ord("\\")):
                    if is_raw:
                        if i + 1 < end and (
                            bs[i + 1] == q or bs[i + 1] == UInt8(ord("\\"))
                        ):
                            i += 2
                        elif (
                            not is_triple
                            and i + 1 < end
                            and (
                                bs[i + 1] == UInt8(ord("\n"))
                                or bs[i + 1] == UInt8(ord("\r"))
                            )
                        ):
                            if (
                                bs[i + 1] == UInt8(ord("\r"))
                                and i + 2 < end
                                and bs[i + 2] == UInt8(ord("\n"))
                            ):
                                i += 3
                            else:
                                i += 2
                            saw_nl = True
                        else:
                            i += 1
                    else:
                        if i + 1 < end and (
                            bs[i + 1] == UInt8(ord("\n"))
                            or bs[i + 1] == UInt8(ord("\r"))
                        ):
                            if (
                                bs[i + 1] == UInt8(ord("\r"))
                                and i + 2 < end
                                and bs[i + 2] == UInt8(ord("\n"))
                            ):
                                i += 3
                            else:
                                i += 2
                            saw_nl = True
                        else:
                            i += 2 if i + 1 < end else 1
                    continue
                if is_triple:
                    if _cm_is_triple_at(bs, i, end, q):
                        i += 3
                        break
                    if c == UInt8(ord("\n")):
                        saw_nl = True
                    i += 1
                else:
                    if c == q:
                        i += 1
                        break
                    if c == UInt8(ord("\n")):
                        break
                    i += 1
            if saw_nl:
                out.append((open_start, i))
            continue
        i += 1
    return out^


def _is_line_in_multiline_spans(
    spans: List[Tuple[Int, Int]], ls: Int
) -> Bool:
    """Binary-search whether line start `ls` falls strictly inside a multiline string."""
    var lo = 0
    var hi = len(spans)
    while lo < hi:
        var mid = (lo + hi) >> 1
        var sp = spans[mid]
        if sp[1] <= ls:
            lo = mid + 1
        elif sp[0] >= ls:
            hi = mid
        else:
            return True
    return False


def _is_line_in_or_starts_multiline_string(
    bs: Span[UInt8, _],
    ls: Int,
    le: Int,
    spans: List[Tuple[Int, Int]],
) -> Bool:
    """Return True if `ls` is inside a multiline string or opens one as its first token."""
    if _is_line_in_multiline_spans(spans, ls):
        return True
    var lp = ls
    while lp < le and (
        bs[lp] == UInt8(ord(" ")) or bs[lp] == UInt8(ord("\t"))
    ):
        lp += 1
    if lp >= le:
        return False
    if not _cm_match_str_prefix(bs, lp, le)[0]:
        return False
    var lo = 0
    var hi = len(spans)
    while lo < hi:
        var mid = (lo + hi) >> 1
        var sp = spans[mid]
        if sp[1] <= lp:
            lo = mid + 1
        elif sp[0] >= le:
            hi = mid
        else:
            return sp[0] >= lp and sp[0] < le
    return False


def _find_fn_header_colon_line_end(
    bs: Span[UInt8, _], fn_start: Int, n: Int
) -> Int:
    """Return line-end byte offset of the `:` terminating a (possibly multi-line) fn header.
    """
    var pd = 0
    var bd = 0
    var i = fn_start
    while i < n:
        var b = bs[i]
        if b == UInt8(ord("#")):
            while i < n and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if b == UInt8(ord("`")):
            i += 1
            while (
                i < n and bs[i] != UInt8(ord("`")) and bs[i] != UInt8(ord("\n"))
            ):
                i += 1
            if i < n and bs[i] == UInt8(ord("`")):
                i += 1
            continue
        var mp = _cm_match_str_prefix(bs, i, n)
        if mp[0]:
            var pref_len = mp[1]
            var is_raw = mp[2]
            var q = mp[3]
            var is_triple = mp[4]
            i += pref_len + (3 if is_triple else 1)
            while i < n:
                var c = bs[i]
                if c == UInt8(ord("\\")):
                    if is_raw:
                        if i + 1 < n and (
                            bs[i + 1] == q or bs[i + 1] == UInt8(ord("\\"))
                        ):
                            i += 2
                        elif (
                            not is_triple
                            and i + 1 < n
                            and (
                                bs[i + 1] == UInt8(ord("\n"))
                                or bs[i + 1] == UInt8(ord("\r"))
                            )
                        ):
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
                    else:
                        if (
                            i + 1 < n
                            and bs[i + 1] == UInt8(ord("\r"))
                            and i + 2 < n
                            and bs[i + 2] == UInt8(ord("\n"))
                        ):
                            i += 3
                        else:
                            i += 2 if i + 1 < n else 1
                    continue
                if is_triple:
                    if _cm_is_triple_at(bs, i, n, q):
                        i += 3
                        break
                    i += 1
                else:
                    if c == q:
                        i += 1
                        break
                    if c == UInt8(ord("\n")):
                        break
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
            var le = i
            while le < n and bs[le] != UInt8(ord("\n")):
                le += 1
            return le
        i += 1
    var fallback = fn_start
    while fallback < n and bs[fallback] != UInt8(ord("\n")):
        fallback += 1
    return fallback


def _line_has_unmatched_close_before_colon(
    bs: Span[UInt8, _], ls: Int, le: Int
) -> Bool:
    """Return True if `ls..le` has an unmatched `)` or `]` before a top-level `:`.
    """
    var pd = 0
    var bd = 0
    var quote: UInt8 = 0
    var unmatched_close = False
    var i = ls
    while i < le:
        var b = bs[i]
        if quote != 0:
            if b == UInt8(ord("\\")) and i + 1 < le:
                i += 2
                continue
            if b == quote:
                quote = 0
            i += 1
            continue
        if b == UInt8(ord("#")):
            break
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            quote = b
            i += 1
            continue
        if b == UInt8(ord("(")):
            pd += 1
        elif b == UInt8(ord(")")):
            if pd > 0:
                pd -= 1
            else:
                unmatched_close = True
        elif b == UInt8(ord("[")):
            bd += 1
        elif b == UInt8(ord("]")):
            if bd > 0:
                bd -= 1
            else:
                unmatched_close = True
        elif b == UInt8(ord(":")) and pd == 0 and bd == 0 and unmatched_close:
            return True
        i += 1
    return False


def _match_multiline_fn_header_closing_line(
    src: String,
    bs: Span[UInt8, _],
    ls: Int,
    le: Int,
    n: Int,
    ml_spans: List[Tuple[Int, Int]],
) -> Tuple[Int, String]:
    """Match a line closing a multi-line `def`/`fn` header to its opening header line.

    Handles both standalone `) -> T:` / `):` lines and trailing-`)` parameter lines
    such as `    elem_e: ExprId, default_mode: UInt8) -> UInt8:`. Verifies via the
    forward comment/string-aware `_find_fn_header_colon_line_end` scan so multi-line
    `if (...)` or dict/call expressions never misclassify as function headers.
    """
    if not _line_has_unmatched_close_before_colon(bs, ls, le):
        return (-1, String(""))
    var up_end = ls
    var steps = 0
    while up_end > 0 and steps < 128:
        var ols = up_end - 1
        while ols > 0 and bs[ols - 1] != UInt8(ord("\n")):
            ols -= 1
        var ole = up_end - 1
        up_end = ols
        steps += 1
        if _is_line_in_or_starts_multiline_string(bs, ols, ole, ml_spans):
            continue
        if _is_blank_or_comment_line(bs, ols, ole):
            continue
        var ohdr = _classify_header_line(src, bs, ols, ole)
        if ohdr[0] == 1:
            if _find_fn_header_colon_line_end(bs, ols, n) == le:
                return (ols, ohdr[1].copy())
            return (-1, String(""))
        if ohdr[0] == 2:
            return (-1, String(""))
        if _line_indent_cols(bs, ols, ole) == 0:
            var tpos = ols
            while tpos < ole and (
                bs[tpos] == UInt8(ord(" ")) or bs[tpos] == UInt8(ord("\t"))
            ):
                tpos += 1
            if tpos >= ole or (
                bs[tpos] != UInt8(ord(")")) and bs[tpos] != UInt8(ord("]"))
            ):
                return (-1, String(""))
    return (-1, String(""))


def extract_enclosing_block_slice(
    src: String, byte_off: Int
) -> Tuple[Int, Int, String, String]:
    """Return `(block_start, block_end, enclosing_fn_name, enclosing_type_name)`.

    Scans strictly outward from `byte_off` along indentation boundaries so
    completion never reparses unrelated declarations in large files. Includes
    the cursor's own `def`/`fn` header line (and multi-line signature closing
    line) so parameter rename/references stay scoped to that function.
    """
    var bs = src.as_bytes()
    var n = len(bs)
    var cur = byte_off
    if cur < 0:
        cur = 0
    if cur > n:
        cur = n

    var cur_ls = cur
    while cur_ls > 0 and bs[cur_ls - 1] != UInt8(ord("\n")):
        cur_ls -= 1
    var cur_le = cur
    while cur_le < n and bs[cur_le] != UInt8(ord("\n")):
        cur_le += 1
    var ml_spans = _collect_multiline_string_spans(bs, cur_le)
    var cur_in_ml = _is_line_in_multiline_spans(ml_spans, cur_ls)
    var cur_is_blank = cur_in_ml or _is_blank_or_comment_line(
        bs, cur_ls, cur_le
    )
    var cur_indent = _line_indent_cols(
        bs, cur_ls, cur_le
    ) if not cur_is_blank else 9999

    var block_start = 0
    var fn_name = String("")
    var type_name = String("")
    var min_indent = cur_indent
    var found_fn = False
    var found_type = False
    var saw_col0_close_cont = False

    # Inspect the cursor line itself first so `def foo(x: Int):` and nested
    # `def inner(x: Int):` own their own header and body scope.
    if not cur_is_blank:
        var cur_hdr = _classify_header_line(src, bs, cur_ls, cur_le)
        if cur_hdr[0] == 1:
            fn_name = cur_hdr[1].copy()
            block_start = cur_ls
            found_fn = True
            min_indent = cur_indent
        elif cur_hdr[0] == 2:
            type_name = cur_hdr[1].copy()
            block_start = cur_ls
            found_type = True
        else:
            # Handle closing line `) -> T:` or `last_param: T) -> T:` of a multi-line `def`.
            var cur_ml = _match_multiline_fn_header_closing_line(
                src, bs, cur_ls, cur_le, n, ml_spans
            )
            if cur_ml[0] >= 0:
                var ole = cur_ml[0]
                while ole < n and bs[ole] != UInt8(ord("\n")):
                    ole += 1
                fn_name = cur_ml[1].copy()
                block_start = cur_ml[0]
                found_fn = True
                min_indent = _line_indent_cols(bs, cur_ml[0], ole)
                cur_ls = cur_ml[0]
            elif (
                cur_indent == 0
                and cur_ls < cur_le
                and (
                    bs[cur_ls] == UInt8(ord(")"))
                    or bs[cur_ls] == UInt8(ord("]"))
                )
            ):
                # Cursor is on a col-0 `](` or `) -> ...[` continuation line
                # of a multi-line `def` header; scan upward to its `def` line.
                saw_col0_close_cont = True
                min_indent = 9999

    var scan_end = cur_ls
    while scan_end > 0 and not found_type:
        var ls = scan_end - 1
        while ls > 0 and bs[ls - 1] != UInt8(ord("\n")):
            ls -= 1
        var le = scan_end - 1
        scan_end = ls
        if _is_line_in_or_starts_multiline_string(bs, ls, le, ml_spans):
            continue
        if _is_blank_or_comment_line(bs, ls, le):
            continue
        var ind = _line_indent_cols(bs, ls, le)
        if ind >= min_indent:
            continue
        var hdr = _classify_header_line(src, bs, ls, le)
        if hdr[0] == 1:
            if (
                saw_col0_close_cont
                and not found_fn
                and _find_fn_header_colon_line_end(bs, ls, n) < cur_le
            ):
                block_start = cur_ls
                break
            if not found_fn:
                fn_name = hdr[1].copy()
                block_start = ls
                found_fn = True
            min_indent = ind
            if min_indent == 0:
                break
        elif hdr[0] == 2:
            type_name = hdr[1].copy()
            if not found_fn:
                block_start = ls
            break
        else:
            var ml_hdr = _match_multiline_fn_header_closing_line(
                src, bs, ls, le, n, ml_spans
            )
            if ml_hdr[0] >= 0:
                if not found_fn:
                    fn_name = ml_hdr[1].copy()
                    block_start = ml_hdr[0]
                    found_fn = True
                var ole = ml_hdr[0]
                while ole < n and bs[ole] != UInt8(ord("\n")):
                    ole += 1
                min_indent = _line_indent_cols(bs, ml_hdr[0], ole)
                scan_end = ml_hdr[0]
                if min_indent == 0:
                    break
            elif ind == 0:
                if (
                    not found_fn
                    and ls < le
                    and (bs[ls] == UInt8(ord(")")) or bs[ls] == UInt8(ord("]")))
                ):
                    saw_col0_close_cont = True
                    continue
                if not found_fn:
                    block_start = ls
                break
            else:
                min_indent = ind

    # Clamp `block_end` at the next outer/sibling decl boundary AFTER the signature colon.
    var block_end = n
    var body_scan_le = cur_le
    if found_fn:
        var colon_le = _find_fn_header_colon_line_end(bs, block_start, n)
        if colon_le > body_scan_le:
            body_scan_le = colon_le
    var triple_q: UInt8 = 0
    var triple_raw = False
    var is_single_cont = False
    var state_pos = block_start
    while state_pos < body_scan_le and state_pos < n:
        var state_nl = state_pos
        while state_nl < n and bs[state_nl] != UInt8(ord("\n")):
            state_nl += 1
        _advance_line_triple_state(
            bs, state_pos, state_nl, triple_q, triple_raw, is_single_cont
        )
        if state_nl >= body_scan_le:
            break
        state_pos = state_nl + 1
    var pos = body_scan_le
    if pos < n and bs[pos] == UInt8(ord("\n")):
        pos += 1
    var header_indent = _line_indent_cols(bs, block_start, n)
    while pos < n:
        var nl = pos
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        var started_in_triple = triple_q != 0
        _advance_line_triple_state(
            bs, pos, nl, triple_q, triple_raw, is_single_cont
        )
        var starts_ml_str = False
        if not started_in_triple and triple_q != 0:
            var lp = pos
            while lp < nl and (
                bs[lp] == UInt8(ord(" ")) or bs[lp] == UInt8(ord("\t"))
            ):
                lp += 1
            if lp < nl and _cm_match_str_prefix(bs, lp, nl)[0]:
                starts_ml_str = True
        if (
            not started_in_triple
            and not starts_ml_str
            and not _is_blank_or_comment_line(bs, pos, nl)
        ):
            var ind = _line_indent_cols(bs, pos, nl)
            if ind <= header_indent and pos > body_scan_le:
                block_end = pos
                break
        pos = nl + 1

    return (block_start, block_end, fn_name^, type_name^)


def reparse_completion_block(
    old_tree: Optional[GreenTree],
    src: String,
    byte_off: Int,
    prefix_only: Bool = True,
) -> GreenTree:
    """Reparse only the enclosing block (up to cursor when `prefix_only=True`).
    """
    var binfo = extract_enclosing_block_slice(src, byte_off)
    var bstart = binfo[0]
    var bend = byte_off if prefix_only else binfo[1]
    if bend < bstart:
        bend = bstart
    if bend > src.byte_length():
        bend = src.byte_length()

    if not prefix_only:
        if case .some(gt) = old_tree:
            if Int(gt.text_len()) == src.byte_length():
                var inc = reparse_edit(gt, src, bstart, bstart, String(""))
                if not inc.did_fallback:
                    return inc.tree.copy()

    var slice_src = String(src[byte=bstart:bend])
    return parse_source(slice_src, PARSE_FULL)


# ---------------------------------------------------------------------------
# Cursor Analysis & Local Scope / Type Inference Helpers
# ---------------------------------------------------------------------------


def _extract_dotted_receiver_before_dot(
    src: String, bs: Span[UInt8, _], dot_idx: Int
) -> List[String]:
    """Walk backward from `dot_idx` collecting `a.b.c` (stripping trailing `()`).
    """
    var rev = List[String]()
    var pos = dot_idx
    while pos > 0:
        # Skip whitespace immediately before `.` or `(`.
        while pos > 0 and (
            bs[pos - 1] == UInt8(ord(" ")) or bs[pos - 1] == UInt8(ord("\t"))
        ):
            pos -= 1
        if pos > 0 and bs[pos - 1] == UInt8(ord(")")):
            var depth = 1
            pos -= 1
            while pos > 0 and depth > 0:
                pos -= 1
                if bs[pos] == UInt8(ord(")")):
                    depth += 1
                elif bs[pos] == UInt8(ord("(")):
                    depth -= 1
        if pos > 0 and bs[pos - 1] == UInt8(ord("]")):
            var depth = 1
            pos -= 1
            while pos > 0 and depth > 0:
                pos -= 1
                if bs[pos] == UInt8(ord("]")):
                    depth += 1
                elif bs[pos] == UInt8(ord("[")):
                    depth -= 1
        var end = pos
        while pos > 0 and _is_ident_char(bs[pos - 1]):
            pos -= 1
        if pos == end:
            break
        rev.append(String(src[byte=pos:end]))
        if pos > 0 and bs[pos - 1] == UInt8(ord(".")):
            pos -= 1
            continue
        break
    var chain = List[String](capacity=len(rev))
    var i = len(rev) - 1
    while i >= 0:
        chain.append(rev[i].copy())
        i -= 1
    return chain^


def _find_enclosing_call_context(
    src: String, bs: Span[UInt8, _], block_start: Int, cursor: Int
) -> Tuple[Bool, String, String, Int, List[String]]:
    """Scan backward from `cursor` to detect an enclosing unclosed `callee(...)`.

    Returns `(found, callee_name, callee_receiver, pos_arg_count, used_kwargs)`.
    """
    var p = cursor
    var paren_depth = 0
    var bracket_depth = 0
    var brace_depth = 0
    var open_paren = -1
    var quote: UInt8 = 0

    while p > block_start:
        p -= 1
        var b = bs[p]
        if quote != 0:
            if b == quote and (p == 0 or bs[p - 1] != UInt8(ord("\\"))):
                quote = 0
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            quote = b
            continue
        if b == UInt8(ord(")")):
            paren_depth += 1
        elif b == UInt8(ord("]")):
            bracket_depth += 1
        elif b == UInt8(ord("}")):
            brace_depth += 1
        elif b == UInt8(ord("(")):
            if paren_depth == 0 and bracket_depth == 0 and brace_depth == 0:
                open_paren = p
                break
            if paren_depth > 0:
                paren_depth -= 1
        elif b == UInt8(ord("[")) and bracket_depth > 0:
            bracket_depth -= 1
        elif b == UInt8(ord("{")) and brace_depth > 0:
            brace_depth -= 1

    if open_paren <= block_start:
        return (False, String(""), String(""), 0, List[String]())

    # Reject `def foo(`, `fn foo(`, `struct Foo(`, `if (`, `from x import (`.
    var cal_end = open_paren
    while cal_end > block_start and (
        bs[cal_end - 1] == UInt8(ord(" "))
        or bs[cal_end - 1] == UInt8(ord("\t"))
    ):
        cal_end -= 1
    # Skip generic `[T]` on constructor calls like `List[Int](`.
    if cal_end > block_start and bs[cal_end - 1] == UInt8(ord("]")):
        var bd = 1
        cal_end -= 1
        while cal_end > block_start and bd > 0:
            cal_end -= 1
            if bs[cal_end] == UInt8(ord("]")):
                bd += 1
            elif bs[cal_end] == UInt8(ord("[")):
                bd -= 1
    var cal_start = cal_end
    while cal_start > block_start and _is_ident_char(bs[cal_start - 1]):
        cal_start -= 1
    if cal_start == cal_end:
        return (False, String(""), String(""), 0, List[String]())
    var callee = String(src[byte=cal_start:cal_end])
    var kw_tok = lookup_keyword(callee.as_bytes(), 0, callee.byte_length())
    if kw_tok != SyntaxKind.TOK_IDENT and kw_tok != SyntaxKind.KW_SELF_TYPE:
        return (False, String(""), String(""), 0, List[String]())

    # Also check if preceded by `def`/`fn`/`struct`/`trait`/`enum`/`union` header.
    var prev_end = cal_start
    while prev_end > block_start and (
        bs[prev_end - 1] == UInt8(ord(" "))
        or bs[prev_end - 1] == UInt8(ord("\t"))
    ):
        prev_end -= 1
    var prev_start = prev_end
    while prev_start > block_start and _is_ident_char(bs[prev_start - 1]):
        prev_start -= 1
    if prev_end > prev_start:
        var prev_w = String(src[byte=prev_start:prev_end])
        if (
            prev_w == "def"
            or prev_w == "fn"
            or prev_w == "struct"
            or prev_w == "trait"
            or prev_w == "enum"
            or prev_w == "union"
            or prev_w == "__extension"
            or prev_w == "import"
        ):
            return (False, String(""), String(""), 0, List[String]())

    var receiver = String("")
    if cal_start > block_start and bs[cal_start - 1] == UInt8(ord(".")):
        var rchain = _extract_dotted_receiver_before_dot(src, bs, cal_start - 1)
        if len(rchain) > 0:
            receiver = rchain[len(rchain) - 1].copy()

    # Count top-level commas and collect already-used keyword arguments.
    var used_kw = List[String]()
    var pos_count = 0
    var q: UInt8 = 0
    var pd = 0
    var bd = 0
    var cd = 0
    var arg_start = open_paren + 1
    var i = open_paren + 1
    while i <= cursor:
        var at_end = i == cursor
        var b: UInt8 = UInt8(ord(",")) if at_end else bs[i]
        if not at_end:
            if q != 0:
                if b == UInt8(ord("\\")):
                    i += 2
                    continue
                if b == q:
                    q = 0
                i += 1
                continue
            if b == UInt8(ord("#")):
                while i < cursor and bs[i] != UInt8(ord("\n")):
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
            var seg = _trim_ws(String(src[byte=arg_start:i]))
            var eq_idx = -1
            var sb = seg.as_bytes()
            for j in range(len(sb)):
                if sb[j] == UInt8(ord("=")):
                    var prev_is_cmp = j > 0 and (
                        sb[j - 1] == UInt8(ord("!"))
                        or sb[j - 1] == UInt8(ord("<"))
                        or sb[j - 1] == UInt8(ord(">"))
                        or sb[j - 1] == UInt8(ord("="))
                    )
                    var next_is_eq = j + 1 < len(sb) and sb[j + 1] == UInt8(
                        ord("=")
                    )
                    if not prev_is_cmp and not next_is_eq:
                        eq_idx = j
                    break
            if eq_idx > 0:
                var kw_name = _trim_ws(String(seg[byte=0:eq_idx]))
                if kw_name.byte_length() > 0:
                    used_kw.append(kw_name^)
            elif not at_end:
                pos_count += 1
            arg_start = i + 1
        i += 1

    return (True, callee^, receiver^, pos_count, used_kw^)


def _detect_multiline_import_prefix(
    src: String, bs: Span[UInt8, _], block_start: Int, cursor: Int
) -> Optional[String]:
    var p = cursor
    var pd = 0
    while p > block_start:
        p -= 1
        var b = bs[p]
        if b == UInt8(ord(")")):
            pd += 1
        elif b == UInt8(ord("(")):
            if pd == 0:
                var ls = p
                while ls > 0 and bs[ls - 1] != UInt8(ord("\n")):
                    ls -= 1
                var hdr = _trim_ws(String(src[byte=ls:cursor]))
                if hdr.startswith("from ") and " import " in hdr:
                    return Optional(hdr^)
                return None
            pd -= 1
    return None


def _parse_type_expr_from_annotation(raw: String) -> String:
    var s = _trim_ws(raw)
    if s.byte_length() == 0:
        return String("")
    var bs = s.as_bytes()
    var end = 0
    while end < len(bs):
        var b = bs[end]
        if (
            b == UInt8(ord("="))
            or b == UInt8(ord(","))
            or b == UInt8(ord(")"))
            or b == UInt8(ord(":"))
            or b == UInt8(ord("#"))
            or b == UInt8(ord("\n"))
        ):
            break
        end += 1
    return _trim_ws(String(s[byte=0:end]))


def _infer_expr_type_name(
    rhs_raw: String, locals_list: List[CompletionLocalBinding]
) -> String:
    """Fast expression type inference for `var x = <rhs>` in block prefix scans.
    """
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
    if bs[0] >= UInt8(ord("0")) and bs[0] <= UInt8(ord("9")):
        for i in range(n):
            if bs[i] == UInt8(ord(".")):
                return String("Float64")
        return String("Int")
    if (
        bs[0] == UInt8(ord("-"))
        and n > 1
        and bs[1] >= UInt8(ord("0"))
        and bs[1] <= UInt8(ord("9"))
    ):
        for i in range(1, n):
            if bs[i] == UInt8(ord(".")):
                return String("Float64")
        return String("Int")
    # Constructor call: `TypeName(...)` or `TypeName[T](...)`
    var head_end = 0
    while head_end < n and _is_ident_char(bs[head_end]):
        head_end += 1
    if head_end > 0:
        var head = String(rhs[byte=0:head_end])
        if head_end == n:
            for i in range(len(locals_list)):
                if (
                    locals_list[i].name == head
                    and locals_list[i].type_name.byte_length() > 0
                ):
                    return locals_list[i].type_name.copy()
        var after = head_end
        while after < n and (
            bs[after] == UInt8(ord(" ")) or bs[after] == UInt8(ord("\t"))
        ):
            after += 1
        if after < n and (
            bs[after] == UInt8(ord("(")) or bs[after] == UInt8(ord("["))
        ):
            var h0 = head.as_bytes()[0]
            if h0 >= UInt8(ord("A")) and h0 <= UInt8(ord("Z")):
                return head^
    return String("")


def scan_block_locals(
    src: String,
    block_start: Int,
    cursor: Int,
    enclosing_type_name: String,
    extra_locals: List[CompletionLocalBinding] = List[CompletionLocalBinding](),
) -> List[CompletionLocalBinding]:
    """Scan enclosing block prefix up to `cursor` collecting params and locals.
    """
    var out = List[CompletionLocalBinding]()
    for i in range(len(extra_locals)):
        out.append(extra_locals[i].copy())

    var bs = src.as_bytes()
    var end = cursor
    if end > len(bs):
        end = len(bs)
    var pos = block_start
    if pos < 0:
        pos = 0

    var saw_block_header = False
    var block_is_fn = False
    var block_indent = 0
    var triple_q: UInt8 = 0
    var triple_raw = False
    var is_single_cont = False

    while pos < end:
        var nl = pos
        while nl < end and bs[nl] != UInt8(ord("\n")):
            nl += 1
        if triple_q != 0:
            _advance_line_triple_state(
                bs, pos, nl, triple_q, triple_raw, is_single_cont
            )
            pos = nl + 1
            continue
        var line = String(src[byte=pos:nl])
        var trimmed = _trim_ws(line)
        if trimmed.byte_length() > 0 and not trimmed.startswith("#"):
            var line_ind = _line_indent_cols(bs, pos, nl)
            var line_hdr = _classify_header_line(src, bs, pos, nl)
            if not saw_block_header:
                saw_block_header = True
                block_is_fn = line_hdr[0] == 1
                block_indent = line_ind
            # Function parameters: `def f(a: T, b: U):` (including multiline header)
            if (
                trimmed.startswith("def ")
                or trimmed.startswith("fn ")
                or trimmed.startswith("async def ")
                or trimmed.startswith("async fn ")
            ):
                if block_is_fn and line_ind > block_indent:
                    var nested_name = line_hdr[1].copy()
                    if nested_name.byte_length() > 0:
                        out.append(
                            CompletionLocalBinding(
                                nested_name,
                                String(""),
                                False,
                                False,
                                UInt32(pos),
                                is_func=True,
                            )
                        )
                    var n_colon_le = _find_fn_header_colon_line_end(
                        bs, pos, end
                    )
                    pos = n_colon_le + 1
                    var n_tq: UInt8 = 0
                    var n_tr = False
                    var n_sc = False
                    while pos < end:
                        var nnl = pos
                        while nnl < end and bs[nnl] != UInt8(ord("\n")):
                            nnl += 1
                        var started_in_ml = n_tq != 0
                        _advance_line_triple_state(
                            bs, pos, nnl, n_tq, n_tr, n_sc
                        )
                        var starts_ml_str = False
                        if not started_in_ml and n_tq != 0:
                            var lp = pos
                            while lp < nnl and (
                                bs[lp] == UInt8(ord(" "))
                                or bs[lp] == UInt8(ord("\t"))
                            ):
                                lp += 1
                            if (
                                lp < nnl
                                and _cm_match_str_prefix(bs, lp, nnl)[0]
                            ):
                                starts_ml_str = True
                        if (
                            not started_in_ml
                            and not starts_ml_str
                            and not _is_blank_or_comment_line(bs, pos, nnl)
                        ):
                            if _line_indent_cols(bs, pos, nnl) <= line_ind:
                                break
                        pos = nnl + 1
                    continue
                var hdr_end = nl
                var hdr_pos = pos
                var pd = 0
                var saw_lp = False
                var scan_i = pos
                while scan_i < end:
                    var ch = bs[scan_i]
                    if ch == UInt8(ord("(")):
                        if not saw_lp:
                            hdr_pos = scan_i + 1
                            saw_lp = True
                        pd += 1
                    elif ch == UInt8(ord(")")):
                        pd -= 1
                        if saw_lp and pd == 0:
                            hdr_end = scan_i
                            break
                    scan_i += 1
                if saw_lp and hdr_end > hdr_pos:
                    var param_blob = String(src[byte=hdr_pos:hdr_end])
                    var pbs = param_blob.as_bytes()
                    var ps = 0
                    var bd = 0
                    var prd = 0
                    var j = 0
                    while j <= len(pbs):
                        var is_end = j == len(pbs)
                        var cb: UInt8 = UInt8(ord(",")) if is_end else pbs[j]
                        if not is_end:
                            if cb == UInt8(ord("[")):
                                bd += 1
                            elif cb == UInt8(ord("]")) and bd > 0:
                                bd -= 1
                            elif cb == UInt8(ord("(")):
                                prd += 1
                            elif cb == UInt8(ord(")")) and prd > 0:
                                prd -= 1
                        if bd == 0 and prd == 0 and cb == UInt8(ord(",")):
                            var pseg = _trim_ws(String(param_blob[byte=ps:j]))
                            if (
                                pseg.byte_length() > 0
                                and pseg != "/"
                                and pseg != "*"
                            ):
                                # Strip convention keywords (`read`, `mut`, `var`, `out`, `deinit`, `ref`, `owned`, `borrowed`, `inout`).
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
                                        var rest = _trim_ws(
                                            String(
                                                ptok[byte = sk.byte_length() :]
                                            )
                                        )
                                        ptok = rest^
                                        break
                                if ptok.startswith("**"):
                                    var rest = String(ptok[byte=2:])
                                    ptok = rest^
                                elif ptok.startswith("*"):
                                    var rest = String(ptok[byte=1:])
                                    ptok = rest^
                                var p_bs = ptok.as_bytes()
                                var nm_end = 0
                                while nm_end < len(p_bs) and _is_ident_char(
                                    p_bs[nm_end]
                                ):
                                    nm_end += 1
                                if nm_end > 0:
                                    var pname = String(ptok[byte=0:nm_end])
                                    var ptype = String("")
                                    if (
                                        pname == "self"
                                        and enclosing_type_name.byte_length()
                                        > 0
                                    ):
                                        ptype = enclosing_type_name.copy()
                                    if case .some(col_idx) = ptok.find(":"):
                                        if col_idx >= nm_end:
                                            ptype = _parse_type_expr_from_annotation(
                                                String(
                                                    ptok[byte = col_idx + 1 :]
                                                )
                                            )
                                    out.append(
                                        CompletionLocalBinding(
                                            pname,
                                            ptype,
                                            True,
                                            False,
                                            UInt32(pos),
                                        )
                                    )
                            ps = j + 1
                        j += 1
                var outer_colon_le = _find_fn_header_colon_line_end(
                    bs, pos, end
                )
                if outer_colon_le > nl:
                    pos = outer_colon_le + 1
                    continue
            elif (
                trimmed.startswith("var ")
                or trimmed.startswith("comptime ")
                or trimmed.startswith("alias ")
            ):
                var is_comp = trimmed.startswith(
                    "comptime "
                ) or trimmed.startswith("alias ")
                var kw_len = 4 if trimmed.startswith("var ") else (
                    9 if trimmed.startswith("comptime ") else 6
                )
                var rest = _trim_ws(String(trimmed[byte=kw_len:]))
                var rbs = rest.as_bytes()
                var nm_end = 0
                while nm_end < len(rbs) and _is_ident_char(rbs[nm_end]):
                    nm_end += 1
                if nm_end > 0:
                    var vname = String(rest[byte=0:nm_end])
                    var vtype = String("")
                    var after_nm = _trim_ws(String(rest[byte=nm_end:]))
                    if after_nm.startswith(":"):
                        vtype = _parse_type_expr_from_annotation(
                            String(after_nm[byte=1:])
                        )
                    elif after_nm.startswith("="):
                        vtype = _infer_expr_type_name(
                            String(after_nm[byte=1:]), out
                        )
                    out.append(
                        CompletionLocalBinding(
                            vname, vtype, False, is_comp, UInt32(pos)
                        )
                    )
            elif trimmed.startswith("for "):
                var rest = _trim_ws(String(trimmed[byte=4:]))
                if case .some(in_idx) = rest.find(" in "):
                    var target = _trim_ws(String(rest[byte=0:in_idx]))
                    var tbs = target.as_bytes()
                    var nm_end = 0
                    while nm_end < len(tbs) and _is_ident_char(tbs[nm_end]):
                        nm_end += 1
                    if nm_end > 0:
                        out.append(
                            CompletionLocalBinding(
                                String(target[byte=0:nm_end]),
                                String(""),
                                False,
                                False,
                                UInt32(pos),
                            )
                        )
            elif trimmed.startswith("with ") or trimmed.startswith("except "):
                if case .some(as_idx) = trimmed.find(" as "):
                    var rest = _trim_ws(String(trimmed[byte = as_idx + 4 :]))
                    var rbs = rest.as_bytes()
                    var nm_end = 0
                    while nm_end < len(rbs) and _is_ident_char(rbs[nm_end]):
                        nm_end += 1
                    if nm_end > 0:
                        out.append(
                            CompletionLocalBinding(
                                String(rest[byte=0:nm_end]),
                                String(""),
                                False,
                                False,
                                UInt32(pos),
                            )
                        )
        _advance_line_triple_state(
            bs, pos, nl, triple_q, triple_raw, is_single_cont
        )
        pos = nl + 1
    return out^


def _lookup_local_type(
    locals_list: List[CompletionLocalBinding], name: String
) -> String:
    var i = len(locals_list) - 1
    while i >= 0:
        if (
            locals_list[i].name == name
            and locals_list[i].type_name.byte_length() > 0
        ):
            return locals_list[i].type_name.copy()
        i -= 1
    return String("")


def _detect_expected_type_for_dot(
    src: String,
    bs: Span[UInt8, _],
    block_start: Int,
    dot_idx: Int,
    line_prefix: String,
    locals_list: List[CompletionLocalBinding],
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
) -> String:
    """Infer contextual expected type name for `.<cursor>` (Mode 2)."""
    var lp = _trim_ws(line_prefix)
    # Pattern 1: `var x: Color = .` or `x: Color = .`
    if case .some(eq_idx) = lp.rfind("="):
        var lhs = _trim_ws(String(lp[byte=0:eq_idx]))
        # Handle `x == .` / `x != .`
        if lhs.endswith("=") or lhs.endswith("!"):
            var cmp_lhs = _trim_ws(
                String(lhs[byte = 0 : lhs.byte_length() - 1])
            )
            var t = _lookup_local_type(locals_list, cmp_lhs)
            if t.byte_length() > 0:
                return _strip_generic_args(t)
        else:
            if case .some(col_idx) = lhs.rfind(":"):
                var t = _parse_type_expr_from_annotation(
                    String(lhs[byte = col_idx + 1 :])
                )
                if t.byte_length() > 0:
                    return _strip_generic_args(t)
            if lhs.startswith("var "):
                var vnm = _trim_ws(String(lhs[byte=4:]))
                var t = _lookup_local_type(locals_list, vnm)
                if t.byte_length() > 0:
                    return _strip_generic_args(t)
            var t = _lookup_local_type(locals_list, lhs)
            if t.byte_length() > 0:
                return _strip_generic_args(t)

    # Pattern 2: `case .` inside `match <subj>:`
    if lp.startswith("case "):
        var p = dot_idx
        while p > block_start:
            p -= 1
            if bs[p] == UInt8(ord("\n")) or p == block_start:
                var ls = p + 1 if bs[p] == UInt8(ord("\n")) else p
                var le = ls
                while le < len(bs) and bs[le] != UInt8(ord("\n")):
                    le += 1
                var ltxt = _trim_ws(String(src[byte=ls:le]))
                if ltxt.startswith("match "):
                    var subj = _trim_ws(String(ltxt[byte=6:]))
                    if subj.endswith(":"):
                        var s2 = _trim_ws(
                            String(subj[byte = 0 : subj.byte_length() - 1])
                        )
                        subj = s2^
                    var t = _lookup_local_type(locals_list, subj)
                    if t.byte_length() > 0:
                        return _strip_generic_args(t)
                    break

    # Pattern 3: `return .` -> enclosing function return type
    if lp.startswith("return "):
        var binfo = extract_enclosing_block_slice(src, dot_idx)
        var fn_name = binfo[2]
        if fn_name.byte_length() > 0:
            var ret = _lookup_fn_return_type(
                fn_name, tree, item_tree, interner, base_image
            )
            if ret.byte_length() > 0:
                return _strip_generic_args(ret)

    # Pattern 4: inside call `f(.` -> callee parameter type at `pos_arg_count`
    var call_ctx = _find_enclosing_call_context(src, bs, block_start, dot_idx)
    if call_ctx[0]:
        var cname = call_ctx[1]
        var arg_idx = call_ctx[3]
        var ptype = _lookup_fn_arg_type(
            cname, arg_idx, tree, item_tree, interner, base_image
        )
        if ptype.byte_length() > 0:
            return _strip_generic_args(ptype)

    return String("")


def _lookup_fn_return_type(
    fn_name: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
) -> String:
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if it.kind == ItemKind.FUNC and interner.resolve(it.name) == fn_name:
            var sres = build_decl_signature_from_cst(
                tree.arena[], it, interner, DeclId(UInt32(i))
            )
            if (
                sres.is_known()
                and sres.value.value().return_type.byte_length() > 0
            ):
                return sres.value.value().return_type.copy()
    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(fn_name)
        for i in range(len(matches)):
            if case .some(rec) = img.decl_record(matches[i].raw):
                if (
                    rec.kind == CoreDeclKind.FN.code
                    and rec.return_type != INVALID_RAW_ID
                ):
                    return img.format_type(rec.return_type)
    return String("")


def _lookup_fn_arg_type(
    fn_name: String,
    arg_idx: Int,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
) -> String:
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if it.kind == ItemKind.FUNC and interner.resolve(it.name) == fn_name:
            var sres = build_decl_signature_from_cst(
                tree.arena[], it, interner, DeclId(UInt32(i))
            )
            if sres.is_known():
                ref sig = sres.value.value()
                var vis = 0
                for ai in range(len(sig.args)):
                    if sig.args[ai].is_self:
                        continue
                    if vis == arg_idx:
                        return sig.args[ai].type_name.copy()
                    vis += 1
    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(fn_name)
        for i in range(len(matches)):
            if case .some(rec) = img.decl_record(matches[i].raw):
                if rec.kind == CoreDeclKind.FN.code:
                    var args = img.decl_args(rec.decl_id)
                    var vis = 0
                    for ai in range(len(args)):
                        if (args[ai].flags & ARG_SPEC_SELF) != 0 or (
                            args[ai].flags & ARG_SPEC_IMPLICIT
                        ) != 0:
                            continue
                        if vis == arg_idx:
                            return img.format_type(args[ai].type_id)
                        vis += 1
    return String("")


# ---------------------------------------------------------------------------
# Cursor Analysis Entry Point
# ---------------------------------------------------------------------------


# upstream: Mojo/lib/MojoParser/ParserExprs.cpp
def analyze_completion_cursor(
    src: String,
    byte_off: Int,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage] = None,
    hooks: CompletionHooks = CompletionHooks(),
) -> CompletionCursorContext:
    """Classify the cursor into one of the 5 completion modes using prefix scanning.
    """
    var ctx = CompletionCursorContext()
    var bs = src.as_bytes()
    var n = len(bs)
    var cur = byte_off
    if cur < 0:
        cur = 0
    if cur > n:
        cur = n

    var binfo = extract_enclosing_block_slice(src, cur)
    ctx.block_start_byte = UInt32(binfo[0])
    ctx.block_end_byte = UInt32(binfo[1])
    ctx.enclosing_fn_name = binfo[2].copy()
    ctx.enclosing_type_name = binfo[3].copy()

    var ls = cur
    while ls > 0 and bs[ls - 1] != UInt8(ord("\n")):
        ls -= 1
    if _is_byte_in_string_or_comment(bs, cur, exclude_open_start=True):
        ctx.in_comment_or_string = True
        return ctx^

    var raw_line_prefix = String(src[byte=ls:cur])
    var trimmed_lp = _trim_ws(raw_line_prefix)
    ctx.line_prefix = trimmed_lp.copy()

    # Mode 3: `from ... import ...` / `import ...` (single-line or multiline)
    if trimmed_lp.startswith("from ") or trimmed_lp.startswith("import "):
        if case .some(imp_idx) = trimmed_lp.find(" import "):
            if trimmed_lp.startswith("from "):
                ctx.kind = CompletionContextKind.import_symbol
                ctx.module_path = _trim_ws(String(trimmed_lp[byte=5:imp_idx]))
                var tail = String(trimmed_lp[byte = imp_idx + 8 :])
                var tb = tail.as_bytes()
                var ps = len(tb)
                while ps > 0 and _is_ident_char(tb[ps - 1]):
                    ps -= 1
                ctx.prefix = String(tail[byte=ps:])
                return ctx^
        ctx.kind = CompletionContextKind.import_module
        var tail = String(trimmed_lp[byte=5:]) if trimmed_lp.startswith(
            "from "
        ) else String(trimmed_lp[byte=7:])
        tail = _trim_ws(tail)
        if case .some(dot_idx) = tail.rfind("."):
            ctx.module_path = String(tail[byte=0:dot_idx])
            ctx.prefix = String(tail[byte = dot_idx + 1 :])
        else:
            ctx.module_path = String("")
            ctx.prefix = tail^
        return ctx^

    if case .some(multi_imp) = _detect_multiline_import_prefix(
        src, bs, binfo[0], cur
    ):
        if case .some(imp_idx) = multi_imp.find(" import "):
            ctx.kind = CompletionContextKind.import_symbol
            ctx.module_path = _trim_ws(String(multi_imp[byte=5:imp_idx]))
            var ps = cur
            while ps > ls and _is_ident_char(bs[ps - 1]):
                ps -= 1
            ctx.prefix = String(src[byte=ps:cur])
            return ctx^

    # Extract trailing identifier prefix before cursor.
    var pfx_start = cur
    while pfx_start > ls and _is_ident_char(bs[pfx_start - 1]):
        pfx_start -= 1
    ctx.prefix = String(src[byte=pfx_start:cur])

    # Mode 1 (`foo.`) vs Mode 2 (`.Variant`)
    if pfx_start > 0 and bs[pfx_start - 1] == UInt8(ord(".")):
        var dot_idx = pfx_start - 1
        var before_dot = dot_idx
        while before_dot > ls and (
            bs[before_dot - 1] == UInt8(ord(" "))
            or bs[before_dot - 1] == UInt8(ord("\t"))
        ):
            before_dot -= 1
        var is_member = before_dot > ls and (
            _is_ident_char(bs[before_dot - 1])
            or bs[before_dot - 1] == UInt8(ord(")"))
            or bs[before_dot - 1] == UInt8(ord("]"))
        )
        if is_member and _is_ident_char(bs[before_dot - 1]):
            var wend = before_dot
            var wstart = wend
            while wstart > ls and _is_ident_char(bs[wstart - 1]):
                wstart -= 1
            var wkind = lookup_keyword(bs, wstart, wend)
            if (
                wkind != SyntaxKind.TOK_IDENT
                and wkind != SyntaxKind.KW_SELF_TYPE
                and wkind != SyntaxKind.KW_TRUE
                and wkind != SyntaxKind.KW_FALSE
                and wkind != SyntaxKind.KW_NONE
            ):
                is_member = False
        if is_member:
            var chain = _extract_dotted_receiver_before_dot(src, bs, dot_idx)
            if len(chain) > 0:
                ctx.kind = CompletionContextKind.member_access
                ctx.receiver_name = chain[len(chain) - 1].copy()
                ctx.receiver_chain = chain^
                return ctx^
        # Bare `.` / `=.` / `(.` / `case .` -> Mode 2 contextual enum/union variant
        ctx.kind = CompletionContextKind.contextual_dot
        if hooks.expected_type_override.byte_length() > 0:
            ctx.expected_type_hint = _strip_generic_args(
                hooks.expected_type_override
            )
        else:
            var locals_list = scan_block_locals(
                src, binfo[0], cur, ctx.enclosing_type_name, hooks.local_types
            )
            ctx.expected_type_hint = _detect_expected_type_for_dot(
                src,
                bs,
                binfo[0],
                dot_idx,
                raw_line_prefix,
                locals_list,
                tree,
                item_tree,
                interner,
                base_image,
            )
        return ctx^

    # Mode 4: inside `callee(...)` call argument list
    var call_ctx = _find_enclosing_call_context(src, bs, binfo[0], cur)
    if call_ctx[0]:
        ctx.kind = CompletionContextKind.keyword_arg
        ctx.callee_name = call_ctx[1].copy()
        ctx.callee_receiver = call_ctx[2].copy()
        ctx.pos_arg_count = call_ctx[3]
        ctx.used_kwargs = call_ctx[4].copy()
        return ctx^

    # Mode 5: default lexical scope
    ctx.kind = CompletionContextKind.lexical_scope
    return ctx^


# ---------------------------------------------------------------------------
# Candidate Sorting, Deduplication & Adding
# ---------------------------------------------------------------------------


def _item_less(a: LspCompletionItem, b: LspCompletionItem) -> Bool:
    if a.sort_priority != b.sort_priority:
        return a.sort_priority < b.sort_priority
    return a.label < b.label


@inline(.never)
def _sort_items(mut items: List[LspCompletionItem]):
    var n = len(items)
    if n <= 1:
        return
    var buf = List[LspCompletionItem](capacity=n)
    for i in range(n):
        buf.append(items[i].copy())
    var width = 1
    while width < n:
        var left = 0
        while left < n:
            var mid = min(left + width, n)
            var right = min(left + width * 2, n)
            var i = left
            var j = mid
            var k = left
            while i < mid and j < right:
                if _item_less(items[j], items[i]):
                    buf[k] = items[j].copy()
                    j += 1
                else:
                    buf[k] = items[i].copy()
                    i += 1
                k += 1
            while i < mid:
                buf[k] = items[i].copy()
                i += 1
                k += 1
            while j < right:
                buf[k] = items[j].copy()
                j += 1
                k += 1
            left += width * 2
        for idx in range(n):
            items[idx] = buf[idx].copy()
        width *= 2


def _add_candidate(
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
    label: String,
    kind: LspCompletionKind,
    detail: String,
    prefix: String,
    priority: UInt8,
    insert_text: String = "",
    data_json: String = "",
    allow_private: Bool = True,
    hide_dunder_unless_prefixed: Bool = False,
):
    if label.byte_length() == 0 or label == "_Self" or label in seen:
        return
    if not allow_private and _is_private_name(label):
        return
    if (
        hide_dunder_unless_prefixed
        and not prefix.startswith("__")
        and _is_dunder_name(label)
    ):
        return
    var m = _matches_prefix(label, prefix)
    if not m[0]:
        return
    var eff_prio = priority if m[1] else (
        priority + UInt8(1) if priority < UInt8(250) else priority
    )
    seen.add(label.copy())
    var ins = insert_text if insert_text.byte_length() > 0 else label
    out.append(
        LspCompletionItem(
            label=label.copy(),
            kind=kind,
            detail=detail.copy(),
            insert_text=ins.copy(),
            docstring=None,
            sort_priority=eff_prio,
            filter_text=label.copy(),
            data_json=data_json.copy(),
        )
    )


# ---------------------------------------------------------------------------
# Type Resolution Helpers (Local `ItemTree` + `FrozenBaseImage`)
# ---------------------------------------------------------------------------


def _follow_base_alias_chain(
    img: FrozenBaseImage, start_decl_idx: UInt32
) -> UInt32:
    """Follow alias chains (e.g. `Int -> SIMD[DType.int64, 1]`) with cycle cap.
    """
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


def _unwrap_completion_alias(
    raw_name: String, sem_snapshot: LspSemanticSnapshot
) -> String:
    var clean = _strip_generic_args(raw_name)
    if sem_snapshot.valid:
        return _strip_generic_args(sem_snapshot.unwrap_alias(clean))
    return clean^


def _resolve_receiver_type_name(
    ctx: CompletionCursorContext,
    locals_list: List[CompletionLocalBinding],
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    hooks: CompletionHooks,
    sem_snapshot: LspSemanticSnapshot,
) -> String:
    if hooks.receiver_type_override.byte_length() > 0:
        return _unwrap_completion_alias(
            hooks.receiver_type_override, sem_snapshot
        )
    var rname = ctx.receiver_name
    if rname == "self" and ctx.enclosing_type_name.byte_length() > 0:
        return _unwrap_completion_alias(ctx.enclosing_type_name, sem_snapshot)
    if len(ctx.receiver_chain) > 1:
        var cur_type = _lookup_local_type(locals_list, ctx.receiver_chain[0])
        if cur_type.byte_length() == 0:
            cur_type = ctx.receiver_chain[0].copy()
        cur_type = _unwrap_completion_alias(cur_type, sem_snapshot)
        for ci in range(1, len(ctx.receiver_chain)):
            var field_nm = ctx.receiver_chain[ci]
            var next_type = _lookup_field_type_on_type(
                cur_type, field_nm, tree, item_tree, interner, base_image
            )
            if next_type.byte_length() == 0 and sem_snapshot.valid:
                if case .some(ms) = sem_snapshot.lookup_member(
                    cur_type, field_nm
                ):
                    next_type = ms.type_name.copy()
            if next_type.byte_length() == 0:
                return ctx.receiver_name.copy()
            cur_type = _unwrap_completion_alias(next_type, sem_snapshot)
        return cur_type^

    var lt = _lookup_local_type(locals_list, rname)
    if lt.byte_length() > 0:
        return _unwrap_completion_alias(lt, sem_snapshot)

    if sem_snapshot.valid:
        var st = sem_snapshot.lookup_symbol_type(rname)
        if st.byte_length() > 0:
            return _unwrap_completion_alias(st, sem_snapshot)
        if case .some(fsigs) = sem_snapshot.local_fn_sigs.find(rname):
            if len(fsigs) > 0 and fsigs[0].return_type.byte_length() > 0:
                return _unwrap_completion_alias(
                    fsigs[0].return_type, sem_snapshot
                )

    # Check if receiver is a function call result (`make_pair().`).
    var ret = _lookup_fn_return_type(
        rname, tree, item_tree, interner, base_image
    )
    if ret.byte_length() > 0:
        return _unwrap_completion_alias(ret, sem_snapshot)

    # Could be a type name directly (`Color.`, `MyStruct.`) or module alias.
    return _unwrap_completion_alias(rname, sem_snapshot)


def _lookup_field_type_on_type(
    type_name: String,
    field_name: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
) -> String:
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if (
            it.kind == ItemKind.STRUCT
            or it.kind == ItemKind.ENUM
            or it.kind == ItemKind.UNION
        ) and interner.resolve(it.name) == type_name:
            var kids = item_tree.children_of(i)
            for k in range(len(kids)):
                ref kit = item_tree.items[kids[k]]
                if (
                    kit.kind == ItemKind.VAR
                    and interner.resolve(kit.name) == field_name
                ):
                    var sres = build_decl_signature_from_cst(
                        tree.arena[], kit, interner, DeclId(UInt32(kids[k]))
                    )
                    if (
                        sres.is_known()
                        and sres.value.value().alias_type.byte_length() > 0
                    ):
                        return sres.value.value().alias_type.copy()
                    var txt = tree.arena[].render(kit.node_handle)
                    if case .some(col_idx) = txt.find(":"):
                        return _parse_type_expr_from_annotation(
                            String(txt[byte = col_idx + 1 :])
                        )
    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(type_name)
        for i in range(len(matches)):
            var target = _follow_base_alias_chain(img, matches[i].raw)
            var flds = img.decl_fields(target)
            for fi in range(len(flds)):
                if img.get_str(flds[fi].name_sym) == field_name:
                    return img.format_type(flds[fi].type_id)
    return String("")


def _extract_declared_traits_from_header(
    arena: GreenArena, node: GreenHandle
) -> List[String]:
    var traits = List[String]()
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        if arena.child_kind(ch) == SyntaxKind.HEADER:
            var hdr_txt = arena.render(ch)
            var lp = -1
            var rp = -1
            var hb = hdr_txt.as_bytes()
            for j in range(len(hb)):
                if hb[j] == UInt8(ord("(")) and lp < 0:
                    lp = j
                elif hb[j] == UInt8(ord(")")) and lp >= 0:
                    rp = j
                    break
            if lp >= 0 and rp > lp + 1:
                var inner = String(hdr_txt[byte = lp + 1 : rp])
                var parts = inner.split(",")
                for pi in range(len(parts)):
                    var t = _strip_generic_args(String(parts[pi]))
                    if t.byte_length() > 0:
                        traits.append(t^)
            break
    return traits^


# ---------------------------------------------------------------------------
# Mode 1: Member Access (`foo.`)
# ---------------------------------------------------------------------------


def _collect_base_type_members(
    img: FrozenBaseImage,
    target_decl_idx: UInt32,
    prefix: String,
    only_variants_and_static: Bool,
    mut cache: CompletionCache,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
):
    var d_opt = img.decl_record(target_decl_idx)
    if not d_opt:
        return
    cache.ensure_base_modules(img)
    # 1. Fields (zero-copy slice on owner record).
    if not only_variants_and_static:
        var flds = img.decl_fields(target_decl_idx)
        for fi in range(len(flds)):
            var fname = String(img.get_str(flds[fi].name_sym))
            var data = _make_base_field_data_json(
                target_decl_idx, fname, String("")
            )
            _add_candidate(
                out,
                seen,
                fname,
                LspCompletionKind.field,
                String("field"),
                prefix,
                UInt8(0),
                data_json=data,
                allow_private=False,
            )

    # 2. Methods / nested types / enum cases via O(1) parent->children index.
    if case .some(kids) = cache._decls_by_parent.find(target_decl_idx):
        for ki in range(len(kids)):
            if case .some(rec) = img.decl_record(kids[ki]):
                if only_variants_and_static:
                    var is_var_or_static = (
                        rec.kind == CoreDeclKind.ALIAS.code
                        or rec.kind == CoreDeclKind.GLOBAL.code
                        or (
                            rec.kind == CoreDeclKind.FN.code
                            and (rec.flags & UInt32(1 << 3)) != 0
                        )
                    )
                    if not is_var_or_static:
                        continue
                var mname = String(img.get_str(rec.name_sym))
                var kind = _core_kind_to_completion_kind(rec.kind, True)
                var prio: UInt8 = UInt8(1)
                if (
                    only_variants_and_static
                    and rec.kind != CoreDeclKind.FN.code
                ):
                    kind = LspCompletionKind.enum_member
                    prio = UInt8(0)
                _add_candidate(
                    out,
                    seen,
                    mname,
                    kind,
                    String("method") if rec.kind
                    == CoreDeclKind.FN.code else String("member"),
                    prefix,
                    prio,
                    data_json=_make_base_data_json(rec.decl_id),
                    allow_private=False,
                    hide_dunder_unless_prefixed=True,
                )


def _collect_local_type_members(
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    type_name: String,
    prefix: String,
    only_variants_and_static: Bool,
    base_image: Optional[FrozenBaseImage],
    mut cache: CompletionCache,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
    doc_uri: String = "",
    doc_version: Optional[Int64] = None,
):
    var inherited_traits = List[String]()
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        var iname = interner.resolve(it.name)
        var is_match = (
            it.kind == ItemKind.STRUCT
            or it.kind == ItemKind.TRAIT
            or it.kind == ItemKind.ENUM
            or it.kind == ItemKind.UNION
            or it.kind == ItemKind.EXTENSION
        ) and _strip_generic_args(iname) == type_name
        if not is_match:
            continue

        if (
            it.kind == ItemKind.STRUCT
            or it.kind == ItemKind.ENUM
            or it.kind == ItemKind.UNION
        ):
            var ts = _extract_declared_traits_from_header(
                tree.arena[], it.node_handle
            )
            for ti in range(len(ts)):
                inherited_traits.append(ts[ti].copy())

        var kids = item_tree.children_of(i)
        for k in range(len(kids)):
            var kidx = kids[k]
            ref kit = item_tree.items[kidx]
            var kname = interner.resolve(kit.name)
            if only_variants_and_static:
                if (
                    kit.kind != ItemKind.VARIANT
                    and kit.kind != ItemKind.ALIAS
                    and kit.kind != ItemKind.COMPTIME
                ):
                    continue
            var prio: UInt8 = UInt8(0) if (
                kit.kind == ItemKind.VAR or kit.kind == ItemKind.VARIANT
            ) else UInt8(1)
            var detail = String("case") if kit.kind == ItemKind.VARIANT else (
                String("field") if kit.kind
                == ItemKind.VAR else (
                    String("method") if kit.kind
                    == ItemKind.FUNC else String("member")
                )
            )
            _add_candidate(
                out,
                seen,
                kname,
                _item_kind_to_completion_kind(kit.kind, True),
                detail,
                prefix,
                prio,
                data_json=_make_cst_data_json(
                    kidx, kname, doc_uri, doc_version
                ),
                allow_private=True,
                hide_dunder_unless_prefixed=True,
            )

    # Inherited trait methods from local `ItemTree` or `FrozenBaseImage`.
    if not only_variants_and_static:
        for ti in range(len(inherited_traits)):
            var tname = inherited_traits[ti]
            for i in range(len(item_tree.items)):
                ref it = item_tree.items[i]
                if (
                    it.kind == ItemKind.TRAIT
                    and interner.resolve(it.name) == tname
                ):
                    var tkids = item_tree.children_of(i)
                    for k in range(len(tkids)):
                        var kidx = tkids[k]
                        ref kit = item_tree.items[kidx]
                        var kname = interner.resolve(kit.name)
                        _add_candidate(
                            out,
                            seen,
                            kname,
                            _item_kind_to_completion_kind(kit.kind, True),
                            String("trait method"),
                            prefix,
                            UInt8(2),
                            data_json=_make_cst_data_json(
                                kidx, kname, doc_uri, doc_version
                            ),
                            allow_private=False,
                            hide_dunder_unless_prefixed=True,
                        )
            if case .some(img) = base_image:
                var tm = img.lookup_decls_by_name_global(tname)
                if len(tm) > 0:
                    var tdecl = _follow_base_alias_chain(img, tm[0].raw)
                    _collect_base_type_members(
                        img, tdecl, prefix, False, cache, out, seen
                    )


def _complete_module_members(
    mod_qname: String,
    prefix: String,
    base_image: Optional[FrozenBaseImage],
    mut cache: CompletionCache,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
):
    if case .some(img) = base_image:
        cache.ensure_base_modules(img)
        if case .some(mid) = cache._module_ids_by_qname.find(mod_qname):
            if case .some(dids) = cache._decls_by_module.find(mid):
                for di in range(len(dids)):
                    if case .some(rec) = img.decl_record(dids[di]):
                        var nm = String(img.get_str(rec.name_sym))
                        _add_candidate(
                            out,
                            seen,
                            nm,
                            _core_kind_to_completion_kind(rec.kind, False),
                            mod_qname,
                            prefix,
                            UInt8(1),
                            data_json=_make_base_data_json(rec.decl_id),
                            allow_private=False,
                        )
        if case .some(children) = cache._child_modules.find(mod_qname):
            for ci in range(len(children)):
                var cname = children[ci]
                var full = (
                    String(mod_qname, ".", cname) if mod_qname.byte_length()
                    > 0 else cname
                )
                _add_candidate(
                    out,
                    seen,
                    cname,
                    LspCompletionKind.module,
                    String("module"),
                    prefix,
                    UInt8(2),
                    data_json=_make_mod_data_json(full),
                    allow_private=False,
                )


def _ident_token_in_text(haystack: String, needle: String) -> Bool:
    var hb = haystack.as_bytes()
    var nb = needle.as_bytes()
    var hn = len(hb)
    var nn = len(nb)
    if nn == 0 or nn > hn:
        return False
    var i = 0
    while i <= hn - nn:
        if _is_ident_char(hb[i]):
            var s = i
            while i < hn and _is_ident_char(hb[i]):
                i += 1
            if i - s == nn:
                var eq = True
                for j in range(nn):
                    if hb[s + j] != nb[j]:
                        eq = False
                        break
                if eq:
                    return True
            continue
        i += 1
    return False


def _complete_member_access(
    ctx: CompletionCursorContext,
    locals_list: List[CompletionLocalBinding],
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    mut cache: CompletionCache,
    hooks: CompletionHooks,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
    sem_snapshot: LspSemanticSnapshot,
    module_name: String = "",
    rctx_opt: Optional[
        MutPointer[ResolverContext, MutUnsafeUntrackedOrigin]
    ] = None,
    doc_uri: String = "",
    doc_version: Optional[Int64] = None,
    open_doc_versions: Dict[FileId, Int64] = Dict[FileId, Int64](),
):
    """Mode 1: member completion (`foo.`) from struct/trait/extension/module/snapshot/BaseImage/rctx.
    """
    var target_type = _resolve_receiver_type_name(
        ctx,
        locals_list,
        tree,
        item_tree,
        interner,
        base_image,
        hooks,
        sem_snapshot,
    )
    if target_type.byte_length() == 0:
        return

    _collect_local_type_members(
        tree,
        item_tree,
        interner,
        target_type,
        ctx.prefix,
        False,
        base_image,
        cache,
        out,
        seen,
        doc_uri,
        doc_version,
    )

    if sem_snapshot.valid:
        if case .some(members) = sem_snapshot.local_struct_members.find(
            target_type
        ):
            for kv in members.items():
                var mname = kv.key
                ref ms = kv.value
                var kind = (
                    LspCompletionKind.method if ms.is_method else LspCompletionKind.field
                )
                var prio: UInt8 = UInt8(1) if ms.is_method else UInt8(0)
                var detail = String("method") if ms.is_method else (
                    ms.type_name if ms.type_name.byte_length()
                    > 0 else String("field")
                )
                _add_candidate(
                    out,
                    seen,
                    mname,
                    kind,
                    detail,
                    ctx.prefix,
                    prio,
                    allow_private=True,
                    hide_dunder_unless_prefixed=True,
                )
        if case .some(traits) = sem_snapshot.local_struct_traits.find(
            target_type
        ):
            for ti in range(len(traits)):
                var tr_name = _strip_generic_args(traits[ti])
                if tr_name.byte_length() > 0:
                    _collect_local_type_members(
                        tree,
                        item_tree,
                        interner,
                        tr_name,
                        ctx.prefix,
                        False,
                        base_image,
                        cache,
                        out,
                        seen,
                        doc_uri,
                        doc_version,
                    )

    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(target_type)
        if len(matches) > 0:
            for mi in range(len(matches)):
                var target = _follow_base_alias_chain(img, matches[mi].raw)
                if case .some(rec) = img.decl_record(target):
                    if (
                        rec.kind == CoreDeclKind.MODULE.code
                        or rec.kind == CoreDeclKind.PACKAGE.code
                    ):
                        if case .some(mrec) = img.module_record(rec.module_id):
                            var mq = String(
                                img.get_str(mrec.qualified_name_sym)
                            )
                            _complete_module_members(
                                mq, ctx.prefix, base_image, cache, out, seen
                            )
                        continue
                    _collect_base_type_members(
                        img, target, ctx.prefix, False, cache, out, seen
                    )
                    # Inherited trait methods from BaseImage conformances.
                    var confs = img.conformances_for_subject(target)
                    var limit = min(len(confs), 12)
                    for ci in range(limit):
                        var tdecl = confs[ci].trait_decl
                        if tdecl != INVALID_RAW_ID:
                            _collect_base_type_members(
                                img, tdecl, ctx.prefix, False, cache, out, seen
                            )
        else:
            # Check if receiver matches a module name (`collections.`, `std.collections.`).
            cache.ensure_base_modules(img)
            var full_q = String("")
            for ci in range(len(ctx.receiver_chain)):
                if ci > 0:
                    full_q.write(".")
                full_q.write(ctx.receiver_chain[ci])
            if (
                full_q in cache._module_ids_by_qname
                or full_q in cache._child_modules
            ):
                _complete_module_members(
                    full_q, ctx.prefix, base_image, cache, out, seen
                )

    # Cross-file fallback via `ResolverContext` for imported workspace types (e.g. `from pkg import Point`).
    # Guard against calling `module_scope()` on `self` or unimported field names in large files,
    # and reuse cached cross-file member summaries across body-only edits to the active file.
    if len(out) == 0 and target_type != "self":
        if case .some(rcp) = rctx_opt:
            var root_recv = (
                ctx.receiver_chain[0] if len(ctx.receiver_chain)
                > 0 else target_type
            )
            var base_checksum = UInt64(0)
            if case .some(img) = base_image:
                base_checksum = img.header().payload_checksum
            var import_sig = fnv1a_64_u64(FNV1A_64_OFFSET_BASIS, base_checksum)
            var maybe_imported = False
            for ii in range(len(item_tree.items)):
                ref imp = item_tree.items[ii]
                if imp.kind != ItemKind.IMPORT:
                    continue
                import_sig = fnv1a_64_u64(import_sig, imp.header_hash)
                if not maybe_imported:
                    var ihdr = tree.arena[].render(imp.node_handle)
                    if (
                        "*" in ihdr
                        or _ident_token_in_text(ihdr, target_type)
                        or (
                            root_recv != target_type
                            and _ident_token_in_text(ihdr, root_recv)
                        )
                    ):
                        maybe_imported = True
            if not maybe_imported:
                return
            var mname = (
                module_name if module_name.byte_length()
                > 0 else String(PRELUDE_MODULE_NAME)
            )
            var cache_key = String(mname, "\x00", target_type)
            if case .some(cached) = cache._imported_members.find(cache_key):
                var fresh = (
                    cached.valid
                    and cached.import_sig == import_sig
                    and cached.base_checksum == base_checksum
                    and cached.owner_file_id == item_tree.file_id
                )
                if fresh:
                    for si in range(len(cached.source_file_ids)):
                        var sfid = cached.source_file_ids[si]
                        if (
                            sfid == item_tree.file_id
                            or rcp[].state.vfs.version(sfid)
                            != cached.source_file_vers[si]
                        ):
                            fresh = False
                            break
                if fresh:
                    for mi in range(len(cached.members)):
                        ref ent = cached.members[mi]
                        var m_data = String("")
                        if (
                            ent.item_idx >= 0
                            and ent.source_uri.byte_length() > 0
                        ):
                            var tver: Optional[Int64] = None
                            if ent.source_file_id in open_doc_versions:
                                try:
                                    tver = Optional(
                                        open_doc_versions[ent.source_file_id]
                                    )
                                except err:
                                    _log_completion_warn(
                                        "cache hit open_doc_versions", err
                                    )
                            m_data = _make_cst_data_json(
                                ent.item_idx,
                                ent.name,
                                ent.source_uri,
                                tver,
                            )
                        _add_candidate(
                            out,
                            seen,
                            ent.name,
                            ent.kind,
                            ent.detail,
                            ctx.prefix,
                            ent.prio,
                            data_json=m_data,
                            allow_private=True,
                            hide_dunder_unless_prefixed=True,
                        )
                    if case .some(img) = base_image:
                        for bi in range(len(cached.base_decl_ids)):
                            _collect_base_type_members(
                                img,
                                cached.base_decl_ids[bi],
                                ctx.prefix,
                                False,
                                cache,
                                out,
                                seen,
                            )
                    return

            var sc_res = module_scope(rcp[], mname)
            if sc_res.is_known():
                var rres = resolve_path(
                    rcp[], sc_res.value.value(), target_type
                )
                if rres.is_known():
                    var syms = rres.value.value().copy()
                    var entry = _CachedImportedTypeMembers(
                        item_tree.file_id, import_sig, base_checksum
                    )
                    var can_cache = True
                    for si in range(len(syms)):
                        ref sym = syms[si]
                        if (
                            sym.source_kind == SYMBOL_ORIGIN_SOURCE
                            and sym.item_index >= 0
                        ):
                            if sym.file_id == item_tree.file_id:
                                can_cache = False
                            var tres = load_module_item_tree(rcp[], sym.file_id)
                            if tres.is_known():
                                var src_ver = rcp[].state.vfs.version(
                                    sym.file_id
                                )
                                var seen_fid = False
                                for fi in range(len(entry.source_file_ids)):
                                    if entry.source_file_ids[fi] == sym.file_id:
                                        seen_fid = True
                                        break
                                if not seen_fid:
                                    entry.source_file_ids.append(sym.file_id)
                                    entry.source_file_vers.append(src_ver)
                                var tit = tres.value.value().copy()
                                var idx = Int(sym.item_index)
                                if idx < len(tit.items):
                                    var kids = tit.children_of(idx)
                                    for ki in range(len(kids)):
                                        ref kit = tit.items[kids[ki]]
                                        var kname = rcp[].sym_name(kit.name)
                                        var prio: UInt8 = UInt8(0) if (
                                            kit.kind == ItemKind.VAR
                                            or kit.kind == ItemKind.VARIANT
                                        ) else UInt8(1)
                                        var detail = String(
                                            "method"
                                        ) if kit.kind == ItemKind.FUNC else (
                                            String("field") if kit.kind
                                            == ItemKind.VAR else String(
                                                "member"
                                            )
                                        )
                                        var ckind = (
                                            _item_kind_to_completion_kind(
                                                kit.kind, True
                                            )
                                        )
                                        var m_uri = String("")
                                        var m_data = String("")
                                        var src_path_opt = (
                                            rcp[].state.vfs.path_for_file_id(
                                                sym.file_id
                                            )
                                        )
                                        if case .some(src_path) = src_path_opt:
                                            m_uri = fs_path_to_uri(src_path)
                                            var tver: Optional[Int64] = None
                                            if sym.file_id in open_doc_versions:
                                                try:
                                                    tver = Optional(
                                                        open_doc_versions[
                                                            sym.file_id
                                                        ]
                                                    )
                                                except err:
                                                    _log_completion_warn(
                                                        "cache miss open_doc_versions",
                                                        err,
                                                    )
                                            m_data = _make_cst_data_json(
                                                kids[ki],
                                                kname,
                                                m_uri,
                                                tver,
                                            )
                                        entry.members.append(
                                            _ImportedMemberEntry(
                                                kname,
                                                ckind,
                                                detail,
                                                prio,
                                                kids[ki],
                                                sym.file_id,
                                                m_uri,
                                            )
                                        )
                                        _add_candidate(
                                            out,
                                            seen,
                                            kname,
                                            ckind,
                                            detail,
                                            ctx.prefix,
                                            prio,
                                            data_json=m_data,
                                            allow_private=True,
                                            hide_dunder_unless_prefixed=True,
                                        )
                            else:
                                can_cache = False
                        elif (
                            sym.source_kind == SYMBOL_ORIGIN_BASE
                            and sym.base_decl_idx != INVALID_RAW_ID
                        ):
                            if case .some(img) = base_image:
                                var target = _follow_base_alias_chain(
                                    img, sym.base_decl_idx
                                )
                                entry.base_decl_ids.append(target)
                                _collect_base_type_members(
                                    img,
                                    target,
                                    ctx.prefix,
                                    False,
                                    cache,
                                    out,
                                    seen,
                                )
                    if can_cache and (
                        len(entry.members) > 0 or len(entry.base_decl_ids) > 0
                    ):
                        if (
                            cache_key not in cache._imported_members
                            and len(cache._imported_members)
                            >= MAX_IMPORTED_MEMBER_CACHE
                        ):
                            cache._evict_oldest_half_imported()
                        cache._imported_members[cache_key] = entry^
                        cache._touch_imported_key(cache_key)


# ---------------------------------------------------------------------------
# Mode 2: Contextual Enum / Union Variant (`.Variant`)
# ---------------------------------------------------------------------------


def _complete_contextual_dot(
    ctx: CompletionCursorContext,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    mut cache: CompletionCache,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
    doc_uri: String = "",
    doc_version: Optional[Int64] = None,
):
    """Mode 2: contextual `.Variant` completion for enums, unions, and static aliases.
    """
    var target = ctx.expected_type_hint
    if target.byte_length() == 0:
        return

    _collect_local_type_members(
        tree,
        item_tree,
        interner,
        target,
        ctx.prefix,
        True,
        base_image,
        cache,
        out,
        seen,
        doc_uri,
        doc_version,
    )
    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(target)
        for mi in range(len(matches)):
            var td = _follow_base_alias_chain(img, matches[mi].raw)
            _collect_base_type_members(
                img, td, ctx.prefix, True, cache, out, seen
            )


# ---------------------------------------------------------------------------
# Mode 3: Imports (`from std.col... import ...`)
# ---------------------------------------------------------------------------


def _complete_vfs_modules(
    vfs: Optional[VfsStore],
    dir_path: String,
    prefix: String,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
):
    if dir_path.byte_length() == 0:
        return
    if case .some(store) = vfs:
        if not store.is_dir(dir_path):
            return
        try:
            var entries = store.list_dir(dir_path)
            for i in range(len(entries)):
                var name = entries[i]
                if (
                    name == "__init__.mojo"
                    or name == "__init__.🔥"
                    or name.startswith("__")
                ):
                    continue
                var full = join(dir_path, name)
                if store.is_dir(full):
                    _add_candidate(
                        out,
                        seen,
                        name,
                        LspCompletionKind.module,
                        String("package"),
                        prefix,
                        UInt8(0),
                        data_json=_make_mod_data_json(name),
                        allow_private=False,
                    )
                else:
                    var stem = _strip_mojo_suffix(name)
                    if stem.byte_length() > 0:
                        _add_candidate(
                            out,
                            seen,
                            stem,
                            LspCompletionKind.module,
                            String("module"),
                            prefix,
                            UInt8(0),
                            data_json=_make_mod_data_json(stem),
                            allow_private=False,
                        )
        except err:
            print(
                "[mo-lsp] level=warn method=completion dir=",
                dir_path,
                " detail=",
                err,
                sep="",
                file=stderr,
                flush=True,
            )
    else:
        var osfs = OsFileSystem()
        if not osfs.is_dir(dir_path):
            return
        try:
            var entries = osfs.list_dir(dir_path)
            for i in range(len(entries)):
                var name = entries[i]
                if (
                    name == "__init__.mojo"
                    or name == "__init__.🔥"
                    or name.startswith("__")
                ):
                    continue
                var full = join(dir_path, name)
                if osfs.is_dir(full):
                    _add_candidate(
                        out,
                        seen,
                        name,
                        LspCompletionKind.module,
                        String("package"),
                        prefix,
                        UInt8(0),
                        data_json=_make_mod_data_json(name),
                        allow_private=False,
                    )
                else:
                    var stem = _strip_mojo_suffix(name)
                    if stem.byte_length() > 0:
                        _add_candidate(
                            out,
                            seen,
                            stem,
                            LspCompletionKind.module,
                            String("module"),
                            prefix,
                            UInt8(0),
                            data_json=_make_mod_data_json(stem),
                            allow_private=False,
                        )
        except err:
            print(
                "[mo-lsp] level=warn method=completion dir=",
                dir_path,
                " detail=",
                err,
                sep="",
                file=stderr,
                flush=True,
            )


def _complete_imports(
    ctx: CompletionCursorContext,
    file_path: String,
    base_image: Optional[FrozenBaseImage],
    vfs: Optional[VfsStore],
    mut cache: CompletionCache,
    hooks: CompletionHooks,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
):
    """Mode 3: `import` / `from <pkg> import <sym>` across BaseImage + VFS."""
    var mod_qname = ctx.module_path
    if ctx.kind == CompletionContextKind.import_symbol:
        _complete_module_members(
            mod_qname, ctx.prefix, base_image, cache, out, seen
        )
        # Also collect symbols from direct submodules when `mod_qname` is a package
        # (e.g. `from std.collections import List` -> `std.collections.list.List`).
        if case .some(img) = base_image:
            cache.ensure_base_modules(img)
            if case .some(kids) = cache._child_modules.find(mod_qname):
                for ki in range(len(kids)):
                    var sub_q = String(mod_qname, ".", kids[ki])
                    _complete_module_members(
                        sub_q, ctx.prefix, base_image, cache, out, seen
                    )
        var rel_sub = mod_qname.replace(".", "/")
        var cur_dir = dirname(file_path)
        if cur_dir.byte_length() > 0:
            _complete_vfs_modules(
                vfs, join(cur_dir, rel_sub), ctx.prefix, out, seen
            )
        for ri in range(len(hooks.include_roots)):
            _complete_vfs_modules(
                vfs,
                join(hooks.include_roots[ri], rel_sub),
                ctx.prefix,
                out,
                seen,
            )
        return

    # Module path position (`import std.col` or `from std.col`)
    if case .some(img) = base_image:
        cache.ensure_base_modules(img)
        if case .some(children) = cache._child_modules.find(mod_qname):
            for ci in range(len(children)):
                var cname = children[ci]
                var full_q = (
                    String(mod_qname, ".", cname) if mod_qname.byte_length()
                    > 0 else cname
                )
                _add_candidate(
                    out,
                    seen,
                    cname,
                    LspCompletionKind.module,
                    String("module"),
                    ctx.prefix,
                    UInt8(0),
                    data_json=_make_mod_data_json(full_q),
                    allow_private=False,
                )

    var rel_parent = mod_qname.replace(".", "/")
    var cur_dir = dirname(file_path)
    if cur_dir.byte_length() > 0:
        var tdir = (
            join(cur_dir, rel_parent) if rel_parent.byte_length()
            > 0 else cur_dir
        )
        _complete_vfs_modules(vfs, tdir, ctx.prefix, out, seen)
    for ri in range(len(hooks.include_roots)):
        var tdir = (
            join(
                hooks.include_roots[ri], rel_parent
            ) if rel_parent.byte_length()
            > 0 else hooks.include_roots[ri].copy()
        )
        _complete_vfs_modules(vfs, tdir, ctx.prefix, out, seen)


# ---------------------------------------------------------------------------
# Mode 4: Keyword Arguments (`fn_name(arg=`)
# ---------------------------------------------------------------------------


def _emit_kwarg_from_cst_item(
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    item_idx: Int,
    is_bound_method: Bool,
    ctx: CompletionCursorContext,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
    doc_uri: String = "",
    doc_version: Optional[Int64] = None,
):
    ref it = item_tree.items[item_idx]
    var args_to_scan = List[Tuple[String, String, PassingKind, Bool]]()

    if it.kind == ItemKind.FUNC:
        var sres = build_decl_signature_from_cst(
            tree.arena[], it, interner, DeclId(UInt32(item_idx))
        )
        if sres.is_known():
            ref sig = sres.value.value()
            for ai in range(len(sig.args)):
                ref a = sig.args[ai]
                args_to_scan.append(
                    (
                        a.name.copy(),
                        a.type_name.copy(),
                        a.passing_kind,
                        a.is_self,
                    )
                )
    elif it.kind == ItemKind.STRUCT:
        var lres = build_struct_layout_from_cst(
            tree.arena[], it, interner, DeclId(UInt32(item_idx))
        )
        if lres.is_known():
            ref layout = lres.value.value()
            for si in range(len(layout.synthesized_methods)):
                if layout.synthesized_methods[si].signature.is_init:
                    ref isig = layout.synthesized_methods[si].signature
                    for ai in range(len(isig.args)):
                        ref a = isig.args[ai]
                        args_to_scan.append(
                            (
                                a.name.copy(),
                                a.type_name.copy(),
                                a.passing_kind,
                                a.is_self,
                            )
                        )
                    break

    var vis_idx = 0
    for i in range(len(args_to_scan)):
        var name = args_to_scan[i][0].copy()
        var tname = args_to_scan[i][1].copy()
        var pk = args_to_scan[i][2]
        var is_self = args_to_scan[i][3]
        if is_bound_method and (is_self or (i == 0 and name == "self")):
            continue
        if is_self and name == "self":
            continue
        if pk == PassingKind.POS_ONLY or pk == PassingKind.IMPLICIT:
            vis_idx += 1
            continue
        var used = False
        for ui in range(len(ctx.used_kwargs)):
            if ctx.used_kwargs[ui] == name:
                used = True
                break
        if used:
            vis_idx += 1
            continue
        if pk == PassingKind.POS_OR_KW and vis_idx < ctx.pos_arg_count:
            vis_idx += 1
            continue
        vis_idx += 1
        var lbl = String(name, "=")
        _add_candidate(
            out,
            seen,
            lbl,
            LspCompletionKind.parameter,
            tname if tname.byte_length() > 0 else String("parameter"),
            ctx.prefix,
            UInt8(0),
            insert_text=lbl,
            data_json=_make_cst_data_json(
                item_idx, interner.resolve(it.name), doc_uri, doc_version
            ),
            allow_private=True,
        )


def _emit_kwarg_from_base_fn(
    img: FrozenBaseImage,
    fn_decl_idx: UInt32,
    is_bound_method: Bool,
    ctx: CompletionCursorContext,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
):
    var args = img.decl_args(fn_decl_idx)
    var vis_idx = 0
    for i in range(len(args)):
        var a = args[i]
        var flags = a.flags
        var name = String(img.get_str(a.name_sym))
        if (flags & ARG_SPEC_IMPLICIT) != 0:
            continue
        var is_self = (flags & ARG_SPEC_SELF) != 0 or (
            i == 0 and name == "self"
        )
        if is_bound_method and is_self:
            continue
        if (flags & ARG_SPEC_POSONLY) != 0 or (flags & ARG_SPEC_VARIADIC) != 0:
            vis_idx += 1
            continue
        if name.byte_length() == 0:
            vis_idx += 1
            continue
        var used = False
        for ui in range(len(ctx.used_kwargs)):
            if ctx.used_kwargs[ui] == name:
                used = True
                break
        if used:
            vis_idx += 1
            continue
        var is_kwonly = (flags & ARG_SPEC_KWONLY) != 0
        if not is_kwonly and vis_idx < ctx.pos_arg_count:
            vis_idx += 1
            continue
        vis_idx += 1
        var lbl = String(name, "=")
        var detail = img.format_type(
            a.type_id
        ) if a.type_id != INVALID_RAW_ID else String("parameter")
        _add_candidate(
            out,
            seen,
            lbl,
            LspCompletionKind.parameter,
            detail,
            ctx.prefix,
            UInt8(0),
            insert_text=lbl,
            data_json=_make_base_data_json(fn_decl_idx),
            allow_private=True,
        )


def _complete_kwargs(
    ctx: CompletionCursorContext,
    locals_list: List[CompletionLocalBinding],
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
    doc_uri: String = "",
    doc_version: Optional[Int64] = None,
):
    """Mode 4: keyword-argument completion (`fn_name(arg=`)."""
    var cname = ctx.callee_name
    if cname.byte_length() == 0:
        return
    var is_method = ctx.callee_receiver.byte_length() > 0
    var recv_type = String("")
    if is_method:
        if (
            ctx.callee_receiver == "self"
            and ctx.enclosing_type_name.byte_length() > 0
        ):
            recv_type = ctx.enclosing_type_name.copy()
        else:
            recv_type = _strip_generic_args(
                _lookup_local_type(locals_list, ctx.callee_receiver)
            )
            if recv_type.byte_length() == 0:
                recv_type = _strip_generic_args(ctx.callee_receiver)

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
                    if (
                        kit.kind == ItemKind.FUNC
                        and interner.resolve(kit.name) == cname
                    ):
                        _emit_kwarg_from_cst_item(
                            tree,
                            item_tree,
                            interner,
                            kids[k],
                            True,
                            ctx,
                            out,
                            seen,
                            doc_uri,
                            doc_version,
                        )
        if case .some(img) = base_image:
            var rmatches = img.lookup_decls_by_name_global(recv_type)
            for ri in range(len(rmatches)):
                var owner_idx = _follow_base_alias_chain(img, rmatches[ri].raw)
                if case .some(orec) = img.decl_record(owner_idx):
                    var cands = img.lookup_decls_by_name(orec.module_id, cname)
                    for ci in range(len(cands)):
                        if case .some(crec) = img.decl_record(cands[ci].raw):
                            if (
                                crec.parent_decl == owner_idx
                                and crec.kind == CoreDeclKind.FN.code
                            ):
                                _emit_kwarg_from_base_fn(
                                    img, cands[ci].raw, True, ctx, out, seen
                                )
        return

    # Free function or struct constructor call (`Foo(...)`).
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if it.parent_idx < 0 and interner.resolve(it.name) == cname:
            if it.kind == ItemKind.FUNC or it.kind == ItemKind.STRUCT:
                _emit_kwarg_from_cst_item(
                    tree,
                    item_tree,
                    interner,
                    i,
                    False,
                    ctx,
                    out,
                    seen,
                    doc_uri,
                    doc_version,
                )
    if case .some(img) = base_image:
        var matches = img.lookup_decls_by_name_global(cname)
        for mi in range(len(matches)):
            var did = _follow_base_alias_chain(img, matches[mi].raw)
            if case .some(rec) = img.decl_record(did):
                if rec.kind == CoreDeclKind.FN.code:
                    _emit_kwarg_from_base_fn(img, did, False, ctx, out, seen)
                elif rec.kind == CoreDeclKind.STRUCT.code:
                    if case .some(mrec) = img.module_record(rec.module_id):
                        var inits = img.lookup_decls_by_name(
                            mrec.module_id, "__init__"
                        )
                        for ii in range(len(inits)):
                            if case .some(irec) = img.decl_record(
                                inits[ii].raw
                            ):
                                if irec.parent_decl == did:
                                    _emit_kwarg_from_base_fn(
                                        img, inits[ii].raw, True, ctx, out, seen
                                    )


# ---------------------------------------------------------------------------
# Mode 5: Lexical Locals + Module Scope + Prelude + Mojo 1.3.0 Keywords
# ---------------------------------------------------------------------------


def _add_mojo_keywords(
    prefix: String,
    priority: UInt8,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
):
    var keywords: List[StaticString] = [
        "def",
        "fn",
        "struct",
        "trait",
        "enum",
        "union",
        "alias",
        "comptime",
        "var",
        "if",
        "elif",
        "else",
        "for",
        "while",
        "match",
        "case",
        "guard",
        "try",
        "except",
        "finally",
        "with",
        "return",
        "raise",
        "raises",
        "yield",
        "break",
        "continue",
        "pass",
        "import",
        "from",
        "as",
        "and",
        "or",
        "not",
        "in",
        "is",
        "lambda",
        "assert",
        "del",
        "async",
        "await",
        "read",
        "mut",
        "out",
        "deinit",
        "ref",
        "where",
        "conforms_to",
        "type_of",
        "origin_of",
        "True",
        "False",
        "None",
        "Self",
        "__extension",
    ]
    for i in range(len(keywords)):
        var kw = String(keywords[i])
        _add_candidate(
            out,
            seen,
            kw,
            LspCompletionKind.keyword,
            String("keyword"),
            prefix,
            priority,
            allow_private=True,
        )


def _complete_lexical_scope(
    ctx: CompletionCursorContext,
    locals_list: List[CompletionLocalBinding],
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    mut cache: CompletionCache,
    priority_base: UInt8,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
    doc_uri: String = "",
    doc_version: Optional[Int64] = None,
):
    """Mode 5: locals -> module decls -> prelude -> Mojo keywords."""
    if case .some(img) = base_image:
        cache.ensure_base_modules(img)
    # 1. Locals & params (innermost / latest first wins dedup).
    var li = len(locals_list) - 1
    while li >= 0:
        ref b = locals_list[li]
        var kind = LspCompletionKind.function if b.is_func else (
            LspCompletionKind.parameter if b.is_param else (
                LspCompletionKind.constant if b.is_comptime else LspCompletionKind.variable
            )
        )
        var det = String(
            "local function"
        ) if b.is_func else (
            b.type_name if b.type_name.byte_length() > 0 else (
                String("parameter") if b.is_param else String("local")
            )
        )
        _add_candidate(
            out,
            seen,
            b.name,
            kind,
            det,
            ctx.prefix,
            priority_base,
            allow_private=True,
        )
        li -= 1

    # 2. Module top-level declarations from `ItemTree`.
    var mod_prio = priority_base + UInt8(1)
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if it.parent_idx >= 0 or it.kind == ItemKind.IMPORT:
            continue
        var nm = interner.resolve(it.name)
        _add_candidate(
            out,
            seen,
            nm,
            _item_kind_to_completion_kind(it.kind, False),
            String("module decl"),
            ctx.prefix,
            mod_prio,
            data_json=_make_cst_data_json(i, nm, doc_uri, doc_version),
            allow_private=True,
        )

    # 3. Prelude symbols (fast manifest lookup; lazy BaseImage resolve).
    var prel_prio = priority_base + UInt8(2)
    for i in range(len(cache._prelude_names)):
        var nm = cache._prelude_names[i]
        var mcheck = _matches_prefix(nm, ctx.prefix)
        if not mcheck[0]:
            continue
        var data = String("")
        if case .some(img) = base_image:
            var matches = img.lookup_decls_by_name_global(nm)
            if len(matches) > 0:
                data = _make_base_data_json(matches[0].raw)
        var kind = LspCompletionKind.function
        if nm.byte_length() > 0:
            var b0 = nm.as_bytes()[0]
            if b0 >= UInt8(ord("A")) and b0 <= UInt8(ord("Z")):
                kind = LspCompletionKind.struct_type
        _add_candidate(
            out,
            seen,
            nm,
            kind,
            String("prelude"),
            ctx.prefix,
            prel_prio,
            data_json=data,
            allow_private=False,
        )

    # 4. Mojo 1.3.0 keywords.
    _add_mojo_keywords(ctx.prefix, priority_base + UInt8(3), out, seen)


# ---------------------------------------------------------------------------
# Public Completion Entry Points
# ---------------------------------------------------------------------------


def _compute_completions_impl(
    file_path: String,
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    mut cache: CompletionCache,
    base_image: Optional[FrozenBaseImage],
    vfs: Optional[VfsStore],
    hooks: CompletionHooks,
    limit: Int,
    sem_snapshot: LspSemanticSnapshot,
    module_name: String,
    rctx_opt: Optional[MutPointer[ResolverContext, MutUnsafeUntrackedOrigin]],
    doc_uri: String = "",
    doc_version: Optional[Int64] = None,
    open_doc_versions: Dict[FileId, Int64] = Dict[FileId, Int64](),
) -> LspCompletionList:
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return LspCompletionList(False, List[LspCompletionItem]())
    var byte_off = Int(off_opt.value())
    var ctx = analyze_completion_cursor(
        src, byte_off, tree, item_tree, interner, base_image, hooks
    )
    var out = List[LspCompletionItem]()
    if ctx.in_comment_or_string:
        return LspCompletionList(False, out^)

    var seen = Set[String]()
    var locals_list = List[CompletionLocalBinding]()
    if (
        ctx.kind == CompletionContextKind.member_access
        or ctx.kind == CompletionContextKind.keyword_arg
        or ctx.kind == CompletionContextKind.lexical_scope
    ):
        locals_list = scan_block_locals(
            src,
            Int(ctx.block_start_byte),
            byte_off,
            ctx.enclosing_type_name,
            hooks.local_types,
        )

    if ctx.kind == CompletionContextKind.member_access:
        _complete_member_access(
            ctx,
            locals_list,
            tree,
            item_tree,
            interner,
            base_image,
            cache,
            hooks,
            out,
            seen,
            sem_snapshot,
            module_name,
            rctx_opt,
            doc_uri,
            doc_version,
            open_doc_versions,
        )
    elif ctx.kind == CompletionContextKind.contextual_dot:
        _complete_contextual_dot(
            ctx,
            tree,
            item_tree,
            interner,
            base_image,
            cache,
            out,
            seen,
            doc_uri,
            doc_version,
        )
    elif (
        ctx.kind == CompletionContextKind.import_module
        or ctx.kind == CompletionContextKind.import_symbol
    ):
        _complete_imports(
            ctx, file_path, base_image, vfs, cache, hooks, out, seen
        )
    elif ctx.kind == CompletionContextKind.keyword_arg:
        _complete_kwargs(
            ctx,
            locals_list,
            tree,
            item_tree,
            interner,
            base_image,
            out,
            seen,
            doc_uri,
            doc_version,
        )
        var lex_prio: UInt8 = UInt8(10) if len(out) > 0 else UInt8(1)
        _complete_lexical_scope(
            ctx,
            locals_list,
            item_tree,
            interner,
            base_image,
            cache,
            lex_prio,
            out,
            seen,
            doc_uri,
            doc_version,
        )
    else:
        _complete_lexical_scope(
            ctx,
            locals_list,
            item_tree,
            interner,
            base_image,
            cache,
            UInt8(1),
            out,
            seen,
            doc_uri,
            doc_version,
        )

    _sort_items(out)
    var cap = limit if limit > 0 else DEFAULT_COMPLETION_LIMIT
    var incomplete = len(out) > cap
    if incomplete:
        var trimmed = List[LspCompletionItem](capacity=cap)
        for i in range(cap):
            trimmed.append(out[i].copy())
        return LspCompletionList(True, trimmed^)
    return LspCompletionList(False, out^)


def compute_completions(
    file_path: String,
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    mut cache: CompletionCache,
    base_image: Optional[FrozenBaseImage] = None,
    vfs: Optional[VfsStore] = None,
    hooks: CompletionHooks = CompletionHooks(),
    limit: Int = DEFAULT_COMPLETION_LIMIT,
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> LspCompletionList:
    """Fast 5-way completion endpoint targeting `p99 <= 10 ms`.

    Uses incremental enclosing-block prefix scanning and emits lightweight
    items carrying compact `data_json` for lazy `completionItem/resolve`.
    """
    if case .some(ref snap) = sem_snapshot:
        return _compute_completions_impl(
            file_path,
            src,
            line_index,
            pos,
            tree,
            item_tree,
            interner,
            cache,
            base_image,
            vfs,
            hooks,
            limit,
            snap,
            String(""),
            None,
        )
    var empty_snap = LspSemanticSnapshot()
    return _compute_completions_impl(
        file_path,
        src,
        line_index,
        pos,
        tree,
        item_tree,
        interner,
        cache,
        base_image,
        vfs,
        hooks,
        limit,
        empty_snap,
        String(""),
        None,
    )


def compute_completions_with_ctx(
    file_path: String,
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    mut cache: CompletionCache,
    mut rctx: ResolverContext,
    module_name: String = "",
    base_image: Optional[FrozenBaseImage] = None,
    vfs: Optional[VfsStore] = None,
    hooks: CompletionHooks = CompletionHooks(),
    limit: Int = DEFAULT_COMPLETION_LIMIT,
    sem_snapshot: Optional[LspSemanticSnapshot] = None,
) -> LspCompletionList:
    """5-way completion with cross-file `ResolverContext` member fallback."""
    var rctx_ptr = Pointer(to=rctx).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    if case .some(ref snap) = sem_snapshot:
        return _compute_completions_impl(
            file_path,
            src,
            line_index,
            pos,
            tree,
            item_tree,
            interner,
            cache,
            base_image,
            vfs,
            hooks,
            limit,
            snap,
            module_name,
            Optional(rctx_ptr),
        )
    var empty_snap = LspSemanticSnapshot()
    return _compute_completions_impl(
        file_path,
        src,
        line_index,
        pos,
        tree,
        item_tree,
        interner,
        cache,
        base_image,
        vfs,
        hooks,
        limit,
        empty_snap,
        module_name,
        Optional(rctx_ptr),
    )


def compute_completions_with_ctx_snap(
    file_path: String,
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    mut cache: CompletionCache,
    mut rctx: ResolverContext,
    sem_snapshot: LspSemanticSnapshot,
    module_name: String = "",
    base_image: Optional[FrozenBaseImage] = None,
    vfs: Optional[VfsStore] = None,
    hooks: CompletionHooks = CompletionHooks(),
    limit: Int = DEFAULT_COMPLETION_LIMIT,
    doc_uri: String = "",
    doc_version: Optional[Int64] = None,
    open_doc_versions: Dict[FileId, Int64] = Dict[FileId, Int64](),
) -> LspCompletionList:
    """Zero-copy variant of `compute_completions_with_ctx` borrowing `sem_snapshot`.
    """
    var rctx_ptr = Pointer(to=rctx).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    return _compute_completions_impl(
        file_path,
        src,
        line_index,
        pos,
        tree,
        item_tree,
        interner,
        cache,
        base_image,
        vfs,
        hooks,
        limit,
        sem_snapshot,
        module_name,
        Optional(rctx_ptr),
        doc_uri,
        doc_version,
        open_doc_versions,
    )


def compute_completions_fast_block(
    file_path: String,
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    mut cache: CompletionCache,
    base_image: Optional[FrozenBaseImage] = None,
    vfs: Optional[VfsStore] = None,
    hooks: CompletionHooks = CompletionHooks(),
    limit: Int = DEFAULT_COMPLETION_LIMIT,
) -> LspCompletionList:
    """Fast completion path parsing ONLY the enclosing block prefix up to cursor.
    """
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return LspCompletionList(False, List[LspCompletionItem]())
    var byte_off = Int(off_opt.value())
    var block_tree = reparse_completion_block(
        None, src, byte_off, prefix_only=True
    )
    var interner = StringInterner()
    var block_items = extract_item_tree_from_tree(
        FileId(UInt32(0)), block_tree, interner
    )
    return compute_completions(
        file_path,
        src,
        line_index,
        pos,
        block_tree,
        block_items,
        interner,
        cache,
        base_image,
        vfs,
        hooks,
        limit,
    )


# ---------------------------------------------------------------------------
# Lazy `completionItem/resolve` via `DeclSignaturePrinter`
# ---------------------------------------------------------------------------


def _extract_leading_docstring_from_src(
    src: String, arena: GreenArena, node: GreenHandle, item_start_byte: UInt32
) -> Optional[String]:
    # 1. Check triple-quoted docstring right inside a `BLOCK` child.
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
                var txt = _trim_ws(arena.render(bch))
                if (
                    txt.startswith('"""')
                    and txt.endswith('"""')
                    and txt.byte_length() >= 6
                ):
                    var inner = _trim_ws(
                        String(txt[byte = 3 : txt.byte_length() - 3])
                    )
                    if inner.byte_length() > 0:
                        return Optional(inner^)
                break
            break

    # 2. Fall back to contiguous `#` comment lines immediately preceding `item_start_byte`.
    var bs = src.as_bytes()
    var end = Int(item_start_byte)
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
        var trimmed = _trim_ws(String(src[byte=ls:p]))
        if trimmed.startswith("#"):
            var body = _trim_ws(String(trimmed[byte=1:]))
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


def _find_node_byte_off(
    arena: GreenArena, cur: GreenHandle, target: GreenHandle, base_off: UInt32
) -> Optional[UInt32]:
    if cur == target:
        return Optional(base_off)
    if not cur.is_node():
        return None
    var nd = arena.node_data(cur)
    var cl = Int(nd.children_len)
    var off = base_off
    for i in range(cl):
        var ch = arena.node_child_at(cur, i)
        if ch == target:
            return Optional(off)
        if ch.is_node():
            var found = _find_node_byte_off(arena, ch, target, off)
            if found:
                return found
        off += arena.child_text_len(ch)
    return None


def _resolve_non_cst_completion_item(
    mut out: LspCompletionItem,
    doc: JsonDoc,
    root: Int,
    src_tag: String,
    base_image: Optional[FrozenBaseImage],
) -> Bool:
    if src_tag == "base":
        var id_opt = doc.obj_get_int(root, "id")
        if not id_opt:
            return True
        var decl_idx = UInt32(id_opt.value())
        if case .some(img) = base_image:
            var sres = build_decl_signature_from_base_image(
                img, DeclId(decl_idx)
            )
            if sres.is_known():
                ref sig = sres.value.value()
                var rendered = print_decl_signature(sig)
                if rendered.byte_length() > 0:
                    out.detail = rendered.copy()
                var mod_q = String("std")
                if case .some(rec) = img.decl_record(decl_idx):
                    if case .some(mrec) = img.module_record(rec.module_id):
                        var mq = String(img.get_str(mrec.qualified_name_sym))
                        if mq.byte_length() > 0:
                            mod_q = mq^
                var vuri = make_mojoc_virtual_uri(mod_q, sig.name)
                var md = String("Module: `", mod_q, "` (`", vuri, "`)")
                if sig.is_deprecated:
                    md.write("\n\n**Deprecated**")
                    if sig.deprecated_message.byte_length() > 0:
                        md.write(": ")
                        md.write(sig.deprecated_message)
                if sig.is_unavailable:
                    md.write("\n\n**Unavailable**")
                    if sig.unavailable_reason.byte_length() > 0:
                        md.write(": ")
                        md.write(sig.unavailable_reason)
                if sig.since_version.byte_length() > 0:
                    md.write("\n\nSince: ")
                    md.write(sig.since_version)
                out.docstring = Optional(md^)
        return True

    if src_tag == "field":
        var id_opt = doc.obj_get_int(root, "id")
        var fname = doc.obj_get_string(root, "name").or_else(out.label)
        if not id_opt:
            return True
        var owner_idx = UInt32(id_opt.value())
        if case .some(img) = base_image:
            var owner_name = String("")
            var mod_q = String("std")
            if case .some(orec) = img.decl_record(owner_idx):
                owner_name = String(img.get_str(orec.name_sym))
                if case .some(mrec) = img.module_record(orec.module_id):
                    mod_q = String(img.get_str(mrec.qualified_name_sym))
            var flds = img.decl_fields(owner_idx)
            for fi in range(len(flds)):
                if img.get_str(flds[fi].name_sym) == fname:
                    var tstr = img.format_type(flds[fi].type_id)
                    out.detail = String("var ", fname, ": ", tstr)
                    out.docstring = Optional(
                        String("Field of `", owner_name, "` (`", mod_q, "`)")
                    )
                    break
        return True

    if src_tag == "mod":
        var mq = doc.obj_get_string(root, "mod").or_else(out.label)
        out.detail = String("module ", mq)
        if base_image:
            var vuri = make_mojoc_virtual_uri(mq, String("__init__"))
            out.docstring = Optional(
                String("Mojo module `", mq, "` (`", vuri, "`)")
            )
        else:
            out.docstring = Optional(String("Mojo module `", mq, "`"))
        return True

    return False


# upstream: Mojo/lib/MojoParser/DeclSignaturePrinter.cpp:synthesizeDeclSignature
def resolve_completion_item_base_only(
    item: LspCompletionItem,
    base_image: Optional[FrozenBaseImage] = None,
) -> LspCompletionItem:
    """Resolve `base`/`field`/`mod` completion items without requiring an open document.
    """
    var out = item.copy()
    if item.data_json.byte_length() == 0:
        return out^
    var parsed = JsonDoc.parse(item.data_json)
    if not parsed.ok:
        return out^
    var doc = parsed.doc.copy()
    var root = doc.root
    var src_tag = doc.obj_get_string(root, "src").or_else(String(""))
    _ = _resolve_non_cst_completion_item(out, doc, root, src_tag, base_image)
    return out^


# upstream: Mojo/lib/MojoParser/DeclSignaturePrinter.cpp:synthesizeDeclSignature
def resolve_completion_item(
    item: LspCompletionItem,
    src: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage] = None,
) -> LspCompletionItem:
    """Lazily attach full `DeclSignaturePrinter` signature, detail, and docs."""
    var out = item.copy()
    if item.data_json.byte_length() == 0:
        return out^

    var parsed = JsonDoc.parse(item.data_json)
    if not parsed.ok:
        return out^
    var doc = parsed.doc.copy()
    var root = doc.root
    var src_tag = doc.obj_get_string(root, "src").or_else(String(""))

    if _resolve_non_cst_completion_item(out, doc, root, src_tag, base_image):
        return out^

    if src_tag == "cst":
        var idx_opt = doc.obj_get_int(root, "item")
        if not idx_opt:
            return out^
        var idx = Int(idx_opt.value())
        if idx < 0 or idx >= len(item_tree.items):
            return out^
        ref it = item_tree.items[idx]
        if case .some(exp_name) = doc.obj_get_string(root, "name"):
            if interner.resolve(it.name) != exp_name:
                return out^
        var owner = String("")
        if it.parent_idx >= 0:
            owner = interner.resolve(item_tree.items[Int(it.parent_idx)].name)
        var sres = build_decl_signature_from_cst(
            tree.arena[],
            it,
            interner,
            DeclId(UInt32(idx)),
            owner,
            it.parent_idx >= 0 and it.kind == ItemKind.FUNC,
        )
        var cst_meta = String("")
        if sres.is_known():
            ref sig = sres.value.value()
            var rendered = print_decl_signature(sig)
            if rendered.byte_length() > 0:
                out.detail = rendered^
            if sig.is_deprecated:
                cst_meta.write("\n\n**Deprecated**")
                if sig.deprecated_message.byte_length() > 0:
                    cst_meta.write(": ")
                    cst_meta.write(sig.deprecated_message)
            if sig.is_unavailable:
                cst_meta.write("\n\n**Unavailable**")
                if sig.unavailable_reason.byte_length() > 0:
                    cst_meta.write(": ")
                    cst_meta.write(sig.unavailable_reason)
            if sig.since_version.byte_length() > 0:
                cst_meta.write("\n\nSince: ")
                cst_meta.write(sig.since_version)
        var start_b: UInt32 = 0
        if case .some(off) = _find_node_byte_off(
            tree.arena[], tree.root, it.node_handle, UInt32(0)
        ):
            start_b = off
        var ds = _extract_leading_docstring_from_src(
            src, tree.arena[], it.node_handle, start_b
        )
        if ds:
            var md = ds.take()
            if cst_meta.byte_length() > 0:
                md.write(cst_meta)
            out.docstring = Optional(md^)
        elif cst_meta.byte_length() > 0:
            var trimmed_meta = _trim_ws(cst_meta)
            out.docstring = Optional(trimmed_meta^)
        return out^

    return out^
