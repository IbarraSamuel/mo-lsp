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
    FrozenArc,
    INVALID_RAW_ID,
    LspPosition,
    LspRange,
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
from mo_v4.lsp.json import (
    JsonSerializable,
    JsonSerializer,
    LSP_JSON_LIMITS,
    json_attr,
    to_json,
    try_from_json,
)
from mo_v4.lsp.protocol import (
    LSP_INSERT_TEXT_PLAIN,
    LSP_INSERT_TEXT_SNIPPET,
    LspCompletionItem,
    LspCompletionKind,
    LspCompletionList,
    LspSemanticSnapshot,
    LspTextEdit,
    fs_path_to_uri,
)
from mo_v4.lsp.syntax_features import (
    MlSpansIndex,
    _collect_multiline_string_spans,
    _is_byte_in_string_or_comment,
    build_ml_spans_index,
    extract_cst_decorator_meta,
    extract_leading_docstring_from_src,
    format_cst_decorator_meta_md,
    format_decl_meta_md,
    make_mojoc_virtual_uri,
)
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.resolve import (
    PRELUDE_MODULE_NAME,
    ResolverContext,
    ResolvedSymbol,
    SYMBOL_ORIGIN_BASE,
    SYMBOL_ORIGIN_MODULE,
    SYMBOL_ORIGIN_SOURCE,
    ScopeKind,
    load_module_item_tree,
    module_scope,
    parse_imports_from_cst,
    resolve_module_spec,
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
comptime DEFAULT_MAX_AUTO_IMPORT_ITEMS: Int = 25
comptime MAX_AUTO_IMPORT_BUCKET_CAP: Int = 64


def _log_completion_warn(ctx: String, err: Error):
    print("mo-lsp completion warn [", ctx, "]: ", err, file=stderr)


# ---------------------------------------------------------------------------
# Public Hook & Context Types
# ---------------------------------------------------------------------------


struct AutoImportCandidate(Copyable, Movable):
    """Pre-indexed workspace symbol eligible for bounded auto-import completion.
    """

    var name: String
    var module_name: String
    var kind: UInt8

    def __init__(
        out self,
        name: String,
        module_name: String,
        kind: UInt8 = CoreDeclKind.FN.code,
    ):
        self.name = name.copy()
        self.module_name = module_name.copy()
        self.kind = kind

    def __init__(out self, *, copy: Self):
        self.name = copy.name.copy()
        self.module_name = copy.module_name.copy()
        self.kind = copy.kind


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
    var snippet_support: Bool
    var auto_import: Bool
    var postfix: Bool
    var fuzzy: Bool
    var max_auto_import_items: Int
    var label_details_support: Bool
    var commit_chars_support: Bool
    var tag_support: Bool
    var ws_auto_import_candidates: List[AutoImportCandidate]

    def __init__(
        out self,
        snippet_support: Bool = False,
        auto_import: Bool = True,
        postfix: Bool = True,
        fuzzy: Bool = True,
        max_auto_import_items: Int = DEFAULT_MAX_AUTO_IMPORT_ITEMS,
        label_details_support: Bool = False,
        commit_chars_support: Bool = False,
        tag_support: Bool = False,
        ws_auto_import_candidates: List[AutoImportCandidate] = List[
            AutoImportCandidate
        ](),
    ):
        self.local_types = List[CompletionLocalBinding]()
        self.receiver_type_override = String("")
        self.expected_type_override = String("")
        self.include_roots = List[String]()
        self.snippet_support = snippet_support
        self.auto_import = auto_import
        self.postfix = postfix
        self.fuzzy = fuzzy
        self.max_auto_import_items = (
            max_auto_import_items if max_auto_import_items >= 0 else 0
        )
        self.label_details_support = label_details_support
        self.commit_chars_support = commit_chars_support
        self.tag_support = tag_support
        self.ws_auto_import_candidates = ws_auto_import_candidates.copy()

    def __init__(out self, *, copy: Self):
        self.local_types = copy.local_types.copy()
        self.receiver_type_override = copy.receiver_type_override.copy()
        self.expected_type_override = copy.expected_type_override.copy()
        self.include_roots = copy.include_roots.copy()
        self.snippet_support = copy.snippet_support
        self.auto_import = copy.auto_import
        self.postfix = copy.postfix
        self.fuzzy = copy.fuzzy
        self.max_auto_import_items = copy.max_auto_import_items
        self.label_details_support = copy.label_details_support
        self.commit_chars_support = copy.commit_chars_support
        self.tag_support = copy.tag_support
        self.ws_auto_import_candidates = copy.ws_auto_import_candidates.copy()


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
    var dot_byte_off: Int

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
        self.dot_byte_off = -1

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
        self.dot_byte_off = copy.dot_byte_off


struct _ImportedMemberEntry(Copyable, Movable):
    var name: String
    var kind: LspCompletionKind
    var detail: String
    var prio: UInt8
    var item_idx: Int
    var source_file_id: FileId
    var source_uri: String
    var allow_private: Bool
    var mod_qname: String
    var base_decl_id: UInt32

    def __init__(
        out self,
        name: String,
        kind: LspCompletionKind,
        detail: String,
        prio: UInt8,
        item_idx: Int = -1,
        source_file_id: FileId = FileId.INVALID,
        source_uri: String = "",
        allow_private: Bool = True,
        mod_qname: String = "",
        base_decl_id: UInt32 = INVALID_RAW_ID,
    ):
        self.name = name.copy()
        self.kind = kind
        self.detail = detail.copy()
        self.prio = prio
        self.item_idx = item_idx
        self.source_file_id = source_file_id
        self.source_uri = source_uri.copy()
        self.allow_private = allow_private
        self.mod_qname = mod_qname.copy()
        self.base_decl_id = base_decl_id

    def __init__(out self, *, copy: Self):
        self.name = copy.name.copy()
        self.kind = copy.kind
        self.detail = copy.detail.copy()
        self.prio = copy.prio
        self.item_idx = copy.item_idx
        self.source_file_id = copy.source_file_id
        self.source_uri = copy.source_uri.copy()
        self.allow_private = copy.allow_private
        self.mod_qname = copy.mod_qname.copy()
        self.base_decl_id = copy.base_decl_id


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


struct _BaseAutoImportEntry(Copyable, Movable):
    var name: String
    var module_name: String
    var decl_id: UInt32
    var kind: UInt8

    def __init__(
        out self,
        name: String,
        module_name: String,
        decl_id: UInt32,
        kind: UInt8,
    ):
        self.name = name.copy()
        self.module_name = module_name.copy()
        self.decl_id = decl_id
        self.kind = kind

    def __init__(out self, *, copy: Self):
        self.name = copy.name.copy()
        self.module_name = copy.module_name.copy()
        self.decl_id = copy.decl_id
        self.kind = copy.kind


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
    var _auto_import_ready: Bool
    var _auto_import_buckets: Dict[String, List[_BaseAutoImportEntry]]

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
        self._auto_import_ready = False
        self._auto_import_buckets = Dict[String, List[_BaseAutoImportEntry]]()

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
        self._auto_import_ready = copy._auto_import_ready
        self._auto_import_buckets = copy._auto_import_buckets.copy()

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
        self._auto_import_ready = False
        self._auto_import_buckets.clear()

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

    def ensure_auto_import_index(mut self, img: FrozenBaseImage):
        """Lazily build bounded 2-char lowercase prefix buckets for non-prelude BaseImage symbols.
        """
        self.ensure_base_modules(img)
        if self._auto_import_ready:
            return
        self._auto_import_ready = True
        self._auto_import_buckets.clear()
        for kv in self._decls_by_module.items():
            var mid = kv.key
            var mod_q = String("")
            if case .some(mrec) = img.module_record(mid):
                mod_q = String(img.get_str(mrec.qualified_name_sym))
            if mod_q.byte_length() == 0:
                continue
            if mod_q.endswith(".__init__"):
                var stripped_mod = String(
                    mod_q[byte = 0 : mod_q.byte_length() - 9]
                )
                mod_q = stripped_mod^
            if (
                mod_q == "std.prelude"
                or mod_q == "std.builtin"
                or mod_q.startswith("std.builtin._")
                or "._" in mod_q
            ):
                continue
            ref dids = kv.value
            for di in range(len(dids)):
                if case .some(rec) = img.decl_record(dids[di]):
                    if (
                        rec.kind == CoreDeclKind.EXTENSION.code
                        or rec.kind == CoreDeclKind.MODULE.code
                        or rec.kind == CoreDeclKind.PACKAGE.code
                        or rec.kind == CoreDeclKind.FIELD.code
                    ):
                        continue
                    var nm = String(img.get_str(rec.name_sym))
                    if nm.byte_length() < 2 or nm.as_bytes()[0] == UInt8(
                        ord("_")
                    ):
                        continue
                    if nm in self._prelude_modules:
                        continue
                    var bkey = _auto_import_bucket_key(nm)
                    try:
                        if bkey in self._auto_import_buckets:
                            if (
                                len(self._auto_import_buckets[bkey])
                                >= MAX_AUTO_IMPORT_BUCKET_CAP
                            ):
                                continue
                            var dup = False
                            for j in range(
                                len(self._auto_import_buckets[bkey])
                            ):
                                if (
                                    self._auto_import_buckets[bkey][j].name
                                    == nm
                                    and self._auto_import_buckets[bkey][
                                        j
                                    ].module_name
                                    == mod_q
                                ):
                                    dup = True
                                    break
                            if not dup:
                                self._auto_import_buckets[bkey].append(
                                    _BaseAutoImportEntry(
                                        nm, mod_q, rec.decl_id, rec.kind
                                    )
                                )
                        else:
                            var fresh = List[_BaseAutoImportEntry]()
                            fresh.append(
                                _BaseAutoImportEntry(
                                    nm, mod_q, rec.decl_id, rec.kind
                                )
                            )
                            self._auto_import_buckets[bkey] = fresh^
                    except err:
                        _log_completion_warn(
                            "CompletionCache.ensure_auto_import_index", err
                        )

    def auto_import_matches(
        mut self, img: FrozenBaseImage, prefix: String, max_items: Int
    ) -> List[_BaseAutoImportEntry]:
        """Return bounded prefix-matching non-prelude BaseImage symbols (`prefix >= 2`).
        """
        var out = List[_BaseAutoImportEntry]()
        if max_items <= 0 or prefix.byte_length() < 2:
            return out^
        self.ensure_auto_import_index(img)
        var bkey = _auto_import_bucket_key(prefix)
        if _utf8_codepoint_count(prefix) == 1:
            for kv in self._auto_import_buckets.items():
                if len(out) >= max_items:
                    break
                if kv.key.startswith(bkey):
                    for i in range(len(kv.value)):
                        if len(out) >= max_items:
                            break
                        if _matches_prefix(kv.value[i].name, prefix)[0]:
                            out.append(kv.value[i].copy())
            return out^
        if case .some(bucket) = self._auto_import_buckets.find(bkey):
            for i in range(len(bucket)):
                if len(out) >= max_items:
                    break
                if _matches_prefix(bucket[i].name, prefix)[0]:
                    out.append(bucket[i].copy())
        return out^


def _utf8_codepoint_count(s: String) -> Int:
    var bs = s.as_bytes()
    var count = 0
    for i in range(len(bs)):
        if (bs[i] & UInt8(0xC0)) != UInt8(0x80):
            count += 1
    return count


def _auto_import_bucket_key(s: String) -> String:
    """Build a bucket key from up to 2 full UTF-8 codepoints (ASCII-lowercased).
    """
    var bs = s.as_bytes()
    var n = len(bs)
    var kbytes = List[UInt8](capacity=8)
    var i = 0
    var cps = 0
    while i < n and cps < 2:
        var b = bs[i]
        if b < UInt8(0x80):
            kbytes.append(_ascii_lower(b))
            i += 1
        else:
            var clen = 1
            if (b & UInt8(0xE0)) == UInt8(0xC0):
                clen = 2
            elif (b & UInt8(0xF0)) == UInt8(0xE0):
                clen = 3
            elif (b & UInt8(0xF8)) == UInt8(0xF0):
                clen = 4
            var end_i = i + clen
            if end_i > n:
                end_i = n
            while i < end_i:
                kbytes.append(bs[i])
                i += 1
        cps += 1
    return String(from_utf8_lossy=kbytes)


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


def _is_fuzzy_boundary(lb: Span[UInt8, _], idx: Int) -> Bool:
    if idx <= 0:
        return True
    var prev = lb[idx - 1]
    var cur = lb[idx]
    if prev == UInt8(ord("_")) or prev == UInt8(ord(".")):
        return True
    var prev_lower = prev >= UInt8(ord("a")) and prev <= UInt8(ord("z"))
    var cur_upper = cur >= UInt8(ord("A")) and cur <= UInt8(ord("Z"))
    if prev_lower and cur_upper:
        return True
    if idx + 1 < len(lb) and cur_upper:
        var nxt = lb[idx + 1]
        var prev_upper = prev >= UInt8(ord("A")) and prev <= UInt8(ord("Z"))
        var nxt_lower = nxt >= UInt8(ord("a")) and nxt <= UInt8(ord("z"))
        if prev_upper and nxt_lower:
            return True
    return False


def _can_subseq_from(
    lb: Span[UInt8, _], l_start: Int, pb: Span[UInt8, _], p_start: Int
) -> Bool:
    var ln = len(lb)
    var pn = len(pb)
    var li = l_start
    var pi = p_start
    while pi < pn:
        var target = _ascii_lower(pb[pi])
        var found = False
        while li < ln:
            if _ascii_lower(lb[li]) == target:
                li += 1
                found = True
                break
            li += 1
        if not found:
            return False
        pi += 1
    return True


def _match_fuzzy_tier(
    label: String, prefix: String, allow_fuzzy: Bool
) -> Tuple[Bool, UInt8]:
    """Return `(matched, sort_penalty)` where exact prefix < ci prefix < word-boundary < subsequence.
    """
    var pm = _matches_prefix(label, prefix)
    if pm[0]:
        return (True, UInt8(0) if pm[1] else UInt8(1))
    if not allow_fuzzy or prefix.byte_length() < 2:
        return (False, UInt8(0))
    var lb = label.as_bytes()
    var pb = prefix.as_bytes()
    var ln = len(lb)
    var pn = len(pb)
    if pn > ln:
        return (False, UInt8(0))
    if not _can_subseq_from(lb, 0, pb, 0):
        return (False, UInt8(0))

    # Count word-boundary matches preferring boundary hits that keep remaining subsequence feasible.
    var li = 0
    var bound_hits = 0
    var all_contiguous = True
    var prev_pos = -2
    for pi in range(pn):
        var target = _ascii_lower(pb[pi])
        var chosen = -1
        var first_any = -1
        var j = li
        while j < ln:
            if _ascii_lower(lb[j]) == target:
                if first_any < 0:
                    first_any = j
                if _is_fuzzy_boundary(lb, j) and _can_subseq_from(
                    lb, j + 1, pb, pi + 1
                ):
                    chosen = j
                    bound_hits += 1
                    break
            j += 1
        if chosen < 0:
            chosen = first_any
        if prev_pos >= 0 and chosen != prev_pos + 1:
            all_contiguous = False
        prev_pos = chosen
        li = chosen + 1

    if bound_hits >= 3:
        return (True, UInt8(18))
    if bound_hits == 2:
        return (True, UInt8(22))
    if bound_hits == 1 and all_contiguous:
        return (True, UInt8(24))
    if all_contiguous:
        return (True, UInt8(30))
    return (True, UInt8(40))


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
        return String(name[byte = 0 : name.byte_length() - 5])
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


@always_inline
def _cm_bytes_startswith(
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


@fieldwise_init
struct _BaseCompletionData(Copyable, Movable):
    var src: String
    var id: Int64


@fieldwise_init
struct _FieldCompletionData(Copyable, Movable):
    var src: String
    var id: Int64
    var name: String
    var type: String


@fieldwise_init
struct _CstCompletionData(Copyable, JsonSerializable, Movable):
    var src: String
    var item: Int
    var name: String
    var uri: String
    var ver: Optional[Int64]

    def write_json(self, mut out: Some[JsonSerializer]):
        out.begin_object()
        out.write_key("src")
        out.write_str(self.src)
        out.write_comma()
        out.write_key("item")
        out.write_i64(Int64(self.item))
        out.write_comma()
        out.write_key("name")
        out.write_str(self.name)
        if self.uri.byte_length() > 0:
            out.write_comma()
            out.write_key("uri")
            out.write_str(self.uri)
            if case .some(v) = self.ver:
                out.write_comma()
                out.write_key("ver")
                out.write_i64(v)
        out.end_object()


@fieldwise_init
struct _ModCompletionData(Copyable, Movable):
    var src: String
    var mod: String


@fieldwise_init
struct _CompletionDataPayload(Copyable, Movable):
    @__annotation(json_attr.default(String("")))
    var src: String
    var id: Optional[Int64]
    var item: Optional[Int]
    var name: Optional[String]
    var uri: Optional[String]
    var ver: Optional[Int64]
    var mod: Optional[String]


@inline(.always)
def _valid_u32_id(val: Int64) -> Bool:
    return val >= Int64(0) and val <= Int64(0xFFFFFFFF)


def _make_base_data_json(decl_idx: UInt32) -> String:
    return to_json(_BaseCompletionData(String("base"), Int64(decl_idx)))


def _make_base_field_data_json(
    owner_decl_idx: UInt32, field_name: String, type_name: String
) -> String:
    return to_json(
        _FieldCompletionData(
            String("field"),
            Int64(owner_decl_idx),
            field_name.copy(),
            type_name.copy(),
        )
    )


def _make_cst_data_json(
    item_idx: Int,
    name: String,
    uri: String = "",
    version: Optional[Int64] = None,
) -> String:
    return to_json(
        _CstCompletionData(
            String("cst"), item_idx, name.copy(), uri.copy(), version
        )
    )


def _make_mod_data_json(mod_qname: String) -> String:
    return to_json(_ModCompletionData(String("mod"), mod_qname.copy()))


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
    """Advance triple-quoted and backslash-continued string state across `bs[ls:le]`.
    """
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
                            if bs[i + 1] == triple_q or bs[i + 1] == UInt8(
                                ord("\\")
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
                        bs[i + 1] == triple_q or bs[i + 1] == UInt8(ord("\\"))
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
                            if bs[i + 1] == q or bs[i + 1] == UInt8(ord("\\")):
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


def _is_line_in_multiline_spans(spans: List[Tuple[Int, Int]], ls: Int) -> Bool:
    """Binary-search whether line start `ls` falls strictly inside a multiline string.
    """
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
    """Return True if `ls` is inside a multiline string or opens one as its first token.
    """
    if _is_line_in_multiline_spans(spans, ls):
        return True
    var lp = ls
    while lp < le and (bs[lp] == UInt8(ord(" ")) or bs[lp] == UInt8(ord("\t"))):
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
    src: String,
    byte_off: Int,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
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
    var ml_spans_local = ml_spans_opt.value() if ml_spans_opt else FrozenArc[
        MlSpansIndex
    ](build_ml_spans_index(bs, cur_le))
    ref ml_spans = ml_spans_local.get().spans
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
    var has_ml = len(ml_spans) > 0
    while scan_end > 0 and not found_type:
        var ls = scan_end - 1
        while ls > 0 and bs[ls - 1] != UInt8(ord("\n")):
            ls -= 1
        var le = scan_end - 1
        scan_end = ls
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
            if ind >= min_indent:
                skip_ind = True
                break
            p += 1
        if (
            skip_ind
            or p >= le
            or bs[p] == UInt8(ord("\r"))
            or bs[p] == UInt8(ord("#"))
        ):
            continue
        if has_ml and _is_line_in_or_starts_multiline_string(
            bs, ls, le, ml_spans
        ):
            continue
        var b0 = bs[p]
        var maybe_hdr = (
            (b0 == UInt8(ord("d")) and _cm_bytes_startswith(bs, p, le, "def "))
            or (
                b0 == UInt8(ord("f")) and _cm_bytes_startswith(bs, p, le, "fn ")
            )
            or (
                b0 == UInt8(ord("a"))
                and _cm_bytes_startswith(bs, p, le, "async ")
            )
            or (
                b0 == UInt8(ord("s"))
                and _cm_bytes_startswith(bs, p, le, "struct ")
            )
            or (
                b0 == UInt8(ord("e"))
                and _cm_bytes_startswith(bs, p, le, "enum ")
            )
            or (
                b0 == UInt8(ord("u"))
                and _cm_bytes_startswith(bs, p, le, "union ")
            )
            or (
                b0 == UInt8(ord("t"))
                and _cm_bytes_startswith(bs, p, le, "trait ")
            )
            or (
                b0 == UInt8(ord("_"))
                and _cm_bytes_startswith(bs, p, le, "__extension ")
            )
        )
        var hdr = _classify_header_line(src, bs, ls, le) if maybe_hdr else (
            0,
            String(""),
        )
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
    var use_cached_ml = Bool(ml_spans_opt)
    var triple_q: UInt8 = 0
    var triple_raw = False
    var is_single_cont = False
    if not use_cached_ml:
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
    var ml_fwd_i = 0
    var n_ml_fwd = len(ml_spans)
    while pos < n:
        var nl = pos
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        if use_cached_ml:
            var in_ml_fwd = False
            if n_ml_fwd > 0:
                while ml_fwd_i < n_ml_fwd and ml_spans[ml_fwd_i][1] <= pos:
                    ml_fwd_i += 1
                if ml_fwd_i < n_ml_fwd and ml_spans[ml_fwd_i][0] <= pos:
                    in_ml_fwd = True
                elif ml_fwd_i < n_ml_fwd and ml_spans[ml_fwd_i][0] < nl:
                    var lp = pos
                    while lp < nl and (
                        bs[lp] == UInt8(ord(" ")) or bs[lp] == UInt8(ord("\t"))
                    ):
                        lp += 1
                    if ml_spans[ml_fwd_i][0] == lp:
                        in_ml_fwd = True
            if not in_ml_fwd and not _is_blank_or_comment_line(bs, pos, nl):
                var ind = _line_indent_cols(bs, pos, nl)
                if ind <= header_indent and pos > body_scan_le:
                    block_end = pos
                    break
            pos = nl + 1
            continue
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


def _scan_back_matching_delim(
    bs: Span[UInt8, _],
    min_pos: Int,
    mut pos: Int,
    close_b: UInt8,
    open_b: UInt8,
):
    """Walk `pos` backward past a matched `close_b`/`open_b` pair, skipping single- and triple-quoted strings.
    """
    var depth = 1
    var q: UInt8 = 0
    var q_is_triple = False
    pos -= 1
    while pos > min_pos and depth > 0:
        pos -= 1
        var cb = bs[pos]
        if cb == UInt8(ord('"')) or cb == UInt8(ord("'")):
            if q == 0:
                var is_triple = (
                    pos - min_pos >= 2
                    and bs[pos - 1] == cb
                    and bs[pos - 2] == cb
                )
                var bp = pos - 2 if is_triple else pos
                var bs_cnt = 0
                while bp > min_pos and bs[bp - 1] == UInt8(ord("\\")):
                    bs_cnt += 1
                    bp -= 1
                if (bs_cnt & 1) == 0:
                    q = cb
                    q_is_triple = is_triple
                    if is_triple:
                        pos -= 2
            elif q == cb:
                if q_is_triple:
                    if (
                        pos - min_pos >= 2
                        and bs[pos - 1] == cb
                        and bs[pos - 2] == cb
                    ):
                        var bs_cnt = 0
                        var bp = pos - 2
                        while bp > min_pos and bs[bp - 1] == UInt8(ord("\\")):
                            bs_cnt += 1
                            bp -= 1
                        if (bs_cnt & 1) == 0:
                            q = 0
                            q_is_triple = False
                            pos -= 2
                else:
                    var bs_cnt = 0
                    var bp = pos
                    while bp > min_pos and bs[bp - 1] == UInt8(ord("\\")):
                        bs_cnt += 1
                        bp -= 1
                    if (bs_cnt & 1) == 0:
                        q = 0
            continue
        if q == 0:
            if cb == close_b:
                depth += 1
            elif cb == open_b:
                depth -= 1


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
        while pos > 0 and (
            bs[pos - 1] == UInt8(ord(")")) or bs[pos - 1] == UInt8(ord("]"))
        ):
            var close_b = bs[pos - 1]
            var open_b = UInt8(ord("(")) if close_b == UInt8(
                ord(")")
            ) else UInt8(ord("["))
            _scan_back_matching_delim(bs, 0, pos, close_b, open_b)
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
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
) -> List[CompletionLocalBinding]:
    """Scan enclosing block prefix up to `cursor` collecting params and locals.
    """
    var out = List[CompletionLocalBinding](capacity=len(extra_locals) + 32)
    for i in range(len(extra_locals)):
        out.append(extra_locals[i].copy())

    var bs = src.as_bytes()
    var end = cursor
    if end > len(bs):
        end = len(bs)
    var pos = block_start
    if pos < 0:
        pos = 0

    var has_ml = Bool(ml_spans_opt)
    var ml_arc = ml_spans_opt.value() if ml_spans_opt else FrozenArc[
        MlSpansIndex
    ](MlSpansIndex())
    ref ml_spans = ml_arc.get().spans
    var ml_i = 0
    var n_ml = len(ml_spans)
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
        if has_ml:
            while ml_i < n_ml and ml_spans[ml_i][1] <= pos:
                ml_i += 1
            if ml_i < n_ml and ml_spans[ml_i][0] <= pos:
                pos = nl + 1
                continue
        elif triple_q != 0:
            _advance_line_triple_state(
                bs, pos, nl, triple_q, triple_raw, is_single_cont
            )
            pos = nl + 1
            continue
        var ws_p = pos
        var line_ind = 0
        while ws_p < nl:
            var wb = bs[ws_p]
            if wb == UInt8(ord(" ")):
                line_ind += 1
            elif wb == UInt8(ord("\t")):
                line_ind += 4
            else:
                break
            ws_p += 1
        var ws_e = nl
        while ws_e > ws_p and (
            bs[ws_e - 1] == UInt8(ord(" "))
            or bs[ws_e - 1] == UInt8(ord("\t"))
            or bs[ws_e - 1] == UInt8(ord("\r"))
        ):
            ws_e -= 1
        if ws_p < ws_e and bs[ws_p] != UInt8(ord("#")):
            var b0 = bs[ws_p]
            var is_fn_hdr = (
                (
                    b0 == UInt8(ord("d"))
                    and _cm_bytes_startswith(bs, ws_p, ws_e, "def ")
                )
                or (
                    b0 == UInt8(ord("f"))
                    and _cm_bytes_startswith(bs, ws_p, ws_e, "fn ")
                )
                or (
                    b0 == UInt8(ord("a"))
                    and (
                        _cm_bytes_startswith(bs, ws_p, ws_e, "async def ")
                        or _cm_bytes_startswith(bs, ws_p, ws_e, "async fn ")
                    )
                )
            )
            if not saw_block_header:
                var first_hdr = _classify_header_line(src, bs, pos, nl)
                saw_block_header = True
                block_is_fn = first_hdr[0] == 1
                block_indent = line_ind
            # Function parameters: `def f(a: T, b: U):` (including multiline header)
            if is_fn_hdr:
                if block_is_fn and line_ind > block_indent:
                    var line_hdr = _classify_header_line(src, bs, pos, nl)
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
                (
                    b0 == UInt8(ord("v"))
                    and _cm_bytes_startswith(bs, ws_p, ws_e, "var ")
                )
                or (
                    b0 == UInt8(ord("c"))
                    and _cm_bytes_startswith(bs, ws_p, ws_e, "comptime ")
                )
                or (
                    b0 == UInt8(ord("a"))
                    and _cm_bytes_startswith(bs, ws_p, ws_e, "alias ")
                )
            ):
                var is_comp = b0 != UInt8(ord("v"))
                var kw_len = 4 if b0 == UInt8(ord("v")) else (
                    9 if b0 == UInt8(ord("c")) else 6
                )
                var rs = ws_p + kw_len
                while rs < ws_e and (
                    bs[rs] == UInt8(ord(" ")) or bs[rs] == UInt8(ord("\t"))
                ):
                    rs += 1
                var nm_end = rs
                while nm_end < ws_e and _is_ident_char(bs[nm_end]):
                    nm_end += 1
                if nm_end > rs:
                    var vname = String(src[byte=rs:nm_end])
                    var vtype = String("")
                    var ap = nm_end
                    while ap < ws_e and (
                        bs[ap] == UInt8(ord(" ")) or bs[ap] == UInt8(ord("\t"))
                    ):
                        ap += 1
                    if ap < ws_e:
                        if bs[ap] == UInt8(ord(":")):
                            vtype = _parse_type_expr_from_annotation(
                                String(src[byte = ap + 1 : ws_e])
                            )
                        elif bs[ap] == UInt8(ord("=")):
                            vtype = _infer_expr_type_name(
                                String(src[byte = ap + 1 : ws_e]), out
                            )
                    out.append(
                        CompletionLocalBinding(
                            vname, vtype, False, is_comp, UInt32(pos)
                        )
                    )
            elif b0 == UInt8(ord("f")) and _cm_bytes_startswith(
                bs, ws_p, ws_e, "for "
            ):
                var rest = _trim_ws(String(src[byte = ws_p + 4 : ws_e]))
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
            elif (
                b0 == UInt8(ord("w"))
                and _cm_bytes_startswith(bs, ws_p, ws_e, "with ")
            ) or (
                b0 == UInt8(ord("e"))
                and _cm_bytes_startswith(bs, ws_p, ws_e, "except ")
            ):
                var trimmed = String(src[byte=ws_p:ws_e])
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
        if not has_ml:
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
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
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

    var cur_le = cur
    while cur_le < n and bs[cur_le] != UInt8(ord("\n")):
        cur_le += 1
    var eff_ml_spans = ml_spans_opt.value() if ml_spans_opt else FrozenArc[
        MlSpansIndex
    ](build_ml_spans_index(bs, cur_le))
    var eff_ml_opt = Optional(eff_ml_spans)
    var binfo = extract_enclosing_block_slice(
        src, cur, ml_spans_opt=ml_spans_opt
    )
    ctx.block_start_byte = UInt32(binfo[0])
    ctx.block_end_byte = UInt32(binfo[1])
    ctx.enclosing_fn_name = binfo[2].copy()
    ctx.enclosing_type_name = binfo[3].copy()

    var ls = cur
    while ls > 0 and bs[ls - 1] != UInt8(ord("\n")):
        ls -= 1
    if _is_byte_in_string_or_comment(
        bs, cur, exclude_open_start=True, ml_spans_opt=eff_ml_opt
    ):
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
                ctx.dot_byte_off = dot_idx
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
    insert_text_format: Int = LSP_INSERT_TEXT_PLAIN,
    label_detail: String = "",
    label_description: String = "",
    additional_text_edits: List[LspTextEdit] = List[LspTextEdit](),
    deprecated: Bool = False,
    commit_characters: List[String] = List[String](),
    allow_fuzzy: Bool = False,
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
    var m = _match_fuzzy_tier(label, prefix, allow_fuzzy)
    if not m[0]:
        return
    var raw_prio = Int(priority) + Int(m[1])
    var eff_prio = UInt8(raw_prio) if raw_prio < 250 else UInt8(250)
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
            insert_text_format=insert_text_format,
            label_detail=label_detail.copy(),
            label_description=label_description.copy(),
            additional_text_edits=additional_text_edits,
            deprecated=deprecated,
            commit_characters=commit_characters,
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
    allow_fuzzy: Bool = False,
    commit_chars_support: Bool = False,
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
            var ckind = _item_kind_to_completion_kind(kit.kind, True)
            var cchars = _default_commit_chars(
                ckind
            ) if commit_chars_support else List[String]()
            _add_candidate(
                out,
                seen,
                kname,
                ckind,
                detail,
                prefix,
                prio,
                data_json=_make_cst_data_json(
                    kidx, kname, doc_uri, doc_version
                ),
                allow_private=True,
                hide_dunder_unless_prefixed=True,
                commit_characters=cchars,
                allow_fuzzy=allow_fuzzy,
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
                        var tckind = _item_kind_to_completion_kind(
                            kit.kind, True
                        )
                        var tcchars = _default_commit_chars(
                            tckind
                        ) if commit_chars_support else List[String]()
                        _add_candidate(
                            out,
                            seen,
                            kname,
                            tckind,
                            String("trait method"),
                            prefix,
                            UInt8(2),
                            data_json=_make_cst_data_json(
                                kidx, kname, doc_uri, doc_version
                            ),
                            allow_private=False,
                            hide_dunder_unless_prefixed=True,
                            commit_characters=tcchars,
                            allow_fuzzy=allow_fuzzy,
                        )
            if case .some(img) = base_image:
                var tm = img.lookup_decls_by_name_global(tname)
                if len(tm) > 0:
                    var tdecl = _follow_base_alias_chain(img, tm[0].raw)
                    _collect_base_type_members(
                        img, tdecl, prefix, False, cache, out, seen
                    )


def _collect_ws_sym_list(
    mut rctx: ResolverContext,
    syms: List[ResolvedSymbol],
    mod_qname: String,
    prefix: String,
    base_image: Optional[FrozenBaseImage],
    owner_file_id: FileId,
    open_doc_versions: Dict[FileId, Int64],
    mut entry: _CachedImportedTypeMembers,
    mut can_cache: Bool,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
    allow_fuzzy: Bool,
    commit_chars_support: Bool,
):
    for si in range(len(syms)):
        ref sym = syms[si]
        var sname = rctx.sym_name(sym.name)
        if sname.byte_length() == 0 or _is_private_name(sname):
            continue
        if sym.source_kind == SYMBOL_ORIGIN_SOURCE and sym.item_index >= 0:
            if sym.file_id == owner_file_id:
                can_cache = False
            var src_ver = rctx.state.vfs.version(sym.file_id)
            var seen_fid = False
            for fi in range(len(entry.source_file_ids)):
                if entry.source_file_ids[fi] == sym.file_id:
                    seen_fid = True
                    break
            if not seen_fid:
                entry.source_file_ids.append(sym.file_id)
                entry.source_file_vers.append(src_ver)
            var ckind = _core_kind_to_completion_kind(sym.decl_kind, False)
            var m_uri = String("")
            var m_data = String("")
            if case .some(src_path) = rctx.state.vfs.path_for_file_id(
                sym.file_id
            ):
                m_uri = fs_path_to_uri(src_path)
                var tver: Optional[Int64] = None
                if sym.file_id in open_doc_versions:
                    try:
                        tver = Optional(open_doc_versions[sym.file_id])
                    except err:
                        _log_completion_warn("ws_mod open_doc_versions", err)
                m_data = _make_cst_data_json(
                    Int(sym.item_index), sname, m_uri, tver
                )
            entry.members.append(
                _ImportedMemberEntry(
                    sname,
                    ckind,
                    mod_qname,
                    UInt8(1),
                    Int(sym.item_index),
                    sym.file_id,
                    m_uri,
                    allow_private=False,
                )
            )
            var cchars = _default_commit_chars(
                ckind
            ) if commit_chars_support else List[String]()
            _add_candidate(
                out,
                seen,
                sname,
                ckind,
                mod_qname,
                prefix,
                UInt8(1),
                data_json=m_data,
                allow_private=False,
                commit_characters=cchars,
                allow_fuzzy=allow_fuzzy,
            )
        elif (
            sym.source_kind == SYMBOL_ORIGIN_BASE
            and sym.base_decl_idx != INVALID_RAW_ID
        ):
            if case .some(img) = base_image:
                if case .some(rec) = img.decl_record(sym.base_decl_idx):
                    var ckind = _core_kind_to_completion_kind(rec.kind, False)
                    entry.members.append(
                        _ImportedMemberEntry(
                            sname,
                            ckind,
                            mod_qname,
                            UInt8(1),
                            allow_private=False,
                            base_decl_id=rec.decl_id,
                        )
                    )
                    var cchars = _default_commit_chars(
                        ckind
                    ) if commit_chars_support else List[String]()
                    _add_candidate(
                        out,
                        seen,
                        sname,
                        ckind,
                        mod_qname,
                        prefix,
                        UInt8(1),
                        data_json=_make_base_data_json(rec.decl_id),
                        allow_private=False,
                        commit_characters=cchars,
                        allow_fuzzy=allow_fuzzy,
                    )
        elif sym.source_kind == SYMBOL_ORIGIN_MODULE:
            # Strip trailing '.' emitted by Layer-6 `.🔥` 4-byte suffix stripping
            # (`resolver.mojo:295`, `module_loader.mojo:136`), both bare and backtick-wrapped.
            var mod_label = sname.copy()
            if (
                mod_label.startswith("`")
                and mod_label.endswith("`")
                and mod_label.byte_length() > 3
            ):
                var inner_lbl = String(
                    mod_label[byte = 1 : mod_label.byte_length() - 1]
                )
                if inner_lbl.endswith(".") and inner_lbl.byte_length() > 1:
                    var trimmed_lbl = String(
                        inner_lbl[byte = 0 : inner_lbl.byte_length() - 1]
                    )
                    mod_label = trimmed_lbl^ if not (
                        "." in trimmed_lbl
                    ) else String("`", trimmed_lbl, "`")
            elif mod_label.endswith(".") and mod_label.byte_length() > 1:
                var trimmed_lbl = String(
                    mod_label[byte = 0 : mod_label.byte_length() - 1]
                )
                mod_label = trimmed_lbl^
            var full_sub = (
                sym.target_module if sym.target_module.byte_length()
                > 0 else String(mod_qname, ".", mod_label)
            )
            if full_sub.endswith(".`"):
                var fbs = full_sub.as_bytes()
                var bt = len(fbs) - 3
                while bt >= 0 and fbs[bt] != UInt8(ord("`")):
                    bt -= 1
                if bt >= 0 and (bt == 0 or fbs[bt - 1] == UInt8(ord("."))):
                    var inner_seg = String(
                        full_sub[byte = bt + 1 : len(fbs) - 2]
                    )
                    if inner_seg.byte_length() > 0:
                        var clean_seg = inner_seg.copy() if not (
                            "." in inner_seg
                        ) else String("`", inner_seg, "`")
                        var cleaned_sub = String(full_sub[byte=0:bt], clean_seg)
                        full_sub = cleaned_sub^
            elif full_sub.endswith(".") and full_sub.byte_length() > 1:
                var trimmed_sub = String(
                    full_sub[byte = 0 : full_sub.byte_length() - 1]
                )
                full_sub = trimmed_sub^
            entry.members.append(
                _ImportedMemberEntry(
                    mod_label,
                    LspCompletionKind.module,
                    String("module"),
                    UInt8(2),
                    allow_private=False,
                    mod_qname=full_sub,
                )
            )
            var cchars = _default_commit_chars(
                LspCompletionKind.module
            ) if commit_chars_support else List[String]()
            _add_candidate(
                out,
                seen,
                mod_label,
                LspCompletionKind.module,
                String("module"),
                prefix,
                UInt8(2),
                data_json=_make_mod_data_json(full_sub),
                allow_private=False,
                commit_characters=cchars,
                allow_fuzzy=allow_fuzzy,
            )


def _collect_workspace_module_members(
    mut rctx: ResolverContext,
    mod_qname: String,
    prefix: String,
    include_roots: List[String],
    base_image: Optional[FrozenBaseImage],
    mut cache: CompletionCache,
    owner_file_id: FileId,
    open_doc_versions: Dict[FileId, Int64],
    mut entry: _CachedImportedTypeMembers,
    mut can_cache: Bool,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
    allow_fuzzy: Bool = False,
    commit_chars_support: Bool = False,
):
    """Populate completion candidates and cache entries from a workspace `ModuleScope` and its package directory.
    """
    if mod_qname.byte_length() == 0:
        return
    var mod_fid = FileId.INVALID
    var initial_imports = List[String]()
    var sc_res = module_scope(rctx, mod_qname)
    if sc_res.is_known():
        var sc = sc_res.value.value().copy()
        if sc.file_id.is_valid():
            mod_fid = sc.file_id
        initial_imports = sc.imported_modules.copy()
        for kv in sc.bindings.items():
            _collect_ws_sym_list(
                rctx,
                kv.value,
                mod_qname,
                prefix,
                base_image,
                owner_file_id,
                open_doc_versions,
                entry,
                can_cache,
                out,
                seen,
                allow_fuzzy,
                commit_chars_support,
            )
        for kv in sc.reexports.items():
            _collect_ws_sym_list(
                rctx,
                kv.value,
                mod_qname,
                prefix,
                base_image,
                owner_file_id,
                open_doc_versions,
                entry,
                can_cache,
                out,
                seen,
                allow_fuzzy,
                commit_chars_support,
            )

    # Also list child `.mojo` submodules / packages via `vfs` (zero raw disk walk).
    var roots = (
        include_roots.copy() if len(include_roots)
        > 0 else rctx.state.include_roots.copy()
    )
    if len(roots) > 0:
        if case .some(spec) = resolve_module_spec(
            rctx.state.vfs,
            mod_qname,
            roots,
            rctx.state.working_dir,
            disable_prebuilt=True,
        ):
            var spec_is_dir = rctx.state.vfs.is_dir(spec.path)
            if not mod_fid.is_valid() and not spec_is_dir:
                if case .some(sfid) = rctx.state.vfs.lookup_file_id(spec.path):
                    mod_fid = sfid
            if spec_is_dir:
                if not mod_fid.is_valid():
                    if case .some(ifid) = rctx.state.vfs.lookup_file_id(
                        join(spec.path, "__init__.mojo")
                    ):
                        mod_fid = ifid
                    elif case .some(ifid2) = rctx.state.vfs.lookup_file_id(
                        join(spec.path, "__init__.🔥")
                    ):
                        mod_fid = ifid2
                try:
                    var children = rctx.state.vfs.list_dir(spec.path)
                    for ci in range(len(children)):
                        var cname = children[ci]
                        if (
                            cname == "__init__.mojo"
                            or cname == "__init__.🔥"
                            or cname.startswith("__")
                            or cname.startswith(".")
                        ):
                            continue
                        var child_full = join(spec.path, cname)
                        var stem = cname if rctx.state.vfs.is_dir(
                            child_full
                        ) else _strip_mojo_suffix(cname)
                        if stem.byte_length() == 0 or _is_private_name(stem):
                            continue
                        var qsub = String(mod_qname, ".", stem)
                        entry.members.append(
                            _ImportedMemberEntry(
                                stem,
                                LspCompletionKind.module,
                                String("module"),
                                UInt8(2),
                                allow_private=False,
                                mod_qname=qsub,
                            )
                        )
                        var cchars = _default_commit_chars(
                            LspCompletionKind.module
                        ) if commit_chars_support else List[String]()
                        _add_candidate(
                            out,
                            seen,
                            stem,
                            LspCompletionKind.module,
                            String("module"),
                            prefix,
                            UInt8(2),
                            data_json=_make_mod_data_json(qsub),
                            allow_private=False,
                            commit_characters=cchars,
                            allow_fuzzy=allow_fuzzy,
                        )
                except err:
                    _log_completion_warn(
                        String("list_dir workspace module ", spec.path), err
                    )
    # Track the workspace module's own `FileId` so pure `SYMBOL_ORIGIN_BASE` re-exports invalidate on edit.
    if mod_fid.is_valid():
        if mod_fid == owner_file_id:
            can_cache = False
        var seen_mod_fid = False
        for fi in range(len(entry.source_file_ids)):
            if entry.source_file_ids[fi] == mod_fid:
                seen_mod_fid = True
                break
        if not seen_mod_fid:
            entry.source_file_ids.append(mod_fid)
            entry.source_file_vers.append(rctx.state.vfs.version(mod_fid))

    # Bounded BFS over transitive workspace imports so chained pure `SYMBOL_ORIGIN_BASE` re-exports invalidate.
    var bfs_visited = Set[String]()
    bfs_visited.add(mod_qname)
    var bfs_queue = List[String]()
    for ii in range(len(initial_imports)):
        ref imp_mod = initial_imports[ii]
        if (
            imp_mod.byte_length() > 0
            and not (imp_mod in bfs_visited)
            and len(bfs_queue) < 64
        ):
            bfs_visited.add(imp_mod)
            bfs_queue.append(imp_mod.copy())
    var bfs_head = 0
    while bfs_head < len(bfs_queue) and bfs_head < 64:
        var t_mod = bfs_queue[bfs_head].copy()
        bfs_head += 1
        var t_fid = FileId.INVALID
        var t_is_base_only = False
        var t_sc_res = module_scope(rctx, t_mod)
        if t_sc_res.is_known():
            var t_sc = t_sc_res.value.value().copy()
            if t_sc.kind != ScopeKind.SOURCE_MODULE:
                t_is_base_only = True
            else:
                if t_sc.file_id.is_valid():
                    t_fid = t_sc.file_id
                for ti in range(len(t_sc.imported_modules)):
                    ref sub_mod = t_sc.imported_modules[ti]
                    if (
                        sub_mod.byte_length() > 0
                        and not (sub_mod in bfs_visited)
                        and len(bfs_queue) < 64
                    ):
                        bfs_visited.add(sub_mod)
                        bfs_queue.append(sub_mod.copy())
        if t_is_base_only:
            continue
        if not t_fid.is_valid() and len(roots) > 0:
            if case .some(t_spec) = resolve_module_spec(
                rctx.state.vfs,
                t_mod,
                roots,
                rctx.state.working_dir,
                disable_prebuilt=True,
            ):
                if rctx.state.vfs.is_dir(t_spec.path):
                    if case .some(ifid) = rctx.state.vfs.lookup_file_id(
                        join(t_spec.path, "__init__.mojo")
                    ):
                        t_fid = ifid
                    elif case .some(ifid2) = rctx.state.vfs.lookup_file_id(
                        join(t_spec.path, "__init__.🔥")
                    ):
                        t_fid = ifid2
                else:
                    if case .some(sfid) = rctx.state.vfs.lookup_file_id(
                        t_spec.path
                    ):
                        t_fid = sfid
        if t_fid.is_valid():
            if t_fid == owner_file_id:
                can_cache = False
            var seen_tfid = False
            for fi in range(len(entry.source_file_ids)):
                if entry.source_file_ids[fi] == t_fid:
                    seen_tfid = True
                    break
            if not seen_tfid:
                entry.source_file_ids.append(t_fid)
                entry.source_file_vers.append(rctx.state.vfs.version(t_fid))


def _complete_module_members(
    mod_qname: String,
    prefix: String,
    base_image: Optional[FrozenBaseImage],
    mut cache: CompletionCache,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
    rctx_opt: Optional[
        MutPointer[ResolverContext, MutUnsafeUntrackedOrigin]
    ] = None,
    include_roots: List[String] = List[String](),
    owner_file_id: FileId = FileId.INVALID,
    open_doc_versions: Dict[FileId, Int64] = Dict[FileId, Int64](),
    allow_fuzzy: Bool = False,
    commit_chars_support: Bool = False,
):
    if case .some(img) = base_image:
        cache.ensure_base_modules(img)
        if case .some(mid) = cache._module_ids_by_qname.find(mod_qname):
            if case .some(dids) = cache._decls_by_module.find(mid):
                for di in range(len(dids)):
                    if case .some(rec) = img.decl_record(dids[di]):
                        var nm = String(img.get_str(rec.name_sym))
                        var ckind = _core_kind_to_completion_kind(
                            rec.kind, False
                        )
                        var cchars = _default_commit_chars(
                            ckind
                        ) if commit_chars_support else List[String]()
                        _add_candidate(
                            out,
                            seen,
                            nm,
                            ckind,
                            mod_qname,
                            prefix,
                            UInt8(1),
                            data_json=_make_base_data_json(rec.decl_id),
                            allow_private=False,
                            commit_characters=cchars,
                            allow_fuzzy=allow_fuzzy,
                        )
        if case .some(children) = cache._child_modules.find(mod_qname):
            for ci in range(len(children)):
                var cname = children[ci]
                var full = (
                    String(mod_qname, ".", cname) if mod_qname.byte_length()
                    > 0 else cname
                )
                var cchars = _default_commit_chars(
                    LspCompletionKind.module
                ) if commit_chars_support else List[String]()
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
                    commit_characters=cchars,
                    allow_fuzzy=allow_fuzzy,
                )
    if case .some(rcp) = rctx_opt:
        var dummy_entry = _CachedImportedTypeMembers()
        var dummy_cache = False
        _collect_workspace_module_members(
            rcp[],
            mod_qname,
            prefix,
            include_roots,
            base_image,
            cache,
            owner_file_id,
            open_doc_versions,
            dummy_entry,
            dummy_cache,
            out,
            seen,
            allow_fuzzy=allow_fuzzy,
            commit_chars_support=commit_chars_support,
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
    src: String = "",
    byte_off: Int = 0,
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
    var want_snip = (
        hooks.snippet_support
        and src.byte_length() > 0
        and not _has_open_paren_after_cursor(src, byte_off)
    )
    var full_q = String("")
    for ci in range(len(ctx.receiver_chain)):
        if ci > 0:
            full_q.write(".")
        full_q.write(ctx.receiver_chain[ci])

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
        allow_fuzzy=hooks.fuzzy,
        commit_chars_support=hooks.commit_chars_support,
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
                var cchars = _default_commit_chars(
                    kind
                ) if hooks.commit_chars_support else List[String]()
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
                    commit_characters=cchars,
                    allow_fuzzy=hooks.fuzzy,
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
                        allow_fuzzy=hooks.fuzzy,
                        commit_chars_support=hooks.commit_chars_support,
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
                                mq,
                                ctx.prefix,
                                base_image,
                                cache,
                                out,
                                seen,
                                rctx_opt=rctx_opt,
                                include_roots=hooks.include_roots,
                                owner_file_id=item_tree.file_id,
                                open_doc_versions=open_doc_versions,
                                allow_fuzzy=hooks.fuzzy,
                                commit_chars_support=hooks.commit_chars_support,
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
            if (
                full_q in cache._module_ids_by_qname
                or full_q in cache._child_modules
            ):
                _complete_module_members(
                    full_q,
                    ctx.prefix,
                    base_image,
                    cache,
                    out,
                    seen,
                    rctx_opt=rctx_opt,
                    include_roots=hooks.include_roots,
                    owner_file_id=item_tree.file_id,
                    open_doc_versions=open_doc_versions,
                    allow_fuzzy=hooks.fuzzy,
                    commit_chars_support=hooks.commit_chars_support,
                )

    # Cross-file fallback via `ResolverContext` for imported workspace types AND modules (`P8`).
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
            var full_q_in_import = False
            for ii in range(len(item_tree.items)):
                ref imp = item_tree.items[ii]
                if imp.kind != ItemKind.IMPORT:
                    continue
                import_sig = fnv1a_64_u64(import_sig, imp.header_hash)
                var ihdr = tree.arena[].render(imp.node_handle)
                if (
                    len(ctx.receiver_chain) > 1
                    and full_q.byte_length() > 0
                    and full_q in ihdr
                ):
                    full_q_in_import = True
                    maybe_imported = True
                if not maybe_imported:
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
            var direct_mod_q = String("")
            if len(ctx.receiver_chain) > 0:
                var eff_roots = (
                    hooks.include_roots.copy() if len(hooks.include_roots)
                    > 0 else rcp[].state.include_roots.copy()
                )
                var parsed_imps = parse_imports_from_cst(
                    tree.arena[], tree.root
                )
                for pii in range(len(parsed_imps)):
                    ref pimp = parsed_imps[pii]
                    if pimp.module_path.relative_level > 0:
                        continue
                    var mq = pimp.module_path.to_dotted_string()
                    if mq.byte_length() == 0:
                        continue
                    if not pimp.is_from and len(pimp.items) > 0:
                        if (
                            pimp.items[0].has_alias
                            and ctx.receiver_chain[0]
                            == pimp.items[0].alias_name
                        ):
                            var joined = mq.copy()
                            for rci in range(1, len(ctx.receiver_chain)):
                                joined.write(".")
                                joined.write(ctx.receiver_chain[rci])
                            direct_mod_q = joined^
                            break
                        if not pimp.items[0].has_alias and (
                            mq == full_q or mq.startswith(String(full_q, "."))
                        ):
                            direct_mod_q = full_q.copy()
                            break
                    elif pimp.is_from and not pimp.is_wildcard:
                        var matched_from = False
                        for fiti in range(len(pimp.items)):
                            ref fit = pimp.items[fiti]
                            if fit.alias_name == ctx.receiver_chain[0]:
                                var cand = String(mq, ".", fit.source_name)
                                for rci in range(1, len(ctx.receiver_chain)):
                                    cand.write(".")
                                    cand.write(ctx.receiver_chain[rci])
                                var is_mod = module_scope(
                                    rcp[], cand
                                ).is_known()
                                if not is_mod and len(eff_roots) > 0:
                                    if case .some(_) = resolve_module_spec(
                                        rcp[].state.vfs,
                                        cand,
                                        eff_roots,
                                        rcp[].state.working_dir,
                                        disable_prebuilt=True,
                                    ):
                                        is_mod = True
                                if not is_mod:
                                    if case .some(img) = base_image:
                                        cache.ensure_base_modules(img)
                                        if cand in cache._module_ids_by_qname:
                                            is_mod = True
                                if is_mod:
                                    direct_mod_q = cand^
                                    matched_from = True
                                    break
                        if matched_from:
                            break
            var cache_target = String(
                "mod:", direct_mod_q
            ) if direct_mod_q.byte_length() > 0 else (
                full_q if full_q_in_import else target_type
            )
            var cache_key = String(mname, "\x00", cache_target)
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
                            ent.detail == "module"
                            and ent.mod_qname.byte_length() > 0
                        ):
                            m_data = _make_mod_data_json(ent.mod_qname)
                        elif ent.base_decl_id != INVALID_RAW_ID:
                            m_data = _make_base_data_json(ent.base_decl_id)
                        elif (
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
                        var cchars = _default_commit_chars(
                            ent.kind
                        ) if hooks.commit_chars_support else List[String]()
                        _add_candidate(
                            out,
                            seen,
                            ent.name,
                            ent.kind,
                            ent.detail,
                            ctx.prefix,
                            ent.prio,
                            data_json=m_data,
                            allow_private=ent.allow_private,
                            hide_dunder_unless_prefixed=True,
                            commit_characters=cchars,
                            allow_fuzzy=hooks.fuzzy,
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

            var entry = _CachedImportedTypeMembers(
                item_tree.file_id, import_sig, base_checksum
            )
            var can_cache = True
            var handled_dotted_mod = False

            # Direct/alias/parent module completion (works for namespace dirs & unsaved buffers).
            if direct_mod_q.byte_length() > 0:
                var used_base_mod = False
                if case .some(img) = base_image:
                    cache.ensure_base_modules(img)
                    if direct_mod_q in cache._module_ids_by_qname:
                        _complete_module_members(
                            direct_mod_q,
                            ctx.prefix,
                            base_image,
                            cache,
                            out,
                            seen,
                            rctx_opt=rctx_opt,
                            include_roots=hooks.include_roots,
                            owner_file_id=item_tree.file_id,
                            open_doc_versions=open_doc_versions,
                            allow_fuzzy=hooks.fuzzy,
                            commit_chars_support=hooks.commit_chars_support,
                        )
                        used_base_mod = True
                        can_cache = False
                if not used_base_mod:
                    _collect_workspace_module_members(
                        rcp[],
                        direct_mod_q,
                        ctx.prefix,
                        hooks.include_roots,
                        base_image,
                        cache,
                        item_tree.file_id,
                        open_doc_versions,
                        entry,
                        can_cache,
                        out,
                        seen,
                        allow_fuzzy=hooks.fuzzy,
                        commit_chars_support=hooks.commit_chars_support,
                    )
                handled_dotted_mod = len(out) > 0
            # Direct dotted module chain (`import pkg.sub_a; pkg.sub_a.`).
            elif full_q_in_import and len(ctx.receiver_chain) > 1:
                var dmod_res = module_scope(rcp[], full_q)
                if dmod_res.is_known():
                    _collect_workspace_module_members(
                        rcp[],
                        full_q,
                        ctx.prefix,
                        hooks.include_roots,
                        base_image,
                        cache,
                        item_tree.file_id,
                        open_doc_versions,
                        entry,
                        can_cache,
                        out,
                        seen,
                        allow_fuzzy=hooks.fuzzy,
                        commit_chars_support=hooks.commit_chars_support,
                    )
                    handled_dotted_mod = len(out) > 0

            if not handled_dotted_mod:
                var sc_res = module_scope(rcp[], mname)
                if sc_res.is_known():
                    var rres = resolve_path(
                        rcp[], sc_res.value.value(), target_type
                    )
                    if (
                        not rres.is_known() or len(rres.value.value()) == 0
                    ) and len(ctx.receiver_chain) > 1:
                        rres = resolve_path(rcp[], sc_res.value.value(), full_q)
                    if rres.is_known():
                        var syms = rres.value.value().copy()
                        for si in range(len(syms)):
                            ref sym = syms[si]
                            if (
                                sym.source_kind == SYMBOL_ORIGIN_SOURCE
                                and sym.item_index >= 0
                            ):
                                if sym.file_id == item_tree.file_id:
                                    can_cache = False
                                var tres = load_module_item_tree(
                                    rcp[], sym.file_id
                                )
                                if tres.is_known():
                                    var src_ver = rcp[].state.vfs.version(
                                        sym.file_id
                                    )
                                    var seen_fid = False
                                    for fi in range(len(entry.source_file_ids)):
                                        if (
                                            entry.source_file_ids[fi]
                                            == sym.file_id
                                        ):
                                            seen_fid = True
                                            break
                                    if not seen_fid:
                                        entry.source_file_ids.append(
                                            sym.file_id
                                        )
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
                                            var src_path_opt = rcp[].state.vfs.path_for_file_id(
                                                sym.file_id
                                            )
                                            if case .some(
                                                src_path
                                            ) = src_path_opt:
                                                m_uri = fs_path_to_uri(src_path)
                                                var tver: Optional[Int64] = None
                                                if (
                                                    sym.file_id
                                                    in open_doc_versions
                                                ):
                                                    try:
                                                        tver = Optional(
                                                            open_doc_versions[
                                                                sym.file_id
                                                            ]
                                                        )
                                                    except err:
                                                        _log_completion_warn(
                                                            (
                                                                "cache miss"
                                                                " open_doc_versions"
                                                            ),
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
                                            var cchars = _default_commit_chars(
                                                ckind
                                            ) if hooks.commit_chars_support else List[
                                                String
                                            ]()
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
                                                commit_characters=cchars,
                                                allow_fuzzy=hooks.fuzzy,
                                            )
                                else:
                                    can_cache = False
                            elif sym.source_kind == SYMBOL_ORIGIN_MODULE:
                                # P8: workspace/stdlib module & alias imports (`import mod_a; mod_a.`, `import mod_a as ma; ma.`).
                                var target_mod = (
                                    sym.target_module if sym.target_module.byte_length()
                                    > 0 else full_q
                                )
                                if target_mod.byte_length() > 0:
                                    if case .some(img) = base_image:
                                        cache.ensure_base_modules(img)
                                        if (
                                            target_mod
                                            in cache._module_ids_by_qname
                                            or target_mod
                                            in cache._child_modules
                                        ):
                                            _complete_module_members(
                                                target_mod,
                                                ctx.prefix,
                                                base_image,
                                                cache,
                                                out,
                                                seen,
                                                allow_fuzzy=hooks.fuzzy,
                                                commit_chars_support=hooks.commit_chars_support,
                                            )
                                    _collect_workspace_module_members(
                                        rcp[],
                                        target_mod,
                                        ctx.prefix,
                                        hooks.include_roots,
                                        base_image,
                                        cache,
                                        item_tree.file_id,
                                        open_doc_versions,
                                        entry,
                                        can_cache,
                                        out,
                                        seen,
                                        allow_fuzzy=hooks.fuzzy,
                                        commit_chars_support=hooks.commit_chars_support,
                                    )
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

    # Enrich local/base callable member items with snippets / commit chars / tags / label details.
    if (
        want_snip
        or hooks.commit_chars_support
        or hooks.tag_support
        or hooks.label_details_support
    ):
        for oi in range(len(out)):
            if (
                hooks.commit_chars_support
                and len(out[oi].commit_characters) == 0
            ):
                out[oi].commit_characters = _default_commit_chars(out[oi].kind)
            if (
                (want_snip or hooks.tag_support or hooks.label_details_support)
                and (
                    out[oi].kind == LspCompletionKind.method
                    or out[oi].kind == LspCompletionKind.function
                )
                and out[oi].data_json.byte_length() > 0
            ):
                var dres = try_from_json[_CompletionDataPayload](
                    out[oi].data_json, limits=LSP_JSON_LIMITS
                )
                if dres.is_ok():
                    var data = dres^.unsafe_take_value()
                    if data.src == "base":
                        if case .some(img) = base_image:
                            if case .some(bid) = data.id:
                                if _valid_u32_id(bid):
                                    var binfo = _base_decl_snippet_and_deprecated(
                                        img,
                                        UInt32(bid),
                                        out[oi].label,
                                        out[oi].kind,
                                        want_snip,
                                    )
                                    if (
                                        want_snip
                                        and out[oi].insert_text_format
                                        == LSP_INSERT_TEXT_PLAIN
                                        and binfo[0].byte_length() > 0
                                    ):
                                        out[oi].insert_text = binfo[0].copy()
                                        out[oi].insert_text_format = binfo[1]
                                    if binfo[2]:
                                        out[oi].deprecated = True
                    elif data.src == "cst":
                        var c_uri = data.uri.or_else(String(""))
                        if (
                            c_uri.byte_length() == 0 or c_uri == doc_uri
                        ) and src.byte_length() > 0:
                            if case .some(cidx) = data.item:
                                if (
                                    cidx >= 0
                                    and cidx < len(item_tree.items)
                                    and interner.resolve(
                                        item_tree.items[cidx].name
                                    )
                                    == out[oi].label
                                ):
                                    var cinfo = _cst_item_snippet_and_meta(
                                        src,
                                        tree,
                                        item_tree,
                                        interner,
                                        cidx,
                                        out[oi].label,
                                        want_snip,
                                        check_deprecated=hooks.tag_support,
                                        want_label_detail=hooks.label_details_support,
                                    )
                                    if (
                                        want_snip
                                        and out[oi].insert_text_format
                                        == LSP_INSERT_TEXT_PLAIN
                                        and cinfo[0].byte_length() > 0
                                    ):
                                        out[oi].insert_text = cinfo[0].copy()
                                        out[oi].insert_text_format = cinfo[1]
                                    if (
                                        hooks.label_details_support
                                        and cinfo[2].byte_length() > 0
                                        and out[oi].label_detail.byte_length()
                                        == 0
                                    ):
                                        out[oi].label_detail = cinfo[2].copy()
                                    if cinfo[3]:
                                        out[oi].deprecated = True
                else:
                    var derr = dres^.unsafe_take_error()
                    _ = String(derr)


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


def _has_open_paren_after_cursor(src: String, byte_off: Int) -> Bool:
    var bs = src.as_bytes()
    var n = len(bs)
    var p = byte_off if byte_off >= 0 else 0
    while p < n and (bs[p] == UInt8(ord(" ")) or bs[p] == UInt8(ord("\t"))):
        p += 1
    return p < n and bs[p] == UInt8(ord("("))


def _default_commit_chars(kind: LspCompletionKind) -> List[String]:
    var out = List[String]()
    if kind == LspCompletionKind.function or kind == LspCompletionKind.method:
        out.append(String("("))
        out.append(String("."))
    elif (
        kind == LspCompletionKind.struct_type
        or kind == LspCompletionKind.trait_type
        or kind == LspCompletionKind.enum_type
    ):
        out.append(String("."))
        out.append(String("("))
    elif (
        kind == LspCompletionKind.module
        or kind == LspCompletionKind.field
        or kind == LspCompletionKind.variable
        or kind == LspCompletionKind.parameter
    ):
        out.append(String("."))
    return out^


def _format_callable_snippet(name: String, arg_names: List[String]) -> String:
    var s = String(name, "(")
    for i in range(len(arg_names)):
        if i > 0:
            s.write(", ")
        var an = arg_names[i]
        if an.byte_length() == 0:
            an = String("arg", i + 1)
        s.write("${")
        s.write(i + 1)
        s.write(":")
        s.write(an)
        s.write("}")
    s.write(")$0")
    return s^


def _build_top_level_byte_offs(tree: GreenTree) -> Dict[UInt32, UInt32]:
    """Single-pass O(top-level statements) map from `GreenHandle.raw` to byte offset.
    """
    var offs = Dict[UInt32, UInt32]()
    if not tree.root.is_node():
        return offs^
    var nd = tree.arena[].node_data(tree.root)
    var cl = Int(nd.children_len)
    var off: UInt32 = 0
    for i in range(cl):
        var ch = tree.arena[].node_child_at(tree.root, i)
        if ch.is_node() and ch.raw not in offs:
            offs[ch.raw] = off
        off += tree.arena[].child_text_len(ch)
    return offs^


def _find_direct_child_byte_off(
    arena: GreenArena,
    parent: GreenHandle,
    target: GreenHandle,
    base_off: UInt32,
) -> Optional[UInt32]:
    if not parent.is_node():
        return None
    var nd = arena.node_data(parent)
    var cl = Int(nd.children_len)
    var off = base_off
    for i in range(cl):
        var ch = arena.node_child_at(parent, i)
        if ch == target:
            return Optional(off)
        off += arena.child_text_len(ch)
    return None


def _find_direct_child_kind_byte_off(
    arena: GreenArena, parent: GreenHandle, kind: SyntaxKind, base_off: UInt32
) -> Optional[Tuple[GreenHandle, UInt32]]:
    if not parent.is_node():
        return None
    var nd = arena.node_data(parent)
    var cl = Int(nd.children_len)
    var off = base_off
    for i in range(cl):
        var ch = arena.node_child_at(parent, i)
        if ch.is_node() and arena.child_kind(ch) == kind:
            return Optional((ch, off))
        off += arena.child_text_len(ch)
    return None


def _find_item_byte_off_opt(
    arena: GreenArena,
    root: GreenHandle,
    item_tree: ItemTree,
    item_idx: Int,
) -> Optional[UInt32]:
    if item_idx < 0 or item_idx >= len(item_tree.items):
        return None
    ref it = item_tree.items[item_idx]
    if it.parent_idx < 0:
        return _find_direct_child_byte_off(
            arena, root, it.node_handle, UInt32(0)
        )
    var parent_idx = Int(it.parent_idx)
    if parent_idx >= len(item_tree.items):
        return None
    var parent_off_opt = _find_item_byte_off_opt(
        arena, root, item_tree, parent_idx
    )
    if not parent_off_opt:
        return None
    var parent_handle = item_tree.items[parent_idx].node_handle
    var blk_opt = _find_direct_child_kind_byte_off(
        arena, parent_handle, SyntaxKind.BLOCK, parent_off_opt.value()
    )
    if not blk_opt:
        return None
    var blk = blk_opt.value()
    return _find_direct_child_byte_off(arena, blk[0], it.node_handle, blk[1])


def _find_item_byte_off_fast(
    arena: GreenArena,
    root: GreenHandle,
    item_tree: ItemTree,
    item_idx: Int,
) -> UInt32:
    """Locate an `ItemTree` item's byte offset without descending into function bodies.
    """
    if item_idx < 0 or item_idx >= len(item_tree.items):
        return UInt32(0)
    if case .some(off) = _find_item_byte_off_opt(
        arena, root, item_tree, item_idx
    ):
        return off
    ref it = item_tree.items[item_idx]
    return _find_node_byte_off(arena, root, it.node_handle, UInt32(0)).or_else(
        UInt32(0)
    )


def _cst_item_snippet_and_meta(
    src: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    item_idx: Int,
    name: String,
    want_snippet: Bool,
    check_deprecated: Bool = True,
    want_label_detail: Bool = True,
    precomputed_byte_off: Optional[UInt32] = None,
) -> Tuple[String, Int, String, Bool]:
    """Return `(insert_text, insert_text_format, label_detail, is_deprecated)` for a CST item.
    """
    if item_idx < 0 or item_idx >= len(item_tree.items):
        return (String(""), LSP_INSERT_TEXT_PLAIN, String(""), False)
    if not want_snippet and not want_label_detail and not check_deprecated:
        return (String(""), LSP_INSERT_TEXT_PLAIN, String(""), False)
    ref it = item_tree.items[item_idx]
    var is_dep = False
    if check_deprecated:
        var start_b: UInt32
        if case .some(poff) = precomputed_byte_off:
            start_b = poff
        else:
            start_b = _find_item_byte_off_fast(
                tree.arena[], tree.root, item_tree, item_idx
            )
        var cst_dec = extract_cst_decorator_meta(src, Int(start_b))
        is_dep = cst_dec.is_deprecated
    var ins = String("")
    var fmt = LSP_INSERT_TEXT_PLAIN
    var ldetail = String("")
    if it.kind == ItemKind.FUNC and (
        want_snippet or want_label_detail or (check_deprecated and not is_dep)
    ):
        var owner = String("")
        if it.parent_idx >= 0:
            owner = interner.resolve(item_tree.items[Int(it.parent_idx)].name)
        var sres = build_decl_signature_from_cst(
            tree.arena[],
            it,
            interner,
            DeclId(UInt32(item_idx)),
            owner,
            it.parent_idx >= 0,
        )
        if sres.is_known():
            ref sig = sres.value.value()
            if check_deprecated and sig.is_deprecated:
                is_dep = True
            if want_snippet or want_label_detail:
                var arg_names = List[String]()
                var detail_buf = String("(")
                for ai in range(len(sig.args)):
                    ref a = sig.args[ai]
                    if (
                        a.is_synthetic
                        or a.passing_kind == PassingKind.IMPLICIT
                        or a.is_self
                        or (ai == 0 and a.name == "self" and it.parent_idx >= 0)
                    ):
                        continue
                    if want_label_detail:
                        if len(arg_names) > 0:
                            detail_buf.write(", ")
                        detail_buf.write(a.name)
                        if a.type_name.byte_length() > 0:
                            detail_buf.write(": ")
                            detail_buf.write(a.type_name)
                    arg_names.append(a.name.copy())
                if want_label_detail:
                    detail_buf.write(")")
                    if sig.return_type.byte_length() > 0:
                        detail_buf.write(" -> ")
                        detail_buf.write(sig.return_type)
                    ldetail = detail_buf^
                if want_snippet:
                    ins = _format_callable_snippet(name, arg_names)
                    fmt = LSP_INSERT_TEXT_SNIPPET
        elif want_snippet:
            ins = String(name, "($1)$0")
            fmt = LSP_INSERT_TEXT_SNIPPET
    return (ins^, fmt, ldetail^, is_dep)


def _base_decl_snippet_and_deprecated(
    img: FrozenBaseImage,
    decl_idx: UInt32,
    name: String,
    kind: LspCompletionKind,
    want_snippet: Bool,
) -> Tuple[String, Int, Bool]:
    var is_dep = False
    if case .some(dm) = img.decl_meta(decl_idx):
        if dm.deprecated_sym != INVALID_RAW_ID:
            is_dep = True
    var ins = String("")
    var fmt = LSP_INSERT_TEXT_PLAIN
    if want_snippet and (
        kind == LspCompletionKind.function or kind == LspCompletionKind.method
    ):
        var args = img.decl_args(decl_idx)
        var arg_names = List[String]()
        for ai in range(len(args)):
            if (args[ai].flags & ARG_SPEC_SELF) != 0 or (
                args[ai].flags & ARG_SPEC_IMPLICIT
            ) != 0:
                continue
            arg_names.append(String(img.get_str(args[ai].name_sym)))
        ins = _format_callable_snippet(name, arg_names)
        fmt = LSP_INSERT_TEXT_SNIPPET
    return (ins^, fmt, is_dep)


def _is_word_keyword_before_expr(w: String) -> Bool:
    return (
        w == "return"
        or w == "if"
        or w == "elif"
        or w == "while"
        or w == "for"
        or w == "match"
        or w == "case"
        or w == "not"
        or w == "and"
        or w == "or"
        or w == "in"
        or w == "is"
        or w == "assert"
        or w == "raise"
        or w == "yield"
        or w == "var"
        or w == "comptime"
        or w == "alias"
        or w == "from"
        or w == "import"
    )


def _find_postfix_receiver_range(src: String, dot_idx: Int) -> Tuple[Int, Int]:
    """Return `(expr_start, expr_end)` immediately preceding `dot_idx` for postfix completions.
    """
    var bs = src.as_bytes()
    var n = len(bs)
    if dot_idx <= 0 or dot_idx >= n:
        return (-1, -1)
    var ls = dot_idx
    while ls > 0 and bs[ls - 1] != UInt8(ord("\n")):
        ls -= 1
    var end = dot_idx
    while end > ls and (
        bs[end - 1] == UInt8(ord(" ")) or bs[end - 1] == UInt8(ord("\t"))
    ):
        end -= 1
    if end <= ls:
        return (-1, -1)
    var p = end
    while p > ls:
        var ch = bs[p - 1]
        if ch == UInt8(ord(")")):
            _scan_back_matching_delim(
                bs, ls, p, UInt8(ord(")")), UInt8(ord("("))
            )
            continue
        if ch == UInt8(ord("]")):
            _scan_back_matching_delim(
                bs, ls, p, UInt8(ord("]")), UInt8(ord("["))
            )
            continue
        var seg_e = p
        while p > ls and _is_ident_char(bs[p - 1]):
            p -= 1
        if p == seg_e:
            break
        var word = String(src[byte=p:seg_e])
        if _is_word_keyword_before_expr(word):
            p = seg_e
            break
        if p > ls and bs[p - 1] == UInt8(ord(".")):
            p -= 1
            continue
        break
    while p < end and (bs[p] == UInt8(ord(" ")) or bs[p] == UInt8(ord("\t"))):
        p += 1
    if p >= end:
        return (-1, -1)
    return (p, end)


def _add_postfix_completions(
    src: String,
    line_index: FileLineIndex,
    ctx: CompletionCursorContext,
    hooks: CompletionHooks,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
):
    """Emit `.var`, `.print`, `.return`, `.not`, `.if`, `.len` postfix templates.
    """
    if not hooks.postfix or ctx.dot_byte_off <= 0:
        return
    var rng = _find_postfix_receiver_range(src, ctx.dot_byte_off)
    if rng[0] < 0 or rng[1] <= rng[0]:
        return
    var expr = _trim_ws(String(src[byte = rng[0] : rng[1]]))
    if expr.byte_length() == 0:
        return
    var del_range = line_index.utf16_range(
        src, UInt32(rng[0]), UInt32(ctx.dot_byte_off + 1)
    )
    var del_edits = List[LspTextEdit]()
    del_edits.append(LspTextEdit(del_range, String("")))

    var names: List[StaticString] = [
        "var",
        "print",
        "return",
        "not",
        "if",
        "len",
    ]
    for i in range(len(names)):
        var nm = String(names[i])
        var m = _match_fuzzy_tier(nm, ctx.prefix, False)
        if not m[0]:
            continue
        var ins: String
        var fmt = LSP_INSERT_TEXT_PLAIN
        var ldet: String
        if nm == "var":
            if hooks.snippet_support:
                ins = String("var ${1:x} = ", expr)
                fmt = LSP_INSERT_TEXT_SNIPPET
            else:
                ins = String("var x = ", expr)
            ldet = String("var x = ", expr)
        elif nm == "print":
            ins = String("print(", expr, ")")
            ldet = ins.copy()
        elif nm == "return":
            ins = String("return ", expr)
            ldet = ins.copy()
        elif nm == "not":
            ins = String("not ", expr)
            ldet = ins.copy()
        elif nm == "if":
            if hooks.snippet_support:
                ins = String("if ", expr, ":\n    ${0:pass}")
                fmt = LSP_INSERT_TEXT_SNIPPET
            else:
                ins = String("if ", expr, ":")
            ldet = String("if ", expr, ":")
        else:
            ins = String("len(", expr, ")")
            ldet = ins.copy()
        var dedup_lbl = nm.copy()
        if dedup_lbl in seen:
            continue
        seen.add(dedup_lbl.copy())
        var eff_prio: UInt8 = UInt8(
            6
        ) if ctx.prefix.byte_length() > 0 else UInt8(18)
        eff_prio = eff_prio + m[1] if eff_prio + m[1] < UInt8(250) else UInt8(
            250
        )
        out.append(
            LspCompletionItem(
                label=nm.copy(),
                kind=LspCompletionKind.keyword,
                detail=String("postfix"),
                insert_text=ins,
                docstring=None,
                sort_priority=eff_prio,
                filter_text=nm.copy(),
                data_json=String(""),
                insert_text_format=fmt,
                label_detail=ldet if hooks.label_details_support else String(
                    ""
                ),
                label_description=String(
                    "postfix"
                ) if hooks.label_details_support else String(""),
                additional_text_edits=del_edits,
            )
        )


def _skip_leading_module_preamble(src: String) -> Tuple[Int, UInt32]:
    """Return `(byte_off, line_no)` right after any leading shebang/comments/module docstring.
    """
    var bs = src.as_bytes()
    var n = len(bs)
    var p = 0
    var line_no: UInt32 = 0
    var in_triple: UInt8 = 0
    var saw_doc = False
    while p < n:
        var nl = p
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        var trimmed = _trim_ws(String(src[byte=p:nl]))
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
            var tail = String(trimmed[byte=3:])
            if qpat in tail:
                saw_doc = True
            else:
                in_triple = qch
            p = nl + 1 if nl < n else n
            line_no += UInt32(1)
            continue
        break
    return (p, line_no)


def _strip_import_line_comment(line: String) -> String:
    var lb = line.as_bytes()
    var n = len(lb)
    var q: UInt8 = 0
    var code_end = n
    var i = 0
    while i < n:
        var b = lb[i]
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
    while code_end > 0 and (
        lb[code_end - 1] == UInt8(ord(" "))
        or lb[code_end - 1] == UInt8(ord("\t"))
        or lb[code_end - 1] == UInt8(ord("\r"))
    ):
        code_end -= 1
    return String(line[byte=0:code_end])


def _update_in_triple_line(line: String, cur_triple: UInt8) -> UInt8:
    var lb = line.as_bytes()
    var n = len(lb)
    var tq = cur_triple
    var sq: UInt8 = 0
    var i = 0
    while i < n:
        var b = lb[i]
        if tq != 0:
            if b == UInt8(ord("\\")) and i + 1 < n:
                i += 2
                continue
            if b == tq and i + 2 < n and lb[i + 1] == tq and lb[i + 2] == tq:
                tq = 0
                i += 3
                continue
            i += 1
            continue
        if sq != 0:
            if b == UInt8(ord("\\")) and i + 1 < n:
                i += 2
                continue
            if b == sq:
                sq = 0
            i += 1
            continue
        if b == UInt8(ord("#")):
            break
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            if i + 2 < n and lb[i + 1] == b and lb[i + 2] == b:
                tq = b
                i += 3
                continue
            sq = b
        i += 1
    return tq


def _import_list_contains_symbol(rhs: String, sym_name: String) -> Bool:
    var cleaned = rhs.copy()
    if case .some(lp) = cleaned.find("("):
        var after_lp = String(cleaned[byte = lp + 1 :])
        cleaned = after_lp^
    if case .some(rp) = cleaned.find(")"):
        var before_rp = String(cleaned[byte=0:rp])
        cleaned = before_rp^
    var parts = cleaned.split(",")
    for pi in range(len(parts)):
        var pitem = _trim_ws(String(parts[pi]))
        if pitem.byte_length() == 0:
            continue
        var bound_tok = pitem
        var pbs = pitem.as_bytes()
        var plen = len(pbs)
        var i = 1
        while i + 2 < plen:
            var prev_b = pbs[i - 1]
            var next_b = pbs[i + 2]
            if (
                pbs[i] == UInt8(ord("a"))
                and pbs[i + 1] == UInt8(ord("s"))
                and (
                    prev_b == UInt8(ord(" "))
                    or prev_b == UInt8(ord("\t"))
                    or prev_b == UInt8(ord("\r"))
                    or prev_b == UInt8(ord("\n"))
                )
                and (
                    next_b == UInt8(ord(" "))
                    or next_b == UInt8(ord("\t"))
                    or next_b == UInt8(ord("\r"))
                    or next_b == UInt8(ord("\n"))
                )
            ):
                bound_tok = _trim_ws(String(pitem[byte = i + 2 :]))
                break
            i += 1
        if bound_tok == sym_name:
            return True
    return False


def build_auto_import_edit(
    src: String, line_index: FileLineIndex, mod_name: String, sym_name: String
) -> LspTextEdit:
    """Build a minimal `LspTextEdit` importing `sym_name` from `mod_name`, merging into an existing single-line or multiline `from <mod_name> import ...` when possible.
    """
    var bs = src.as_bytes()
    var n = len(bs)
    var target_prefix = String("from ", mod_name, " import ")
    var last_imp_end_line: UInt32 = 0
    var last_imp_end_b = 0
    var saw_imp = False
    var in_triple: UInt8 = 0
    var p = 0
    var line_no: UInt32 = 0
    while p < n:
        var nl = p
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        var line = String(src[byte=p:nl])
        if in_triple != 0:
            in_triple = _update_in_triple_line(line, in_triple)
            p = nl + 1 if nl < n else n
            line_no += UInt32(1)
            continue
        var starts_col0 = p < n and (
            bs[p] != UInt8(ord(" ")) and bs[p] != UInt8(ord("\t"))
        )
        if starts_col0 and (
            line.startswith("import ") or line.startswith("from ")
        ):
            var code_line = _strip_import_line_comment(line)
            var stmt_end_line = line_no
            var stmt_end_b = nl
            if code_line.startswith(target_prefix) and "(" in code_line:
                var acc = String(
                    code_line[byte = target_prefix.byte_length() :]
                )
                var found_close = False
                var close_line_start = p
                var close_rp_b = -1
                var entry_indent = String("    ")
                var saw_entry = False
                var last_entry_has_comma = False
                var last_entry_code_end_b = -1
                var same_line_close = ")" in code_line
                if same_line_close:
                    found_close = True
                    if case .some(lp0) = acc.find("("):
                        if case .some(rp0) = acc.find(")"):
                            var inside0 = _trim_ws(
                                String(acc[byte = lp0 + 1 : rp0])
                            )
                            if inside0.byte_length() > 0:
                                saw_entry = True
                                last_entry_has_comma = inside0.endswith(",")
                            close_rp_b = p + target_prefix.byte_length() + rp0
                else:
                    if case .some(lp0) = acc.find("("):
                        var after_lp = _trim_ws(String(acc[byte = lp0 + 1 :]))
                        if after_lp.byte_length() > 0:
                            saw_entry = True
                            last_entry_has_comma = after_lp.endswith(",")
                            last_entry_code_end_b = p + code_line.byte_length()
                    var scan = nl + 1
                    var sl = line_no + UInt32(1)
                    var last_snl = nl
                    var last_sl = line_no
                    while scan < n:
                        var snl = scan
                        while snl < n and bs[snl] != UInt8(ord("\n")):
                            snl += 1
                        var sline_nc = _strip_import_line_comment(
                            String(src[byte=scan:snl])
                        )
                        acc.write(" ")
                        acc.write(sline_nc)
                        stmt_end_line = sl
                        stmt_end_b = snl
                        last_snl = snl
                        last_sl = sl
                        if case .some(rp) = sline_nc.find(")"):
                            found_close = True
                            close_line_start = scan
                            close_rp_b = scan + rp
                            var before_rp = _trim_ws(
                                String(sline_nc[byte=0:rp])
                            )
                            if before_rp.byte_length() > 0:
                                same_line_close = True
                                saw_entry = True
                                last_entry_has_comma = before_rp.endswith(",")
                            nl = snl
                            line_no = sl
                            break
                        var trimmed_nc = _trim_ws(sline_nc)
                        if trimmed_nc.byte_length() > 0:
                            var s_bs = sline_nc.as_bytes()
                            var ws_i = 0
                            while ws_i < len(s_bs) and (
                                s_bs[ws_i] == UInt8(ord(" "))
                                or s_bs[ws_i] == UInt8(ord("\t"))
                            ):
                                ws_i += 1
                            if not saw_entry and ws_i > 0:
                                entry_indent = String(sline_nc[byte=0:ws_i])
                            saw_entry = True
                            last_entry_has_comma = trimmed_nc.endswith(",")
                            var r_end = len(s_bs)
                            while r_end > ws_i and (
                                s_bs[r_end - 1] == UInt8(ord(" "))
                                or s_bs[r_end - 1] == UInt8(ord("\t"))
                                or s_bs[r_end - 1] == UInt8(ord("\r"))
                            ):
                                r_end -= 1
                            last_entry_code_end_b = scan + r_end
                        scan = snl + 1
                        sl += UInt32(1)
                    if not found_close:
                        nl = last_snl
                        line_no = last_sl
                if _import_list_contains_symbol(acc, sym_name):
                    var noop_pos = line_index.utf16_pos(src, UInt32(stmt_end_b))
                    return LspTextEdit(LspRange(noop_pos, noop_pos), String(""))
                if found_close:
                    if same_line_close and close_rp_b >= 0:
                        var ins_pos = line_index.utf16_pos(
                            src, UInt32(close_rp_b)
                        )
                        var ins_txt = (
                            String(
                                " ", sym_name
                            ) if last_entry_has_comma else String(
                                ", ", sym_name
                            )
                        ) if saw_entry else sym_name.copy()
                        if (
                            saw_entry
                            and last_entry_has_comma
                            and close_rp_b > 0
                            and bs[close_rp_b - 1] == UInt8(ord(" "))
                        ):
                            ins_txt = sym_name.copy()
                        return LspTextEdit(LspRange(ins_pos, ins_pos), ins_txt^)
                    if not saw_entry or last_entry_has_comma:
                        var ins_pos = line_index.utf16_pos(
                            src, UInt32(close_line_start)
                        )
                        var ins_txt = String(
                            entry_indent, sym_name, ",\n"
                        ) if last_entry_has_comma else String(
                            entry_indent, sym_name, "\n"
                        )
                        return LspTextEdit(LspRange(ins_pos, ins_pos), ins_txt^)
                    if last_entry_code_end_b >= 0:
                        var rep_s = line_index.utf16_pos(
                            src, UInt32(last_entry_code_end_b)
                        )
                        var rep_e = line_index.utf16_pos(
                            src, UInt32(close_line_start)
                        )
                        var between = String(
                            src[byte=last_entry_code_end_b:close_line_start]
                        )
                        var ins_txt = String(
                            ",", between, entry_indent, sym_name, "\n"
                        )
                        return LspTextEdit(LspRange(rep_s, rep_e), ins_txt^)
            elif "(" in code_line and not (")" in code_line):
                var scan = nl + 1
                var sl = line_no + UInt32(1)
                while scan < n:
                    var snl = scan
                    while snl < n and bs[snl] != UInt8(ord("\n")):
                        snl += 1
                    var sline_nc = _strip_import_line_comment(
                        String(src[byte=scan:snl])
                    )
                    stmt_end_line = sl
                    stmt_end_b = snl
                    if ")" in sline_nc:
                        nl = snl
                        line_no = sl
                        break
                    scan = snl + 1
                    sl += UInt32(1)
            elif code_line.startswith(target_prefix):
                var code_end = p + code_line.byte_length()
                var rhs = _trim_ws(
                    String(code_line[byte = target_prefix.byte_length() :])
                )
                if (
                    rhs.byte_length() > 0
                    and rhs != "*"
                    and not rhs.startswith("(")
                    and not rhs.endswith("\\")
                ):
                    if _import_list_contains_symbol(rhs, sym_name):
                        var noop_pos = line_index.utf16_pos(
                            src, UInt32(code_end)
                        )
                        return LspTextEdit(
                            LspRange(noop_pos, noop_pos), String("")
                        )
                    var ins_pos = line_index.utf16_pos(src, UInt32(code_end))
                    var ins_txt = String(" ", sym_name) if rhs.endswith(
                        ","
                    ) else String(", ", sym_name)
                    return LspTextEdit(LspRange(ins_pos, ins_pos), ins_txt^)
            saw_imp = True
            last_imp_end_line = stmt_end_line + UInt32(1)
            last_imp_end_b = stmt_end_b
        else:
            in_triple = _update_in_triple_line(line, in_triple)
        p = nl + 1 if nl < n else n
        line_no += UInt32(1)

    var new_line = String("from ", mod_name, " import ", sym_name, "\n")
    if saw_imp:
        if last_imp_end_b == n and n > 0 and bs[n - 1] != UInt8(ord("\n")):
            var ins_pos = line_index.utf16_pos(src, UInt32(n))
            return LspTextEdit(
                LspRange(ins_pos, ins_pos),
                String("\nfrom ", mod_name, " import ", sym_name, "\n"),
            )
        var ins_pos = LspPosition(last_imp_end_line, UInt32(0))
        return LspTextEdit(LspRange(ins_pos, ins_pos), new_line^)
    var preamble = _skip_leading_module_preamble(src)
    var ins_pos = LspPosition(preamble[1], UInt32(0))
    return LspTextEdit(LspRange(ins_pos, ins_pos), new_line^)


def _collect_imported_names_in_src(src: String) -> Set[String]:
    var imported = Set[String]()
    var bs = src.as_bytes()
    var n = len(bs)
    var p = 0
    while p < n:
        var nl = p
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        if p < n and bs[p] != UInt8(ord(" ")) and bs[p] != UInt8(ord("\t")):
            var line = String(src[byte=p:nl])
            if line.startswith("from "):
                var imp_idx = line.find(" import ")
                if imp_idx:
                    var body = String(line[byte = imp_idx.value() + 8 :])
                    if case .some(hash_idx) = body.find("#"):
                        var body_nc = String(body[byte=0:hash_idx])
                        body = body_nc^
                    if "(" in body and not (")" in body):
                        var scan = nl + 1
                        while scan < n:
                            var snl = scan
                            while snl < n and bs[snl] != UInt8(ord("\n")):
                                snl += 1
                            var sline = String(src[byte=scan:snl])
                            if case .some(hi) = sline.find("#"):
                                var sline_nc = String(sline[byte=0:hi])
                                sline = sline_nc^
                            body.write(" ")
                            body.write(sline)
                            if ")" in sline:
                                nl = snl
                                break
                            scan = snl + 1
                    body = body.replace("(", " ").replace(")", " ")
                    var parts = body.split(",")
                    for pi in range(len(parts)):
                        var item = _trim_ws(String(parts[pi]))
                        if item.byte_length() == 0 or item == "*":
                            continue
                        if case .some(as_idx) = item.find(" as "):
                            imported.add(
                                _trim_ws(String(item[byte = as_idx + 4 :]))
                            )
                        else:
                            imported.add(item^)
            elif line.startswith("import "):
                var body = String(line[byte=7:])
                if case .some(hash_idx) = body.find("#"):
                    var body_nc = String(body[byte=0:hash_idx])
                    body = body_nc^
                var parts = body.split(",")
                for pi in range(len(parts)):
                    var item = _trim_ws(String(parts[pi]))
                    if case .some(as_idx) = item.find(" as "):
                        imported.add(
                            _trim_ws(String(item[byte = as_idx + 4 :]))
                        )
                    else:
                        if case .some(dot_idx) = item.find("."):
                            imported.add(_trim_ws(String(item[byte=0:dot_idx])))
                        elif item.byte_length() > 0:
                            imported.add(item^)
        p = nl + 1 if nl < n else n
    return imported^


struct _FromImportSlot(Copyable, Movable):
    var acc: String
    var found_close: Bool
    var same_line_close: Bool
    var saw_entry: Bool
    var last_entry_has_comma: Bool
    var close_rp_b: Int
    var close_line_start: Int
    var last_entry_code_end_b: Int
    var entry_indent: String
    var is_multiline: Bool
    var code_end_b: Int
    var rhs: String
    var stmt_end_b: Int

    def __init__(out self):
        self.acc = String("")
        self.found_close = False
        self.same_line_close = False
        self.saw_entry = False
        self.last_entry_has_comma = False
        self.close_rp_b = -1
        self.close_line_start = 0
        self.last_entry_code_end_b = -1
        self.entry_indent = String("    ")
        self.is_multiline = False
        self.code_end_b = 0
        self.rhs = String("")
        self.stmt_end_b = 0

    def __init__(out self, *, copy: Self):
        self.acc = copy.acc.copy()
        self.found_close = copy.found_close
        self.same_line_close = copy.same_line_close
        self.saw_entry = copy.saw_entry
        self.last_entry_has_comma = copy.last_entry_has_comma
        self.close_rp_b = copy.close_rp_b
        self.close_line_start = copy.close_line_start
        self.last_entry_code_end_b = copy.last_entry_code_end_b
        self.entry_indent = copy.entry_indent.copy()
        self.is_multiline = copy.is_multiline
        self.code_end_b = copy.code_end_b
        self.rhs = copy.rhs.copy()
        self.stmt_end_b = copy.stmt_end_b


struct _AutoImportPlan(Copyable, Movable):
    var imported_names: Set[String]
    var from_slots: Dict[String, _FromImportSlot]
    var saw_imp: Bool
    var last_imp_end_line: UInt32
    var last_imp_end_b: Int
    var preamble_line: UInt32

    def __init__(out self):
        self.imported_names = Set[String]()
        self.from_slots = Dict[String, _FromImportSlot]()
        self.saw_imp = False
        self.last_imp_end_line = UInt32(0)
        self.last_imp_end_b = 0
        self.preamble_line = UInt32(0)

    def __init__(out self, *, copy: Self):
        self.imported_names = copy.imported_names.copy()
        self.from_slots = copy.from_slots.copy()
        self.saw_imp = copy.saw_imp
        self.last_imp_end_line = copy.last_imp_end_line
        self.last_imp_end_b = copy.last_imp_end_b
        self.preamble_line = copy.preamble_line


def _build_auto_import_plan(
    src: String,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
) -> _AutoImportPlan:
    var plan = _AutoImportPlan()
    var bs = src.as_bytes()
    var n = len(bs)
    var has_ml = Bool(ml_spans_opt)
    var ml_arc = ml_spans_opt.value() if ml_spans_opt else FrozenArc[
        MlSpansIndex
    ](MlSpansIndex())
    ref ml_spans = ml_arc.get().spans
    var ml_i = 0
    var n_ml = len(ml_spans)
    var triple_q: UInt8 = 0
    var triple_raw = False
    var is_single_cont = False
    var p = 0
    var line_no: UInt32 = 0
    while p < n:
        var nl = p
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        if has_ml:
            while ml_i < n_ml and ml_spans[ml_i][1] <= p:
                ml_i += 1
            if ml_i < n_ml and ml_spans[ml_i][0] <= p:
                p = nl + 1 if nl < n else n
                line_no += UInt32(1)
                continue
        elif triple_q != 0:
            _advance_line_triple_state(
                bs, p, nl, triple_q, triple_raw, is_single_cont
            )
            p = nl + 1 if nl < n else n
            line_no += UInt32(1)
            continue
        var b0 = bs[p] if p < nl else UInt8(0)
        var is_from = b0 == UInt8(ord("f")) and _cm_bytes_startswith(
            bs, p, nl, "from "
        )
        var is_imp = b0 == UInt8(ord("i")) and _cm_bytes_startswith(
            bs, p, nl, "import "
        )
        if is_from or is_imp:
            var line = String(src[byte=p:nl])
            var code_line = _strip_import_line_comment(line)
            var stmt_end_line = line_no
            var stmt_end_b = nl
            if is_from:
                if case .some(imp_idx) = code_line.find(" import "):
                    var mod_nm = _trim_ws(String(code_line[byte=5:imp_idx]))
                    var rhs_raw = String(code_line[byte = imp_idx + 8 :])
                    var body = rhs_raw.copy()
                    var slot = _FromImportSlot()
                    slot.code_end_b = p + code_line.byte_length()
                    if "(" in code_line:
                        slot.is_multiline = True
                        slot.acc = rhs_raw.copy()
                        slot.close_line_start = p
                        var same_line_close = ")" in code_line
                        if same_line_close:
                            slot.found_close = True
                            slot.same_line_close = True
                            if case .some(lp0) = slot.acc.find("("):
                                if case .some(rp0) = slot.acc.find(")"):
                                    var inside0 = _trim_ws(
                                        String(slot.acc[byte = lp0 + 1 : rp0])
                                    )
                                    if inside0.byte_length() > 0:
                                        slot.saw_entry = True
                                        slot.last_entry_has_comma = (
                                            inside0.endswith(",")
                                        )
                                    slot.close_rp_b = p + imp_idx + 8 + rp0
                        else:
                            if case .some(lp0) = slot.acc.find("("):
                                var after_lp = _trim_ws(
                                    String(slot.acc[byte = lp0 + 1 :])
                                )
                                if after_lp.byte_length() > 0:
                                    slot.saw_entry = True
                                    slot.last_entry_has_comma = (
                                        after_lp.endswith(",")
                                    )
                                    slot.last_entry_code_end_b = (
                                        p + code_line.byte_length()
                                    )
                            var scan = nl + 1
                            var sl = line_no + UInt32(1)
                            var last_snl = nl
                            var last_sl = line_no
                            while scan < n:
                                var snl = scan
                                while snl < n and bs[snl] != UInt8(ord("\n")):
                                    snl += 1
                                var sline_nc = _strip_import_line_comment(
                                    String(src[byte=scan:snl])
                                )
                                slot.acc.write(" ")
                                slot.acc.write(sline_nc)
                                body.write(" ")
                                body.write(sline_nc)
                                stmt_end_line = sl
                                stmt_end_b = snl
                                last_snl = snl
                                last_sl = sl
                                if case .some(rp) = sline_nc.find(")"):
                                    slot.found_close = True
                                    slot.close_line_start = scan
                                    slot.close_rp_b = scan + rp
                                    var before_rp = _trim_ws(
                                        String(sline_nc[byte=0:rp])
                                    )
                                    if before_rp.byte_length() > 0:
                                        slot.same_line_close = True
                                        slot.saw_entry = True
                                        slot.last_entry_has_comma = (
                                            before_rp.endswith(",")
                                        )
                                    nl = snl
                                    line_no = sl
                                    break
                                var trimmed_nc = _trim_ws(sline_nc)
                                if trimmed_nc.byte_length() > 0:
                                    var s_bs = sline_nc.as_bytes()
                                    var ws_i = 0
                                    while ws_i < len(s_bs) and (
                                        s_bs[ws_i] == UInt8(ord(" "))
                                        or s_bs[ws_i] == UInt8(ord("\t"))
                                    ):
                                        ws_i += 1
                                    if not slot.saw_entry and ws_i > 0:
                                        slot.entry_indent = String(
                                            sline_nc[byte=0:ws_i]
                                        )
                                    slot.saw_entry = True
                                    slot.last_entry_has_comma = (
                                        trimmed_nc.endswith(",")
                                    )
                                    var r_end = len(s_bs)
                                    while r_end > ws_i and (
                                        s_bs[r_end - 1] == UInt8(ord(" "))
                                        or s_bs[r_end - 1] == UInt8(ord("\t"))
                                        or s_bs[r_end - 1] == UInt8(ord("\r"))
                                    ):
                                        r_end -= 1
                                    slot.last_entry_code_end_b = scan + r_end
                                scan = snl + 1
                                sl += UInt32(1)
                            if not slot.found_close:
                                nl = last_snl
                                line_no = last_sl
                        slot.stmt_end_b = stmt_end_b
                        if (
                            mod_nm.byte_length() > 0
                            and mod_nm not in plan.from_slots
                        ):
                            plan.from_slots[mod_nm.copy()] = slot^
                    else:
                        slot.rhs = _trim_ws(rhs_raw)
                        slot.stmt_end_b = stmt_end_b
                        if (
                            mod_nm.byte_length() > 0
                            and mod_nm not in plan.from_slots
                        ):
                            plan.from_slots[mod_nm.copy()] = slot^
                    var cleaned = body.replace("(", " ").replace(")", " ")
                    var parts = cleaned.split(",")
                    for pi in range(len(parts)):
                        var item = _trim_ws(String(parts[pi]))
                        if item.byte_length() == 0 or item == "*":
                            continue
                        if case .some(as_idx) = item.find(" as "):
                            plan.imported_names.add(
                                _trim_ws(String(item[byte = as_idx + 4 :]))
                            )
                        else:
                            plan.imported_names.add(item^)
            else:
                if "(" in code_line and not (")" in code_line):
                    var scan = nl + 1
                    var sl = line_no + UInt32(1)
                    while scan < n:
                        var snl = scan
                        while snl < n and bs[snl] != UInt8(ord("\n")):
                            snl += 1
                        var sline_nc = _strip_import_line_comment(
                            String(src[byte=scan:snl])
                        )
                        stmt_end_line = sl
                        stmt_end_b = snl
                        if ")" in sline_nc:
                            nl = snl
                            line_no = sl
                            break
                        scan = snl + 1
                        sl += UInt32(1)
                var body = String(code_line[byte=7:])
                var parts = body.split(",")
                for pi in range(len(parts)):
                    var item = _trim_ws(String(parts[pi]))
                    if case .some(as_idx) = item.find(" as "):
                        plan.imported_names.add(
                            _trim_ws(String(item[byte = as_idx + 4 :]))
                        )
                    else:
                        if case .some(dot_idx) = item.find("."):
                            plan.imported_names.add(
                                _trim_ws(String(item[byte=0:dot_idx]))
                            )
                        elif item.byte_length() > 0:
                            plan.imported_names.add(item^)
            plan.saw_imp = True
            plan.last_imp_end_line = stmt_end_line + UInt32(1)
            plan.last_imp_end_b = stmt_end_b
        elif not has_ml:
            _advance_line_triple_state(
                bs, p, nl, triple_q, triple_raw, is_single_cont
            )
        p = nl + 1 if nl < n else n
        line_no += UInt32(1)
    if not plan.saw_imp:
        plan.preamble_line = _skip_leading_module_preamble(src)[1]
    return plan^


def _build_auto_import_edit_from_plan(
    src: String,
    line_index: FileLineIndex,
    plan: _AutoImportPlan,
    mod_name: String,
    sym_name: String,
) -> LspTextEdit:
    var bs = src.as_bytes()
    var n = len(bs)
    if case .some(ref slot) = plan.from_slots.find(mod_name):
        if slot.is_multiline:
            if _import_list_contains_symbol(slot.acc, sym_name):
                var noop_pos = line_index.utf16_pos(
                    src, UInt32(slot.stmt_end_b)
                )
                return LspTextEdit(LspRange(noop_pos, noop_pos), String(""))
            if slot.found_close:
                if slot.same_line_close and slot.close_rp_b >= 0:
                    var ins_pos = line_index.utf16_pos(
                        src, UInt32(slot.close_rp_b)
                    )
                    var ins_txt = (
                        String(
                            " ", sym_name
                        ) if slot.last_entry_has_comma else String(
                            ", ", sym_name
                        )
                    ) if slot.saw_entry else sym_name.copy()
                    if (
                        slot.saw_entry
                        and slot.last_entry_has_comma
                        and slot.close_rp_b > 0
                        and bs[slot.close_rp_b - 1] == UInt8(ord(" "))
                    ):
                        ins_txt = sym_name.copy()
                    return LspTextEdit(LspRange(ins_pos, ins_pos), ins_txt^)
                if not slot.saw_entry or slot.last_entry_has_comma:
                    var ins_pos = line_index.utf16_pos(
                        src, UInt32(slot.close_line_start)
                    )
                    var ins_txt = String(
                        slot.entry_indent, sym_name, ",\n"
                    ) if slot.last_entry_has_comma else String(
                        slot.entry_indent, sym_name, "\n"
                    )
                    return LspTextEdit(LspRange(ins_pos, ins_pos), ins_txt^)
                if slot.last_entry_code_end_b >= 0:
                    var rep_s = line_index.utf16_pos(
                        src, UInt32(slot.last_entry_code_end_b)
                    )
                    var rep_e = line_index.utf16_pos(
                        src, UInt32(slot.close_line_start)
                    )
                    var between = String(
                        src[
                            byte = slot.last_entry_code_end_b : slot.close_line_start
                        ]
                    )
                    var ins_txt = String(
                        ",", between, slot.entry_indent, sym_name, "\n"
                    )
                    return LspTextEdit(LspRange(rep_s, rep_e), ins_txt^)
        elif (
            slot.rhs.byte_length() > 0
            and slot.rhs != "*"
            and not slot.rhs.startswith("(")
            and not slot.rhs.endswith("\\")
        ):
            if _import_list_contains_symbol(slot.rhs, sym_name):
                var noop_pos = line_index.utf16_pos(
                    src, UInt32(slot.code_end_b)
                )
                return LspTextEdit(LspRange(noop_pos, noop_pos), String(""))
            var ins_pos = line_index.utf16_pos(src, UInt32(slot.code_end_b))
            var ins_txt = String(" ", sym_name) if slot.rhs.endswith(
                ","
            ) else String(", ", sym_name)
            return LspTextEdit(LspRange(ins_pos, ins_pos), ins_txt^)

    var new_line = String("from ", mod_name, " import ", sym_name, "\n")
    if plan.saw_imp:
        if plan.last_imp_end_b == n and n > 0 and bs[n - 1] != UInt8(ord("\n")):
            var ins_pos = line_index.utf16_pos(src, UInt32(n))
            return LspTextEdit(
                LspRange(ins_pos, ins_pos),
                String("\nfrom ", mod_name, " import ", sym_name, "\n"),
            )
        var ins_pos = LspPosition(plan.last_imp_end_line, UInt32(0))
        return LspTextEdit(LspRange(ins_pos, ins_pos), new_line^)
    var ins_pos = LspPosition(plan.preamble_line, UInt32(0))
    return LspTextEdit(LspRange(ins_pos, ins_pos), new_line^)


def _add_auto_import_completions(
    src: String,
    line_index: FileLineIndex,
    prefix: String,
    module_name: String,
    base_image: Optional[FrozenBaseImage],
    mut cache: CompletionCache,
    hooks: CompletionHooks,
    priority_base: UInt8,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
):
    """Suggest bounded unimported symbols (`prefix >= 2`, zero disk walks)."""
    if (
        not hooks.auto_import
        or hooks.max_auto_import_items <= 0
        or prefix.byte_length() < 2
    ):
        return
    var plan = _build_auto_import_plan(src, ml_spans_opt)
    ref imported_names = plan.imported_names
    var added = 0
    var max_items = hooks.max_auto_import_items
    var ai_prio = (
        priority_base + UInt8(8) if priority_base
        < UInt8(240) else priority_base
    )

    # 1. Pre-indexed workspace candidates supplied by server (`_ws_sym_cache`).
    for i in range(len(hooks.ws_auto_import_candidates)):
        if added >= max_items:
            break
        ref cand = hooks.ws_auto_import_candidates[i]
        if cand.name.byte_length() == 0 or cand.module_name.byte_length() == 0:
            continue
        if module_name.byte_length() > 0 and cand.module_name == module_name:
            continue
        if cand.name in seen or cand.name in imported_names:
            continue
        if _is_private_name(cand.name):
            continue
        var m = _matches_prefix(cand.name, prefix)
        if not m[0]:
            continue
        var edit = _build_auto_import_edit_from_plan(
            src, line_index, plan, cand.module_name, cand.name
        )
        if edit.new_text.byte_length() == 0:
            continue
        var add_edits = List[LspTextEdit]()
        add_edits.append(edit^)
        seen.add(cand.name.copy())
        var ckind = _core_kind_to_completion_kind(cand.kind, False)
        var eff_prio = ai_prio if m[1] else ai_prio + UInt8(1)
        out.append(
            LspCompletionItem(
                label=cand.name.copy(),
                kind=ckind,
                detail=String("auto-import from ", cand.module_name),
                insert_text=cand.name.copy(),
                docstring=None,
                sort_priority=eff_prio,
                filter_text=cand.name.copy(),
                data_json=String(""),
                insert_text_format=LSP_INSERT_TEXT_PLAIN,
                label_detail=String(""),
                label_description=String("from ", cand.module_name),
                additional_text_edits=add_edits,
                deprecated=False,
                commit_characters=_default_commit_chars(
                    ckind
                ) if hooks.commit_chars_support else List[String](),
            )
        )
        added += 1

    # 2. Cached `FrozenBaseImage` 2-char prefix bucket index (O(1) bucket lookup).
    if added < max_items:
        if case .some(img) = base_image:
            var bmatches = cache.auto_import_matches(
                img, prefix, max_items - added + 8
            )
            for i in range(len(bmatches)):
                if added >= max_items:
                    break
                ref ent = bmatches[i]
                if ent.name in seen or ent.name in imported_names:
                    continue
                if (
                    module_name.byte_length() > 0
                    and ent.module_name == module_name
                ):
                    continue
                var m = _matches_prefix(ent.name, prefix)
                if not m[0]:
                    continue
                var edit = _build_auto_import_edit_from_plan(
                    src, line_index, plan, ent.module_name, ent.name
                )
                if edit.new_text.byte_length() == 0:
                    continue
                var add_edits = List[LspTextEdit]()
                add_edits.append(edit^)
                seen.add(ent.name.copy())
                var ckind = _core_kind_to_completion_kind(ent.kind, False)
                var eff_prio = (
                    ai_prio + UInt8(1) if m[1] else ai_prio + UInt8(2)
                )
                out.append(
                    LspCompletionItem(
                        label=ent.name.copy(),
                        kind=ckind,
                        detail=String("auto-import from ", ent.module_name),
                        insert_text=ent.name.copy(),
                        docstring=None,
                        sort_priority=eff_prio,
                        filter_text=ent.name.copy(),
                        data_json=_make_base_data_json(ent.decl_id),
                        insert_text_format=LSP_INSERT_TEXT_PLAIN,
                        label_detail=String(""),
                        label_description=String("from ", ent.module_name),
                        additional_text_edits=add_edits,
                        deprecated=False,
                        commit_characters=_default_commit_chars(
                            ckind
                        ) if hooks.commit_chars_support else List[String](),
                    )
                )
                added += 1


def _keyword_snippet_for(kw: String) -> String:
    if kw == "def":
        return String("def ${1:name}(${2:}) -> ${3:None}:\n    ${0:pass}")
    if kw == "struct":
        return String("struct ${1:Name}:\n    ${0:pass}")
    if kw == "trait":
        return String("trait ${1:Name}:\n    ${0:pass}")
    if kw == "match":
        return String(
            "match ${1:expr}:\n    case ${2:pattern}:\n        ${0:pass}"
        )
    if kw == "for":
        return String("for ${1:item} in ${2:iterable}:\n    ${0:pass}")
    if kw == "if":
        return String("if ${1:cond}:\n    ${0:pass}")
    return String("")


def _add_mojo_keywords(
    prefix: String,
    priority: UInt8,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
    snippet_support: Bool = False,
    allow_fuzzy: Bool = False,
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
        var snip = _keyword_snippet_for(kw) if snippet_support else String("")
        if snip.byte_length() > 0:
            _add_candidate(
                out,
                seen,
                kw,
                LspCompletionKind.keyword,
                String("snippet"),
                prefix,
                priority,
                insert_text=snip,
                allow_private=True,
                insert_text_format=LSP_INSERT_TEXT_SNIPPET,
                allow_fuzzy=allow_fuzzy,
            )
        else:
            _add_candidate(
                out,
                seen,
                kw,
                LspCompletionKind.keyword,
                String("keyword"),
                prefix,
                priority,
                allow_private=True,
                allow_fuzzy=allow_fuzzy,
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
    line_index: FileLineIndex,
    tree_ref: GreenTree,
    doc_uri: String = "",
    doc_version: Optional[Int64] = None,
    src: String = "",
    byte_off: Int = 0,
    hooks: CompletionHooks = CompletionHooks(),
    module_name: String = "",
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
):
    """Mode 5: locals -> module decls -> prelude -> Mojo keywords -> bounded auto-imports.
    """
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
        var det = String("local function") if b.is_func else (
            b.type_name if b.type_name.byte_length()
            > 0 else (String("parameter") if b.is_param else String("local"))
        )
        var cchars = _default_commit_chars(
            kind
        ) if hooks.commit_chars_support else List[String]()
        _add_candidate(
            out,
            seen,
            b.name,
            kind,
            det,
            ctx.prefix,
            priority_base,
            allow_private=True,
            commit_characters=cchars,
            allow_fuzzy=hooks.fuzzy,
        )
        li -= 1

    # 2. Module top-level declarations from `ItemTree`.
    # Snippets, labelDetails, and deprecation tags are populated lazily AFTER
    # sorting & truncation to `limit` in `_enrich_lexical_completion_items`.
    var mod_prio = priority_base + UInt8(1)
    for i in range(len(item_tree.items)):
        ref it = item_tree.items[i]
        if it.parent_idx >= 0 or it.kind == ItemKind.IMPORT:
            continue
        var nm = interner.resolve(it.name)
        var mcheck = _match_fuzzy_tier(nm, ctx.prefix, hooks.fuzzy)
        if not mcheck[0]:
            continue
        var ckind = _item_kind_to_completion_kind(it.kind, False)
        var cchars = _default_commit_chars(
            ckind
        ) if hooks.commit_chars_support else List[String]()
        _add_candidate(
            out,
            seen,
            nm,
            ckind,
            String("module decl"),
            ctx.prefix,
            mod_prio,
            data_json=_make_cst_data_json(i, nm, doc_uri, doc_version),
            allow_private=True,
            commit_characters=cchars,
            allow_fuzzy=hooks.fuzzy,
        )

    # 3. Prelude symbols (fast manifest lookup; lazy BaseImage resolve).
    var prel_prio = priority_base + UInt8(2)
    for i in range(len(cache._prelude_names)):
        var nm = cache._prelude_names[i]
        var mcheck = _match_fuzzy_tier(nm, ctx.prefix, hooks.fuzzy)
        if not mcheck[0]:
            continue
        var data = String("")
        var kind = LspCompletionKind.function
        if nm.byte_length() > 0:
            var b0 = nm.as_bytes()[0]
            if b0 >= UInt8(ord("A")) and b0 <= UInt8(ord("Z")):
                kind = LspCompletionKind.struct_type
        if case .some(img) = base_image:
            var matches = img.lookup_decls_by_name_global(nm)
            if len(matches) > 0:
                data = _make_base_data_json(matches[0].raw)
                if case .some(rec) = img.decl_record(matches[0].raw):
                    kind = _core_kind_to_completion_kind(rec.kind, False)
        var cchars = _default_commit_chars(
            kind
        ) if hooks.commit_chars_support else List[String]()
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
            commit_characters=cchars,
            allow_fuzzy=hooks.fuzzy,
        )

    # 4. Mojo 1.3.0 keywords (with block snippets when `snippet_support` is enabled).
    _add_mojo_keywords(
        ctx.prefix,
        priority_base + UInt8(3),
        out,
        seen,
        snippet_support=hooks.snippet_support,
        allow_fuzzy=hooks.fuzzy,
    )

    # 5. Bounded auto-import completions (`prefix >= 2`, zero disk walks).
    _add_auto_import_completions(
        src,
        line_index,
        ctx.prefix,
        module_name,
        base_image,
        cache,
        hooks,
        priority_base,
        out,
        seen,
        ml_spans_opt=ml_spans_opt,
    )


def _enrich_lexical_completion_items(
    mut items: List[LspCompletionItem],
    src: String,
    byte_off: Int,
    doc_uri: String,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    base_image: Optional[FrozenBaseImage],
    hooks: CompletionHooks,
):
    """Lazily populate snippets, labelDetails, and deprecation tags only on truncated top-K items.
    """
    var want_snip = (
        hooks.snippet_support
        and src.byte_length() > 0
        and not _has_open_paren_after_cursor(src, byte_off)
    )
    if (
        not want_snip
        and not hooks.label_details_support
        and not hooks.tag_support
    ):
        return
    var top_offs_ready = False
    var top_offs = Dict[UInt32, UInt32]()
    for oi in range(len(items)):
        if items[oi].data_json.byte_length() == 0:
            continue
        var dres = try_from_json[_CompletionDataPayload](
            items[oi].data_json, limits=LSP_JSON_LIMITS
        )
        if dres.is_err():
            var derr = dres^.unsafe_take_error()
            _ = String(derr)
            continue
        var data = dres^.unsafe_take_value()
        if data.src == "cst":
            if src.byte_length() == 0:
                continue
            var c_uri = data.uri.or_else(String(""))
            if c_uri.byte_length() > 0 and c_uri != doc_uri:
                continue
            if case .some(cidx) = data.item:
                if (
                    cidx < 0
                    or cidx >= len(item_tree.items)
                    or interner.resolve(item_tree.items[cidx].name)
                    != items[oi].label
                ):
                    continue
                var pre_off: Optional[UInt32] = None
                if item_tree.items[cidx].parent_idx < 0:
                    if not top_offs_ready:
                        top_offs = _build_top_level_byte_offs(tree)
                        top_offs_ready = True
                    if case .some(found_off) = top_offs.find(
                        item_tree.items[cidx].node_handle.raw
                    ):
                        pre_off = Optional(found_off)
                var cinfo = _cst_item_snippet_and_meta(
                    src,
                    tree,
                    item_tree,
                    interner,
                    cidx,
                    items[oi].label,
                    want_snip,
                    check_deprecated=hooks.tag_support,
                    want_label_detail=hooks.label_details_support,
                    precomputed_byte_off=pre_off,
                )
                if (
                    want_snip
                    and items[oi].insert_text_format == LSP_INSERT_TEXT_PLAIN
                    and cinfo[0].byte_length() > 0
                ):
                    items[oi].insert_text = cinfo[0].copy()
                    items[oi].insert_text_format = cinfo[1]
                if (
                    hooks.label_details_support
                    and cinfo[2].byte_length() > 0
                    and items[oi].label_detail.byte_length() == 0
                ):
                    items[oi].label_detail = cinfo[2].copy()
                if hooks.tag_support and cinfo[3]:
                    items[oi].deprecated = True
        elif data.src == "base" and (want_snip or hooks.tag_support):
            if case .some(img) = base_image:
                if case .some(bid) = data.id:
                    if _valid_u32_id(bid):
                        var binfo = _base_decl_snippet_and_deprecated(
                            img,
                            UInt32(bid),
                            items[oi].label,
                            items[oi].kind,
                            want_snip,
                        )
                        if (
                            want_snip
                            and items[oi].insert_text_format
                            == LSP_INSERT_TEXT_PLAIN
                            and binfo[0].byte_length() > 0
                        ):
                            items[oi].insert_text = binfo[0].copy()
                            items[oi].insert_text_format = binfo[1]
                        if hooks.tag_support and binfo[2]:
                            items[oi].deprecated = True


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
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
) -> LspCompletionList:
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return LspCompletionList(False, List[LspCompletionItem]())
    var byte_off = Int(off_opt.value())
    var ctx = analyze_completion_cursor(
        src,
        byte_off,
        tree,
        item_tree,
        interner,
        base_image,
        hooks,
        ml_spans_opt=ml_spans_opt,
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
            ml_spans_opt=ml_spans_opt,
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
            src,
            byte_off,
        )
        _add_postfix_completions(src, line_index, ctx, hooks, out, seen)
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
            line_index,
            tree,
            doc_uri,
            doc_version,
            src=src,
            byte_off=byte_off,
            hooks=hooks,
            module_name=module_name,
            ml_spans_opt=ml_spans_opt,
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
            line_index,
            tree,
            doc_uri,
            doc_version,
            src=src,
            byte_off=byte_off,
            hooks=hooks,
            module_name=module_name,
            ml_spans_opt=ml_spans_opt,
        )

    _sort_items(out)
    var cap = limit if limit > 0 else DEFAULT_COMPLETION_LIMIT
    var incomplete = len(out) > cap
    var needs_lex_enrich = (
        ctx.kind == CompletionContextKind.lexical_scope
        or ctx.kind == CompletionContextKind.keyword_arg
    )
    if incomplete:
        var trimmed = List[LspCompletionItem](capacity=cap)
        for i in range(cap):
            trimmed.append(out[i].copy())
        if needs_lex_enrich:
            _enrich_lexical_completion_items(
                trimmed,
                src,
                byte_off,
                doc_uri,
                tree,
                item_tree,
                interner,
                base_image,
                hooks,
            )
        return LspCompletionList(True, trimmed^)
    if needs_lex_enrich:
        _enrich_lexical_completion_items(
            out,
            src,
            byte_off,
            doc_uri,
            tree,
            item_tree,
            interner,
            base_image,
            hooks,
        )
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
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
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
        ml_spans_opt,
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
    data: _CompletionDataPayload,
    base_image: Optional[FrozenBaseImage],
) -> Bool:
    if data.src == "base":
        var id_opt = data.id
        if not id_opt or not _valid_u32_id(id_opt.value()):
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
                if sig.is_deprecated:
                    out.deprecated = True
                var mod_q = String("std")
                if case .some(rec) = img.decl_record(decl_idx):
                    if case .some(mrec) = img.module_record(rec.module_id):
                        var mq = String(img.get_str(mrec.qualified_name_sym))
                        if mq.byte_length() > 0:
                            mod_q = mq^
                var vuri = make_mojoc_virtual_uri(mod_q, sig.name)
                var md = String("Module: `", mod_q, "` (`", vuri, "`)")
                var meta_md = format_decl_meta_md(sig)
                if meta_md.byte_length() > 0:
                    md.write(meta_md)
                out.docstring = Optional(md^)
        return True

    if data.src == "field":
        var id_opt = data.id
        var fname = data.name.or_else(out.label)
        if not id_opt or not _valid_u32_id(id_opt.value()):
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

    if data.src == "mod":
        var mq = data.mod.or_else(out.label)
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
    var res = try_from_json[_CompletionDataPayload](
        item.data_json, limits=LSP_JSON_LIMITS
    )
    if res.is_err():
        var err = res^.unsafe_take_error()
        _ = String(err)
        return out^
    var data = res^.unsafe_take_value()
    _ = _resolve_non_cst_completion_item(out, data, base_image)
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

    var res = try_from_json[_CompletionDataPayload](
        item.data_json, limits=LSP_JSON_LIMITS
    )
    if res.is_err():
        var err = res^.unsafe_take_error()
        _ = String(err)
        return out^
    var data = res^.unsafe_take_value()

    if _resolve_non_cst_completion_item(out, data, base_image):
        return out^

    if data.src == "cst":
        var idx_opt = data.item
        if not idx_opt:
            return out^
        var idx = idx_opt.value()
        if idx < 0 or idx >= len(item_tree.items):
            return out^
        ref it = item_tree.items[idx]
        if case .some(ref exp_name) = data.name:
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
        var start_b = _find_item_byte_off_fast(
            tree.arena[], tree.root, item_tree, idx
        )
        var cst_dec = extract_cst_decorator_meta(src, Int(start_b))
        var cst_meta = String("")
        if cst_dec.is_deprecated:
            out.deprecated = True
        if sres.is_known():
            ref sig = sres.value.value()
            var rendered = print_decl_signature(sig)
            if rendered.byte_length() > 0:
                out.detail = rendered^
            if sig.is_deprecated:
                out.deprecated = True
            cst_meta = format_decl_meta_md(sig, Optional(cst_dec^))
        elif (
            cst_dec.is_deprecated
            or cst_dec.is_unavailable
            or cst_dec.since_version.byte_length() > 0
        ):
            cst_meta = format_cst_decorator_meta_md(cst_dec)
        var ds = extract_leading_docstring_from_src(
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
