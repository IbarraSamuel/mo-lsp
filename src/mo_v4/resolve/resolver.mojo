"""Demand-driven lazy name resolver wired through `mo_v4.query_db`.

Layer: `mo_v4.resolve` (depends on `base`, `syntax`, `vfs`, `query_db`,
`core_ir`, `mojoc_base`).

# upstream: Mojo/lib/MojoParser/DeclResolver.cpp
# upstream: Mojo/lib/MojoParser/DeclResolution.cpp
# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp
"""

from std.collections import Dict, List, Optional, Set
from std.os.path import basename, dirname, join

from mo_v4.base import (
    AnalysisResult,
    CancelToken,
    DeclId,
    DeclKey,
    DiagId,
    DiagNote,
    Diagnostic,
    FNV1A_64_OFFSET_BASIS,
    FileId,
    INVALID_RAW_ID,
    IndeterminateReason,
    Severity,
    ShardedDeclInterner,
    ShardedSymInterner,
    StringInterner,
    SymId,
    TextSpan,
    fnv1a_64_str,
    fnv1a_64_u32,
)
from mo_v4.core_ir import (
    CoreDeclKind,
    CoreTypeKind,
    IMPORT_FLAG_MODULE,
    IMPORT_FLAG_NESTED,
    IMPORT_FLAG_PRIVATE,
    IMPORT_FLAG_WILDCARD,
    VIS_INTERNAL,
    VIS_PRIVATE,
    VIS_PUBLIC,
)
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.query_db import (
    Durability as QueryDurability,
    QUERY_KIND_INPUT,
    QUERY_KIND_ITEM_TREE,
    QUERY_KIND_USER_BASE,
    PayloadHandle,
    QueryDb,
    QueryEvaluator,
    QueryKey,
    QueryPayload,
    ValueHash,
)
from mo_v4.syntax import (
    GreenTree,
    ItemEntry,
    ItemKind,
    ItemTree,
    PARSE_LAZY_DECL,
    Visibility,
    extract_item_tree_from_tree,
    parse_source,
)
from mo_v4.vfs import Durability as VfsDurability, VfsStore

from .module_loader import (
    ImportPath,
    ModuleSpec,
    ParsedImport,
    ParsedImportItem,
    base_module_synthetic_file_id,
    diagnose_module_lookup,
    escape_segment_if_dotted,
    join_child_mod,
    list_module_files_impl,
    list_package_children,
    parse_imports_from_cst,
    resolve_module_spec,
    resolve_relative_module_name,
    strip_outer_backticks,
)
from .scope import (
    ModuleScope,
    ResolvedSymbol,
    SYMBOL_ORIGIN_BASE,
    SYMBOL_ORIGIN_MODULE,
    SYMBOL_ORIGIN_SOURCE,
    ScopeKind,
    classify_symbol_visibility,
    collect_overload_group,
    is_internal_name,
    is_visible_in_scope,
)


struct _ModuleOrigin(Copyable, Movable):
    """First-bound canonical origin for dual-mount import shadowing checks."""

    var canonical_path: String
    var canonical_mount: String
    var is_module: Bool
    var first_file_path: String
    var first_byte_offset: UInt32
    var first_line: UInt32
    var first_col: UInt32

    def __init__(
        out self,
        canonical_path: String,
        canonical_mount: String,
        is_module: Bool,
        first_file_path: String,
        first_byte_offset: UInt32,
        first_line: UInt32,
        first_col: UInt32,
    ):
        self.canonical_path = canonical_path
        self.canonical_mount = canonical_mount
        self.is_module = is_module
        self.first_file_path = first_file_path
        self.first_byte_offset = first_byte_offset
        self.first_line = first_line
        self.first_col = first_col

    def __init__(out self, *, copy: Self):
        self.canonical_path = copy.canonical_path
        self.canonical_mount = copy.canonical_mount
        self.is_module = copy.is_module
        self.first_file_path = copy.first_file_path
        self.first_byte_offset = copy.first_byte_offset
        self.first_line = copy.first_line
        self.first_col = copy.first_col


# Query kinds assigned above `QUERY_KIND_USER_BASE` (100).
comptime QUERY_KIND_MODULE_SCOPE: UInt16 = QUERY_KIND_USER_BASE + UInt16(1)
comptime QUERY_KIND_RESOLVE_PATH: UInt16 = QUERY_KIND_USER_BASE + UInt16(2)
comptime QUERY_KIND_LOOKUP_MEMBER: UInt16 = QUERY_KIND_USER_BASE + UInt16(3)
comptime QUERY_KIND_MODULE_DECLS: UInt16 = QUERY_KIND_USER_BASE + UInt16(4)
comptime QUERY_KIND_RESOLVE_EXPORT: UInt16 = QUERY_KIND_USER_BASE + UInt16(5)

# Reserved input key representing the immutable `FrozenBaseImage` at HIGH durability.
comptime _BASE_IMAGE_INPUT_RAW_ID: UInt64 = UInt64(0xFFFF_FFFF_FFFF_0001)

# Canonical module name for the implicit Mojo prelude.
comptime PRELUDE_MODULE_NAME: StaticString = "std.prelude"


def _vfs_to_query_durability(d: VfsDurability) -> QueryDurability:
    if d == VfsDurability.LOW:
        return QueryDurability.LOW
    if d == VfsDurability.HIGH:
        return QueryDurability.HIGH
    return QueryDurability.MEDIUM


def _item_kind_to_decl_kind(k: ItemKind) -> UInt8:
    if k == ItemKind.FUNC:
        return CoreDeclKind.FN.code
    if k == ItemKind.STRUCT:
        return CoreDeclKind.STRUCT.code
    if k == ItemKind.TRAIT:
        return CoreDeclKind.TRAIT.code
    if k == ItemKind.ENUM:
        return CoreDeclKind.ENUM.code
    if k == ItemKind.UNION:
        return CoreDeclKind.UNION.code
    if k == ItemKind.EXTENSION:
        return CoreDeclKind.EXTENSION.code
    if k == ItemKind.ALIAS:
        return CoreDeclKind.ALIAS.code
    if k == ItemKind.COMPTIME:
        return CoreDeclKind.ALIAS.code
    if k == ItemKind.VAR:
        return CoreDeclKind.GLOBAL.code
    if k == ItemKind.VARIANT:
        return CoreDeclKind.GLOBAL.code
    return CoreDeclKind.GLOBAL.code


def _syntax_vis_to_core_vis(v: Visibility) -> UInt8:
    # Leading-`_` declarations are internal (excluded from wildcard imports,
    # still accessible within the same module and via explicit imports).
    # upstream: Mojo/lib/MojoParser/MojoUtils.cpp:179 (LIT::isInternalName)
    if v == Visibility.PRIVATE:
        return VIS_INTERNAL
    if v == Visibility.DUNDER:
        return VIS_PUBLIC
    return VIS_PUBLIC


def _base_image_input_key() -> QueryKey:
    return QueryKey.make(QUERY_KIND_INPUT, _BASE_IMAGE_INPUT_RAW_ID, UInt64(0))


def _file_input_key(file_id: FileId) -> QueryKey:
    return QueryKey.make(QUERY_KIND_INPUT, UInt64(file_id.raw), UInt64(0))


def _item_tree_key(file_id: FileId) -> QueryKey:
    return QueryKey.make(QUERY_KIND_ITEM_TREE, UInt64(file_id.raw), UInt64(0))


def _module_decls_key(mod_name_id: UInt32) -> QueryKey:
    return QueryKey.make(
        QUERY_KIND_MODULE_DECLS, UInt64(mod_name_id), UInt64(0)
    )


def _resolve_export_key(mod_name_id: UInt32, name_sym: SymId) -> QueryKey:
    return QueryKey.make(
        QUERY_KIND_RESOLVE_EXPORT, UInt64(mod_name_id), UInt64(name_sym.raw)
    )


def _module_scope_key(mod_name_id: UInt32) -> QueryKey:
    return QueryKey.make(
        QUERY_KIND_MODULE_SCOPE, UInt64(mod_name_id), UInt64(0)
    )


def _resolve_path_key(mod_name_id: UInt32, name_sym: SymId) -> QueryKey:
    return QueryKey.make(
        QUERY_KIND_RESOLVE_PATH, UInt64(mod_name_id), UInt64(name_sym.raw)
    )


def _lookup_member_key(owner_decl_id: DeclId, member_sym: SymId) -> QueryKey:
    return QueryKey.make(
        QUERY_KIND_LOOKUP_MEMBER,
        UInt64(owner_decl_id.raw),
        UInt64(member_sym.raw),
    )


def _hash_symbol_list(syms: List[ResolvedSymbol]) -> UInt64:
    var h = fnv1a_64_u32(FNV1A_64_OFFSET_BASIS, UInt32(len(syms)))
    for i in range(len(syms)):
        h = fnv1a_64_u32(h, syms[i].name.raw)
        h = fnv1a_64_u32(h, syms[i].decl_id.raw)
        h = fnv1a_64_u32(h, UInt32(syms[i].decl_kind))
        h = fnv1a_64_u32(h, UInt32(syms[i].visibility))
        h = fnv1a_64_u32(h, syms[i].base_decl_idx)
        h = fnv1a_64_u32(h, syms[i].file_id.raw)
        h = fnv1a_64_u32(h, UInt32(len(syms[i].overload_group)))
        if syms[i].target_module.byte_length() > 0:
            h ^= fnv1a_64_str(syms[i].target_module)
    return h


def _hash_parsed_imports(imports: List[ParsedImport]) -> UInt64:
    var h = fnv1a_64_u32(FNV1A_64_OFFSET_BASIS, UInt32(len(imports)))
    for i in range(len(imports)):
        ref imp = imports[i]
        h = fnv1a_64_u32(h, UInt32(1) if imp.is_from else UInt32(0))
        h = fnv1a_64_u32(h, UInt32(1) if imp.is_wildcard else UInt32(0))
        h = fnv1a_64_u32(h, UInt32(imp.module_path.relative_level))
        h ^= fnv1a_64_str(imp.module_path.to_dotted_string())
        h = fnv1a_64_u32(h, UInt32(len(imp.items)))
        for j in range(len(imp.items)):
            h ^= fnv1a_64_str(imp.items[j].source_name)
            h = (h ^ fnv1a_64_str(imp.items[j].alias_name)) * UInt64(
                0x0000_0100_0000_01B3
            )
    return h


def _canonicalize_item_tree_hash(tree: ItemTree) -> UInt64:
    var h = FNV1A_64_OFFSET_BASIS
    for i in range(len(tree.items)):
        ref it = tree.items[i]
        h = fnv1a_64_u32(h, UInt32(it.kind.value))
        h = fnv1a_64_u32(h, UInt32(it.visibility.value))
        h = fnv1a_64_u32(h, UInt32(it.parent_idx))
        h = fnv1a_64_u32(h, it.name.raw)
        h = fnv1a_64_u32(h, it.key.disambiguator)
        h = fnv1a_64_u32(h, it.anchor_rel_offset)
        var lo = UInt32(it.header_hash & UInt64(0xFFFF_FFFF))
        var hi = UInt32((it.header_hash >> UInt64(32)) & UInt64(0xFFFF_FFFF))
        h = fnv1a_64_u32(h, lo)
        h = fnv1a_64_u32(h, hi)
    return h


def _strip_ext_name(name: String) -> String:
    if name.endswith(".mojoc"):
        return String(name[byte = 0 : name.byte_length() - 6])
    if name.endswith(".mojo"):
        return String(name[byte = 0 : name.byte_length() - 5])
    if name.endswith(".🔥"):
        return String(name[byte = 0 : name.byte_length() - 4])
    return name.copy()


def _has_dot(raw: String) -> Bool:
    var bs = raw.as_bytes()
    for i in range(len(bs)):
        if bs[i] == UInt8(ord(".")):
            return True
    return False


def _split_segments(raw: String) -> List[String]:
    var out = List[String]()
    var bs = raw.as_bytes()
    var start = 0
    var in_bt = False
    for i in range(len(bs)):
        var b = bs[i]
        if b == UInt8(ord("`")):
            in_bt = not in_bt
        elif b == UInt8(ord(".")) and not in_bt:
            if i > start:
                var seg = strip_outer_backticks(String(raw[byte=start:i]))
                if seg.byte_length() > 0:
                    out.append(seg^)
            start = i + 1
    if start == 0 and len(bs) > 0:
        var seg = strip_outer_backticks(raw)
        if seg.byte_length() > 0:
            out.append(seg^)
    elif start < len(bs):
        var seg = strip_outer_backticks(String(raw[byte = start : len(bs)]))
        if seg.byte_length() > 0:
            out.append(seg^)
    return out^


struct _DeclBinding(Copyable, Movable):
    """Unified internal descriptor mapping canonical `DeclId` to its backing store.
    """

    var decl_id: DeclId
    var source_kind: UInt8
    var decl_kind: UInt8
    var visibility: UInt8
    var name_sym: SymId
    var file_id: FileId
    var item_idx: Int32
    var base_decl_idx: UInt32
    var base_module_id: UInt32
    var owner_decl_id: DeclId
    var module_name: String

    def __init__(
        out self,
        decl_id: DeclId,
        source_kind: UInt8,
        decl_kind: UInt8,
        visibility: UInt8,
        name_sym: SymId,
        file_id: FileId = FileId.INVALID,
        item_idx: Int32 = -1,
        base_decl_idx: UInt32 = INVALID_RAW_ID,
        base_module_id: UInt32 = INVALID_RAW_ID,
        owner_decl_id: DeclId = DeclId.INVALID,
        module_name: String = "",
    ):
        self.decl_id = decl_id
        self.source_kind = source_kind
        self.decl_kind = decl_kind
        self.visibility = visibility
        self.name_sym = name_sym
        self.file_id = file_id
        self.item_idx = item_idx
        self.base_decl_idx = base_decl_idx
        self.base_module_id = base_module_id
        self.owner_decl_id = owner_decl_id
        self.module_name = module_name

    def to_resolved_symbol(
        self,
        is_reexport: Bool = False,
        is_wildcard_import: Bool = False,
    ) -> ResolvedSymbol:
        var target_mod = self.module_name if (
            self.decl_kind == CoreDeclKind.MODULE.code
            or self.decl_kind == CoreDeclKind.PACKAGE.code
        ) else String("")
        return ResolvedSymbol(
            name=self.name_sym,
            decl_id=self.decl_id,
            source_kind=self.source_kind,
            file_id=self.file_id,
            base_decl_idx=self.base_decl_idx,
            decl_kind=self.decl_kind,
            visibility=self.visibility,
            item_index=self.item_idx,
            target_module=target_mod,
            is_reexport=is_reexport,
            is_wildcard_import=is_wildcard_import,
        )


struct _ResolverState(Deinitable, not Movable, QueryEvaluator):
    """Mutable resolver storage implementing `QueryEvaluator` independently of `QueryDb`.
    """

    var vfs: VfsStore
    var base_image: Optional[FrozenBaseImage]
    var sym_interner: ShardedSymInterner
    var decl_interner: ShardedDeclInterner
    var include_roots: List[String]
    var working_dir: String
    var disable_prebuilt: Bool
    var disable_builtins: Bool

    # Tracked source files for automatic VFS -> QueryDb input synchronization.
    var _tracked_files: List[FileId]
    var _synced_versions: Dict[FileId, UInt64]
    var _synced_durabilities: Dict[FileId, UInt8]
    var _last_synced_vfs_epoch: UInt64
    var _last_synced_tracked_count: Int
    var _base_input_synced: Bool

    # Collision-free module name table for `QueryKey` encoding.
    var _mod_name_to_id: Dict[String, UInt32]
    var _mod_id_to_name: List[String]
    var _file_to_mod_name: Dict[FileId, String]

    # Lazy index over `FrozenBaseImage` module hierarchy (355 modules in std.mojoc).
    var _base_indexed: Bool
    var _base_mod_name_to_id: Dict[String, UInt32]
    var _base_mod_children: Dict[UInt32, List[UInt32]]

    # Derived value caches kept aligned with `QueryDb` memos.
    var _green_trees: Dict[FileId, GreenTree]
    var _item_trees: Dict[FileId, ItemTree]
    var _module_decls: Dict[UInt32, ModuleScope]
    var _module_imports: Dict[UInt32, List[ParsedImport]]
    var _module_scopes: Dict[UInt32, ModuleScope]
    var _export_cache: Dict[QueryKey, List[ResolvedSymbol]]
    var _resolve_cache: Dict[QueryKey, List[ResolvedSymbol]]
    var _member_cache: Dict[QueryKey, List[ResolvedSymbol]]

    # Fast warm-hit cache validated against `QueryDb.revision.value`.
    var _fast_cache_rev: UInt64
    var _fast_resolve_keys: Set[QueryKey]
    var _fast_member_keys: Set[QueryKey]
    var _fast_export_keys: Set[QueryKey]
    var _fast_scope_ids: Set[UInt32]

    # Cached `resolve_module_spec` lookups invalidated on VFS epoch / wd change.
    var _module_spec_cache: Dict[String, Optional[ModuleSpec]]
    var _spec_cache_epoch: UInt64
    var _spec_cache_wd: String

    # Dual-mount realpath tracking (`ModuleLoader.cpp:370-454`).
    var _origins_by_canonical_path: Dict[String, _ModuleOrigin]
    var _warned_alias_sites: Set[String]

    # Unified declaration table keyed by `DeclId`.
    var _decl_bindings: Dict[DeclId, _DeclBinding]
    var _base_decl_to_id: Dict[UInt32, DeclId]
    var _next_diag_id: UInt32

    def __init__(
        out self,
        var vfs: VfsStore,
        base_image: Optional[FrozenBaseImage],
        var include_roots: List[String],
        working_dir: String,
        disable_prebuilt: Bool,
        disable_builtins: Bool = False,
    ):
        self.vfs = vfs^
        self.base_image = base_image
        self.sym_interner = ShardedSymInterner()
        self.decl_interner = ShardedDeclInterner()
        self.include_roots = include_roots^
        self.working_dir = working_dir
        self.disable_prebuilt = disable_prebuilt
        self.disable_builtins = disable_builtins
        self._tracked_files = List[FileId]()
        self._synced_versions = Dict[FileId, UInt64]()
        self._synced_durabilities = Dict[FileId, UInt8]()
        self._last_synced_vfs_epoch = UInt64(0xFFFF_FFFF_FFFF_FFFF)
        self._last_synced_tracked_count = -1
        self._base_input_synced = False
        self._mod_name_to_id = Dict[String, UInt32]()
        self._mod_id_to_name = List[String]()
        self._file_to_mod_name = Dict[FileId, String]()
        self._base_indexed = False
        self._base_mod_name_to_id = Dict[String, UInt32]()
        self._base_mod_children = Dict[UInt32, List[UInt32]]()
        self._green_trees = Dict[FileId, GreenTree]()
        self._item_trees = Dict[FileId, ItemTree]()
        self._module_decls = Dict[UInt32, ModuleScope]()
        self._module_imports = Dict[UInt32, List[ParsedImport]]()
        self._module_scopes = Dict[UInt32, ModuleScope]()
        self._export_cache = Dict[QueryKey, List[ResolvedSymbol]]()
        self._resolve_cache = Dict[QueryKey, List[ResolvedSymbol]]()
        self._member_cache = Dict[QueryKey, List[ResolvedSymbol]]()
        self._fast_cache_rev = UInt64(0)
        self._fast_resolve_keys = Set[QueryKey]()
        self._fast_member_keys = Set[QueryKey]()
        self._fast_export_keys = Set[QueryKey]()
        self._fast_scope_ids = Set[UInt32]()
        self._module_spec_cache = Dict[String, Optional[ModuleSpec]]()
        self._spec_cache_epoch = UInt64(0xFFFF_FFFF_FFFF_FFFF)
        self._spec_cache_wd = String("")
        self._origins_by_canonical_path = Dict[String, _ModuleOrigin]()
        self._warned_alias_sites = Set[String]()
        self._decl_bindings = Dict[DeclId, _DeclBinding]()
        self._base_decl_to_id = Dict[UInt32, DeclId]()
        self._next_diag_id = UInt32(100_000)

    def _clear_mount_tracking(mut self):
        self._origins_by_canonical_path.clear()
        self._warned_alias_sites.clear()

    # upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:723-734
    def first_missing_module_segment(mut self, mod_name: String) -> String:
        """Walk dotted prefixes of `mod_name` and return the first missing segment.
        """
        var missing_seg = String("")
        var m_bytes = mod_name.as_bytes()
        var seg_start = 0
        var in_bt = False
        var norm_prefix = String("")
        var has_empty_seg = False
        var any_quoted_dot = False
        for si in range(len(m_bytes) + 1):
            if si < len(m_bytes) and m_bytes[si] == UInt8(ord("`")):
                in_bt = not in_bt
                continue
            if si == len(m_bytes) or (
                m_bytes[si] == UInt8(ord(".")) and not in_bt
            ):
                var prefix = String(mod_name[byte=:si])
                var seg_nm = strip_outer_backticks(
                    String(mod_name[byte=seg_start:si])
                )
                if seg_nm.byte_length() == 0:
                    has_empty_seg = True
                else:
                    var seg_bytes = seg_nm.as_bytes()
                    for bi in range(len(seg_bytes)):
                        if seg_bytes[bi] == UInt8(ord(".")):
                            any_quoted_dot = True
                            break
                    if norm_prefix.byte_length() > 0:
                        norm_prefix.write(".")
                    norm_prefix.write(seg_nm)
                var p_spec = self._resolve_module_spec_cached(prefix)
                var p_base = not self.disable_prebuilt and (
                    self._has_base_module(prefix)
                    or (
                        not has_empty_seg
                        and not any_quoted_dot
                        and norm_prefix.byte_length() > 0
                        and self._has_base_module(norm_prefix)
                    )
                )
                if not p_spec and not p_base:
                    missing_seg = seg_nm
                    break
                seg_start = si + 1
        if missing_seg.byte_length() > 0:
            return missing_seg^
        var fallback = String("")
        seg_start = 0
        in_bt = False
        for si in range(len(m_bytes) + 1):
            if si < len(m_bytes) and m_bytes[si] == UInt8(ord("`")):
                in_bt = not in_bt
                continue
            if si == len(m_bytes) or (
                m_bytes[si] == UInt8(ord(".")) and not in_bt
            ):
                var seg_nm = strip_outer_backticks(
                    String(mod_name[byte=seg_start:si])
                )
                if fallback.byte_length() > 0:
                    fallback.write(".")
                fallback.write(seg_nm)
                seg_start = si + 1
        return fallback^

    def _emit_diag(
        mut self,
        mut db: QueryDb,
        severity: Severity,
        code: String,
        message: String,
        file_path: String = "<resolve>",
        byte_off: UInt32 = UInt32(0),
        line: UInt32 = UInt32(1),
        col: UInt32 = UInt32(1),
        var notes: List[DiagNote] = List[DiagNote](),
    ) -> DiagId:
        var id = DiagId(self._next_diag_id)
        self._next_diag_id += UInt32(1)
        var span = TextSpan(file_path, byte_off, byte_off, line, col)
        var d = Diagnostic(
            id=id,
            severity=severity,
            code=code,
            message=message,
            span=span,
            notes=notes,
            depends_on_indeterminate=False,
        )
        return db.diagnostics.emit(d^)

    def _intern_mod_name(mut self, mod_name: String) -> UInt32:
        if case .some(existing) = self._mod_name_to_id.find(mod_name):
            return existing
        var id = UInt32(len(self._mod_id_to_name))
        self._mod_id_to_name.append(mod_name.copy())
        self._mod_name_to_id[mod_name] = id
        return id

    def _mod_name_for_id(self, id: UInt32) -> Optional[String]:
        var idx = Int(id)
        if idx < 0 or idx >= len(self._mod_id_to_name):
            return None
        return Optional(self._mod_id_to_name[idx].copy())

    def _ensure_base_index(mut self):
        if self._base_indexed:
            return
        self._base_indexed = True
        if not self.base_image:
            return
        var base = self.base_image.value()
        var mods = base.modules()
        for i in range(len(mods)):
            var m = mods[i]
            var fq = String(base.get_str(m.qualified_name_sym))
            if fq.byte_length() > 0:
                self._base_mod_name_to_id[fq] = m.module_id
            if m.parent_module != INVALID_RAW_ID:
                if case .some(existing) = self._base_mod_children.find(
                    m.parent_module
                ):
                    var lst = existing.copy()
                    lst.append(m.module_id)
                    self._base_mod_children[m.parent_module] = lst^
                else:
                    var fresh = List[UInt32]()
                    fresh.append(m.module_id)
                    self._base_mod_children[m.parent_module] = fresh^

    def _has_base_module(mut self, mod_name: String) -> Bool:
        if not self.base_image:
            return False
        self._ensure_base_index()
        return mod_name in self._base_mod_name_to_id

    def _base_module_decl_id(self, base_mod_id: UInt32) -> UInt32:
        if not self.base_image:
            return INVALID_RAW_ID
        var base = self.base_image.value()
        var m_opt = base.module_record(base_mod_id)
        if not m_opt:
            return INVALID_RAW_ID
        var fq = base.get_str(m_opt.value().qualified_name_sym)
        var leaf = base.get_str(m_opt.value().name_sym)
        var cands = base.lookup_decls_by_name(base_mod_id, leaf)
        for i in range(len(cands)):
            var did = cands[i].raw
            if case .some(drec) = base.decl_record(did):
                if (
                    drec.kind == CoreDeclKind.MODULE.code
                    or drec.kind == CoreDeclKind.PACKAGE.code
                ) and base.get_str(drec.qualified_name_sym) == fq:
                    return did
        return INVALID_RAW_ID

    def _register_base_decl(
        mut self, base_decl_idx: UInt32
    ) -> Optional[ResolvedSymbol]:
        if not self.base_image:
            return None
        var base = self.base_image.value()
        var d_opt = base.decl_record(base_decl_idx)
        if not d_opt:
            return None
        var d = d_opt.value()
        var name_str = String(base.get_str(d.name_sym))
        var name_sym = self.sym_interner.intern(name_str)
        var eff_vis = classify_symbol_visibility(name_str, d.visibility)
        var mod_fq = String("")
        if case .some(mrec) = base.module_record(d.module_id):
            mod_fq = String(base.get_str(mrec.qualified_name_sym))

        if case .some(existing_id) = self._base_decl_to_id.find(base_decl_idx):
            if case .some(bind) = self._decl_bindings.find(existing_id):
                return Optional(bind.to_resolved_symbol())

        var syn_fid = base_module_synthetic_file_id(d.module_id)
        var path = List[SymId]()
        var fq_str = String(base.get_str(d.qualified_name_sym))
        if fq_str.byte_length() > 0:
            var segs = _split_segments(fq_str)
            for i in range(len(segs)):
                path.append(self.sym_interner.intern(segs[i]))
        else:
            path.append(name_sym)
        var key = DeclKey(syn_fid, path, base_decl_idx)
        var decl_id = self.decl_interner.intern(key)
        var src_kind = SYMBOL_ORIGIN_MODULE if (
            d.kind == CoreDeclKind.MODULE.code
            or d.kind == CoreDeclKind.PACKAGE.code
        ) else SYMBOL_ORIGIN_BASE
        var binding = _DeclBinding(
            decl_id=decl_id,
            source_kind=src_kind,
            decl_kind=d.kind,
            visibility=eff_vis,
            name_sym=name_sym,
            file_id=syn_fid,
            item_idx=-1,
            base_decl_idx=base_decl_idx,
            base_module_id=d.module_id,
            owner_decl_id=DeclId.INVALID,
            module_name=mod_fq,
        )
        var sym = binding.to_resolved_symbol()
        self._base_decl_to_id[base_decl_idx] = decl_id
        self._decl_bindings[decl_id] = binding^
        return Optional(sym^)

    def _register_base_field(
        mut self,
        owner_decl_id: DeclId,
        owner_base_decl_idx: UInt32,
        owner_mod_id: UInt32,
        field_idx: UInt32,
        field_name: String,
    ) -> ResolvedSymbol:
        var name_sym = self.sym_interner.intern(field_name)
        var syn_fid = base_module_synthetic_file_id(owner_mod_id)
        var path = List[SymId]()
        path.append(SymId(owner_base_decl_idx))
        path.append(name_sym)
        # Disambiguate fields with high bit set so they cannot collide with decl indices.
        var disamb = UInt32(0x8000_0000) | field_idx
        var key = DeclKey(syn_fid, path, disamb)
        var decl_id = self.decl_interner.intern(key)
        var eff_vis = classify_symbol_visibility(field_name, VIS_PUBLIC)
        var binding = _DeclBinding(
            decl_id=decl_id,
            source_kind=SYMBOL_ORIGIN_BASE,
            decl_kind=CoreDeclKind.FIELD.code,
            visibility=eff_vis,
            name_sym=name_sym,
            file_id=syn_fid,
            item_idx=-1,
            base_decl_idx=INVALID_RAW_ID,
            base_module_id=owner_mod_id,
            owner_decl_id=owner_decl_id,
            module_name="",
        )
        var sym = binding.to_resolved_symbol()
        self._decl_bindings[decl_id] = binding^
        return sym^

    def _register_module_stub(
        mut self, qualified_name: String, leaf_name: String
    ) -> ResolvedSymbol:
        var name_sym = self.sym_interner.intern(leaf_name)
        var mod_id_u32 = self._intern_mod_name(qualified_name)
        var syn_fid = base_module_synthetic_file_id(
            UInt32(0x4000_0000) | mod_id_u32
        )
        var segs = _split_segments(qualified_name)
        var path = List[SymId](capacity=len(segs))
        for i in range(len(segs)):
            path.append(self.sym_interner.intern(segs[i]))
        var key = DeclKey(syn_fid, path, UInt32(0))
        var decl_id = self.decl_interner.intern(key)
        var binding = _DeclBinding(
            decl_id=decl_id,
            source_kind=SYMBOL_ORIGIN_MODULE,
            decl_kind=CoreDeclKind.MODULE.code,
            visibility=VIS_PUBLIC,
            name_sym=name_sym,
            file_id=FileId.INVALID,
            item_idx=-1,
            base_decl_idx=INVALID_RAW_ID,
            base_module_id=INVALID_RAW_ID,
            owner_decl_id=DeclId.INVALID,
            module_name=qualified_name,
        )
        var sym = binding.to_resolved_symbol()
        self._decl_bindings[decl_id] = binding^
        return sym^

    def _register_source_item(
        mut self,
        file_id: FileId,
        item_idx: Int32,
        entry: ItemEntry,
        owner_decl_id: DeclId,
        mod_name: String,
    ) -> ResolvedSymbol:
        var decl_id = self.decl_interner.intern(entry.key)
        var dkind = _item_kind_to_decl_kind(entry.kind)
        var vis = _syntax_vis_to_core_vis(entry.visibility)
        var raw_name = self.sym_interner.resolve(entry.name)
        var clean_name = strip_outer_backticks(raw_name)
        var reg_sym = (
            entry.name if clean_name
            == raw_name else self.sym_interner.intern(clean_name)
        )
        var binding = _DeclBinding(
            decl_id=decl_id,
            source_kind=SYMBOL_ORIGIN_SOURCE,
            decl_kind=dkind,
            visibility=vis,
            name_sym=reg_sym,
            file_id=file_id,
            item_idx=item_idx,
            base_decl_idx=INVALID_RAW_ID,
            base_module_id=INVALID_RAW_ID,
            owner_decl_id=owner_decl_id,
            module_name=mod_name,
        )
        var sym = binding.to_resolved_symbol()
        self._decl_bindings[decl_id] = binding^
        return sym^

    def _sync_single_file_input(mut self, mut db: QueryDb, file_id: FileId):
        if not file_id.is_valid():
            return
        var ver = self.vfs.version(file_id)
        var vdur = self.vfs.durability(file_id)
        var qdur = _vfs_to_query_durability(vdur)
        var already_tracked = file_id in self._synced_versions
        if already_tracked:
            var prev_v = self._synced_versions.find(file_id).value()
            var prev_d = self._synced_durabilities.find(file_id).value()
            if prev_v == ver and prev_d == qdur.value:
                return
        else:
            self._tracked_files.append(file_id)

        var text_opt = self.vfs.read(file_id)
        var next_ver = self.vfs.version(file_id)
        if text_opt:
            ref ft = text_opt.value().get()
            var vh = ValueHash.from_pair(ft.hash_lo(), ft.hash_hi())
            var payload = QueryPayload.from_u64(next_ver)
            _ = db.set_input(_file_input_key(file_id), vh, qdur, payload^)
        else:
            var vh = ValueHash.from_u64(UInt64(0))
            _ = db.set_input(
                _file_input_key(file_id), vh, qdur, QueryPayload.empty()
            )
        self._synced_versions[file_id] = next_ver
        self._synced_durabilities[file_id] = qdur.value

    def _sync_fast_cache_rev(mut self, rev: UInt64):
        if self._fast_cache_rev != rev:
            self._fast_cache_rev = rev
            self._fast_resolve_keys.clear()
            self._fast_member_keys.clear()
            self._fast_export_keys.clear()
            self._fast_scope_ids.clear()

    def _sync_all_tracked_files(mut self, mut db: QueryDb):
        if len(db.active_stack) > 0:
            return
        var vfs_epoch = self.vfs.change_epoch()
        var tracked_count = len(self._tracked_files)
        var base_ready = self._base_input_synced or not self.base_image
        if (
            base_ready
            and vfs_epoch == self._last_synced_vfs_epoch
            and tracked_count == self._last_synced_tracked_count
        ):
            return
        if self.base_image and not self._base_input_synced:
            var bkey = _base_image_input_key()
            if not db.peek_input_untracked(bkey):
                var base = self.base_image.value()
                var bh = ValueHash.from_pair(
                    base.header().payload_checksum,
                    base.header().source_checksum,
                )
                _ = db.set_input(
                    bkey, bh, QueryDurability.HIGH, QueryPayload.empty()
                )
            self._base_input_synced = True
        for i in range(len(self._tracked_files)):
            var fid = self._tracked_files[i]
            self._sync_single_file_input(db, fid)
        self._last_synced_vfs_epoch = vfs_epoch
        self._last_synced_tracked_count = len(self._tracked_files)

    def _derive_module_name_for_file(self, file_id: FileId) -> String:
        if case .some(existing) = self._file_to_mod_name.find(file_id):
            return existing.copy()
        var p_opt = self.vfs.path_for_file_id(file_id)
        if not p_opt:
            return String(t"__file_{file_id.raw}")
        var p = p_opt.value()
        # Try matching against include roots / working dir for clean dotted name.
        var best_mod = String("")
        for i in range(len(self.include_roots) + 1):
            var root = (
                self.include_roots[i] if i
                < len(self.include_roots) else self.working_dir
            )
            if root.byte_length() == 0:
                continue
            var norm_root = self.vfs.normalize_path(root)
            var prefix = String("/") if norm_root == "/" else String(
                norm_root, "/"
            )
            if not p.startswith(prefix):
                continue
            var rel = String(p[byte = prefix.byte_length() :])
            var clean = _strip_ext_name(rel)
            if clean.endswith("/__init__"):
                var trimmed = String(clean[byte = 0 : clean.byte_length() - 9])
                clean = trimmed^
            elif clean == "__init__":
                clean = basename(norm_root)
            var dotted = String("")
            var bs = clean.as_bytes()
            for k in range(len(bs)):
                if bs[k] == UInt8(ord("/")):
                    dotted.write(".")
                else:
                    dotted.write(
                        StringSpan(unsafe_from_utf8=Span(bs[k : k + 1]))
                    )
            if dotted.byte_length() > 0:
                best_mod = dotted^
                break
        if best_mod.byte_length() > 0:
            return best_mod^
        var leaf = _strip_ext_name(basename(p))
        if leaf == "__init__":
            return basename(dirname(p))
        return leaf^

    def _is_base_module_level_decl(
        self, base: FrozenBaseImage, parent_decl_raw: UInt32
    ) -> Bool:
        if parent_decl_raw == INVALID_RAW_ID:
            return True
        if case .some(prec) = base.decl_record(parent_decl_raw):
            return (
                prec.kind == CoreDeclKind.MODULE.code
                or prec.kind == CoreDeclKind.PACKAGE.code
            )
        return False

    def _collect_base_module_decls(
        mut self,
        base_mod_id: UInt32,
        mut scope: ModuleScope,
        as_reexport: Bool,
        public_only: Bool,
    ):
        if not self.base_image:
            return
        var base = self.base_image.value()
        var decls = base.decls()
        for i in range(len(decls)):
            var d = decls[i]
            if d.module_id != base_mod_id:
                continue
            if (
                d.kind == CoreDeclKind.MODULE.code
                or d.kind == CoreDeclKind.PACKAGE.code
            ):
                continue
            if not self._is_base_module_level_decl(base, d.parent_decl):
                continue
            var nm = String(base.get_str(d.name_sym))
            if nm.byte_length() == 0:
                continue
            if public_only and is_internal_name(nm):
                continue
            if case .some(sym) = self._register_base_decl(d.decl_id):
                if sym.decl_kind == CoreDeclKind.EXTENSION.code:
                    scope.add_extension_decl(sym.decl_id)
                elif as_reexport:
                    scope.insert_reexport(sym.copy())
                else:
                    scope.insert_binding(sym.copy())

    def _append_base_imports_for_id(
        mut self,
        base_mod_id: UInt32,
        filter_internal: Bool,
        mut out: List[ParsedImport],
    ):
        if not self.base_image or base_mod_id == INVALID_RAW_ID:
            return
        var base = self.base_image.value()
        var imps = base.imports_for_module(base_mod_id)
        for i in range(len(imps)):
            var rec = imps[i]
            # Skip nested `lit.import` chain children (e.g. `import std.memory`
            # binds `std`, not top-level `memory`) and private imports.
            if (rec.flags & IMPORT_FLAG_NESTED) != UInt16(0) or (
                rec.flags & IMPORT_FLAG_PRIVATE
            ) != UInt16(0):
                continue
            var src_mod = String(base.get_str(rec.source_module_sym))
            var src_name = String(base.get_str(rec.source_name_sym))
            var exp_name = String(base.get_str(rec.export_name_sym))
            var rel = Int(rec.relative_level)
            var comps = _split_segments(src_mod)
            if (rec.flags & IMPORT_FLAG_MODULE) != UInt16(0):
                # Skip synthetic root self-import `lit.import 'std'`.
                if src_mod == "std" and exp_name == "std":
                    continue
                if exp_name.byte_length() == 0 or src_mod.byte_length() == 0:
                    continue
                if filter_internal and is_internal_name(exp_name):
                    continue
                var items = List[ParsedImportItem]()
                # has_alias=True makes `stub_target = target_mod` (`src_mod`).
                items.append(
                    ParsedImportItem(exp_name, exp_name, has_alias=True)
                )
                out.append(
                    ParsedImport(
                        ImportPath(rel, comps^),
                        is_from=False,
                        is_wildcard=False,
                        items=items^,
                    )
                )
            elif (rec.flags & IMPORT_FLAG_WILDCARD) != UInt16(
                0
            ) or src_name == "*":
                out.append(
                    ParsedImport(
                        ImportPath(rel, comps^),
                        is_from=True,
                        is_wildcard=True,
                        items=List[ParsedImportItem](),
                    )
                )
            else:
                if exp_name.byte_length() == 0:
                    continue
                if filter_internal and is_internal_name(exp_name):
                    continue
                var eff_src = (
                    src_name if src_name.byte_length() > 0 else exp_name
                )
                var items = List[ParsedImportItem]()
                items.append(
                    ParsedImportItem(
                        eff_src, exp_name, has_alias=(exp_name != eff_src)
                    )
                )
                out.append(
                    ParsedImport(
                        ImportPath(rel, comps^),
                        is_from=True,
                        is_wildcard=False,
                        items=items^,
                    )
                )

    def _base_imports_to_parsed_imports(
        mut self,
        base_mod_id: UInt32,
        init_mod_id: UInt32,
        filter_internal: Bool = False,
    ) -> List[ParsedImport]:
        var out = List[ParsedImport]()
        self._append_base_imports_for_id(base_mod_id, filter_internal, out)
        if init_mod_id != INVALID_RAW_ID and init_mod_id != base_mod_id:
            self._append_base_imports_for_id(init_mod_id, filter_internal, out)
        return out^

    def _insert_base_resolved_sym(
        self,
        mut scope: ModuleScope,
        var sym: ResolvedSymbol,
        is_package: Bool,
        is_prelude: Bool,
        prefer_over_auto_stub: Bool,
    ):
        if prefer_over_auto_stub:
            if case .some(existing) = scope.bindings.find(sym.name):
                if self._is_pure_auto_module_stub(existing):
                    try:
                        # Key was just confirmed present via `find`.
                        _ = scope.bindings.pop(sym.name)
                    except:
                        pass
        if is_prelude:
            scope.insert_reexport(sym^)
        elif is_package:
            scope.insert_reexport(sym.copy())
            scope.insert_binding(sym^)
        else:
            scope.insert_binding(sym^)

    def _resolve_base_scope_imports(
        mut self,
        mut db: QueryDb,
        mod_name: String,
        is_package: Bool,
        is_prelude: Bool,
        imports: List[ParsedImport],
        mut scope: ModuleScope,
    ) -> IndeterminateReason:
        for i in range(len(imports)):
            ref imp = imports[i]
            var target_mod: String
            try:
                target_mod = resolve_relative_module_name(
                    mod_name, is_package, imp.module_path
                )
            except:
                continue

            if not imp.is_from:
                if len(imp.items) > 0:
                    var item = imp.items[0].copy()
                    var stub_target = target_mod if item.has_alias else escape_segment_if_dotted(
                        item.source_name
                    )
                    if self._module_exists_anywhere(stub_target):
                        var stub = self._register_module_stub(
                            stub_target, item.alias_name
                        )
                        var is_child_sub = (
                            is_package
                            and stub_target
                            == join_child_mod(mod_name, item.alias_name)
                        )
                        if is_child_sub:
                            self._insert_base_resolved_sym(
                                scope, stub^, True, is_prelude, False
                            )
                        elif not is_prelude:
                            scope.insert_binding(stub^)
                continue

            if imp.is_wildcard:
                if target_mod == mod_name:
                    continue
                scope.add_import_edge(target_mod)
                var visited = Set[String]()
                visited.add(mod_name)
                var w_syms = List[ResolvedSymbol]()
                var w_exts = List[DeclId]()
                var wr = self._collect_wildcard_exports(
                    db, target_mod, visited, w_syms, w_exts, True
                )
                if (
                    wr == IndeterminateReason.CANCELLED
                    or wr == IndeterminateReason.FUEL_EXHAUSTED
                ):
                    return wr
                if wr != IndeterminateReason.NONE:
                    continue
                for si in range(len(w_syms)):
                    var s = w_syms[si].copy()
                    s.is_wildcard_import = True
                    if is_prelude and is_internal_name(
                        self.sym_interner.resolve(s.name)
                    ):
                        continue
                    self._insert_base_resolved_sym(
                        scope, s^, is_package, is_prelude, False
                    )
                for ex in range(len(w_exts)):
                    scope.add_extension_decl(w_exts[ex])
                continue

            var target_id = self._intern_mod_name(target_mod)
            for ii in range(len(imp.items)):
                var item = imp.items[ii].copy()
                if is_prelude and is_internal_name(item.alias_name):
                    continue
                var child_mod = join_child_mod(target_mod, item.source_name)
                if target_mod == mod_name or (
                    mod_name.startswith(String(target_mod, "."))
                    and imp.module_path.relative_level > 0
                    and len(imp.module_path.components) == 0
                ):
                    if self._module_exists_anywhere(child_mod):
                        scope.add_import_edge(child_mod)
                        var stub = self._register_module_stub(
                            child_mod, item.alias_name
                        )
                        self._insert_base_resolved_sym(
                            scope, stub^, is_package, is_prelude, False
                        )
                        continue
                    if target_mod == mod_name:
                        continue

                var src_sym = self.sym_interner.intern(item.source_name)
                var dst_sym = self.sym_interner.intern(item.alias_name)
                var ek = _resolve_export_key(target_id, src_sym)
                var e_res = db.fetch(ek, self)
                if e_res.is_indeterminate():
                    if (
                        e_res.reason == IndeterminateReason.CANCELLED
                        or e_res.reason == IndeterminateReason.FUEL_EXHAUSTED
                    ):
                        return e_res.reason
                    continue

                var found_any = False
                if case .some(cached) = self._export_cache.find(ek):
                    if len(cached) > 0:
                        found_any = True
                        for ei in range(len(cached)):
                            var s = cached[ei].copy()
                            s.name = dst_sym
                            s.is_wildcard_import = False
                            self._insert_base_resolved_sym(
                                scope, s^, is_package, is_prelude, True
                            )
                if not found_any and self._module_exists_anywhere(child_mod):
                    var stub = self._register_module_stub(
                        child_mod, item.alias_name
                    )
                    self._insert_base_resolved_sym(
                        scope, stub^, is_package, is_prelude, False
                    )
        return IndeterminateReason.NONE

    # upstream: Mojo/lib/MojoParser/SharedState.cpp:1184 (importBuiltinModules)
    # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:3372
    # Tier 1 query: strictly acyclic direct public decls + raw SEC_IMPORTS.
    def _eval_prelude_decls(
        mut self, mut db: QueryDb
    ) -> AnalysisResult[QueryPayload]:
        var mod_name_id = self._intern_mod_name(String(PRELUDE_MODULE_NAME))
        if not self.base_image or self.disable_builtins:
            var empty_scope = ModuleScope(
                ScopeKind.PRELUDE,
                String(PRELUDE_MODULE_NAME),
                has_prelude_fallback=False,
            )
            empty_scope.finalize_hash()
            self._module_imports[mod_name_id] = List[ParsedImport]()
            self._module_decls[mod_name_id] = empty_scope^
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(FNV1A_64_OFFSET_BASIS)
            )

        var b_res = db.read_input(_base_image_input_key())
        if not b_res.is_known():
            return AnalysisResult[QueryPayload].indeterminate(b_res.reason)

        self._ensure_base_index()
        var scope = ModuleScope(
            ScopeKind.PRELUDE,
            String(PRELUDE_MODULE_NAME),
            is_package=True,
            has_prelude_fallback=False,
        )

        # 1. Collect direct public decls in `std.prelude`, `std.prelude.__init__`,
        #    `std.builtin`, and `std.builtin.__init__` (preserves deprecated local
        #    aliases `OpaquePointer`, `MutOpaquePointer`, `ImmOpaquePointer`, `alloc`).
        var direct_roots = List[String]()
        direct_roots.append(String("std.prelude"))
        direct_roots.append(String("std.prelude.__init__"))
        direct_roots.append(String("std.builtin"))
        direct_roots.append(String("std.builtin.__init__"))
        var prel_mod_id = INVALID_RAW_ID
        var prel_init_mod_id = INVALID_RAW_ID
        for r in range(len(direct_roots)):
            if case .some(m_id) = self._base_mod_name_to_id.find(
                direct_roots[r]
            ):
                if r == 0:
                    scope.base_module_id = m_id
                    prel_mod_id = m_id
                elif r == 1:
                    prel_init_mod_id = m_id
                self._collect_base_module_decls(m_id, scope, True, True)

        # 2. Extract non-internal `SEC_IMPORTS` from `std.prelude` / `std.prelude.__init__`
        #    (filters `_alloc`, `_*OpaquePointer` private aliases).
        var base_imps = self._base_imports_to_parsed_imports(
            prel_mod_id, prel_init_mod_id, filter_internal=True
        )
        scope.finalize_hash()
        var h = scope.scope_hash ^ _hash_parsed_imports(base_imps)
        self._module_imports[mod_name_id] = base_imps^
        self._module_decls[mod_name_id] = scope^
        return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(h))

    # Tier 2 query: materialize `std.prelude` re-exports from Tier-1 decls + `_resolve_export`.
    def _eval_prelude_scope(
        mut self, mut db: QueryDb
    ) -> AnalysisResult[QueryPayload]:
        var mod_name_id = self._intern_mod_name(String(PRELUDE_MODULE_NAME))
        var md_res = db.fetch(_module_decls_key(mod_name_id), self)
        if md_res.is_indeterminate():
            return AnalysisResult[QueryPayload].indeterminate(md_res.reason)
        if md_res.is_failed():
            return AnalysisResult[QueryPayload].failed(md_res.diag_id)

        var scope_opt = self._module_decls.find(mod_name_id)
        if not scope_opt:
            return AnalysisResult[QueryPayload].indeterminate(
                IndeterminateReason.UNRESOLVED_IMPORT
            )
        var scope = scope_opt.value().copy()
        var imports = List[ParsedImport]()
        if case .some(raw_imps) = self._module_imports.find(mod_name_id):
            imports = raw_imps.copy()

        var err_r = self._resolve_base_scope_imports(
            db, String(PRELUDE_MODULE_NAME), True, True, imports, scope
        )
        if err_r != IndeterminateReason.NONE:
            return AnalysisResult[QueryPayload].indeterminate(err_r)

        scope.finalize_hash()
        var h = scope.scope_hash
        self._module_scopes[mod_name_id] = scope^
        return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(h))

    def _eval_item_tree(
        mut self, mut db: QueryDb, file_id: FileId
    ) -> AnalysisResult[QueryPayload]:
        var inp_res = db.read_input(_file_input_key(file_id))
        if not inp_res.is_known():
            return AnalysisResult[QueryPayload].indeterminate(inp_res.reason)

        var text_opt = self.vfs.read(file_id)
        if not text_opt:
            var empty_tree = ItemTree(file_id)
            self._item_trees[file_id] = empty_tree^
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(FNV1A_64_OFFSET_BASIS)
            )

        var text_arc = text_opt.value()
        ref src = text_arc.get().text()
        var gtree = parse_source(src, PARSE_LAZY_DECL)
        var local_interner = StringInterner()
        var tree = extract_item_tree_from_tree(file_id, gtree, local_interner)

        # Canonicalize every SymId from the file-local interner into `ShardedSymInterner`
        # so symbols and `DeclKey`s remain consistent across files and revisions.
        for i in range(len(tree.items)):
            var name_str = local_interner.resolve(tree.items[i].name)
            var global_name = self.sym_interner.intern(name_str)
            tree.items[i].name = global_name
            var new_path = List[SymId](capacity=len(tree.items[i].key.path))
            for p in range(len(tree.items[i].key.path)):
                var seg_str = local_interner.resolve(tree.items[i].key.path[p])
                new_path.append(self.sym_interner.intern(seg_str))
            tree.items[i].key = DeclKey(
                file_id, new_path, tree.items[i].key.disambiguator
            )
        tree.tree_hash = _canonicalize_item_tree_hash(tree)
        var h = tree.tree_hash
        self._green_trees[file_id] = gtree^
        self._item_trees[file_id] = tree^
        return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(h))

    def _resolve_module_spec_cached(
        mut self, mod_name: String
    ) -> Optional[ModuleSpec]:
        var ep = self.vfs.change_epoch()
        if (
            ep != self._spec_cache_epoch
            or self.working_dir != self._spec_cache_wd
            or len(self._module_spec_cache) > 4096
        ):
            var real_change = (
                ep != self._spec_cache_epoch
                or self.working_dir != self._spec_cache_wd
            )
            self._module_spec_cache.clear()
            if real_change:
                self._clear_mount_tracking()
            self._spec_cache_epoch = ep
            self._spec_cache_wd = self.working_dir.copy()
        if case .some(cached) = self._module_spec_cache.find(mod_name):
            if cached:
                return Optional(cached.value().copy())
            return None
        var res = resolve_module_spec(
            self.vfs,
            mod_name,
            self.include_roots,
            self.working_dir,
            self.disable_prebuilt,
        )
        if res:
            var out = res.value().copy()
            self._module_spec_cache[mod_name] = Optional(res.value().copy())
            return Optional(out^)
        self._module_spec_cache[mod_name] = None
        return None

    def _module_exists_anywhere(mut self, mod_name: String) -> Bool:
        if mod_name == PRELUDE_MODULE_NAME:
            return True
        if not self.disable_prebuilt and self._has_base_module(mod_name):
            return True
        var spec = self._resolve_module_spec_cached(mod_name)
        return spec.__bool__()

    def _populate_source_file_decls(
        mut self,
        mut db: QueryDb,
        file_id: FileId,
        mod_name: String,
        is_package: Bool,
        mut scope: ModuleScope,
        mut out_imports: List[ParsedImport],
    ) -> IndeterminateReason:
        self._file_to_mod_name[file_id] = mod_name
        self._sync_single_file_input(db, file_id)
        var it_res = db.fetch(_item_tree_key(file_id), self)
        if it_res.is_indeterminate():
            return it_res.reason
        if it_res.is_failed():
            return IndeterminateReason.UPSTREAM_ERROR

        # Register ALL top-level local declarations from `ItemTree` (including
        # module-private/internal `_foo` sibling functions, structs, aliases).
        if case .some(tree) = self._item_trees.find(file_id):
            var entries = tree.items.copy()
            for i in range(len(entries)):
                ref ent = entries[i]
                if ent.parent_idx >= 0 or ent.kind == ItemKind.IMPORT:
                    continue
                var sym = self._register_source_item(
                    file_id, Int32(i), ent, DeclId.INVALID, mod_name
                )
                if sym.decl_kind == CoreDeclKind.EXTENSION.code:
                    scope.add_extension_decl(sym.decl_id)
                else:
                    if is_package:
                        scope.insert_reexport(sym.copy())
                    scope.insert_binding(sym^)

        if case .some(gt) = self._green_trees.find(file_id):
            out_imports = parse_imports_from_cst(gt.arena[], gt.root)
        return IndeterminateReason.NONE

    # upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:1100 (createModuleState)
    # Tier 1 query: strictly acyclic own declarations, child stubs, and raw imports.
    def _eval_module_decls(
        mut self, mut db: QueryDb, mod_name_id: UInt32
    ) -> AnalysisResult[QueryPayload]:
        var mod_opt = self._mod_name_for_id(mod_name_id)
        if not mod_opt:
            return AnalysisResult[QueryPayload].indeterminate(
                IndeterminateReason.UNRESOLVED_IMPORT
            )
        var mod_name = mod_opt.value()

        # 1. Special handling for `std.prelude` (Tier 1 only — acyclic).
        if mod_name == PRELUDE_MODULE_NAME:
            return self._eval_prelude_decls(db)

        # 2. Check `FrozenBaseImage` (PRECOMPILED takes precedence over source).
        if not self.disable_prebuilt and self._has_base_module(mod_name):
            var b_res = db.read_input(_base_image_input_key())
            if not b_res.is_known():
                return AnalysisResult[QueryPayload].indeterminate(b_res.reason)
            self._ensure_base_index()
            var base_mod_id = self._base_mod_name_to_id.find(mod_name).value()
            var base = self.base_image.value()
            var mod_decl_raw = self._base_module_decl_id(base_mod_id)
            var is_pkg = False
            if case .some(drec) = base.decl_record(mod_decl_raw):
                is_pkg = drec.kind == CoreDeclKind.PACKAGE.code
            var scope = ModuleScope(
                ScopeKind.BASE_MODULE,
                mod_name,
                file_id=base_module_synthetic_file_id(base_mod_id),
                base_module_id=base_mod_id,
                is_package=is_pkg,
                has_prelude_fallback=True,
            )
            self._collect_base_module_decls(base_mod_id, scope, False, False)
            # Collect package `__init__` decls (including `_foo` like `std.ffi._Global`;
            # wildcard imports still filter leading-`_` via `is_visible_in_scope`).
            var init_mod_id = INVALID_RAW_ID
            var child_stubs = List[ResolvedSymbol]()
            if case .some(children) = self._base_mod_children.find(base_mod_id):
                for c in range(len(children)):
                    var cmid = children[c]
                    if case .some(cm) = base.module_record(cmid):
                        var cname = String(base.get_str(cm.name_sym))
                        var cfq = String(base.get_str(cm.qualified_name_sym))
                        if cname == "__init__":
                            init_mod_id = cmid
                            self._collect_base_module_decls(
                                cmid, scope, True, False
                            )
                        else:
                            child_stubs.append(
                                self._register_module_stub(cfq, cname)
                            )
            var base_imps = self._base_imports_to_parsed_imports(
                base_mod_id, init_mod_id, filter_internal=False
            )
            for si in range(len(child_stubs)):
                var stub = child_stubs[si].copy()
                if not (stub.name in scope.reexports) and not (
                    stub.name in scope.bindings
                ):
                    scope.insert_binding(stub^)
            scope.finalize_hash()
            var h = scope.scope_hash ^ _hash_parsed_imports(base_imps)
            self._module_imports[mod_name_id] = base_imps^
            self._module_decls[mod_name_id] = scope^
            return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(h))

        # 3. Resolve source module / source package / namespace dir via `VfsStore`.
        var spec_opt = self._resolve_module_spec_cached(mod_name)
        if not spec_opt:
            return AnalysisResult[QueryPayload].indeterminate(
                IndeterminateReason.UNRESOLVED_IMPORT
            )
        var spec = spec_opt.value().copy()
        var segs = _split_segments(mod_name)
        var pkg_name = String("")
        if spec.is_source_package() or spec.is_namespace():
            pkg_name = mod_name.copy()
        elif len(segs) > 1:
            for s in range(len(segs) - 1):
                if s > 0:
                    pkg_name.write(".")
                pkg_name.write(escape_segment_if_dotted(segs[s]))

        if spec.is_source_module():
            var fid = self.vfs.file_id_for_path(spec.path)
            var scope = ModuleScope(
                ScopeKind.SOURCE_MODULE,
                mod_name,
                file_id=fid,
                package_name=pkg_name,
                is_package=False,
                has_prelude_fallback=True,
            )
            var imports = List[ParsedImport]()
            var err_r = self._populate_source_file_decls(
                db, fid, mod_name, False, scope, imports
            )
            if err_r != IndeterminateReason.NONE:
                return AnalysisResult[QueryPayload].indeterminate(err_r)
            scope.finalize_hash()
            var h = scope.scope_hash ^ _hash_parsed_imports(imports)
            self._module_imports[mod_name_id] = imports^
            self._module_decls[mod_name_id] = scope^
            return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(h))

        if spec.is_package_like():
            var init_fid = FileId.INVALID
            if spec.is_source_package():
                init_fid = self.vfs.file_id_for_path(
                    spec.init_file_path(self.vfs)
                )
            var scope = ModuleScope(
                ScopeKind.SOURCE_MODULE,
                mod_name,
                file_id=init_fid,
                package_name=pkg_name,
                is_package=True,
                has_prelude_fallback=True,
            )
            var imports = List[ParsedImport]()
            if spec.is_source_package():
                var err_r = self._populate_source_file_decls(
                    db, init_fid, mod_name, True, scope, imports
                )
                if err_r != IndeterminateReason.NONE:
                    return AnalysisResult[QueryPayload].indeterminate(err_r)
            # Register direct child modules/subpackages (excluding `__init__`)
            # only where no own declaration already claims the name.
            var children = list_package_children(
                self.vfs,
                spec,
                self.include_roots,
                self.working_dir,
                self.disable_prebuilt,
            )
            for c in range(len(children)):
                var child_fq = join_child_mod(mod_name, children[c].name)
                var stub = self._register_module_stub(
                    child_fq, children[c].name
                )
                if not (stub.name in scope.reexports) and not (
                    stub.name in scope.bindings
                ):
                    scope.insert_binding(stub^)
            scope.finalize_hash()
            var h = scope.scope_hash ^ _hash_parsed_imports(imports)
            self._module_imports[mod_name_id] = imports^
            self._module_decls[mod_name_id] = scope^
            return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(h))

        return AnalysisResult[QueryPayload].indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )

    def _is_pure_auto_module_stub(self, syms: List[ResolvedSymbol]) -> Bool:
        if len(syms) == 0:
            return False
        for i in range(len(syms)):
            if (
                syms[i].source_kind != SYMBOL_ORIGIN_MODULE
                or syms[i].is_reexport
            ):
                return False
        return True

    # upstream: Mojo/lib/MojoParser/DeclResolver.cpp:1357 (importDeclFromModule)
    # Tier 2 query: demand-driven per-(module, symbol) export resolution so mutual
    # module imports (e.g. `max._driver.max_license.hal` <-> `device_function`)
    # never form false module-level cycles, while genuine re-export cycles
    # (`a` re-exports `X` from `b`, `b` re-exports `X` from `a`) still report CYCLE.
    def _eval_resolve_export(
        mut self, mut db: QueryDb, mod_name_id: UInt32, name_sym: SymId
    ) -> AnalysisResult[QueryPayload]:
        var qk = _resolve_export_key(mod_name_id, name_sym)
        var md_res = db.fetch(_module_decls_key(mod_name_id), self)
        if md_res.is_indeterminate():
            return AnalysisResult[QueryPayload].indeterminate(md_res.reason)
        if md_res.is_failed():
            return AnalysisResult[QueryPayload].failed(md_res.diag_id)

        var mod_opt = self._mod_name_for_id(mod_name_id)
        if not mod_opt:
            var empty0 = List[ResolvedSymbol]()
            var h0 = _hash_symbol_list(empty0)
            self._export_cache[qk] = empty0^
            return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(h0))
        var mod_name = mod_opt.value()
        var name_text = self.sym_interner.resolve(name_sym)

        # Snapshot decl scope and raw imports before any recursive `db.fetch`.
        var is_package = False
        var has_local = False
        var local_syms = List[ResolvedSymbol]()
        var in_reexports = False
        if case .some(dscope) = self._module_decls.find(mod_name_id):
            is_package = dscope.is_package
            in_reexports = name_sym in dscope.reexports
            if case .some(hits) = dscope.lookup_exported(
                name_sym, False, name_text
            ):
                has_local = True
                local_syms = hits.copy()

        # Step 1: Own declarations and `BASE_MODULE` / `PRELUDE` re-exports win
        # immediately (skipping pure synthesized child-module stubs so explicit
        # imports like `from .alpha import helper as sub` can shadow them).
        if has_local and (
            in_reexports or not self._is_pure_auto_module_stub(local_syms)
        ):
            collect_overload_group(local_syms)
            var h1 = _hash_symbol_list(local_syms)
            self._export_cache[qk] = local_syms^
            return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(h1))

        var imports = List[ParsedImport]()
        if case .some(raw_imps) = self._module_imports.find(mod_name_id):
            imports = raw_imps.copy()

        var out = List[ResolvedSymbol]()

        # Step 2: Explicit `from <target> import <src> [as <alias>]` matching `name_text`.
        for i in range(len(imports)):
            ref imp = imports[i]
            if not imp.is_from or imp.is_wildcard:
                continue
            var target_mod: String
            try:
                target_mod = resolve_relative_module_name(
                    mod_name, is_package, imp.module_path
                )
            except:
                continue
            for ii in range(len(imp.items)):
                var item = imp.items[ii].copy()
                if item.alias_name != name_text:
                    continue
                var child_mod = join_child_mod(target_mod, item.source_name)
                if target_mod == mod_name or (
                    mod_name.startswith(String(target_mod, "."))
                    and imp.module_path.relative_level > 0
                    and len(imp.module_path.components) == 0
                ):
                    if self._module_exists_anywhere(child_mod):
                        out.append(
                            self._register_module_stub(
                                child_mod, item.alias_name
                            )
                        )
                        collect_overload_group(out)
                        var h_sub = _hash_symbol_list(out)
                        self._export_cache[qk] = out^
                        return AnalysisResult[QueryPayload].known(
                            QueryPayload.from_u64(h_sub)
                        )
                    if target_mod == mod_name:
                        continue
                var target_id = self._intern_mod_name(target_mod)
                var src_sym = self.sym_interner.intern(item.source_name)
                var ek = _resolve_export_key(target_id, src_sym)
                var t_res = db.fetch(ek, self)
                if t_res.is_indeterminate():
                    if (
                        t_res.reason == IndeterminateReason.CYCLE
                        or t_res.reason == IndeterminateReason.CANCELLED
                        or t_res.reason == IndeterminateReason.FUEL_EXHAUSTED
                    ):
                        return AnalysisResult[QueryPayload].indeterminate(
                            t_res.reason
                        )
                    continue
                if case .some(cached) = self._export_cache.find(ek):
                    for ci in range(len(cached)):
                        var s = cached[ci].copy()
                        s.name = name_sym
                        s.is_wildcard_import = False
                        out.append(s^)
                if len(out) > 0:
                    collect_overload_group(out)
                    var h2 = _hash_symbol_list(out)
                    self._export_cache[qk] = out^
                    return AnalysisResult[QueryPayload].known(
                        QueryPayload.from_u64(h2)
                    )

        # Step 3: `import <target> [as <alias>]` matching `name_text`.
        for i in range(len(imports)):
            ref imp = imports[i]
            if imp.is_from or len(imp.items) == 0:
                continue
            var item = imp.items[0].copy()
            if item.alias_name != name_text:
                continue
            var target_mod: String
            try:
                target_mod = resolve_relative_module_name(
                    mod_name, is_package, imp.module_path
                )
            except:
                continue
            var stub_target = (
                target_mod if item.has_alias else escape_segment_if_dotted(
                    item.source_name
                )
            )
            if self._module_exists_anywhere(stub_target):
                out.append(
                    self._register_module_stub(stub_target, item.alias_name)
                )
                collect_overload_group(out)
                var h3 = _hash_symbol_list(out)
                self._export_cache[qk] = out^
                return AnalysisResult[QueryPayload].known(
                    QueryPayload.from_u64(h3)
                )

        # Step 4: Wildcard `from <target> import *` (excludes leading-`_` names).
        # Uses Tier-1 `_module_decls_key` + `visited_mods` so mutual wildcard cycles
        # (including `__extension` lookups) never trigger false `E_QUERY_CYCLE`,
        # while Step 2 explicit `from ... import X` cycles keep reporting `E_QUERY_CYCLE`.
        if not is_internal_name(name_text):
            var visited_mods = Set[String]()
            visited_mods.add(mod_name)
            for i in range(len(imports)):
                ref imp = imports[i]
                if not imp.is_from or not imp.is_wildcard:
                    continue
                var target_mod: String
                try:
                    target_mod = resolve_relative_module_name(
                        mod_name, is_package, imp.module_path
                    )
                except:
                    continue
                if target_mod == mod_name:
                    continue
                var w_r = self._resolve_wildcard_export(
                    db, target_mod, name_sym, name_text, visited_mods, out
                )
                if (
                    w_r == IndeterminateReason.CYCLE
                    or w_r == IndeterminateReason.CANCELLED
                    or w_r == IndeterminateReason.FUEL_EXHAUSTED
                ):
                    return AnalysisResult[QueryPayload].indeterminate(w_r)
                if len(out) > 0:
                    collect_overload_group(out)
                    var h4 = _hash_symbol_list(out)
                    self._export_cache[qk] = out^
                    return AnalysisResult[QueryPayload].known(
                        QueryPayload.from_u64(h4)
                    )

        # Step 5: Fallback to auto-generated child module stub or direct submodule.
        if has_local and len(local_syms) > 0:
            collect_overload_group(local_syms)
            var h5 = _hash_symbol_list(local_syms)
            self._export_cache[qk] = local_syms^
            return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(h5))

        var child_fq = join_child_mod(mod_name, name_text)
        if self._module_exists_anywhere(child_fq):
            out.append(self._register_module_stub(child_fq, name_text))

        collect_overload_group(out)
        var h = _hash_symbol_list(out)
        self._export_cache[qk] = out^
        return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(h))

    # upstream: Mojo/lib/MojoParser/DeclResolver.cpp:1506 (importWildcardDeclsFromModule)
    # Walks wildcard imports using only Tier-1 `_module_decls_key` and a local
    # `visited_mods` set so mutual wildcard cycles terminate without false
    # `E_QUERY_CYCLE` or stale intermediate cache entries. Explicit Step 2
    # re-exports still invoke `db.fetch(_resolve_export_key(...))` to preserve
    # genuine circular alias/re-export cycle diagnostics.
    def _resolve_wildcard_export(
        mut self,
        mut db: QueryDb,
        target_mod: String,
        name_sym: SymId,
        name_text: String,
        mut visited_mods: Set[String],
        mut out: List[ResolvedSymbol],
    ) -> IndeterminateReason:
        if target_mod in visited_mods:
            return IndeterminateReason.NONE
        visited_mods.add(target_mod)

        var target_id = self._intern_mod_name(target_mod)
        var md_res = db.fetch(_module_decls_key(target_id), self)
        if md_res.is_indeterminate():
            if (
                md_res.reason == IndeterminateReason.CANCELLED
                or md_res.reason == IndeterminateReason.FUEL_EXHAUSTED
            ):
                return md_res.reason
            return IndeterminateReason.NONE
        if md_res.is_failed():
            return IndeterminateReason.NONE

        var is_package = False
        var has_local = False
        var local_syms = List[ResolvedSymbol]()
        var in_reexports = False
        if case .some(dscope) = self._module_decls.find(target_id):
            is_package = dscope.is_package
            in_reexports = name_sym in dscope.reexports
            if case .some(hits) = dscope.lookup_exported(
                name_sym, True, name_text
            ):
                has_local = True
                local_syms = hits.copy()

        # Step 1: Own exported declarations / re-exports win immediately.
        if has_local and (
            in_reexports or not self._is_pure_auto_module_stub(local_syms)
        ):
            for hi in range(len(local_syms)):
                if is_visible_in_scope(local_syms[hi], False, True, name_text):
                    var s = local_syms[hi].copy()
                    s.is_wildcard_import = True
                    out.append(s^)
            if len(out) > 0:
                return IndeterminateReason.NONE

        var imports = List[ParsedImport]()
        if case .some(raw_imps) = self._module_imports.find(target_id):
            imports = raw_imps.copy()

        # Step 2: Explicit `from <sub_mod> import <src> [as <alias>]`.
        for i in range(len(imports)):
            ref imp = imports[i]
            if not imp.is_from or imp.is_wildcard:
                continue
            var sub_mod: String
            try:
                sub_mod = resolve_relative_module_name(
                    target_mod, is_package, imp.module_path
                )
            except:
                continue
            for ii in range(len(imp.items)):
                var item = imp.items[ii].copy()
                if item.alias_name != name_text:
                    continue
                var child_mod = join_child_mod(sub_mod, item.source_name)
                if sub_mod == target_mod or (
                    target_mod.startswith(String(sub_mod, "."))
                    and imp.module_path.relative_level > 0
                    and len(imp.module_path.components) == 0
                ):
                    if self._module_exists_anywhere(child_mod):
                        var stub = self._register_module_stub(
                            child_mod, item.alias_name
                        )
                        stub.is_wildcard_import = True
                        out.append(stub^)
                        return IndeterminateReason.NONE
                    if sub_mod == target_mod:
                        continue
                var sub_id = self._intern_mod_name(sub_mod)
                var src_sym = self.sym_interner.intern(item.source_name)
                var ek = _resolve_export_key(sub_id, src_sym)
                var s_res = db.fetch(ek, self)
                if s_res.is_indeterminate():
                    if (
                        s_res.reason == IndeterminateReason.CYCLE
                        or s_res.reason == IndeterminateReason.CANCELLED
                        or s_res.reason == IndeterminateReason.FUEL_EXHAUSTED
                    ):
                        return s_res.reason
                    continue
                if case .some(cached) = self._export_cache.find(ek):
                    for ci in range(len(cached)):
                        if is_visible_in_scope(
                            cached[ci], False, True, name_text
                        ):
                            var s = cached[ci].copy()
                            s.name = name_sym
                            s.is_wildcard_import = True
                            out.append(s^)
                if len(out) > 0:
                    return IndeterminateReason.NONE

        # Step 3: `import <sub_mod> [as <alias>]`.
        for i in range(len(imports)):
            ref imp = imports[i]
            if imp.is_from or len(imp.items) == 0:
                continue
            var item = imp.items[0].copy()
            if item.alias_name != name_text:
                continue
            var sub_mod: String
            try:
                sub_mod = resolve_relative_module_name(
                    target_mod, is_package, imp.module_path
                )
            except:
                continue
            var stub_target = (
                sub_mod if item.has_alias else escape_segment_if_dotted(
                    item.source_name
                )
            )
            if self._module_exists_anywhere(stub_target):
                var stub = self._register_module_stub(
                    stub_target, item.alias_name
                )
                stub.is_wildcard_import = True
                out.append(stub^)
                return IndeterminateReason.NONE

        # Step 4: Nested wildcard `from <sub_mod> import *` with shared `visited_mods`.
        for i in range(len(imports)):
            ref imp = imports[i]
            if not imp.is_from or not imp.is_wildcard:
                continue
            var sub_mod: String
            try:
                sub_mod = resolve_relative_module_name(
                    target_mod, is_package, imp.module_path
                )
            except:
                continue
            if sub_mod == target_mod:
                continue
            var sub_r = self._resolve_wildcard_export(
                db, sub_mod, name_sym, name_text, visited_mods, out
            )
            if (
                sub_r == IndeterminateReason.CYCLE
                or sub_r == IndeterminateReason.CANCELLED
                or sub_r == IndeterminateReason.FUEL_EXHAUSTED
            ):
                return sub_r
            if len(out) > 0:
                return IndeterminateReason.NONE

        return IndeterminateReason.NONE

    # upstream: Mojo/lib/MojoParser/DeclResolver.cpp:1943 (completeModuleScope / importModuleExtensions)
    # Collects all `__extension` decls declared directly in `target_mod` or
    # transitively re-exported via `from ... import *` (`stopOnFirstHit = false`).
    # Fetches only Tier-1 `_module_decls_key` to preserve cycle freedom.
    def _collect_module_extensions(
        mut self,
        mut db: QueryDb,
        target_mod: String,
        mut visited_mods: Set[String],
        mut out_exts: List[DeclId],
    ) -> IndeterminateReason:
        if target_mod in visited_mods:
            return IndeterminateReason.NONE
        visited_mods.add(target_mod)

        var target_id = self._intern_mod_name(target_mod)
        var md_res = db.fetch(_module_decls_key(target_id), self)
        if md_res.is_indeterminate():
            if (
                md_res.reason == IndeterminateReason.CANCELLED
                or md_res.reason == IndeterminateReason.FUEL_EXHAUSTED
            ):
                return md_res.reason
            return IndeterminateReason.NONE
        if md_res.is_failed():
            return IndeterminateReason.NONE

        var is_package = False
        if case .some(tscope) = self._module_decls.find(target_id):
            is_package = tscope.is_package
            for ex in range(len(tscope.extension_decls)):
                out_exts.append(tscope.extension_decls[ex])

        var imports = List[ParsedImport]()
        if case .some(raw_imps) = self._module_imports.find(target_id):
            imports = raw_imps.copy()

        for i in range(len(imports)):
            ref imp = imports[i]
            if not imp.is_from or not imp.is_wildcard:
                continue
            var sub_mod: String
            try:
                sub_mod = resolve_relative_module_name(
                    target_mod, is_package, imp.module_path
                )
            except:
                continue
            if sub_mod == target_mod:
                continue
            var sub_r = self._collect_module_extensions(
                db, sub_mod, visited_mods, out_exts
            )
            if (
                sub_r == IndeterminateReason.CANCELLED
                or sub_r == IndeterminateReason.FUEL_EXHAUSTED
            ):
                return sub_r
        return IndeterminateReason.NONE

    # upstream: Mojo/lib/MojoParser/DeclResolver.cpp:1506 (importWildcardDeclsFromModule)
    # Collects all non-internal public symbols exported by `target_mod` with a
    # `visited_mods` guard so mutual wildcard imports (`hal.plugins` <-> `base`)
    # never produce false cycles.
    def _collect_wildcard_exports(
        mut self,
        mut db: QueryDb,
        target_mod: String,
        mut visited_mods: Set[String],
        mut out_syms: List[ResolvedSymbol],
        mut out_exts: List[DeclId],
        is_root: Bool,
    ) -> IndeterminateReason:
        if target_mod in visited_mods:
            return IndeterminateReason.NONE
        visited_mods.add(target_mod)

        var target_id = self._intern_mod_name(target_mod)
        var md_res = db.fetch(_module_decls_key(target_id), self)
        if md_res.is_indeterminate():
            if is_root or (
                md_res.reason == IndeterminateReason.CANCELLED
                or md_res.reason == IndeterminateReason.FUEL_EXHAUSTED
            ):
                return md_res.reason
            return IndeterminateReason.NONE
        if md_res.is_failed():
            return IndeterminateReason.NONE

        var is_package = False
        if case .some(tscope) = self._module_decls.find(target_id):
            is_package = tscope.is_package
            var tnames = tscope.all_names()
            for ni in range(len(tnames)):
                var sym_id = tnames[ni]
                var nm_text = self.sym_interner.resolve(sym_id)
                if is_internal_name(nm_text):
                    continue
                if case .some(exps) = tscope.lookup_exported(
                    sym_id, True, nm_text
                ):
                    for ei in range(len(exps)):
                        var s = exps[ei].copy()
                        s.is_wildcard_import = True
                        out_syms.append(s^)
            for ex in range(len(tscope.extension_decls)):
                out_exts.append(tscope.extension_decls[ex])

        var imports = List[ParsedImport]()
        if case .some(raw_imps) = self._module_imports.find(target_id):
            imports = raw_imps.copy()

        # Re-export non-internal explicit imports of `target_mod`.
        for i in range(len(imports)):
            ref imp = imports[i]
            if not imp.is_from:
                continue
            var sub_mod: String
            try:
                sub_mod = resolve_relative_module_name(
                    target_mod, is_package, imp.module_path
                )
            except:
                continue
            if imp.is_wildcard:
                if sub_mod == target_mod:
                    continue
                var sub_r = self._collect_wildcard_exports(
                    db, sub_mod, visited_mods, out_syms, out_exts, False
                )
                if (
                    sub_r == IndeterminateReason.CANCELLED
                    or sub_r == IndeterminateReason.FUEL_EXHAUSTED
                ):
                    return sub_r
                continue
            for ii in range(len(imp.items)):
                var item = imp.items[ii].copy()
                if is_internal_name(item.alias_name):
                    continue
                var src_sym = self.sym_interner.intern(item.source_name)
                var dst_sym = self.sym_interner.intern(item.alias_name)
                var child_mod = join_child_mod(sub_mod, item.source_name)
                if sub_mod == target_mod and self._module_exists_anywhere(
                    child_mod
                ):
                    var stub = self._register_module_stub(
                        child_mod, item.alias_name
                    )
                    stub.is_wildcard_import = True
                    out_syms.append(stub^)
                    continue
                var sub_id = self._intern_mod_name(sub_mod)
                var ek = _resolve_export_key(sub_id, src_sym)
                var s_res = db.fetch(ek, self)
                if s_res.is_indeterminate():
                    if (
                        s_res.reason == IndeterminateReason.CANCELLED
                        or s_res.reason == IndeterminateReason.FUEL_EXHAUSTED
                    ):
                        return s_res.reason
                    continue
                if case .some(cached) = self._export_cache.find(ek):
                    for ci in range(len(cached)):
                        if is_visible_in_scope(
                            cached[ci], False, True, item.alias_name
                        ):
                            var s = cached[ci].copy()
                            s.name = dst_sym
                            s.is_wildcard_import = True
                            out_syms.append(s^)

        return IndeterminateReason.NONE

    # upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:830 (importModuleState)
    # Fully populated `ModuleScope` built strictly from Tier-1 `_module_decls`
    # and Tier-2 `_resolve_export` queries (never recursively fetches another
    # module's full `_module_scope`).
    def _eval_module_scope(
        mut self, mut db: QueryDb, mod_name_id: UInt32
    ) -> AnalysisResult[QueryPayload]:
        var mod_opt = self._mod_name_for_id(mod_name_id)
        if not mod_opt:
            return AnalysisResult[QueryPayload].indeterminate(
                IndeterminateReason.UNRESOLVED_IMPORT
            )
        var mod_name = mod_opt.value()

        if mod_name == PRELUDE_MODULE_NAME:
            return self._eval_prelude_scope(db)

        var md_res = db.fetch(_module_decls_key(mod_name_id), self)
        if md_res.is_indeterminate():
            return AnalysisResult[QueryPayload].indeterminate(md_res.reason)
        if md_res.is_failed():
            return AnalysisResult[QueryPayload].failed(md_res.diag_id)

        var scope_opt = self._module_decls.find(mod_name_id)
        if not scope_opt:
            return AnalysisResult[QueryPayload].indeterminate(
                IndeterminateReason.UNRESOLVED_IMPORT
            )
        var scope = scope_opt.value().copy()
        if scope.kind == ScopeKind.BASE_MODULE:
            var base_imports = List[ParsedImport]()
            if case .some(raw_base_imps) = self._module_imports.find(
                mod_name_id
            ):
                base_imports = raw_base_imps.copy()
            var err_b = self._resolve_base_scope_imports(
                db, mod_name, scope.is_package, False, base_imports, scope
            )
            if err_b != IndeterminateReason.NONE:
                return AnalysisResult[QueryPayload].indeterminate(err_b)
            scope.finalize_hash()
            var h_base = scope.scope_hash
            self._module_scopes[mod_name_id] = scope^
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(h_base)
            )

        var imports = List[ParsedImport]()
        if case .some(raw_imps) = self._module_imports.find(mod_name_id):
            imports = raw_imps.copy()
        var file_path = self.vfs.path_for_file_id(scope.file_id).or_else(
            String("<unknown>")
        )
        var is_package = scope.is_package

        for i in range(len(imports)):
            ref imp = imports[i]
            var target_mod: String
            try:
                target_mod = resolve_relative_module_name(
                    mod_name, is_package, imp.module_path
                )
            except err:
                _ = self._emit_diag(
                    db,
                    Severity.ERROR,
                    String("E_INVALID_IMPORT"),
                    String(err),
                    file_path,
                    imp.byte_offset,
                )
                continue

            if not imp.is_from:
                scope.add_import_edge(target_mod)
                var _amb_msg = diagnose_module_lookup(
                    self.vfs,
                    target_mod,
                    self.include_roots,
                    self.working_dir,
                    self.disable_prebuilt,
                )
                if _amb_msg.byte_length() > 0:
                    _ = self._emit_diag(
                        db,
                        Severity.ERROR,
                        String("E_UNRESOLVED_IMPORT"),
                        _amb_msg,
                        file_path,
                        imp.byte_offset,
                    )
                    continue
                var target_id = self._intern_mod_name(target_mod)
                var t_res = db.fetch(_module_decls_key(target_id), self)
                if t_res.is_indeterminate():
                    if (
                        t_res.reason == IndeterminateReason.CANCELLED
                        or t_res.reason == IndeterminateReason.FUEL_EXHAUSTED
                    ):
                        return AnalysisResult[QueryPayload].indeterminate(
                            t_res.reason
                        )
                    var missing_seg = self.first_missing_module_segment(
                        target_mod
                    )
                    _ = self._emit_diag(
                        db,
                        Severity.ERROR,
                        String("E_UNRESOLVED_IMPORT"),
                        String(t"unable to locate module '{missing_seg}'"),
                        file_path,
                        imp.byte_offset,
                    )
                    continue
                if len(imp.items) > 0:
                    var item = imp.items[0].copy()
                    var stub_target = target_mod if item.has_alias else escape_segment_if_dotted(
                        item.source_name
                    )
                    var stub = self._register_module_stub(
                        stub_target, item.alias_name
                    )
                    scope.insert_binding(stub^)
                continue

            if imp.is_wildcard:
                if target_mod == mod_name:
                    continue
                scope.add_import_edge(target_mod)
                var _amb_w = diagnose_module_lookup(
                    self.vfs,
                    target_mod,
                    self.include_roots,
                    self.working_dir,
                    self.disable_prebuilt,
                )
                if _amb_w.byte_length() > 0:
                    _ = self._emit_diag(
                        db,
                        Severity.ERROR,
                        String("E_UNRESOLVED_IMPORT"),
                        _amb_w,
                        file_path,
                        imp.byte_offset,
                    )
                    continue
                var visited = Set[String]()
                visited.add(mod_name)
                var w_syms = List[ResolvedSymbol]()
                var w_exts = List[DeclId]()
                var wr = self._collect_wildcard_exports(
                    db, target_mod, visited, w_syms, w_exts, True
                )
                if (
                    wr == IndeterminateReason.CANCELLED
                    or wr == IndeterminateReason.FUEL_EXHAUSTED
                ):
                    return AnalysisResult[QueryPayload].indeterminate(wr)
                if wr != IndeterminateReason.NONE:
                    var missing_seg = self.first_missing_module_segment(
                        target_mod
                    )
                    _ = self._emit_diag(
                        db,
                        Severity.ERROR,
                        String("E_UNRESOLVED_IMPORT"),
                        String(t"unable to locate module '{missing_seg}'"),
                        file_path,
                        imp.byte_offset,
                    )
                    continue
                for si in range(len(w_syms)):
                    var s = w_syms[si].copy()
                    s.is_wildcard_import = True
                    if is_package:
                        scope.insert_reexport(s^)
                    else:
                        scope.insert_binding(s^)
                for ex in range(len(w_exts)):
                    scope.add_extension_decl(w_exts[ex])
                continue

            # Explicit `from <target_mod> import a, b as c`
            var target_id = self._intern_mod_name(target_mod)
            var checked_target = False
            var target_missing = False
            for ii in range(len(imp.items)):
                var item = imp.items[ii].copy()
                var child_mod = join_child_mod(target_mod, item.source_name)
                if target_mod == mod_name or (
                    mod_name.startswith(String(target_mod, "."))
                    and imp.module_path.relative_level > 0
                    and len(imp.module_path.components) == 0
                ):
                    if self._module_exists_anywhere(child_mod):
                        scope.add_import_edge(child_mod)
                        var stub = self._register_module_stub(
                            child_mod, item.alias_name
                        )
                        if is_package:
                            scope.insert_reexport(stub.copy())
                        scope.insert_binding(stub^)
                        continue
                    if target_mod == mod_name:
                        continue

                if not checked_target:
                    checked_target = True
                    scope.add_import_edge(target_mod)
                    var _amb_f = diagnose_module_lookup(
                        self.vfs,
                        target_mod,
                        self.include_roots,
                        self.working_dir,
                        self.disable_prebuilt,
                    )
                    if _amb_f.byte_length() > 0:
                        _ = self._emit_diag(
                            db,
                            Severity.ERROR,
                            String("E_UNRESOLVED_IMPORT"),
                            _amb_f,
                            file_path,
                            imp.byte_offset,
                        )
                        target_missing = True
                        break
                    var td_res = db.fetch(_module_decls_key(target_id), self)
                    if td_res.is_indeterminate():
                        if (
                            td_res.reason == IndeterminateReason.CANCELLED
                            or td_res.reason
                            == IndeterminateReason.FUEL_EXHAUSTED
                        ):
                            return AnalysisResult[QueryPayload].indeterminate(
                                td_res.reason
                            )
                        var missing_seg = self.first_missing_module_segment(
                            target_mod
                        )
                        _ = self._emit_diag(
                            db,
                            Severity.ERROR,
                            String("E_UNRESOLVED_IMPORT"),
                            String(t"unable to locate module '{missing_seg}'"),
                            file_path,
                            imp.byte_offset,
                        )
                        target_missing = True
                        break
                    var visited_exts = Set[String]()
                    var w_exts = List[DeclId]()
                    var ex_r = self._collect_module_extensions(
                        db, target_mod, visited_exts, w_exts
                    )
                    if (
                        ex_r == IndeterminateReason.CANCELLED
                        or ex_r == IndeterminateReason.FUEL_EXHAUSTED
                    ):
                        return AnalysisResult[QueryPayload].indeterminate(ex_r)
                    for ex in range(len(w_exts)):
                        scope.add_extension_decl(w_exts[ex])
            if target_missing:
                continue

            for ii in range(len(imp.items)):
                var item = imp.items[ii].copy()
                var child_mod = join_child_mod(target_mod, item.source_name)
                if target_mod == mod_name or (
                    mod_name.startswith(String(target_mod, "."))
                    and imp.module_path.relative_level > 0
                    and len(imp.module_path.components) == 0
                ):
                    continue
                var src_sym = self.sym_interner.intern(item.source_name)
                var dst_sym = self.sym_interner.intern(item.alias_name)
                var ek = _resolve_export_key(target_id, src_sym)
                var e_res = db.fetch(ek, self)
                if e_res.is_indeterminate():
                    if e_res.reason == IndeterminateReason.CYCLE:
                        _ = self._emit_diag(
                            db,
                            Severity.ERROR,
                            String("E_IMPORT_CYCLE"),
                            String(
                                t"cyclic import detected while importing"
                                t" '{target_mod}.{item.source_name}' from"
                                t" '{mod_name}'"
                            ),
                            file_path,
                            imp.byte_offset,
                        )
                        return AnalysisResult[QueryPayload].indeterminate(
                            IndeterminateReason.CYCLE
                        )
                    if (
                        e_res.reason == IndeterminateReason.CANCELLED
                        or e_res.reason == IndeterminateReason.FUEL_EXHAUSTED
                    ):
                        return AnalysisResult[QueryPayload].indeterminate(
                            e_res.reason
                        )

                var found_any = False
                if case .some(cached) = self._export_cache.find(ek):
                    if len(cached) > 0:
                        found_any = True
                        for ei in range(len(cached)):
                            var s = cached[ei].copy()
                            s.name = dst_sym
                            s.is_wildcard_import = False
                            if is_package:
                                scope.insert_reexport(s.copy())
                            scope.insert_binding(s^)

                if not found_any and self._module_exists_anywhere(child_mod):
                    var stub = self._register_module_stub(
                        child_mod, item.alias_name
                    )
                    if is_package:
                        scope.insert_reexport(stub.copy())
                    scope.insert_binding(stub^)
                    found_any = True

                if not found_any:
                    _ = self._emit_diag(
                        db,
                        Severity.ERROR,
                        String("E_UNKNOWN_IMPORT_MEMBER"),
                        String(
                            t"module '{target_mod}' does not contain"
                            t" '{item.source_name}'"
                        ),
                        file_path,
                        imp.byte_offset,
                    )

        scope.finalize_hash()
        var h = scope.scope_hash
        self._module_scopes[mod_name_id] = scope^
        return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(h))

    def _eval_resolve_path(
        mut self, mut db: QueryDb, mod_name_id: UInt32, name_sym: SymId
    ) -> AnalysisResult[QueryPayload]:
        var qk = _resolve_path_key(mod_name_id, name_sym)
        var ms_res = db.fetch(_module_scope_key(mod_name_id), self)
        if ms_res.is_indeterminate():
            return AnalysisResult[QueryPayload].indeterminate(ms_res.reason)
        if ms_res.is_failed():
            return AnalysisResult[QueryPayload].failed(ms_res.diag_id)

        var out = List[ResolvedSymbol]()
        var need_prelude = False
        if case .some(scope) = self._module_scopes.find(mod_name_id):
            if case .some(local_hits) = scope.lookup_local(name_sym):
                out = local_hits.copy()
            elif (
                scope.has_prelude_fallback
                and scope.kind != ScopeKind.PRELUDE
                and scope.name != PRELUDE_MODULE_NAME
            ):
                need_prelude = True

        if need_prelude:
            var prel_id = self._intern_mod_name(String(PRELUDE_MODULE_NAME))
            var p_res = db.fetch(_module_scope_key(prel_id), self)
            if p_res.is_indeterminate():
                return AnalysisResult[QueryPayload].indeterminate(p_res.reason)
            if case .some(pscope) = self._module_scopes.find(prel_id):
                var nm_text = self.sym_interner.resolve(name_sym)
                if case .some(phits) = pscope.lookup_exported(
                    name_sym, True, nm_text
                ):
                    out = phits.copy()

        collect_overload_group(out)
        var h = _hash_symbol_list(out)
        self._resolve_cache[qk] = out^
        return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(h))

    # upstream: Mojo/lib/MojoParser/DeclResolver.cpp:331 (attachDeclToParentNameTable)
    def _eval_lookup_member(
        mut self, mut db: QueryDb, owner_decl_id: DeclId, member_sym: SymId
    ) -> AnalysisResult[QueryPayload]:
        var qk = _lookup_member_key(owner_decl_id, member_sym)
        var bind_opt = self._decl_bindings.find(owner_decl_id)
        if not bind_opt:
            var empty = List[ResolvedSymbol]()
            var h = _hash_symbol_list(empty)
            self._member_cache[qk] = empty^
            return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(h))

        var bind = bind_opt.value().copy()
        var member_name = self.sym_interner.resolve(member_sym)
        var out = List[ResolvedSymbol]()

        if bind.base_decl_idx != INVALID_RAW_ID and self.base_image:
            var b_res = db.read_input(_base_image_input_key())
            if not b_res.is_known():
                return AnalysisResult[QueryPayload].indeterminate(b_res.reason)
            var base = self.base_image.value()
            var target_decl_idx = bind.base_decl_idx
            var hops = 0
            # Follow alias chains (e.g. `Int -> SIMD[DType.int64, 1]`) with cycle cap.
            while hops < 8:
                var d_opt = base.decl_record(target_decl_idx)
                if not d_opt:
                    break
                var drec = d_opt.value()
                if drec.kind != CoreDeclKind.ALIAS.code:
                    break
                var ty_opt = base.type_record(drec.type_id)
                if not ty_opt:
                    break
                var trec = ty_opt.value()
                var tk = CoreTypeKind(trec.kind)
                if (
                    tk == CoreTypeKind.STRUCT
                    or tk == CoreTypeKind.TRAIT
                    or tk == CoreTypeKind.ENUM
                    or tk == CoreTypeKind.UNION
                    or tk == CoreTypeKind.ALIAS_REF
                ) and trec.decl_id != INVALID_RAW_ID:
                    if trec.decl_id == target_decl_idx:
                        break
                    target_decl_idx = trec.decl_id
                    hops += 1
                    continue
                if tk == CoreTypeKind.SIMD and trec.decl_id != INVALID_RAW_ID:
                    target_decl_idx = trec.decl_id
                    hops += 1
                    continue
                break

            if case .some(owner_rec) = base.decl_record(target_decl_idx):
                if (
                    owner_rec.kind == CoreDeclKind.MODULE.code
                    or owner_rec.kind == CoreDeclKind.PACKAGE.code
                ):
                    self._ensure_base_index()
                    var cands = base.lookup_decls_by_name(
                        owner_rec.module_id, member_name
                    )
                    for i in range(len(cands)):
                        var did = cands[i].raw
                        if case .some(cd) = base.decl_record(did):
                            if self._is_base_module_level_decl(
                                base, cd.parent_decl
                            ) and (
                                cd.kind != CoreDeclKind.MODULE.code
                                and cd.kind != CoreDeclKind.PACKAGE.code
                            ):
                                if case .some(sym) = self._register_base_decl(
                                    did
                                ):
                                    out.append(sym.copy())
                    if len(out) == 0 and bind.module_name.byte_length() > 0:
                        var bmid = self._intern_mod_name(bind.module_name)
                        var bek = _resolve_export_key(bmid, member_sym)
                        var ber = db.fetch(bek, self)
                        if ber.is_indeterminate():
                            return AnalysisResult[QueryPayload].indeterminate(
                                ber.reason
                            )
                        if case .some(bhits) = self._export_cache.find(bek):
                            out = bhits.copy()
                    if len(out) == 0:
                        if case .some(children) = self._base_mod_children.find(
                            owner_rec.module_id
                        ):
                            for c in range(len(children)):
                                if case .some(cm) = base.module_record(
                                    children[c]
                                ):
                                    if base.get_str(cm.name_sym) == member_name:
                                        var cfq = String(
                                            base.get_str(cm.qualified_name_sym)
                                        )
                                        out.append(
                                            self._register_module_stub(
                                                cfq, member_name
                                            )
                                        )
                else:
                    # Methods, nested aliases/types, and enum/union members.
                    var cands = base.lookup_decls_by_name(
                        owner_rec.module_id, member_name
                    )
                    for i in range(len(cands)):
                        var did = cands[i].raw
                        if case .some(cd) = base.decl_record(did):
                            if cd.parent_decl == target_decl_idx:
                                if case .some(sym) = self._register_base_decl(
                                    did
                                ):
                                    out.append(sym.copy())
                    # Fields stored in `owner_rec`'s field slice.
                    var flds = base.decl_fields(target_decl_idx)
                    for fi in range(len(flds)):
                        var fname = base.get_str(flds[fi].name_sym)
                        if fname == member_name:
                            out.append(
                                self._register_base_field(
                                    owner_decl_id,
                                    target_decl_idx,
                                    owner_rec.module_id,
                                    UInt32(fi),
                                    String(fname),
                                )
                            )
        elif (
            bind.decl_kind == CoreDeclKind.MODULE.code
            or bind.decl_kind == CoreDeclKind.PACKAGE.code
        ) and bind.module_name.byte_length() > 0:
            var mid = self._intern_mod_name(bind.module_name)
            var ek = _resolve_export_key(mid, member_sym)
            var e_res = db.fetch(ek, self)
            if e_res.is_indeterminate():
                return AnalysisResult[QueryPayload].indeterminate(e_res.reason)
            if case .some(hits) = self._export_cache.find(ek):
                out = hits.copy()
        elif bind.file_id.is_valid() and bind.item_idx >= 0:
            var it_res = db.fetch(_item_tree_key(bind.file_id), self)
            if it_res.is_indeterminate():
                return AnalysisResult[QueryPayload].indeterminate(it_res.reason)
            if case .some(tree) = self._item_trees.find(bind.file_id):
                var child_idxs = tree.find_by_name(
                    member_sym, Int(bind.item_idx)
                )
                for ci in range(len(child_idxs)):
                    var cidx = child_idxs[ci]
                    var sym = self._register_source_item(
                        bind.file_id,
                        Int32(cidx),
                        tree.items[cidx],
                        owner_decl_id,
                        bind.module_name,
                    )
                    out.append(sym^)
                # Also gather methods from same-file `extension <OwnerName>:`.
                var owner_name_sym = bind.name_sym
                var ext_indices = List[Int]()
                for i in range(len(tree.items)):
                    if (
                        tree.items[i].parent_idx < 0
                        and tree.items[i].kind == ItemKind.EXTENSION
                        and tree.items[i].name == owner_name_sym
                    ):
                        ext_indices.append(i)
                for ei in range(len(ext_indices)):
                    var e_children = tree.find_by_name(
                        member_sym, ext_indices[ei]
                    )
                    for ci in range(len(e_children)):
                        var cidx = e_children[ci]
                        var sym = self._register_source_item(
                            bind.file_id,
                            Int32(cidx),
                            tree.items[cidx],
                            owner_decl_id,
                            bind.module_name,
                        )
                        out.append(sym^)

        collect_overload_group(out)
        var h = _hash_symbol_list(out)
        self._member_cache[qk] = out^
        return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(h))

    def eval_query(
        mut self, mut db: QueryDb, key: QueryKey
    ) -> AnalysisResult[QueryPayload]:
        """Dispatch demand-driven resolution queries executed by `QueryDb.fetch`.
        """
        if key.kind == QUERY_KIND_ITEM_TREE:
            return self._eval_item_tree(db, FileId(UInt32(key.raw_id)))
        if key.kind == QUERY_KIND_MODULE_DECLS:
            return self._eval_module_decls(db, UInt32(key.raw_id))
        if key.kind == QUERY_KIND_RESOLVE_EXPORT:
            return self._eval_resolve_export(
                db, UInt32(key.raw_id), SymId(UInt32(key.sub_id))
            )
        if key.kind == QUERY_KIND_MODULE_SCOPE:
            return self._eval_module_scope(db, UInt32(key.raw_id))
        if key.kind == QUERY_KIND_RESOLVE_PATH:
            return self._eval_resolve_path(
                db, UInt32(key.raw_id), SymId(UInt32(key.sub_id))
            )
        if key.kind == QUERY_KIND_LOOKUP_MEMBER:
            return self._eval_lookup_member(
                db, DeclId(UInt32(key.raw_id)), SymId(UInt32(key.sub_id))
            )
        return AnalysisResult[QueryPayload].indeterminate(
            IndeterminateReason.UNSUPPORTED_OP
        )


struct ResolverContext(Deinitable, not Movable):
    """Owns resolution state (`VfsStore`, `FrozenBaseImage`, interners, `QueryDb`).
    """

    var state: _ResolverState
    var db: QueryDb

    def __init__(
        out self,
        var vfs: VfsStore,
        base_image: Optional[FrozenBaseImage] = None,
        var include_roots: List[String] = List[String](),
        working_dir: String = "",
        disable_prebuilt: Bool = False,
        disable_builtins: Bool = False,
        cancel_token: CancelToken = CancelToken.none(),
    ):
        self.state = _ResolverState(
            vfs^,
            base_image,
            include_roots^,
            working_dir,
            disable_prebuilt,
            disable_builtins,
        )
        self.db = QueryDb(cancel_token=cancel_token)

    def add_include_root(mut self, root: String):
        if root.byte_length() > 0:
            self.state.include_roots.append(root)
            self.state._module_spec_cache.clear()
            self.state._clear_mount_tracking()

    def set_working_dir(mut self, dir_path: String):
        if self.state.working_dir != dir_path:
            self.state.working_dir = dir_path
            self.state._clear_mount_tracking()

    def record_and_check_import_mount(
        mut self,
        mod_name: String,
        file_path: String,
        byte_offset: UInt32,
        line: UInt32,
        col: UInt32,
    ):
        """Record canonical realpath for imported segments and warn on dual mounts.

        # upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:370-454
        # upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:1049-1054,1108-1111
        """
        if mod_name.byte_length() == 0:
            return
        # Ensure spec cache epoch/wd sync happens before checking origins.
        var _ = self.state._resolve_module_spec_cached(mod_name)
        var bs = mod_name.as_bytes()
        var n = len(bs)
        var in_bt = False
        for i in range(n + 1):
            if i < n and bs[i] == UInt8(ord("`")):
                in_bt = not in_bt
                continue
            if i != n and (bs[i] != UInt8(ord(".")) or in_bt):
                continue
            if i == 0:
                continue
            var prefix = String(mod_name[byte=:i])
            var spec_opt = self.state._resolve_module_spec_cached(prefix)
            if not spec_opt:
                continue
            ref spec = spec_opt.value()
            if spec.is_namespace() or spec.is_precompiled():
                continue
            var canon = spec.canonical_path(self.state.vfs)
            if canon.byte_length() == 0:
                continue
            if case .some(
                ref origin
            ) = self.state._origins_by_canonical_path.find(canon):
                if origin.canonical_mount != prefix:
                    var site_key = String(
                        file_path, ":", String(byte_offset), ":", prefix
                    )
                    if site_key not in self.state._warned_alias_sites:
                        self.state._warned_alias_sites.add(site_key^)
                        var kind_word = String(
                            "module"
                        ) if spec.is_source_module() else String("package")
                        var notes = List[DiagNote]()
                        notes.append(
                            DiagNote(
                                String(
                                    "'",
                                    origin.canonical_mount,
                                    (
                                        "' is the name used in error messages"
                                        " and debug info"
                                    ),
                                ),
                                TextSpan(
                                    origin.first_file_path,
                                    origin.first_byte_offset,
                                    origin.first_byte_offset,
                                    origin.first_line,
                                    origin.first_col,
                                ),
                            )
                        )
                        _ = self.state._emit_diag(
                            self.db,
                            Severity.WARNING,
                            String("W_DUAL_MOUNT_IMPORT"),
                            String(
                                "'",
                                prefix,
                                "' and '",
                                origin.canonical_mount,
                                "' name the same ",
                                kind_word,
                                (
                                    "; remove the duplicate import root or file"
                                    " that reaches it twice"
                                ),
                            ),
                            file_path,
                            byte_offset,
                            line,
                            col,
                            notes^,
                        )
                    # First aliased segment wins; do not descend into child segments.
                    break
            else:
                self.state._origins_by_canonical_path[canon] = _ModuleOrigin(
                    canon,
                    prefix,
                    spec.is_source_module(),
                    file_path,
                    byte_offset,
                    line,
                    col,
                )

    def set_base_image(mut self, image: FrozenBaseImage):
        self.state.base_image = Optional(image)
        self.state._base_indexed = False
        self.state._base_mod_name_to_id.clear()
        self.state._base_mod_children.clear()
        self.state._module_decls.clear()
        self.state._module_imports.clear()
        self.state._export_cache.clear()
        self.state._module_spec_cache.clear()
        self.state._clear_mount_tracking()
        var bkey = _base_image_input_key()
        var bh = ValueHash.from_pair(
            image.header().payload_checksum, image.header().source_checksum
        )
        _ = self.db.set_input(
            bkey, bh, QueryDurability.HIGH, QueryPayload.empty()
        )
        self.state._base_input_synced = True
        self.state._fast_cache_rev = UInt64(0)
        self.state._fast_resolve_keys.clear()
        self.state._fast_member_keys.clear()
        self.state._fast_export_keys.clear()
        self.state._fast_scope_ids.clear()

    def set_cancel_token(mut self, token: CancelToken):
        self.db.set_cancel_token(token)

    def sym_name(self, id: SymId) -> String:
        return self.state.sym_interner.resolve(id)

    def intern_sym(self, text: StringSpan[_]) -> SymId:
        return self.state.sym_interner.intern(text)

    def open_overlay(mut self, path: String, text: String) -> FileId:
        var fid = self.state.vfs.open_overlay(path, text)
        self.state._sync_single_file_input(self.db, fid)
        return fid

    def update_overlay(mut self, file_id: FileId, text: String) -> Bool:
        var changed = self.state.vfs.update_overlay(file_id, text)
        self.state._sync_single_file_input(self.db, file_id)
        return changed

    def green_tree_for_file(self, file_id: FileId) -> Optional[GreenTree]:
        if case .some(gt) = self.state._green_trees.find(file_id):
            return Optional(gt.copy())
        return None


# ===-----------------------------------------------------------------------===#
# Public Demand-Driven Query API
# ===-----------------------------------------------------------------------===#


def list_module_files(
    ctx: ResolverContext, path_or_dir: String
) -> List[String]:
    """Deterministically discover and sort `.mojo`/`.🔥` files under `path_or_dir`.
    """
    return list_module_files_impl(ctx.state.vfs, path_or_dir)


# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:1100 (createModuleState)
def load_module_item_tree(
    mut ctx: ResolverContext, file_id: FileId
) -> AnalysisResult[ItemTree]:
    """Load and memoize a source file's header-only `ItemTree` via `query_db`.
    """
    ctx.state._sync_all_tracked_files(ctx.db)
    ctx.state._sync_single_file_input(ctx.db, file_id)
    var qres = ctx.db.fetch(_item_tree_key(file_id), ctx.state)
    if qres.is_indeterminate():
        return AnalysisResult[ItemTree].indeterminate(qres.reason, qres.diag_id)
    if qres.is_failed():
        return AnalysisResult[ItemTree].failed(qres.diag_id)
    if case .some(tree) = ctx.state._item_trees.find(file_id):
        return AnalysisResult[ItemTree].known(tree.copy())
    return AnalysisResult[ItemTree].indeterminate(
        IndeterminateReason.UPSTREAM_ERROR
    )


# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:830 (importModuleState)
def module_scope(
    mut ctx: ResolverContext, module_name: String
) -> AnalysisResult[ModuleScope]:
    """Resolve and memoize `module_name`'s `ModuleScope` via `query_db`."""
    ctx.state._sync_all_tracked_files(ctx.db)
    var mod_id = ctx.state._intern_mod_name(module_name)
    var qres = ctx.db.fetch(_module_scope_key(mod_id), ctx.state)
    if qres.is_indeterminate():
        return AnalysisResult[ModuleScope].indeterminate(
            qres.reason, qres.diag_id
        )
    if qres.is_failed():
        return AnalysisResult[ModuleScope].failed(qres.diag_id)
    if case .some(scope) = ctx.state._module_scopes.find(mod_id):
        return AnalysisResult[ModuleScope].known(scope.copy())
    return AnalysisResult[ModuleScope].indeterminate(
        IndeterminateReason.UNRESOLVED_IMPORT
    )


def resolve_export_in_module(
    mut ctx: ResolverContext, module_name: String, name: String
) -> AnalysisResult[List[ResolvedSymbol]]:
    """Resolve a single exported symbol from `module_name` via Tier-2 `_resolve_export`.

    Avoids evaluating or copying the full `ModuleScope`.
    """
    ctx.state._sync_all_tracked_files(ctx.db)
    if ctx.db.fuel.check_cancel() != IndeterminateReason.NONE:
        ctx.db.stats.cancel_count += UInt64(1)
        return AnalysisResult[List[ResolvedSymbol]].indeterminate(
            IndeterminateReason.CANCELLED
        )
    if module_name.byte_length() == 0 or name.byte_length() == 0:
        return AnalysisResult[List[ResolvedSymbol]].known(
            List[ResolvedSymbol]()
        )
    var mod_id = ctx.state._intern_mod_name(module_name)
    var name_sym = ctx.state.sym_interner.intern(name)
    var ek = _resolve_export_key(mod_id, name_sym)
    var can_fast = (
        len(ctx.db.active_stack) == 0
        and not ctx.db.debug_reverify
        and not ctx.db.bypass_memo
    )
    if can_fast:
        ctx.state._sync_fast_cache_rev(ctx.db.revision.value)
        if ek in ctx.state._fast_export_keys and ek in ctx.state._export_cache:
            try:
                ref cached = ctx.state._export_cache[ek]
                return AnalysisResult[List[ResolvedSymbol]].known(cached.copy())
            except:
                pass
    var qres = ctx.db.fetch(ek, ctx.state)
    if qres.is_indeterminate():
        return AnalysisResult[List[ResolvedSymbol]].indeterminate(
            qres.reason, qres.diag_id
        )
    if qres.is_failed():
        return AnalysisResult[List[ResolvedSymbol]].failed(qres.diag_id)
    if can_fast and qres.is_known():
        ctx.state._sync_fast_cache_rev(ctx.db.revision.value)
        if len(ctx.state._fast_export_keys) > 16384:
            ctx.state._fast_export_keys.clear()
        ctx.state._fast_export_keys.add(ek)
    if ek in ctx.state._export_cache:
        try:
            ref cached = ctx.state._export_cache[ek]
            return AnalysisResult[List[ResolvedSymbol]].known(cached.copy())
        except:
            pass
    return AnalysisResult[List[ResolvedSymbol]].known(List[ResolvedSymbol]())


def lookup_in_module_scope(
    mut ctx: ResolverContext,
    module_name: String,
    name: String,
    include_local: Bool = False,
    is_wildcard: Bool = False,
) -> AnalysisResult[List[ResolvedSymbol]]:
    """Look up `name` in `module_name`'s memoized `ModuleScope` without copying the scope.
    """
    ctx.state._sync_all_tracked_files(ctx.db)
    if ctx.db.fuel.check_cancel() != IndeterminateReason.NONE:
        ctx.db.stats.cancel_count += UInt64(1)
        return AnalysisResult[List[ResolvedSymbol]].indeterminate(
            IndeterminateReason.CANCELLED
        )
    if module_name.byte_length() == 0 or name.byte_length() == 0:
        return AnalysisResult[List[ResolvedSymbol]].known(
            List[ResolvedSymbol]()
        )
    var mod_id = ctx.state._intern_mod_name(module_name)
    var can_fast = (
        len(ctx.db.active_stack) == 0
        and not ctx.db.debug_reverify
        and not ctx.db.bypass_memo
    )
    var scope_ready = False
    if can_fast:
        ctx.state._sync_fast_cache_rev(ctx.db.revision.value)
        if (
            mod_id in ctx.state._fast_scope_ids
            and mod_id in ctx.state._module_scopes
        ):
            scope_ready = True
    if not scope_ready:
        var qres = ctx.db.fetch(_module_scope_key(mod_id), ctx.state)
        if qres.is_indeterminate():
            return AnalysisResult[List[ResolvedSymbol]].indeterminate(
                qres.reason, qres.diag_id
            )
        if qres.is_failed():
            return AnalysisResult[List[ResolvedSymbol]].failed(qres.diag_id)
        if can_fast and qres.is_known():
            ctx.state._sync_fast_cache_rev(ctx.db.revision.value)
            if len(ctx.state._fast_scope_ids) > 4096:
                ctx.state._fast_scope_ids.clear()
            ctx.state._fast_scope_ids.add(mod_id)
    var name_sym = ctx.state.sym_interner.intern(name)
    if mod_id in ctx.state._module_scopes:
        try:
            ref ms = ctx.state._module_scopes[mod_id]
            if case .some(exps) = ms.lookup_exported(
                name_sym, is_wildcard, name
            ):
                return AnalysisResult[List[ResolvedSymbol]].known(exps.copy())
            if include_local:
                if case .some(locals) = ms.lookup_local(name_sym):
                    return AnalysisResult[List[ResolvedSymbol]].known(
                        locals.copy()
                    )
            return AnalysisResult[List[ResolvedSymbol]].known(
                List[ResolvedSymbol]()
            )
        except:
            pass
    return AnalysisResult[List[ResolvedSymbol]].indeterminate(
        IndeterminateReason.UNRESOLVED_IMPORT
    )


def lookup_module_wildcard_exports(
    mut ctx: ResolverContext, module_name: String
) -> AnalysisResult[List[ResolvedSymbol]]:
    """Return non-`_` public `bindings[0]` and `reexports[0]` without copying `ModuleScope`.
    """
    ctx.state._sync_all_tracked_files(ctx.db)
    if ctx.db.fuel.check_cancel() != IndeterminateReason.NONE:
        ctx.db.stats.cancel_count += UInt64(1)
        return AnalysisResult[List[ResolvedSymbol]].indeterminate(
            IndeterminateReason.CANCELLED
        )
    if module_name.byte_length() == 0:
        return AnalysisResult[List[ResolvedSymbol]].known(
            List[ResolvedSymbol]()
        )
    var mod_id = ctx.state._intern_mod_name(module_name)
    var can_fast = (
        len(ctx.db.active_stack) == 0
        and not ctx.db.debug_reverify
        and not ctx.db.bypass_memo
    )
    var scope_ready = False
    if can_fast:
        ctx.state._sync_fast_cache_rev(ctx.db.revision.value)
        if (
            mod_id in ctx.state._fast_scope_ids
            and mod_id in ctx.state._module_scopes
        ):
            scope_ready = True
    if not scope_ready:
        var qres = ctx.db.fetch(_module_scope_key(mod_id), ctx.state)
        if qres.is_indeterminate():
            return AnalysisResult[List[ResolvedSymbol]].indeterminate(
                qres.reason, qres.diag_id
            )
        if qres.is_failed():
            return AnalysisResult[List[ResolvedSymbol]].failed(qres.diag_id)
        if can_fast and qres.is_known():
            ctx.state._sync_fast_cache_rev(ctx.db.revision.value)
            if len(ctx.state._fast_scope_ids) > 4096:
                ctx.state._fast_scope_ids.clear()
            ctx.state._fast_scope_ids.add(mod_id)
    if mod_id in ctx.state._module_scopes:
        try:
            ref ms = ctx.state._module_scopes[mod_id]
            var out = List[ResolvedSymbol](
                capacity=len(ms.bindings) + len(ms.reexports)
            )
            for entry in ms.bindings.items():
                var nm = ctx.state.sym_interner.resolve(entry.key)
                if nm.byte_length() == 0 or nm.as_bytes()[0] == UInt8(ord("_")):
                    continue
                if len(entry.value) == 0:
                    continue
                out.append(entry.value[0].copy())
            for entry in ms.reexports.items():
                var nm = ctx.state.sym_interner.resolve(entry.key)
                if nm.byte_length() == 0 or nm.as_bytes()[0] == UInt8(ord("_")):
                    continue
                if len(entry.value) == 0:
                    continue
                out.append(entry.value[0].copy())
            return AnalysisResult[List[ResolvedSymbol]].known(out^)
        except:
            pass
    return AnalysisResult[List[ResolvedSymbol]].indeterminate(
        IndeterminateReason.UNRESOLVED_IMPORT
    )


# upstream: Mojo/lib/MojoParser/DeclResolver.cpp:331 (attachDeclToParentNameTable)
# upstream: Mojo/lib/MojoParser/DeclResolver.cpp:1357 (importDeclFromModule)
def resolve_path(
    mut ctx: ResolverContext, scope: ModuleScope, name: String
) -> AnalysisResult[List[ResolvedSymbol]]:
    """Resolve a simple or dotted `name` inside `scope` (with prelude fallback).
    """
    ctx.state._sync_all_tracked_files(ctx.db)
    if ctx.db.fuel.check_cancel() != IndeterminateReason.NONE:
        ctx.db.stats.cancel_count += UInt64(1)
        return AnalysisResult[List[ResolvedSymbol]].indeterminate(
            IndeterminateReason.CANCELLED
        )

    if name.byte_length() == 0:
        return AnalysisResult[List[ResolvedSymbol]].known(
            List[ResolvedSymbol]()
        )

    # Fast dot-free path avoiding `List[String]` allocation and slice copies.
    if not _has_dot(name):
        var head_sym = ctx.state.sym_interner.intern(name)
        if (
            scope.kind == ScopeKind.SOURCE_MODULE
            or scope.kind == ScopeKind.BASE_MODULE
            or scope.kind == ScopeKind.PRELUDE
        ) and scope.name.byte_length() > 0:
            var mod_id = ctx.state._intern_mod_name(scope.name)
            var qk = _resolve_path_key(mod_id, head_sym)
            var can_fast = (
                len(ctx.db.active_stack) == 0
                and not ctx.db.debug_reverify
                and not ctx.db.bypass_memo
            )
            if can_fast:
                ctx.state._sync_fast_cache_rev(ctx.db.revision.value)
                if qk in ctx.state._fast_resolve_keys:
                    if case .some(cached) = ctx.state._resolve_cache.find(qk):
                        return AnalysisResult[List[ResolvedSymbol]].known(
                            cached.copy()
                        )
            var qres = ctx.db.fetch(qk, ctx.state)
            if qres.is_indeterminate():
                return AnalysisResult[List[ResolvedSymbol]].indeterminate(
                    qres.reason, qres.diag_id
                )
            if qres.is_failed():
                return AnalysisResult[List[ResolvedSymbol]].failed(qres.diag_id)
            if can_fast and qres.is_known():
                ctx.state._sync_fast_cache_rev(ctx.db.revision.value)
                if len(ctx.state._fast_resolve_keys) > 16384:
                    ctx.state._fast_resolve_keys.clear()
                ctx.state._fast_resolve_keys.add(qk)
            if case .some(cached) = ctx.state._resolve_cache.find(qk):
                return AnalysisResult[List[ResolvedSymbol]].known(cached.copy())
            return AnalysisResult[List[ResolvedSymbol]].known(
                List[ResolvedSymbol]()
            )

        if case .some(hits) = scope.lookup_local(head_sym):
            return AnalysisResult[List[ResolvedSymbol]].known(hits.copy())
        if scope.has_prelude_fallback:
            return lookup_in_module_scope(
                ctx,
                String(PRELUDE_MODULE_NAME),
                name,
                include_local=False,
                is_wildcard=True,
            )
        return AnalysisResult[List[ResolvedSymbol]].known(
            List[ResolvedSymbol]()
        )

    var segs = _split_segments(name)
    if len(segs) == 0:
        return AnalysisResult[List[ResolvedSymbol]].known(
            List[ResolvedSymbol]()
        )

    var head = segs[0]
    var head_sym = ctx.state.sym_interner.intern(head)
    var current: List[ResolvedSymbol]

    # Route named module scopes through `query_db` for automatic dep tracking & cutoff.
    if (
        scope.kind == ScopeKind.SOURCE_MODULE
        or scope.kind == ScopeKind.BASE_MODULE
        or scope.kind == ScopeKind.PRELUDE
    ) and scope.name.byte_length() > 0:
        var mod_id = ctx.state._intern_mod_name(scope.name)
        var qk = _resolve_path_key(mod_id, head_sym)
        var can_fast = (
            len(ctx.db.active_stack) == 0
            and not ctx.db.debug_reverify
            and not ctx.db.bypass_memo
        )
        var hit_fast = False
        current = List[ResolvedSymbol]()
        if can_fast:
            ctx.state._sync_fast_cache_rev(ctx.db.revision.value)
            if qk in ctx.state._fast_resolve_keys:
                if case .some(cached) = ctx.state._resolve_cache.find(qk):
                    current = cached.copy()
                    hit_fast = True
        if not hit_fast:
            var qres = ctx.db.fetch(qk, ctx.state)
            if qres.is_indeterminate():
                return AnalysisResult[List[ResolvedSymbol]].indeterminate(
                    qres.reason, qres.diag_id
                )
            if qres.is_failed():
                return AnalysisResult[List[ResolvedSymbol]].failed(qres.diag_id)
            if can_fast and qres.is_known():
                ctx.state._sync_fast_cache_rev(ctx.db.revision.value)
                if len(ctx.state._fast_resolve_keys) > 16384:
                    ctx.state._fast_resolve_keys.clear()
                ctx.state._fast_resolve_keys.add(qk)
            if case .some(cached) = ctx.state._resolve_cache.find(qk):
                current = cached.copy()
    else:
        if case .some(hits) = scope.lookup_local(head_sym):
            current = hits.copy()
        elif scope.has_prelude_fallback:
            var prel_res = lookup_in_module_scope(
                ctx,
                String(PRELUDE_MODULE_NAME),
                head,
                include_local=False,
                is_wildcard=True,
            )
            if prel_res.is_indeterminate():
                return AnalysisResult[List[ResolvedSymbol]].indeterminate(
                    prel_res.reason, prel_res.diag_id
                )
            if prel_res.is_failed():
                return AnalysisResult[List[ResolvedSymbol]].failed(
                    prel_res.diag_id
                )
            if prel_res.is_known():
                current = prel_res.value.value().copy()
            else:
                current = List[ResolvedSymbol]()
        else:
            current = List[ResolvedSymbol]()

    # Resolve any trailing `.member` segments.
    for idx in range(1, len(segs)):
        if len(current) == 0:
            return AnalysisResult[List[ResolvedSymbol]].known(
                List[ResolvedSymbol]()
            )
        var seg = segs[idx]
        var next_hits = List[ResolvedSymbol]()
        for ci in range(len(current)):
            var cand = current[ci].copy()
            if cand.is_module_like() and cand.target_module.byte_length() > 0:
                var t_mid = ctx.state._intern_mod_name(cand.target_module)
                var s_sym = ctx.state.sym_interner.intern(seg)
                var ek = _resolve_export_key(t_mid, s_sym)
                var e_res = ctx.db.fetch(ek, ctx.state)
                if e_res.is_indeterminate():
                    return AnalysisResult[List[ResolvedSymbol]].indeterminate(
                        e_res.reason, e_res.diag_id
                    )
                if e_res.is_known():
                    if case .some(sub_hits) = ctx.state._export_cache.find(ek):
                        for si in range(len(sub_hits)):
                            next_hits.append(sub_hits[si].copy())
            elif cand.decl_id.is_valid():
                var mem_res = lookup_member(ctx, cand.decl_id, seg)
                if mem_res.is_indeterminate():
                    return mem_res^
                if mem_res.is_known():
                    var mlist = mem_res.value.value().copy()
                    for mi in range(len(mlist)):
                        next_hits.append(mlist[mi].copy())
        collect_overload_group(next_hits)
        current = next_hits^

    return AnalysisResult[List[ResolvedSymbol]].known(current^)


# upstream: Mojo/lib/MojoParser/DeclResolver.cpp:331 (attachDeclToParentNameTable)
def lookup_member(
    mut ctx: ResolverContext, owner_decl_id: DeclId, member_name: String
) -> AnalysisResult[List[ResolvedSymbol]]:
    """Look up `member_name` (methods, fields, nested decls, extensions) on `owner_decl_id`.
    """
    ctx.state._sync_all_tracked_files(ctx.db)
    if ctx.db.fuel.check_cancel() != IndeterminateReason.NONE:
        ctx.db.stats.cancel_count += UInt64(1)
        return AnalysisResult[List[ResolvedSymbol]].indeterminate(
            IndeterminateReason.CANCELLED
        )
    var mem_sym = ctx.state.sym_interner.intern(member_name)
    var qk = _lookup_member_key(owner_decl_id, mem_sym)
    var can_fast = (
        len(ctx.db.active_stack) == 0
        and not ctx.db.debug_reverify
        and not ctx.db.bypass_memo
    )
    if can_fast:
        ctx.state._sync_fast_cache_rev(ctx.db.revision.value)
        if qk in ctx.state._fast_member_keys:
            if case .some(cached) = ctx.state._member_cache.find(qk):
                return AnalysisResult[List[ResolvedSymbol]].known(cached.copy())
    var qres = ctx.db.fetch(qk, ctx.state)
    if qres.is_indeterminate():
        return AnalysisResult[List[ResolvedSymbol]].indeterminate(
            qres.reason, qres.diag_id
        )
    if qres.is_failed():
        return AnalysisResult[List[ResolvedSymbol]].failed(qres.diag_id)
    if can_fast and qres.is_known():
        ctx.state._sync_fast_cache_rev(ctx.db.revision.value)
        if len(ctx.state._fast_member_keys) > 16384:
            ctx.state._fast_member_keys.clear()
        ctx.state._fast_member_keys.add(qk)
    if case .some(cached) = ctx.state._member_cache.find(qk):
        return AnalysisResult[List[ResolvedSymbol]].known(cached.copy())
    return AnalysisResult[List[ResolvedSymbol]].known(List[ResolvedSymbol]())
