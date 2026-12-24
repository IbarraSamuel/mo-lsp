"""Lexical scope model, unified `ResolvedSymbol`, overload sets, and visibility.

Layer: `mo_v4.resolve` (depends on `base`, `syntax`, `vfs`, `query_db`,
`core_ir`, `mojoc_base`).

# upstream: Mojo/lib/MojoParser/DeclResolver.cpp
# upstream: Mojo/lib/MojoParser/MojoUtils.cpp
"""

from std.collections import Dict, List, Optional
from std.hash import Hasher

from mo_v4.base import (
    DeclId,
    FNV1A_64_OFFSET_BASIS,
    FileId,
    INVALID_RAW_ID,
    SymId,
    fnv1a_64_str,
    fnv1a_64_u32,
)
from mo_v4.core_ir import CoreDeclKind, VIS_INTERNAL, VIS_PRIVATE, VIS_PUBLIC


# Discriminants recorded in `ResolvedSymbol.source_kind` per wave4_contracts.md.
# Semantic logic (visibility, shadowing, overload grouping) never branches on these.
comptime SYMBOL_ORIGIN_BASE: UInt8 = UInt8(0)
comptime SYMBOL_ORIGIN_SOURCE: UInt8 = UInt8(1)
comptime SYMBOL_ORIGIN_MODULE: UInt8 = UInt8(2)


@fieldwise_init
struct ScopeKind(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Kind of lexical/container scope tracked by `mo_v4.resolve`."""

    var code: UInt8

    comptime PRELUDE = Self(0)
    comptime BASE_MODULE = Self(1)
    comptime SOURCE_MODULE = Self(2)
    comptime STRUCT = Self(3)
    comptime TRAIT = Self(4)
    comptime EXTENSION = Self(5)
    comptime LOCAL_BLOCK = Self(6)

    def as_str(self) -> StaticString:
        var c = self.code
        if c == 0:
            return "PRELUDE"
        if c == 1:
            return "BASE_MODULE"
        if c == 2:
            return "SOURCE_MODULE"
        if c == 3:
            return "STRUCT"
        if c == 4:
            return "TRAIT"
        if c == 5:
            return "EXTENSION"
        if c == 6:
            return "LOCAL_BLOCK"
        return "UNKNOWN"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# upstream: Mojo/lib/MojoParser/MojoUtils.cpp:179 (LIT::isInternalName)
def is_internal_name(name: StringSpan[_]) -> Bool:
    """Return True iff `name` begins with `_` (excluded from wildcard imports)."""
    var bs = name.as_bytes()
    return len(bs) > 0 and bs[0] == UInt8(ord("_"))


# upstream: Mojo/lib/MojoParser/DeclResolver.cpp:1506 (importWildcardDeclsFromModule)
def classify_symbol_visibility(
    name: StringSpan[_], explicit_vis: UInt8 = VIS_PUBLIC
) -> UInt8:
    """Compute effective visibility combining explicit marker and leading `_`."""
    if explicit_vis == VIS_PRIVATE:
        return VIS_PRIVATE
    if explicit_vis == VIS_INTERNAL:
        return VIS_INTERNAL
    var bs = name.as_bytes()
    var n = len(bs)
    if n >= 4:
        if (
            bs[0] == UInt8(ord("_"))
            and bs[1] == UInt8(ord("_"))
            and bs[n - 1] == UInt8(ord("_"))
            and bs[n - 2] == UInt8(ord("_"))
        ):
            # Dunder names (`__init__`, `__add__`, etc.) are part of the public
            # protocol surface for member lookup, though wildcard imports still
            # filter leading-`_` names per `LIT::isInternalName`.
            return VIS_PUBLIC
    if n > 0 and bs[0] == UInt8(ord("_")):
        return VIS_INTERNAL
    return VIS_PUBLIC


struct ResolvedSymbol(Copyable, Movable):
    """Unified resolved declaration handle over `FrozenBaseImage` and `ItemTree`."""

    var name: SymId
    var decl_id: DeclId
    var source_kind: UInt8
    var file_id: FileId
    var base_decl_idx: UInt32
    var overload_group: List[DeclId]
    var decl_kind: UInt8
    var visibility: UInt8
    var item_index: Int32
    var target_module: String
    var is_reexport: Bool
    var is_wildcard_import: Bool

    def __init__(
        out self,
        name: SymId,
        decl_id: DeclId,
        source_kind: UInt8 = SYMBOL_ORIGIN_SOURCE,
        file_id: FileId = FileId.INVALID,
        base_decl_idx: UInt32 = INVALID_RAW_ID,
        var overload_group: List[DeclId] = List[DeclId](),
        decl_kind: UInt8 = CoreDeclKind.GLOBAL.code,
        visibility: UInt8 = VIS_PUBLIC,
        item_index: Int32 = -1,
        target_module: String = "",
        is_reexport: Bool = False,
        is_wildcard_import: Bool = False,
    ):
        self.name = name
        self.decl_id = decl_id
        self.source_kind = source_kind
        self.file_id = file_id
        self.base_decl_idx = base_decl_idx
        self.overload_group = overload_group^
        self.decl_kind = decl_kind
        self.visibility = visibility
        self.item_index = item_index
        self.target_module = target_module
        self.is_reexport = is_reexport
        self.is_wildcard_import = is_wildcard_import

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.decl_id = copy.decl_id
        self.source_kind = copy.source_kind
        self.file_id = copy.file_id
        self.base_decl_idx = copy.base_decl_idx
        self.overload_group = copy.overload_group.copy()
        self.decl_kind = copy.decl_kind
        self.visibility = copy.visibility
        self.item_index = copy.item_index
        self.target_module = copy.target_module
        self.is_reexport = copy.is_reexport
        self.is_wildcard_import = copy.is_wildcard_import

    @always_inline
    def is_function(self) -> Bool:
        return self.decl_kind == CoreDeclKind.FN.code

    @always_inline
    def is_module_like(self) -> Bool:
        return (
            self.decl_kind == CoreDeclKind.MODULE.code
            or self.decl_kind == CoreDeclKind.PACKAGE.code
        )

    @always_inline
    def is_type_decl(self) -> Bool:
        return (
            self.decl_kind == CoreDeclKind.STRUCT.code
            or self.decl_kind == CoreDeclKind.TRAIT.code
            or self.decl_kind == CoreDeclKind.ENUM.code
            or self.decl_kind == CoreDeclKind.UNION.code
            or self.decl_kind == CoreDeclKind.EXTENSION.code
        )

    @always_inline
    def is_struct_or_extension(self) -> Bool:
        return (
            self.decl_kind == CoreDeclKind.STRUCT.code
            or self.decl_kind == CoreDeclKind.EXTENSION.code
        )

    @always_inline
    def has_overloads(self) -> Bool:
        return len(self.overload_group) > 1


# upstream: Mojo/lib/MojoParser/DeclResolver.cpp:1506 (importWildcardDeclsFromModule)
def is_visible_in_scope(
    sym: ResolvedSymbol,
    from_same_module: Bool,
    is_wildcard: Bool,
    name_text: StringSpan[_] = "",
) -> Bool:
    """Check whether `sym` may be observed under the requested lookup mode."""
    if is_wildcard:
        if name_text.byte_length() > 0 and is_internal_name(name_text):
            return False
        if sym.visibility == VIS_PRIVATE or sym.visibility == VIS_INTERNAL:
            return False
        return True
    if from_same_module:
        return True
    return sym.visibility != VIS_PRIVATE


# upstream: Mojo/lib/MojoParser/DeclResolver.cpp:290 (canMergeSingleNamespaceDecls)
# upstream: Mojo/lib/MojoParser/DeclResolver.cpp:331 (attachDeclToParentNameTable)
def can_overload_pair(existing_kind: UInt8, incoming_kind: UInt8) -> Bool:
    """Return True iff two declarations sharing a name may coexist in one scope.

    Matches upstream Mojo rules:
    - Functions overload with functions.
    - Structs and extensions coexist in a single namespace.
    """
    if (
        existing_kind == CoreDeclKind.FN.code
        and incoming_kind == CoreDeclKind.FN.code
    ):
        return True
    var ex_se = (
        existing_kind == CoreDeclKind.STRUCT.code
        or existing_kind == CoreDeclKind.EXTENSION.code
    )
    var in_se = (
        incoming_kind == CoreDeclKind.STRUCT.code
        or incoming_kind == CoreDeclKind.EXTENSION.code
    )
    if ex_se and in_se:
        # Callers enforce at most one concrete struct declaration when merging.
        return True
    return False


def _contains_decl_id(ids: List[DeclId], target: DeclId) -> Bool:
    for i in range(len(ids)):
        if ids[i] == target:
            return True
    return False


# upstream: Mojo/lib/MojoParser/DeclResolver.cpp:331 (attachDeclToParentNameTable)
def collect_overload_group(mut entries: List[ResolvedSymbol]):
    """Populate `overload_group` on every entry in a same-name binding bucket."""
    var group = List[DeclId](capacity=len(entries))
    for i in range(len(entries)):
        var did = entries[i].decl_id
        if did.is_valid() and not _contains_decl_id(group, did):
            group.append(did)
    for i in range(len(entries)):
        entries[i].overload_group = group.copy()


def _sort_sym_ids(mut syms: List[SymId]):
    var n = len(syms)
    for i in range(1, n):
        var key = syms[i]
        var j = i - 1
        while j >= 0 and syms[j].raw > key.raw:
            syms[j + 1] = syms[j]
            j -= 1
        syms[j + 1] = key


def _sort_strings(mut vals: List[String]):
    var n = len(vals)
    for i in range(1, n):
        var key = vals[i]
        var j = i - 1
        while j >= 0 and vals[j] > key:
            vals[j + 1] = vals[j]
            j -= 1
        vals[j + 1] = key


def _merge_symbol_list(mut existing: List[ResolvedSymbol], var incoming: ResolvedSymbol):
    """Insert `incoming` into `existing` following upstream overload/shadow rules."""
    # Deduplicate identical DeclIds.
    for i in range(len(existing)):
        if incoming.decl_id.is_valid() and existing[i].decl_id == incoming.decl_id:
            if existing[i].is_wildcard_import and not incoming.is_wildcard_import:
                existing[i].is_wildcard_import = False
            if existing[i].is_reexport and not incoming.is_reexport:
                existing[i].is_reexport = False
            return

    if len(existing) == 0:
        existing.append(incoming^)
        collect_overload_group(existing)
        return

    # Explicit binding shadows an earlier wildcard-imported binding.
    # upstream: Mojo/lib/MojoParser/DeclResolver.cpp:2002 (resolveAllWildcardImports)
    var all_wildcard = True
    for i in range(len(existing)):
        if not existing[i].is_wildcard_import:
            all_wildcard = False
            break
    if all_wildcard and not incoming.is_wildcard_import:
        existing.clear()
        existing.append(incoming^)
        collect_overload_group(existing)
        return
    if (not all_wildcard) and incoming.is_wildcard_import:
        return

    # Check overload / struct+extension merge compatibility.
    var compat = True
    var has_struct = False
    for i in range(len(existing)):
        if not can_overload_pair(existing[i].decl_kind, incoming.decl_kind):
            compat = False
            break
        if existing[i].decl_kind == CoreDeclKind.STRUCT.code:
            has_struct = True

    if compat and not (
        has_struct and incoming.decl_kind == CoreDeclKind.STRUCT.code
    ):
        existing.append(incoming^)
        collect_overload_group(existing)
        return

    # Non-overloadable collision: keep explicit local definition over re-export;
    # otherwise retain latest explicit definition for deterministic lookup.
    if existing[0].is_reexport and not incoming.is_reexport:
        existing.clear()
        existing.append(incoming^)
        collect_overload_group(existing)
    elif not incoming.is_reexport:
        # Preserve overload group empty/singleton semantics on conflict.
        existing.clear()
        existing.append(incoming^)
        collect_overload_group(existing)


struct ModuleScope(Copyable, Movable):
    """Per-module symbol table with `__init__.mojo` re-exports and import edges."""

    var kind: ScopeKind
    var name: String
    var file_id: FileId
    var base_module_id: UInt32
    var package_name: String
    var is_package: Bool
    var bindings: Dict[SymId, List[ResolvedSymbol]]
    var reexports: Dict[SymId, List[ResolvedSymbol]]
    var imported_modules: List[String]
    var extension_decls: List[DeclId]
    var has_prelude_fallback: Bool
    var scope_hash: UInt64

    def __init__(
        out self,
        kind: ScopeKind,
        name: String,
        file_id: FileId = FileId.INVALID,
        base_module_id: UInt32 = INVALID_RAW_ID,
        package_name: String = "",
        is_package: Bool = False,
        has_prelude_fallback: Bool = True,
    ):
        self.kind = kind
        self.name = name
        self.file_id = file_id
        self.base_module_id = base_module_id
        self.package_name = package_name
        self.is_package = is_package
        self.bindings = Dict[SymId, List[ResolvedSymbol]]()
        self.reexports = Dict[SymId, List[ResolvedSymbol]]()
        self.imported_modules = List[String]()
        self.extension_decls = List[DeclId]()
        self.has_prelude_fallback = has_prelude_fallback
        self.scope_hash = FNV1A_64_OFFSET_BASIS

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.name = copy.name
        self.file_id = copy.file_id
        self.base_module_id = copy.base_module_id
        self.package_name = copy.package_name
        self.is_package = copy.is_package
        self.bindings = copy.bindings.copy()
        self.reexports = copy.reexports.copy()
        self.imported_modules = copy.imported_modules.copy()
        self.extension_decls = copy.extension_decls.copy()
        self.has_prelude_fallback = copy.has_prelude_fallback
        self.scope_hash = copy.scope_hash

    # upstream: Mojo/lib/MojoParser/DeclResolver.cpp:331 (attachDeclToParentNameTable)
    def insert_binding(mut self, var sym: ResolvedSymbol):
        var key = sym.name
        if case .some(existing) = self.bindings.find(key):
            var lst = existing.copy()
            _merge_symbol_list(lst, sym^)
            self.bindings[key] = lst^
            return
        var fresh = List[ResolvedSymbol]()
        fresh.append(sym^)
        collect_overload_group(fresh)
        self.bindings[key] = fresh^

    # upstream: Mojo/lib/MojoParser/DeclResolver.cpp:1357 (importDeclFromModule)
    def insert_reexport(mut self, var sym: ResolvedSymbol):
        var key = sym.name
        sym.is_reexport = True
        if case .some(existing) = self.reexports.find(key):
            var lst = existing.copy()
            _merge_symbol_list(lst, sym^)
            self.reexports[key] = lst^
            return
        var fresh = List[ResolvedSymbol]()
        fresh.append(sym^)
        collect_overload_group(fresh)
        self.reexports[key] = fresh^

    # upstream: Mojo/lib/MojoParser/DeclResolver.cpp:1949 (importModuleExtensions)
    def add_extension_decl(mut self, decl_id: DeclId):
        if decl_id.is_valid() and not _contains_decl_id(
            self.extension_decls, decl_id
        ):
            self.extension_decls.append(decl_id)

    # upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:1516 (recordDepEdge)
    def add_import_edge(mut self, mod_name: String):
        if mod_name.byte_length() == 0 or mod_name == self.name:
            return
        for i in range(len(self.imported_modules)):
            if self.imported_modules[i] == mod_name:
                return
        self.imported_modules.append(mod_name)

    def lookup_local(self, name: SymId) -> Optional[List[ResolvedSymbol]]:
        """Look up `name` in local `bindings`, then `reexports`."""
        if case .some(found) = self.bindings.find(name):
            return Optional(found.copy())
        if case .some(reex) = self.reexports.find(name):
            return Optional(reex.copy())
        return None

    def lookup_exported(
        self,
        name: SymId,
        is_wildcard: Bool = False,
        name_text: StringSpan[_] = "",
    ) -> Optional[List[ResolvedSymbol]]:
        """Look up `name` respecting export visibility (`_` filtered on wildcard)."""
        var candidates = self.lookup_local(name)
        if not candidates:
            return None
        var raw = candidates.value().copy()
        var out = List[ResolvedSymbol](capacity=len(raw))
        for i in range(len(raw)):
            if is_visible_in_scope(raw[i], False, is_wildcard, name_text):
                out.append(raw[i].copy())
        if len(out) == 0:
            return None
        collect_overload_group(out)
        return Optional(out^)

    def binding_count(self) -> Int:
        return len(self.bindings)

    def reexport_count(self) -> Int:
        return len(self.reexports)

    def all_names(self) -> List[SymId]:
        """Return deterministically sorted unique symbol IDs in scope."""
        var out = List[SymId](capacity=len(self.bindings) + len(self.reexports))
        for k in self.bindings.keys():
            out.append(k)
        for k in self.reexports.keys():
            if not (k in self.bindings):
                out.append(k)
        _sort_sym_ids(out)
        return out^

    def finalize_hash(mut self):
        """Sort edges and compute a deterministic 64-bit scope content hash."""
        _sort_strings(self.imported_modules)
        var h = fnv1a_64_u32(FNV1A_64_OFFSET_BASIS, UInt32(self.kind.code))
        h = fnv1a_64_str(self.name) ^ h
        h = fnv1a_64_u32(h, UInt32(1) if self.is_package else UInt32(0))
        h = fnv1a_64_u32(h, self.base_module_id)
        var names = self.all_names()
        for i in range(len(names)):
            var nm = names[i]
            h = fnv1a_64_u32(h, nm.raw)
            if case .some(lst) = self.bindings.find(nm):
                h = fnv1a_64_u32(h, UInt32(len(lst)))
                for j in range(len(lst)):
                    h = fnv1a_64_u32(h, lst[j].decl_id.raw)
                    h = fnv1a_64_u32(h, UInt32(lst[j].decl_kind))
                    h = fnv1a_64_u32(h, UInt32(lst[j].visibility))
            if case .some(rlst) = self.reexports.find(nm):
                h = fnv1a_64_u32(h, UInt32(0x10000) | UInt32(len(rlst)))
                for j in range(len(rlst)):
                    h = fnv1a_64_u32(h, rlst[j].decl_id.raw)
                    h = fnv1a_64_u32(h, UInt32(rlst[j].decl_kind))
                    h = fnv1a_64_u32(h, UInt32(rlst[j].visibility))
        for i in range(len(self.imported_modules)):
            var ih = fnv1a_64_str(self.imported_modules[i])
            h = (h ^ ih) * UInt64(0x0000_0100_0000_01B3)
        for i in range(len(self.extension_decls)):
            h = fnv1a_64_u32(h, self.extension_decls[i].raw)
        self.scope_hash = h
