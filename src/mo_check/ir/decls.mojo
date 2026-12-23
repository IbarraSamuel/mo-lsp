"""Declaration IR (DeclEntry, DeclSignature, DeclBody, DeclArena) and O(1) ScopeArena."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.os import abort
from std.sys.defines import get_defined_bool
from .ids import (
    ConformanceId,
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileSpan,
    ModuleId,
    ScopeId,
    SliceSpan,
    StmtId,
    TAG_BASE,
    TAG_MASK,
    TypeId,
    make_tagged_raw,
)
from .param_expr import PValue
from .traits_ir import ConformanceSpec


enum DeclKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case module_decl
    case package_decl
    case file_module_decl
    case struct_decl
    case enum_decl
    case union_decl
    case enum_case_decl
    case trait_decl
    case extension_decl
    case fn_decl
    case alias_decl
    case var_decl
    case field_decl
    case param_decl
    case conformance_decl
    case witness_decl
    case import_decl


enum DeclResolvedness(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case unparsed
    case unresolved_slot
    case signature
    case body

    def rank(self) -> UInt8:
        match self:
            case .unparsed:
                return 0
            case .unresolved_slot:
                return 1
            case .signature:
                return 2
            case .body:
                return 3

    def at_least(self, other: Self) -> Bool:
        return self.rank() >= other.rank()


enum DeclOriginSource(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case mojo_source
    case mojoc_bytecode


enum TypeConvention(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Nominal type passability convention."""

    case memory_only
    case register_passable
    case register_passable_trivial


@fieldwise_init
struct DeclEntry(Copyable, Deinitable):
    comptime INVALID_ARENA_IDX: UInt32 = 0xFFFF_FFFF

    var kind: DeclKind
    var source_kind: DeclOriginSource
    var resolvedness: DeclResolvedness
    var name_sym: UInt32
    var parent_decl: DeclId
    var owner_module: ModuleId
    var scope: ScopeId
    var span: FileSpan
    var is_erroneous: Bool
    var primary_diag: DiagId
    var signature_idx: UInt32
    var body_idx: UInt32
    var bytecode_handle: UInt64


@fieldwise_init
struct DeclSignature(Copyable, Deinitable):
    var decl: DeclId
    var type_id: TypeId
    var param_decls: SliceSpan
    var where_constraints: SliceSpan
    var conformances: SliceSpan
    var members_scope: ScopeId
    var is_public: Bool
    var type_convention: TypeConvention
    var linear_error_msg_sym: UInt32
    var allow_legacy_any_origin_fields: Bool


@fieldwise_init
struct DeclBody(Copyable, Deinitable):
    var decl: DeclId
    var root_stmt: StmtId
    var init_expr: ExprId
    var comptime_value: Optional[PValue]
    var child_decls: SliceSpan
    var witness_impls: SliceSpan


struct DeclArena(Movable):
    """Owns unified .mojo/.mojoc DeclEntry, DeclSignature, and DeclBody records.
    """

    var _entries: List[DeclEntry]
    var _signatures: List[DeclSignature]
    var _bodies: List[DeclBody]
    var _decl_id_pool: List[DeclId]
    var _constraint_id_pool: List[ConstraintId]
    var _conformance_spec_pool: List[ConformanceSpec]
    var _conformance_id_pool: List[ConformanceId]
    var _type_param_specs: Dict[DeclId, SliceSpan]
    var erroneous_epoch: UInt64
    var has_internal_error: Bool
    var tier_tag: UInt32

    def __init__(out self, tier_tag: UInt32 = TAG_BASE):
        self._entries = List[DeclEntry]()
        self._signatures = List[DeclSignature]()
        self._bodies = List[DeclBody]()
        self._decl_id_pool = List[DeclId]()
        self._constraint_id_pool = List[ConstraintId]()
        self._conformance_spec_pool = List[ConformanceSpec]()
        self._conformance_id_pool = List[ConformanceId]()
        self._type_param_specs = Dict[DeclId, SliceSpan]()
        self.erroneous_epoch = 0
        self.has_internal_error = False
        self.tier_tag = tier_tag & TAG_MASK

    def count(self) -> UInt32:
        return UInt32(len(self._entries))

    def is_valid_id(self, decl: DeclId) -> Bool:
        return (
            decl.is_valid()
            and decl.tier_tag() == self.tier_tag
            and Int(decl.local_index()) < len(self._entries)
        )

    def alloc_decl(mut self, var entry: DeclEntry) -> DeclId:
        var did = DeclId(
            make_tagged_raw(self.tier_tag, UInt32(len(self._entries)))
        )
        self._entries.append(entry^)
        return did

    def get_entry(
        ref self, decl: DeclId
    ) -> ref[
        List[DeclEntry]._InteriorOrigin[origin_of(self._entries)]
    ] DeclEntry:
        return self._entries[Int(decl.local_index())]

    def set_resolvedness(
        mut self, decl: DeclId, resolvedness: DeclResolvedness
    ):
        if self.is_valid_id(decl):
            self._entries[Int(decl.local_index())].resolvedness = resolvedness

    def mark_erroneous(mut self, decl: DeclId, diag_id: DiagId):
        var eff_diag = diag_id
        if not eff_diag.is_valid():
            comptime if get_defined_bool["MO_CHECK_STRICT_INVARIANTS", True]():
                abort(
                    "DeclArena.mark_erroneous requires a valid emitted DiagId"
                    " (Rule E1/E2)"
                )
            else:
                self.has_internal_error = True
                eff_diag = DiagId.INTERNAL_FALLBACK
        if self.is_valid_id(decl):
            var lidx = Int(decl.local_index())
            if not self._entries[lidx].is_erroneous:
                self._entries[lidx].is_erroneous = True
                self.erroneous_epoch += 1
            self._entries[lidx].primary_diag = eff_diag

    def set_signature(mut self, decl: DeclId, var sig: DeclSignature) -> UInt32:
        if not self.is_valid_id(decl):
            comptime if get_defined_bool["MO_CHECK_STRICT_INVARIANTS", True]():
                abort("DeclArena.set_signature called with invalid DeclId")
            else:
                self.has_internal_error = True
                return DeclEntry.INVALID_ARENA_IDX
        var lidx = Int(decl.local_index())
        var idx = UInt32(len(self._signatures))
        var has_valid_type = sig.type_id.is_valid()
        var entry_kind = self._entries[lidx].kind
        if not has_valid_type:
            if (
                entry_kind != DeclKind.var_decl
                and entry_kind != DeclKind.alias_decl
            ):
                comptime if get_defined_bool[
                    "MO_CHECK_STRICT_INVARIANTS", True
                ]():
                    abort(
                        "TypeId.INVALID in DeclSignature is only permitted on"
                        " var_decl or alias_decl (unresolved_slot)"
                    )
                else:
                    self.has_internal_error = True
        self._signatures.append(sig^)
        self._entries[lidx].signature_idx = idx
        if has_valid_type:
            self._entries[lidx].resolvedness = DeclResolvedness.signature
        else:
            self._entries[lidx].resolvedness = DeclResolvedness.unresolved_slot
        return idx

    def set_body(mut self, decl: DeclId, var body: DeclBody) -> UInt32:
        if not self.is_valid_id(decl):
            comptime if get_defined_bool["MO_CHECK_STRICT_INVARIANTS", True]():
                abort("DeclArena.set_body called with invalid DeclId")
            else:
                self.has_internal_error = True
                return DeclEntry.INVALID_ARENA_IDX
        var lidx = Int(decl.local_index())
        var idx = UInt32(len(self._bodies))
        self._bodies.append(body^)
        self._entries[lidx].body_idx = idx
        self._entries[lidx].resolvedness = DeclResolvedness.body
        return idx

    def has_signature(self, decl: DeclId) -> Bool:
        if not self.is_valid_id(decl):
            return False
        var sig_idx = self._entries[Int(decl.local_index())].signature_idx
        return sig_idx != DeclEntry.INVALID_ARENA_IDX and Int(sig_idx) < len(
            self._signatures
        )

    def get_signature(
        ref self, decl: DeclId
    ) -> ref[
        List[DeclSignature]._InteriorOrigin[origin_of(self._signatures)]
    ] DeclSignature:
        var sig_idx = self._entries[Int(decl.local_index())].signature_idx
        return self._signatures[Int(sig_idx)]

    def has_body(self, decl: DeclId) -> Bool:
        if not self.is_valid_id(decl):
            return False
        var body_idx = self._entries[Int(decl.local_index())].body_idx
        return body_idx != DeclEntry.INVALID_ARENA_IDX and Int(body_idx) < len(
            self._bodies
        )

    def get_body(
        ref self, decl: DeclId
    ) -> ref[List[DeclBody]._InteriorOrigin[origin_of(self._bodies)]] DeclBody:
        var body_idx = self._entries[Int(decl.local_index())].body_idx
        return self._bodies[Int(body_idx)]

    def push_decl_ids(mut self, elems: ImmSpan[DeclId, _]) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self._decl_id_pool))
        )
        for i in range(len(elems)):
            self._decl_id_pool.append(elems[i])
        return SliceSpan(start, UInt32(len(elems)))

    def push_constraints(
        mut self, elems: ImmSpan[ConstraintId, _]
    ) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self._constraint_id_pool))
        )
        for i in range(len(elems)):
            self._constraint_id_pool.append(elems[i])
        return SliceSpan(start, UInt32(len(elems)))

    def push_conformance_specs(
        mut self, elems: ImmSpan[ConformanceSpec, _]
    ) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self._conformance_spec_pool))
        )
        for i in range(len(elems)):
            self._conformance_spec_pool.append(elems[i])
        return SliceSpan(start, UInt32(len(elems)))

    def push_conformance_ids(
        mut self, elems: ImmSpan[ConformanceId, _]
    ) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self._conformance_id_pool))
        )
        for i in range(len(elems)):
            self._conformance_id_pool.append(elems[i])
        return SliceSpan(start, UInt32(len(elems)))

    def decl_ids_view(
        self, span: SliceSpan
    ) -> ImmSpan[
        DeclId, List[DeclId]._InteriorOrigin[origin_of(self._decl_id_pool)]
    ]:
        return span.view(ImmSpan(self._decl_id_pool))

    def constraints_view(
        self, span: SliceSpan
    ) -> ImmSpan[
        ConstraintId,
        List[ConstraintId]._InteriorOrigin[origin_of(self._constraint_id_pool)],
    ]:
        return span.view(ImmSpan(self._constraint_id_pool))

    def conformance_specs_view(
        self, span: SliceSpan
    ) -> ImmSpan[
        ConformanceSpec,
        List[ConformanceSpec]._InteriorOrigin[
            origin_of(self._conformance_spec_pool)
        ],
    ]:
        return span.view(ImmSpan(self._conformance_spec_pool))

    def conformance_ids_view(
        self, span: SliceSpan
    ) -> ImmSpan[
        ConformanceId,
        List[ConformanceId]._InteriorOrigin[
            origin_of(self._conformance_id_pool)
        ],
    ]:
        return span.view(ImmSpan(self._conformance_id_pool))

    def set_param_specs(mut self, decl: DeclId, pspan: SliceSpan):
        if decl.is_valid():
            self._type_param_specs[decl] = pspan

    def get_param_specs(self, decl: DeclId) -> SliceSpan:
        if case .some(pspan) = self._type_param_specs.find(decl):
            return pspan
        return SliceSpan.EMPTY

    def clear_body(mut self, id: DeclId):
        """Clears cached body index and resets `resolvedness` back to `signature`
        for incremental body/file re-indexing."""
        if not self.is_valid_id(id):
            return
        var lidx = Int(id.local_index())
        self._entries[lidx].body_idx = DeclEntry.INVALID_ARENA_IDX
        if self._entries[lidx].resolvedness == DeclResolvedness.body:
            self._entries[lidx].resolvedness = DeclResolvedness.signature
        self._entries[lidx].is_erroneous = False
        self._entries[lidx].primary_diag = DiagId.INVALID

    def update_span(mut self, id: DeclId, span: FileSpan):
        """Updates a declaration's source span after a body-only edit shifts offsets.
        """
        if not self.is_valid_id(id):
            return
        self._entries[Int(id.local_index())].span = span


enum ScopeKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case module_scope
    case package_scope
    case struct_scope
    case trait_scope
    case extension_scope
    case fn_scope
    case block_scope
    case param_scope


@fieldwise_init
struct UnresolvedWildcardImport(Copyable, Deinitable):
    var module_path: SliceSpan
    var loc: FileSpan


@fieldwise_init
struct ScopeNode(Copyable, Deinitable):
    var id: ScopeId
    var kind: ScopeKind
    var parent: ScopeId
    var owner_decl: DeclId
    var bindings: Dict[UInt32, List[DeclId]]
    var wildcard_imports: List[UnresolvedWildcardImport]


struct ScopeArena(Movable):
    """O(1) hash-indexed lexical ScopeId tree (MOCO-522) + wildcard import hooks.
    """

    var _scopes: List[ScopeNode]
    var _sym_pool: List[UInt32]
    var _excluded_ancestor_decls: Dict[ScopeId, Set[DeclId]]
    var _guard_else_scopes_by_parent: Dict[ScopeId, List[ScopeId]]
    var _non_lexical_type_members: Set[DeclId]
    var _type_alias_members: Set[DeclId]
    var tier_tag: UInt32

    def __init__(out self, tier_tag: UInt32 = TAG_BASE):
        self._scopes = List[ScopeNode]()
        self._sym_pool = List[UInt32]()
        self._excluded_ancestor_decls = Dict[ScopeId, Set[DeclId]]()
        self._guard_else_scopes_by_parent = Dict[ScopeId, List[ScopeId]]()
        self._non_lexical_type_members = Set[DeclId]()
        self._type_alias_members = Set[DeclId]()
        self.tier_tag = tier_tag & TAG_MASK

    def is_valid_id(self, scope: ScopeId) -> Bool:
        return (
            scope.is_valid()
            and scope.tier_tag() == self.tier_tag
            and Int(scope.local_index()) < len(self._scopes)
        )

    def mark_non_lexical_type_member(mut self, decl: DeclId):
        if decl.is_valid():
            self._non_lexical_type_members.add(decl)

    def mark_type_alias_member(mut self, decl: DeclId):
        if decl.is_valid():
            self._type_alias_members.add(decl)

    def is_non_lexical_type_member(self, decl: DeclId) -> Bool:
        return decl in self._non_lexical_type_members

    def is_type_alias_member(self, decl: DeclId) -> Bool:
        return decl in self._type_alias_members

    def is_nominal_type_scope(self, scope: ScopeId) -> Bool:
        var k = self.kind_of(scope)
        return (
            k == ScopeKind.struct_scope
            or k == ScopeKind.trait_scope
            or k == ScopeKind.extension_scope
        )

    def lookup_enclosing_type_member(
        self, scope: ScopeId, name_sym: UInt32
    ) -> List[DeclId]:
        """Looks up a member directly in the nearest enclosing struct/trait/extension scope.
        """
        var cur = scope
        var steps = 0
        var max_steps = len(self._scopes)
        while self.is_valid_id(cur) and steps < max_steps:
            if self.is_nominal_type_scope(cur):
                var hits = self.lookup_local(cur, name_sym)
                if len(hits) > 0:
                    return hits^
                break
            cur = self.lexical_parent_of(cur)
            steps += 1
        return List[DeclId]()

    def exclude_ancestor_decl(mut self, scope: ScopeId, decl: DeclId):
        if not scope.is_valid() or not decl.is_valid():
            return
        ref bucket = self._excluded_ancestor_decls.setdefault(
            scope, Set[DeclId]()
        )
        bucket.add(decl)

    def register_guard_else_scope(
        mut self, parent_scope: ScopeId, else_scope: ScopeId
    ):
        if not parent_scope.is_valid() or not else_scope.is_valid():
            return
        ref list_ref = self._guard_else_scopes_by_parent.setdefault(
            parent_scope, List[ScopeId]()
        )
        list_ref.append(else_scope)

    def exclude_guard_decl_for_parent(
        mut self, parent_scope: ScopeId, decl: DeclId
    ):
        if not parent_scope.is_valid() or not decl.is_valid():
            return
        if case .some(else_list) = self._guard_else_scopes_by_parent.find(
            parent_scope
        ):
            for i in range(len(else_list)):
                self.exclude_ancestor_decl(else_list[i], decl)

    def has_excluded_ancestor_decls(self) -> Bool:
        return len(self._excluded_ancestor_decls) > 0

    def collect_excluded_decls(
        self, scope: ScopeId, mut skip_decls: Set[DeclId]
    ):
        if case .some(excl) = self._excluded_ancestor_decls.find(scope):
            for d in excl:
                skip_decls.add(d)

    def count(self) -> UInt32:
        return UInt32(len(self._scopes))

    def create_scope(
        mut self,
        kind: ScopeKind,
        parent: ScopeId = ScopeId.INVALID,
        owner_decl: DeclId = DeclId.INVALID,
    ) -> ScopeId:
        var sid = ScopeId(
            make_tagged_raw(self.tier_tag, UInt32(len(self._scopes)))
        )
        self._scopes.append(
            ScopeNode(
                id=sid,
                kind=kind,
                parent=parent,
                owner_decl=owner_decl,
                bindings=Dict[UInt32, List[DeclId]](),
                wildcard_imports=List[UnresolvedWildcardImport](),
            )
        )
        return sid

    def bind(mut self, scope: ScopeId, name_sym: UInt32, decl: DeclId):
        if not self.is_valid_id(scope):
            return
        ref bucket = self._scopes[Int(scope.local_index())].bindings.setdefault(
            name_sym, List[DeclId]()
        )
        for i in range(len(bucket)):
            if bucket[i] == decl:
                return
        bucket.append(decl)

    def unbind_decl(mut self, scope: ScopeId, name_sym: UInt32, decl: DeclId):
        """Removes a single decl binding from `scope` (e.g. when a legacy
        `except MyError:` identifier resolves to a type rather than a binding).
        """
        if not self.is_valid_id(scope):
            return
        var lidx = Int(scope.local_index())
        if case .some(bucket) = self._scopes[lidx].bindings.find(name_sym):
            var kept = List[DeclId](capacity=len(bucket))
            for i in range(len(bucket)):
                if bucket[i] != decl:
                    kept.append(bucket[i])
            if len(kept) == 0:
                _ = self._scopes[lidx].bindings.pop(
                    name_sym, default=List[DeclId]()
                )
            else:
                self._scopes[lidx].bindings[name_sym] = kept^

    def lookup_local(self, scope: ScopeId, name_sym: UInt32) -> List[DeclId]:
        if not self.is_valid_id(scope):
            return List[DeclId]()
        if case .some(decls) = self._scopes[
            Int(scope.local_index())
        ].bindings.find(name_sym):
            return decls.copy()
        return List[DeclId]()

    def lookup_lexical(self, scope: ScopeId, name_sym: UInt32) -> List[DeclId]:
        var cur = scope
        var steps = 0
        var max_steps = len(self._scopes)
        var has_excl = len(self._excluded_ancestor_decls) > 0
        var skip_decls = Set[DeclId]()
        var deferred_type_aliases = List[DeclId]()
        while self.is_valid_id(cur) and steps < max_steps:
            if has_excl:
                self.collect_excluded_decls(cur, skip_decls)
            if case .some(decls) = self._scopes[
                Int(cur.local_index())
            ].bindings.find(name_sym):
                var is_type_sc = self.is_nominal_type_scope(cur)
                if len(skip_decls) == 0 and not is_type_sc:
                    if len(decls) > 0:
                        return decls.copy()
                else:
                    var filtered = List[DeclId]()
                    for i in range(len(decls)):
                        var d = decls[i]
                        if len(skip_decls) > 0 and d in skip_decls:
                            continue
                        if is_type_sc:
                            if d in self._non_lexical_type_members:
                                continue
                            if d in self._type_alias_members:
                                if len(deferred_type_aliases) == 0:
                                    deferred_type_aliases.append(d)
                                continue
                        filtered.append(d)
                    if len(filtered) > 0:
                        return filtered^
            cur = self.lexical_parent_of(cur)
            steps += 1
        if len(deferred_type_aliases) > 0:
            return deferred_type_aliases^
        return List[DeclId]()

    def lexical_parent_of(self, s: ScopeId) -> ScopeId:
        """Returns the enclosing lexical scope parent, stopping at the boundary
        between a file's `module_scope` and its enclosing `package_scope` so
        sibling modules in a package do not shadow lexical/prelude names."""
        var next_sc = self.parent_of(s)
        if (
            self.kind_of(s) == ScopeKind.module_scope
            and next_sc.is_valid()
            and self.kind_of(next_sc) == ScopeKind.package_scope
        ):
            return ScopeId.INVALID
        return next_sc

    def add_wildcard_import(
        mut self,
        scope: ScopeId,
        path_syms: ImmSpan[UInt32, _],
        loc: FileSpan,
    ):
        if not self.is_valid_id(scope):
            return
        var start = make_tagged_raw(self.tier_tag, UInt32(len(self._sym_pool)))
        for i in range(len(path_syms)):
            self._sym_pool.append(path_syms[i])
        var span = SliceSpan(start, UInt32(len(path_syms)))
        self._scopes[Int(scope.local_index())].wildcard_imports.append(
            UnresolvedWildcardImport(span, loc)
        )

    def wildcard_imports_of(
        self, scope: ScopeId
    ) -> List[UnresolvedWildcardImport]:
        if not self.is_valid_id(scope):
            return List[UnresolvedWildcardImport]()
        return self._scopes[Int(scope.local_index())].wildcard_imports.copy()

    def wildcard_path_snapshot(
        self, imp: UnresolvedWildcardImport
    ) -> List[UInt32]:
        var out = List[UInt32]()
        var end = Int(imp.module_path.local_start()) + Int(
            imp.module_path.count
        )
        if imp.module_path.is_empty() or end > len(self._sym_pool):
            return out^
        var view = imp.module_path.view(ImmSpan(self._sym_pool))
        for i in range(len(view)):
            out.append(view[i])
        return out^

    def parent_of(self, scope: ScopeId) -> ScopeId:
        if not self.is_valid_id(scope):
            return ScopeId.INVALID
        return self._scopes[Int(scope.local_index())].parent

    def owner_decl_of(self, scope: ScopeId) -> DeclId:
        if not self.is_valid_id(scope):
            return DeclId.INVALID
        return self._scopes[Int(scope.local_index())].owner_decl

    def get_node(self, scope: ScopeId) -> ScopeNode:
        return self._scopes[Int(scope.local_index())].copy()

    def kind_of(self, scope: ScopeId) -> ScopeKind:
        if not self.is_valid_id(scope):
            return ScopeKind.block_scope
        return self._scopes[Int(scope.local_index())].kind

    def clear_scope(mut self, scope: ScopeId):
        """Clears all local bindings and wildcard imports in `scope` for incremental re-indexing.
        """
        if not self.is_valid_id(scope):
            return
        var lidx = Int(scope.local_index())
        self._scopes[lidx].bindings.clear()
        self._scopes[lidx].wildcard_imports.clear()

    def retain_bindings_matching(
        mut self, scope: ScopeId, keep_decls: Set[DeclId]
    ):
        """Retains only bindings in `keep_decls` (e.g. function params/args) and clears
        body-local bindings and wildcard imports."""
        if not self.is_valid_id(scope):
            return
        var lidx = Int(scope.local_index())
        var new_bindings = Dict[UInt32, List[DeclId]]()
        for kv in self._scopes[lidx].bindings.items():
            var kept = List[DeclId]()
            for i in range(len(kv.value)):
                if kv.value[i] in keep_decls:
                    kept.append(kv.value[i])
            if len(kept) > 0:
                new_bindings[kv.key] = kept^
        self._scopes[lidx].bindings = new_bindings^
        self._scopes[lidx].wildcard_imports.clear()

    def binding_names_and_decls(
        self, scope: ScopeId
    ) -> List[Tuple[UInt32, DeclId]]:
        """Returns all `(name_sym, decl_id)` bindings registered directly in `scope`.
        """
        var out = List[Tuple[UInt32, DeclId]]()
        if not self.is_valid_id(scope):
            return out^
        var lidx = Int(scope.local_index())
        for kv in self._scopes[lidx].bindings.items():
            for i in range(len(kv.value)):
                out.append((kv.key, kv.value[i]))
        return out^
