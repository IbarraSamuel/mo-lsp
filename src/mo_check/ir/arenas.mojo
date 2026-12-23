"""Tiered `IrArenas`, per-file `FileBodyArena` (`TAG_LOCAL`), and zero-copy `LayeredIrView`."""

from std.collections import ImmSpan, List, Optional, Set
from std.memory import ImmPointer
from .decls import (
    DeclArena,
    DeclBody,
    DeclEntry,
    DeclSignature,
    ScopeArena,
    ScopeKind,
    ScopeNode,
)
from .ids import (
    ConformanceId,
    ConstraintId,
    DeclId,
    FileId,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    TAG_BASE,
    TAG_LOCAL,
    TAG_MASK,
    TAG_SIG,
    TraitRefId,
    TypeId,
    id_tier_tag,
)
from .interner import StringInterner
from .origins import OriginArena, OriginMutability, OriginNode
from .param_expr import ParamExprNode, ParamExprStore
from .std_symbols import StdSymbols
from .traits_ir import (
    ConformanceArena,
    ConformanceRecord,
    ConstraintArena,
    ConstraintNode,
    TraitRefArena,
    TraitRefNode,
)
from .types import FnMetadata, TypeArena, TypeKind


struct IrArenas(Movable):
    """Canonical bundle of all 9 Layer-0 IR arenas + `StdSymbols`, tagged with a 2-bit ownership tier.

    - `TAG_BASE` (`0x0000_0000`): immutable `WorkspaceBase` (`.mojoc` archives & default batch mode).
    - `TAG_SIG` (`0x4000_0000`): frozen `WorkspaceSignatureOverlay` (Phase 2 source decls & signatures).
    - `TAG_LOCAL` (`0x8000_0000`): per-file `FileBodyArena` (Phase 3/4/5 body-local IR, dropped on re-edit).
    """

    var interner: StringInterner
    var types: TypeArena
    var param_exprs: ParamExprStore
    var origins: OriginArena
    var traits: TraitRefArena
    var constraints: ConstraintArena
    var conformances: ConformanceArena
    var decls: DeclArena
    var scopes: ScopeArena
    var std_symbols: StdSymbols
    var tier_tag: UInt32

    def __init__(out self, tier_tag: UInt32 = TAG_BASE):
        var masked = tier_tag & TAG_MASK
        self.tier_tag = masked
        self.interner = StringInterner(tier_tag=masked)
        self.types = TypeArena(tier_tag=masked)
        self.param_exprs = ParamExprStore(tier_tag=masked)
        self.origins = OriginArena(
            StringInterner.SYM_CONSTANTS_FIELD,
            StringInterner.SYM_SUBTREE_MAGIC,
            tier_tag=masked,
        )
        self.traits = TraitRefArena(tier_tag=masked)
        self.constraints = ConstraintArena(tier_tag=masked)
        self.conformances = ConformanceArena(tier_tag=masked)
        self.decls = DeclArena(tier_tag=masked)
        self.scopes = ScopeArena(tier_tag=masked)
        self.std_symbols = StdSymbols()


struct FileBodyArena(Movable):
    """Per-file `TAG_LOCAL` IR arena for Phase 3/4/5 body-instantiated IR.

    Provides O(1) layered hash-consing (`base -> sig -> local`), allocating
    `TAG_LOCAL | idx` entries strictly on miss so `WorkspaceBase` and
    `WorkspaceSignatureOverlay` remain 100% immutable across edits.
    """

    var file_id: FileId
    var arenas: IrArenas

    def __init__(out self, file_id: FileId = FileId.INVALID):
        self.file_id = file_id
        self.arenas = IrArenas(tier_tag=TAG_LOCAL)

    def intern_str_layered(
        mut self, base: IrArenas, sig: IrArenas, s: StringSpan[_]
    ) -> UInt32:
        """Look up `s` in `base -> sig -> local`, interning into `local` (`TAG_LOCAL`) only on miss.
        """
        if case .some(sym) = base.interner.lookup(s):
            return sym
        if case .some(sym) = sig.interner.lookup(s):
            return sym
        return self.arenas.interner.intern(s)

    def intern_type_layered(
        mut self, base: IrArenas, sig: IrArenas, kind: TypeKind
    ) -> TypeId:
        """Hash-cons `kind` across `base -> sig -> local`, allocating `TAG_LOCAL` only on miss.
        """
        var hit_base = base.types.find_interned(kind)
        if hit_base.is_valid():
            return hit_base
        var hit_sig = sig.types.find_interned(kind)
        if hit_sig.is_valid():
            return hit_sig
        return self.arenas.types.intern(kind)

    def intern_param_slice_layered(
        mut self,
        base: IrArenas,
        sig: IrArenas,
        elems: ImmSpan[ParamExprId, _],
    ) -> SliceSpan:
        """Hash-cons a `TypeArena` parameter slice across `base -> sig -> local`.
        """
        if len(elems) == 0:
            return SliceSpan.EMPTY
        if case .some(sp) = base.types.find_param_slice(elems):
            return sp
        if case .some(sp) = sig.types.find_param_slice(elems):
            return sp
        return self.arenas.types.intern_param_slice(elems)

    def intern_type_slice_layered(
        mut self, base: IrArenas, sig: IrArenas, elems: ImmSpan[TypeId, _]
    ) -> SliceSpan:
        """Hash-cons a `TypeArena` type slice across `base -> sig -> local`."""
        if len(elems) == 0:
            return SliceSpan.EMPTY
        if case .some(sp) = base.types.find_type_slice(elems):
            return sp
        if case .some(sp) = sig.types.find_type_slice(elems):
            return sp
        return self.arenas.types.intern_type_slice(elems)

    def intern_fn_metadata_layered(
        mut self, base: IrArenas, sig: IrArenas, meta: FnMetadata
    ) -> UInt32:
        """Hash-cons `FnMetadata` across `base -> sig -> local`."""
        if case .some(idx) = base.types.find_fn_metadata(meta):
            return idx
        if case .some(idx) = sig.types.find_fn_metadata(meta):
            return idx
        return self.arenas.types.intern_fn_metadata(meta)

    def intern_param_expr_layered(
        mut self, base: IrArenas, sig: IrArenas, node: ParamExprNode
    ) -> ParamExprId:
        """Hash-cons `ParamExprNode` across `base -> sig -> local`."""
        var hit_base = base.param_exprs.find_interned(node)
        if hit_base.is_valid():
            return hit_base
        var hit_sig = sig.param_exprs.find_interned(node)
        if hit_sig.is_valid():
            return hit_sig
        return self.arenas.param_exprs.intern(node)

    def intern_param_args_layered(
        mut self,
        base: IrArenas,
        sig: IrArenas,
        elems: ImmSpan[ParamExprId, _],
    ) -> SliceSpan:
        """Hash-cons a `ParamExprStore` argument slice across `base -> sig -> local`.
        """
        if len(elems) == 0:
            return SliceSpan.EMPTY
        if case .some(sp) = base.param_exprs.find_args(elems):
            return sp
        if case .some(sp) = sig.param_exprs.find_args(elems):
            return sp
        return self.arenas.param_exprs.push_args(elems)

    def intern_origin_layered(
        mut self, base: IrArenas, sig: IrArenas, node: OriginNode
    ) -> OriginId:
        """Hash-cons `OriginNode` across `base -> sig -> local`."""
        var hit_base = base.origins.find_interned(node)
        if hit_base.is_valid():
            return hit_base
        var hit_sig = sig.origins.find_interned(node)
        if hit_sig.is_valid():
            return hit_sig
        return self.arenas.origins._intern_raw(node)

    def intern_constraint_layered(
        mut self, base: IrArenas, sig: IrArenas, node: ConstraintNode
    ) -> ConstraintId:
        """Hash-cons `ConstraintNode` across `base -> sig -> local`."""
        var hit_base = base.constraints.find_interned(node)
        if hit_base.is_valid():
            return hit_base
        var hit_sig = sig.constraints.find_interned(node)
        if hit_sig.is_valid():
            return hit_sig
        return self.arenas.constraints.intern_node(node)

    def intern_trait_ref_layered(
        mut self,
        base: IrArenas,
        sig: IrArenas,
        trait_decl: DeclId,
        params: SliceSpan,
        immediate_parents: ImmSpan[TraitRefId, _],
        canonical_ancestors: ImmSpan[TraitRefId, _],
        is_closure_trait: Bool = False,
    ) -> TraitRefId:
        """Hash-cons `TraitRefNode` across `base -> sig -> local`."""
        var hit_base = base.traits.find_trait_ref(trait_decl, params)
        if hit_base.is_valid():
            return hit_base
        var hit_sig = sig.traits.find_trait_ref(trait_decl, params)
        if hit_sig.is_valid():
            return hit_sig
        return self.arenas.traits.intern_trait_ref(
            trait_decl,
            params,
            immediate_parents,
            canonical_ancestors,
            is_closure_trait,
        )

    def alloc_decl(mut self, var entry: DeclEntry) -> DeclId:
        """Allocate a body-local `DeclId` tagged `TAG_LOCAL`."""
        return self.arenas.decls.alloc_decl(entry^)

    def create_scope(
        mut self,
        kind: ScopeKind,
        parent: ScopeId = ScopeId.INVALID,
        owner_decl: DeclId = DeclId.INVALID,
    ) -> ScopeId:
        """Allocate a body-local `ScopeId` tagged `TAG_LOCAL`."""
        return self.arenas.scopes.create_scope(kind, parent, owner_decl)

    def add_conformance(
        mut self, var record: ConformanceRecord
    ) -> ConformanceId:
        """Allocate a body-local `ConformanceId` tagged `TAG_LOCAL`."""
        return self.arenas.conformances.add_conformance(record^)


struct LayeredIrView[
    base_o: ImmOrigin,
    sig_o: ImmOrigin,
    local_o: ImmOrigin,
](Copyable, ImplicitlyCopyable, Movable):
    """Zero-copy read-only O(1) tier-dispatched view across `TAG_BASE`, `TAG_SIG`, and `TAG_LOCAL`.

    Holds strictly tracked `ImmPointer[IrArenas, ...]` borrows with no
    unchecked origin escapes.
    """

    var base: ImmPointer[IrArenas, Self.base_o]
    var sig: Optional[ImmPointer[IrArenas, Self.sig_o]]
    var local: Optional[ImmPointer[IrArenas, Self.local_o]]

    def __init__(
        out self,
        base: ImmPointer[IrArenas, Self.base_o],
        var sig: Optional[ImmPointer[IrArenas, Self.sig_o]] = None,
        var local: Optional[ImmPointer[IrArenas, Self.local_o]] = None,
    ) __accesses(none Self.base_o, none Self.sig_o, none Self.local_o):
        self.base = base
        self.sig = sig^
        self.local = local^

    def resolve_sym(
        self, sym: UInt32
    ) -> String __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var tag = id_tier_tag(sym)
        if tag == TAG_BASE:
            return self.base[].interner.resolve(sym)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].interner.resolve(sym)
            return String("")
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].interner.resolve(sym)
            return String("")
        return String("")

    def lookup_sym(
        self, s: StringSpan[_]
    ) -> Optional[UInt32] __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        if case .some(sym) = self.base[].interner.lookup(s):
            return sym
        if case .some(sp) = self.sig:
            if case .some(sym) = sp[].interner.lookup(s):
                return sym
        if case .some(lp) = self.local:
            if case .some(sym) = lp[].interner.lookup(s):
                return sym
        return None

    def has_decl(
        self, decl: DeclId
    ) -> Bool __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var tag = decl.tier_tag()
        if tag == TAG_BASE:
            return self.base[].decls.is_valid_id(decl)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].decls.is_valid_id(decl)
            return False
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].decls.is_valid_id(decl)
            return False
        return False

    def get_decl_entry(
        self, decl: DeclId
    ) -> DeclEntry __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var tag = decl.tier_tag()
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].decls.get_entry(decl).copy()
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].decls.get_entry(decl).copy()
        return self.base[].decls.get_entry(decl).copy()

    def has_decl_signature(
        self, decl: DeclId
    ) -> Bool __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var tag = decl.tier_tag()
        if tag == TAG_BASE:
            return self.base[].decls.has_signature(decl)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].decls.has_signature(decl)
            return False
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].decls.has_signature(decl)
            return False
        return False

    def get_decl_signature(
        self, decl: DeclId
    ) -> DeclSignature __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var tag = decl.tier_tag()
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].decls.get_signature(decl).copy()
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].decls.get_signature(decl).copy()
        return self.base[].decls.get_signature(decl).copy()

    def has_decl_body(
        self, decl: DeclId
    ) -> Bool __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var tag = decl.tier_tag()
        if tag == TAG_BASE:
            return self.base[].decls.has_body(decl)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].decls.has_body(decl)
            return False
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].decls.has_body(decl)
            return False
        return False

    def get_decl_body(
        self, decl: DeclId
    ) -> DeclBody __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var tag = decl.tier_tag()
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].decls.get_body(decl).copy()
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].decls.get_body(decl).copy()
        return self.base[].decls.get_body(decl).copy()

    def decl_ids_snapshot(
        self, span: SliceSpan
    ) -> List[DeclId] __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var out = List[DeclId]()
        if span.is_empty():
            return out^
        var tag = span.tier_tag()
        if tag == TAG_BASE:
            var v = self.base[].decls.decl_ids_view(span)
            for i in range(len(v)):
                out.append(v[i])
        elif tag == TAG_SIG:
            if case .some(sp) = self.sig:
                var v = sp[].decls.decl_ids_view(span)
                for i in range(len(v)):
                    out.append(v[i])
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                var v = lp[].decls.decl_ids_view(span)
                for i in range(len(v)):
                    out.append(v[i])
        return out^

    def has_scope(
        self, scope: ScopeId
    ) -> Bool __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var tag = scope.tier_tag()
        if tag == TAG_BASE:
            return self.base[].scopes.is_valid_id(scope)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].scopes.is_valid_id(scope)
            return False
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].scopes.is_valid_id(scope)
            return False
        return False

    def get_scope_node(
        self, scope: ScopeId
    ) -> ScopeNode __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var tag = scope.tier_tag()
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].scopes.get_node(scope)
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].scopes.get_node(scope)
        return self.base[].scopes.get_node(scope)

    def scope_parent_of(
        self, scope: ScopeId
    ) -> ScopeId __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var tag = scope.tier_tag()
        if tag == TAG_BASE:
            return self.base[].scopes.parent_of(scope)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].scopes.parent_of(scope)
            return ScopeId.INVALID
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].scopes.parent_of(scope)
            return ScopeId.INVALID
        return ScopeId.INVALID

    def scope_kind_of(
        self, scope: ScopeId
    ) -> ScopeKind __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var tag = scope.tier_tag()
        if tag == TAG_BASE:
            return self.base[].scopes.kind_of(scope)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].scopes.kind_of(scope)
            return ScopeKind.block_scope
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].scopes.kind_of(scope)
            return ScopeKind.block_scope
        return ScopeKind.block_scope

    def scope_lookup_local(
        self, scope: ScopeId, name_sym: UInt32
    ) -> List[DeclId] __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var tag = scope.tier_tag()
        if tag == TAG_BASE:
            return self.base[].scopes.lookup_local(scope, name_sym)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].scopes.lookup_local(scope, name_sym)
            return List[DeclId]()
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].scopes.lookup_local(scope, name_sym)
            return List[DeclId]()
        return List[DeclId]()

    def scope_lookup_lexical(
        self, scope: ScopeId, name_sym: UInt32
    ) -> List[DeclId] __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        """Walks lexical parent scopes across `TAG_LOCAL -> TAG_SIG -> TAG_BASE` boundaries.
        """
        var cur = scope
        var visited = Set[ScopeId]()
        var steps = 0
        while cur.is_valid() and self.has_scope(cur) and steps < 512:
            if cur in visited:
                break
            visited.add(cur)
            var hits = self.scope_lookup_local(cur, name_sym)
            if len(hits) > 0:
                return hits^
            var next_sc = self.scope_parent_of(cur)
            if (
                self.scope_kind_of(cur) == ScopeKind.module_scope
                and next_sc.is_valid()
                and self.scope_kind_of(next_sc) == ScopeKind.package_scope
            ):
                break
            cur = next_sc
            steps += 1
        return List[DeclId]()

    def has_type(
        self, tid: TypeId
    ) -> Bool __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var tag = tid.tier_tag()
        if tag == TAG_BASE:
            return self.base[].types.is_valid_id(tid)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].types.is_valid_id(tid)
            return False
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].types.is_valid_id(tid)
            return False
        return False

    def get_type_kind(
        self, tid: TypeId
    ) -> TypeKind __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var tag = tid.tier_tag()
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].types.get(tid).kind
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].types.get(tid).kind
        return self.base[].types.get(tid).kind

    def resolve_canonical_type(
        self, tid: TypeId
    ) -> TypeId __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var curr = tid
        var steps = 0
        while steps < 256 and self.has_type(curr):
            var tag = curr.tier_tag()
            var canon = TypeId.INVALID
            if tag == TAG_BASE:
                canon = self.base[].types.get(curr).canonical_id
            elif tag == TAG_SIG:
                if case .some(sp) = self.sig:
                    canon = sp[].types.get(curr).canonical_id
            elif tag == TAG_LOCAL:
                if case .some(lp) = self.local:
                    canon = lp[].types.get(curr).canonical_id
            if not canon.is_valid() or canon == curr:
                return curr
            curr = canon
            steps += 1
        return curr

    def get_fn_metadata(
        self, idx: UInt32
    ) -> FnMetadata __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var tag = id_tier_tag(idx)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].types.fn_metadata(idx)
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].types.fn_metadata(idx)
        return self.base[].types.fn_metadata(idx)

    def param_slice_snapshot(
        self, span: SliceSpan
    ) -> List[ParamExprId] __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var out = List[ParamExprId]()
        if span.is_empty():
            return out^
        var tag = span.tier_tag()
        if tag == TAG_BASE:
            var v = self.base[].types.param_slice_view(span)
            for i in range(len(v)):
                out.append(v[i])
        elif tag == TAG_SIG:
            if case .some(sp) = self.sig:
                var v = sp[].types.param_slice_view(span)
                for i in range(len(v)):
                    out.append(v[i])
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                var v = lp[].types.param_slice_view(span)
                for i in range(len(v)):
                    out.append(v[i])
        return out^

    def type_slice_snapshot(
        self, span: SliceSpan
    ) -> List[TypeId] __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var out = List[TypeId]()
        if span.is_empty():
            return out^
        var tag = span.tier_tag()
        if tag == TAG_BASE:
            var v = self.base[].types.type_slice_view(span)
            for i in range(len(v)):
                out.append(v[i])
        elif tag == TAG_SIG:
            if case .some(sp) = self.sig:
                var v = sp[].types.type_slice_view(span)
                for i in range(len(v)):
                    out.append(v[i])
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                var v = lp[].types.type_slice_view(span)
                for i in range(len(v)):
                    out.append(v[i])
        return out^

    def has_param_expr(
        self, pid: ParamExprId
    ) -> Bool __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var tag = pid.tier_tag()
        if tag == TAG_BASE:
            return self.base[].param_exprs.is_valid_id(pid)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].param_exprs.is_valid_id(pid)
            return False
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].param_exprs.is_valid_id(pid)
            return False
        return False

    def get_param_expr(
        self, pid: ParamExprId
    ) -> ParamExprNode __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var tag = pid.tier_tag()
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].param_exprs.get(pid)
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].param_exprs.get(pid)
        return self.base[].param_exprs.get(pid)

    def param_args_snapshot(
        self, span: SliceSpan
    ) -> List[ParamExprId] __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        if span.is_empty():
            return List[ParamExprId]()
        var tag = span.tier_tag()
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].param_exprs._snapshot_args(span)
            return List[ParamExprId]()
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].param_exprs._snapshot_args(span)
            return List[ParamExprId]()
        return self.base[].param_exprs._snapshot_args(span)

    def has_origin(
        self, oid: OriginId
    ) -> Bool __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var tag = oid.tier_tag()
        if tag == TAG_BASE:
            return self.base[].origins.is_valid_id(oid)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].origins.is_valid_id(oid)
            return False
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].origins.is_valid_id(oid)
            return False
        return False

    def get_origin(
        self, oid: OriginId
    ) -> OriginNode __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var tag = oid.tier_tag()
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].origins.get(oid)
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].origins.get(oid)
        return self.base[].origins.get(oid)

    def origin_mutability_of(
        self, oid: OriginId
    ) -> OriginMutability __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var tag = oid.tier_tag()
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].origins.mutability_of(oid)
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].origins.mutability_of(oid)
        return self.base[].origins.mutability_of(oid)

    def has_constraint(
        self, cid: ConstraintId
    ) -> Bool __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var tag = cid.tier_tag()
        if tag == TAG_BASE:
            return self.base[].constraints.is_valid_id(cid)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].constraints.is_valid_id(cid)
            return False
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].constraints.is_valid_id(cid)
            return False
        return False

    def get_constraint(
        self, cid: ConstraintId
    ) -> ConstraintNode __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var tag = cid.tier_tag()
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].constraints.get(cid)
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].constraints.get(cid)
        return self.base[].constraints.get(cid)

    def has_trait_ref(
        self, tid: TraitRefId
    ) -> Bool __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var tag = tid.tier_tag()
        if tag == TAG_BASE:
            return self.base[].traits.is_valid_id(tid)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].traits.is_valid_id(tid)
            return False
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].traits.is_valid_id(tid)
            return False
        return False

    def get_trait_ref(
        self, tid: TraitRefId
    ) -> TraitRefNode __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var tag = tid.tier_tag()
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].traits.get(tid).copy()
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].traits.get(tid).copy()
        return self.base[].traits.get(tid).copy()

    def has_conformance(
        self, cid: ConformanceId
    ) -> Bool __accesses(imm Self.base_o, imm Self.sig_o, imm Self.local_o):
        var tag = cid.tier_tag()
        if tag == TAG_BASE:
            return self.base[].conformances.is_valid_id(cid)
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].conformances.is_valid_id(cid)
            return False
        if tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].conformances.is_valid_id(cid)
            return False
        return False

    def get_conformance(
        self, cid: ConformanceId
    ) -> ConformanceRecord __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        var tag = cid.tier_tag()
        if tag == TAG_SIG:
            if case .some(sp) = self.sig:
                return sp[].conformances.get(cid).copy()
        elif tag == TAG_LOCAL:
            if case .some(lp) = self.local:
                return lp[].conformances.get(cid).copy()
        return self.base[].conformances.get(cid).copy()

    def conformances_for_target(
        self, target_decl: DeclId
    ) -> List[ConformanceId] __accesses(
        imm Self.base_o, imm Self.sig_o, imm Self.local_o
    ):
        """Return all conformances for `target_decl` merged across `base`, `sig`, and `local`.
        """
        var out = self.base[].conformances.conformances_for_target(target_decl)
        if case .some(sp) = self.sig:
            var sig_cs = sp[].conformances.conformances_for_target(target_decl)
            for i in range(len(sig_cs)):
                out.append(sig_cs[i])
        if case .some(lp) = self.local:
            var loc_cs = lp[].conformances.conformances_for_target(target_decl)
            for i in range(len(loc_cs)):
                out.append(loc_cs[i])
        return out^
