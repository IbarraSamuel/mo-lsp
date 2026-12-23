"""Constraint, TraitRef, Conformance, and Witness IR arenas."""

from std.collections import Dict, ImmSpan, List, Set
from std.os import abort
from std.sys.defines import get_defined_bool
from .ids import (
    ConformanceId,
    ConstraintId,
    DeclId,
    DiagId,
    FileId,
    FileSpan,
    ParamExprId,
    SliceSpan,
    TAG_BASE,
    TAG_MASK,
    TraitRefId,
    TriBool,
    TypeId,
    make_tagged_raw,
)


@fieldwise_init
struct ConstraintNode(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Hash-consed ConstraintId payload carrying `where` proposition, custom msg, and source loc.
    """

    var proposition: ParamExprId
    var else_message_sym: UInt32
    var loc: FileSpan


struct ConstraintArena(Movable):
    """Hash-consed ConstraintId arena."""

    var _nodes: List[ConstraintNode]
    var _intern: Dict[ConstraintNode, ConstraintId]
    var tier_tag: UInt32

    def __init__(out self, tier_tag: UInt32 = TAG_BASE):
        self._nodes = List[ConstraintNode]()
        self._intern = Dict[ConstraintNode, ConstraintId]()
        self.tier_tag = tier_tag & TAG_MASK

    def intern(
        mut self,
        proposition: ParamExprId,
        else_message_sym: UInt32 = 0,
        loc: FileSpan = FileSpan(FileId.INVALID, 0, 0),
    ) -> ConstraintId:
        return self.intern_node(
            ConstraintNode(proposition, else_message_sym, loc)
        )

    def find_interned(self, node: ConstraintNode) -> ConstraintId:
        if case .some(existing) = self._intern.find(node):
            return existing
        return ConstraintId.INVALID

    def intern_node(mut self, node: ConstraintNode) -> ConstraintId:
        if case .some(existing) = self._intern.find(node):
            return existing
        var cid = ConstraintId(
            make_tagged_raw(self.tier_tag, UInt32(len(self._nodes)))
        )
        self._nodes.append(node)
        self._intern[node] = cid
        return cid

    def is_valid_id(self, cid: ConstraintId) -> Bool:
        return (
            cid.is_valid()
            and cid.tier_tag() == self.tier_tag
            and Int(cid.local_index()) < len(self._nodes)
        )

    def get(self, cid: ConstraintId) -> ConstraintNode:
        return self._nodes[Int(cid.local_index())]

    def count(self) -> UInt32:
        return UInt32(len(self._nodes))


@fieldwise_init
struct TraitRefKey(Equatable, Hashable, TrivialRegisterPassable):
    """Hash-consing key for TraitRefArena: (trait_decl, interned_param_slice).
    """

    var trait_decl: DeclId
    var params: SliceSpan


@fieldwise_init
struct TraitRefNode(Copyable, Deinitable):
    """Canonical trait reference storing transitive inheritance closure."""

    var decl: DeclId
    var params: SliceSpan
    var immediate_parents: SliceSpan
    var canonical_ancestors: SliceSpan
    var is_closure_trait: Bool
    var is_erroneous: Bool
    var primary_diag: DiagId


struct TraitRefArena(Movable):
    """Hash-consed TraitRefId arena + sorted deduplicated ancestor closures."""

    var _nodes: List[TraitRefNode]
    var _intern: Dict[TraitRefKey, TraitRefId]
    var _trait_id_pool: List[TraitRefId]
    var has_internal_error: Bool
    var tier_tag: UInt32

    def __init__(out self, tier_tag: UInt32 = TAG_BASE):
        self._nodes = List[TraitRefNode]()
        self._intern = Dict[TraitRefKey, TraitRefId]()
        self._trait_id_pool = List[TraitRefId]()
        self.has_internal_error = False
        self.tier_tag = tier_tag & TAG_MASK

    def is_valid_id(self, tid: TraitRefId) -> Bool:
        return (
            tid.is_valid()
            and tid.tier_tag() == self.tier_tag
            and Int(tid.local_index()) < len(self._nodes)
        )

    def find_trait_ref(
        self, trait_decl: DeclId, params: SliceSpan
    ) -> TraitRefId:
        if case .some(existing) = self._intern.find(
            TraitRefKey(trait_decl, params)
        ):
            return existing
        return TraitRefId.INVALID

    def intern_trait_ref(
        mut self,
        trait_decl: DeclId,
        params: SliceSpan,
        immediate_parents: ImmSpan[TraitRefId, _],
        canonical_ancestors: ImmSpan[TraitRefId, _],
        is_closure_trait: Bool = False,
    ) -> TraitRefId:
        var key = TraitRefKey(trait_decl, params)
        if case .some(existing) = self._intern.find(key):
            return existing
        var imm_span = self._append_trait_slice(immediate_parents)
        var canon_span = self._append_trait_slice(canonical_ancestors)
        var tid = TraitRefId(
            make_tagged_raw(self.tier_tag, UInt32(len(self._nodes)))
        )
        self._nodes.append(
            TraitRefNode(
                trait_decl,
                params,
                imm_span,
                canon_span,
                is_closure_trait,
                False,
                DiagId.INVALID,
            )
        )
        self._intern[key] = tid
        return tid

    def intern_simple(
        mut self, trait_decl: DeclId, is_closure_trait: Bool = False
    ) -> TraitRefId:
        var empty = List[TraitRefId]()
        return self.intern_trait_ref(
            trait_decl,
            SliceSpan.EMPTY,
            ImmSpan(empty),
            ImmSpan(empty),
            is_closure_trait,
        )

    def _append_trait_slice(
        mut self, elems: ImmSpan[TraitRefId, _]
    ) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self._trait_id_pool))
        )
        for i in range(len(elems)):
            self._trait_id_pool.append(elems[i])
        return SliceSpan(start, UInt32(len(elems)))

    def get(
        ref self, tid: TraitRefId
    ) -> ref[
        List[TraitRefNode]._InteriorOrigin[origin_of(self._nodes)]
    ] TraitRefNode:
        return self._nodes[Int(tid.local_index())]

    def mark_erroneous(mut self, tid: TraitRefId, diag_id: DiagId):
        var eff_diag = diag_id
        if not eff_diag.is_valid():
            comptime if get_defined_bool["MO_CHECK_STRICT_INVARIANTS", True]():
                abort(
                    "TraitRefArena.mark_erroneous requires a valid emitted"
                    " DiagId (Rule E1)"
                )
            else:
                self.has_internal_error = True
                eff_diag = DiagId.INTERNAL_FALLBACK
        if self.is_valid_id(tid):
            var lidx = Int(tid.local_index())
            self._nodes[lidx].is_erroneous = True
            self._nodes[lidx].primary_diag = eff_diag

    def snapshot_immediate_parents(self, tid: TraitRefId) -> List[TraitRefId]:
        var out = List[TraitRefId]()
        if not self.is_valid_id(tid):
            return out^
        var span = self._nodes[Int(tid.local_index())].immediate_parents
        var end = Int(span.local_start()) + Int(span.count)
        if span.is_empty() or end > len(self._trait_id_pool):
            return out^
        var view = span.view(ImmSpan(self._trait_id_pool))
        for i in range(len(view)):
            out.append(view[i])
        return out^

    def snapshot_canonical_ancestors(self, tid: TraitRefId) -> List[TraitRefId]:
        var out = List[TraitRefId]()
        if not self.is_valid_id(tid):
            return out^
        var span = self._nodes[Int(tid.local_index())].canonical_ancestors
        var end = Int(span.local_start()) + Int(span.count)
        if span.is_empty() or end > len(self._trait_id_pool):
            return out^
        var view = span.view(ImmSpan(self._trait_id_pool))
        for i in range(len(view)):
            out.append(view[i])
        return out^

    def count(self) -> UInt32:
        return UInt32(len(self._nodes))


comptime TraitArena = TraitRefArena


@fieldwise_init
struct ConformanceSpec(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Trait conformance entry on a nominal type (supports `where` and `not Trait`).
    """

    var trait_ref: TraitRefId
    var condition: ConstraintId
    var is_negated: Bool
    var else_message_sym: UInt32


enum ConformanceSourceKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case struct_decl
    case extension_decl
    case compiler_injected
    case assumption


union WitnessKind(Equatable, Hashable, ImplicitlyCopyable):
    case fn_witness(DeclId, ParamExprId)
    case alias_witness(DeclId, ParamExprId)


@fieldwise_init
struct WitnessRecord(Copyable, Deinitable):
    """Lazy witness entry inside ConformanceRecord."""

    var trait_member: DeclId
    var impl_decl: DeclId
    var witness: WitnessKind
    var is_resolved: Bool


@fieldwise_init
struct ConformanceRecord(Copyable, Deinitable):
    """Nominal conformance table entry."""

    var target_decl: DeclId
    var spec: ConformanceSpec
    var source_kind: ConformanceSourceKind
    var source_decl: DeclId
    var immediate_parents: SliceSpan
    var witnesses: SliceSpan
    var is_erroneous: Bool
    var primary_diag: DiagId


@fieldwise_init
struct ConformanceCacheKey(Equatable, Hashable, TrivialRegisterPassable):
    """Assumption-free conformance memoization key."""

    var target_decl: DeclId
    var trait_ref: TraitRefId
    var concrete_type: TypeId


@fieldwise_init
struct ConformanceQueryResult(Copyable, Deinitable):
    var verdict: TriBool
    var failing_constraints: SliceSpan


struct ConformanceArena(Movable):
    """Owns ConformanceRecords, lazy WitnessRecords, and assumption-free cache.
    """

    var records: List[ConformanceRecord]
    var witness_pool: List[WitnessRecord]
    var constraint_pool: List[ConstraintId]
    var trait_ref_pool: List[TraitRefId]
    var _by_target: Dict[DeclId, List[ConformanceId]]
    var cache: Dict[ConformanceCacheKey, TriBool]
    var diamond_conflict_diags: Dict[Tuple[DeclId, UInt32], DiagId]
    var injected_registered_decls: Set[DeclId]
    var has_internal_error: Bool
    var tier_tag: UInt32

    def __init__(out self, tier_tag: UInt32 = TAG_BASE):
        self.records = List[ConformanceRecord]()
        self.witness_pool = List[WitnessRecord]()
        self.constraint_pool = List[ConstraintId]()
        self.trait_ref_pool = List[TraitRefId]()
        self._by_target = Dict[DeclId, List[ConformanceId]]()
        self.cache = Dict[ConformanceCacheKey, TriBool]()
        self.diamond_conflict_diags = Dict[Tuple[DeclId, UInt32], DiagId]()
        self.injected_registered_decls = Set[DeclId]()
        self.has_internal_error = False
        self.tier_tag = tier_tag & TAG_MASK

    def is_valid_id(self, cid: ConformanceId) -> Bool:
        return (
            cid.is_valid()
            and cid.tier_tag() == self.tier_tag
            and Int(cid.local_index()) < len(self.records)
        )

    def add_conformance(
        mut self, var record: ConformanceRecord
    ) -> ConformanceId:
        var cid = ConformanceId(
            make_tagged_raw(self.tier_tag, UInt32(len(self.records)))
        )
        var target = record.target_decl
        self.records.append(record^)
        ref bucket = self._by_target.setdefault(target, List[ConformanceId]())
        bucket.append(cid)
        return cid

    def push_witnesses(mut self, elems: ImmSpan[WitnessRecord, _]) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self.witness_pool))
        )
        for i in range(len(elems)):
            self.witness_pool.append(elems[i].copy())
        return SliceSpan(start, UInt32(len(elems)))

    def push_constraints(
        mut self, elems: ImmSpan[ConstraintId, _]
    ) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self.constraint_pool))
        )
        for i in range(len(elems)):
            self.constraint_pool.append(elems[i])
        return SliceSpan(start, UInt32(len(elems)))

    def push_trait_refs(mut self, elems: ImmSpan[TraitRefId, _]) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self.trait_ref_pool))
        )
        for i in range(len(elems)):
            self.trait_ref_pool.append(elems[i])
        return SliceSpan(start, UInt32(len(elems)))

    def get(
        ref self, cid: ConformanceId
    ) -> ref[
        List[ConformanceRecord]._InteriorOrigin[origin_of(self.records)]
    ] ConformanceRecord:
        return self.records[Int(cid.local_index())]

    def conformances_for_target(
        self, target_decl: DeclId
    ) -> List[ConformanceId]:
        if case .some(lst) = self._by_target.find(target_decl):
            return lst.copy()
        return List[ConformanceId]()

    def mark_erroneous(mut self, cid: ConformanceId, diag_id: DiagId):
        var eff_diag = diag_id
        if not eff_diag.is_valid():
            comptime if get_defined_bool["MO_CHECK_STRICT_INVARIANTS", True]():
                abort(
                    "ConformanceArena.mark_erroneous requires a valid emitted"
                    " DiagId (Rule E1)"
                )
            else:
                self.has_internal_error = True
                eff_diag = DiagId.INTERNAL_FALLBACK
        if self.is_valid_id(cid):
            var lidx = Int(cid.local_index())
            self.records[lidx].is_erroneous = True
            self.records[lidx].primary_diag = eff_diag

    def invalidate_cache(mut self):
        self.cache.clear()

    def count(self) -> UInt32:
        return UInt32(len(self.records))
