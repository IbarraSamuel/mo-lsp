"""Canonical 5-layer OriginNode algebra, OriginSet, and Layer 1 OriginArena."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.hash import hash
from .ids import (
    DeclId,
    OriginId,
    ParamExprId,
    SliceSpan,
    TAG_BASE,
    TAG_MASK,
    TypeId,
    make_tagged_raw,
)


union OriginMutability(Equatable, Hashable, ImplicitlyCopyable):
    case imm()
    case mut()
    case parametric(ParamExprId)


@fieldwise_init
struct OriginSetElem(Equatable, Hashable, ImplicitlyCopyable):
    var mutability: OriginMutability
    var origin: OriginId


union OriginNode(Equatable, Hashable, ImplicitlyCopyable):
    # Layer 1: Normalized union (empty SliceSpan == untracked_origin)
    case origin_union(SliceSpan, OriginMutability)

    # Layer 2: Mutability cast
    case origin_mut_cast(OriginMutability, OriginId)

    # Layer 3: Subtree closure (origin + all reachable field/interior projections)
    case origin_subtree(OriginId, OriginMutability)

    # Layer 4: Field, element, and interior storage projections
    case origin_field(OriginId, UInt32, DeclId, OriginMutability)
    case origin_element(OriginId, ParamExprId, OriginMutability)
    case interior_origin(OriginId, UInt32, OriginMutability)

    # Layer 5: Atomic leaves (all carry OriginMutability so MutCast folds cleanly)
    case param_decl_ref(DeclId, OriginMutability)
    case param_index_ref(UInt16, UInt16, OriginMutability)
    case implicit_origin_ref(UInt16, UInt16, OriginMutability)
    case witness_origin(TypeId, DeclId, Bool, OriginMutability)
    case static_origin(OriginMutability)
    case comptime_origin(OriginMutability)
    case any_origin(OriginMutability)
    case untracked_origin(OriginMutability)


def hash_origin_ids(elems: ImmSpan[OriginId, _]) -> UInt64:
    var h = UInt64(len(elems)) * 0x9E37_79B9_7F4A_7C15
    for i in range(len(elems)):
        h = (h * 0xBF58_476D_1CE4_E5B9) ^ hash(elems[i])
    return h


def hash_origin_set_elems(elems: ImmSpan[OriginSetElem, _]) -> UInt64:
    var h = UInt64(len(elems)) * 0x9E37_79B9_7F4A_7C15
    for i in range(len(elems)):
        h = (h * 0xBF58_476D_1CE4_E5B9) ^ hash(elems[i])
    return h


def meet_mutability[
    F: def(ParamExprId, ParamExprId) -> ParamExprId
](a: OriginMutability, b: OriginMutability, make_and: F,) -> OriginMutability:
    """POC::And over OriginMutability (LITAttrs.cpp:379-386)."""
    if a == b:
        return a
    match (a, b):
        case (.imm(), _) | (_, .imm()):
            return .imm()
        case (.mut(), other) | (other, .mut()):
            return other
        case (.parametric(pa), .parametric(pb)):
            return .parametric(make_and(pa, pb))


def mutability_subtypes_to[
    F: def(ParamExprId, ParamExprId) -> ParamExprId
](from_mut: OriginMutability, to_mut: OriginMutability, make_and: F,) -> Bool:
    """Origin mutability subtyping: POC::And(to_mut, from_mut) == to_mut."""
    return meet_mutability(to_mut, from_mut, make_and) == to_mut


def _mut_rank(m: OriginMutability) -> UInt8:
    match m:
        case .imm():
            return 0
        case .mut():
            return 1
        case .parametric(_):
            return 2


def _compare_mutability(a: OriginMutability, b: OriginMutability) -> Int:
    var ra = _mut_rank(a)
    var rb = _mut_rank(b)
    if ra != rb:
        return -1 if ra < rb else 1
    if case .parametric(pa) = a:
        if case .parametric(pb) = b:
            return -1 if pa.raw < pb.raw else (1 if pa.raw > pb.raw else 0)
    return 0


struct OriginArena(Movable):
    """Hash-consed 5-layer canonical OriginId + OriginSet arena."""

    var _nodes: List[OriginNode]
    var _intern: Dict[OriginNode, OriginId]
    var _union_id_pool: List[OriginId]
    var _union_id_buckets: Dict[UInt64, List[SliceSpan]]
    var _origin_set_pool: List[OriginSetElem]
    var _origin_set_buckets: Dict[UInt64, List[SliceSpan]]
    var _constants_field_sym: UInt32
    var _subtree_magic_sym: UInt32
    var _imm_static_id: OriginId
    var tier_tag: UInt32

    def __init__(
        out self,
        constants_field_sym: UInt32 = 1,
        subtree_magic_sym: UInt32 = 2,
        tier_tag: UInt32 = TAG_BASE,
    ):
        self._nodes = List[OriginNode]()
        self._intern = Dict[OriginNode, OriginId]()
        self._union_id_pool = List[OriginId]()
        self._union_id_buckets = Dict[UInt64, List[SliceSpan]]()
        self._origin_set_pool = List[OriginSetElem]()
        self._origin_set_buckets = Dict[UInt64, List[SliceSpan]]()
        self._constants_field_sym = constants_field_sym
        self._subtree_magic_sym = subtree_magic_sym
        self._imm_static_id = OriginId.INVALID
        self.tier_tag = tier_tag & TAG_MASK
        if self.tier_tag == TAG_BASE:
            var static_base = self._intern_raw(.static_origin(.imm()))
            self._imm_static_id = self._intern_raw(
                .origin_field(
                    static_base, constants_field_sym, DeclId.INVALID, .imm()
                )
            )
        else:
            # Base tier always interns `imm_static_origin` at TAG_BASE | 1.
            self._imm_static_id = OriginId(1)

    def count(self) -> UInt32:
        return UInt32(len(self._nodes))

    def is_valid_id(self, oid: OriginId) -> Bool:
        return (
            oid.is_valid()
            and oid.tier_tag() == self.tier_tag
            and Int(oid.local_index()) < len(self._nodes)
        )

    def find_interned(self, node: OriginNode) -> OriginId:
        if case .some(existing) = self._intern.find(node):
            return existing
        return OriginId.INVALID

    def clone(self) -> OriginArena:
        """Creates an independent snapshot of this arena (used by read-only
        Phase 5 `Phase5Scratch` so transient projections/casts never mutate
        the shared `DeclMaterializer` arena).
        """
        var out = OriginArena(
            self._constants_field_sym, self._subtree_magic_sym, self.tier_tag
        )
        out._nodes = self._nodes.copy()
        out._intern = self._intern.copy()
        out._union_id_pool = self._union_id_pool.copy()
        out._union_id_buckets = self._union_id_buckets.copy()
        out._origin_set_pool = self._origin_set_pool.copy()
        out._origin_set_buckets = self._origin_set_buckets.copy()
        out._imm_static_id = self._imm_static_id
        return out^

    def imm_static_origin(self) -> OriginId:
        return self._imm_static_id

    def subtree_magic_sym(self) -> UInt32:
        return self._subtree_magic_sym

    def constants_field_sym(self) -> UInt32:
        return self._constants_field_sym

    def intern_param_decl_ref(
        mut self, decl: DeclId, mutability: OriginMutability
    ) -> OriginId:
        return self._intern_raw(.param_decl_ref(decl, mutability))

    def intern_param_index_ref(
        mut self, depth: UInt16, index: UInt16, mutability: OriginMutability
    ) -> OriginId:
        return self._intern_raw(.param_index_ref(depth, index, mutability))

    def intern_implicit_origin_ref(
        mut self, depth: UInt16, index: UInt16, mutability: OriginMutability
    ) -> OriginId:
        return self._intern_raw(.implicit_origin_ref(depth, index, mutability))

    def intern_witness_origin(
        mut self,
        base_type: TypeId,
        assoc_decl: DeclId,
        is_incoming: Bool,
        mutability: OriginMutability,
    ) -> OriginId:
        return self._intern_raw(
            .witness_origin(base_type, assoc_decl, is_incoming, mutability)
        )

    def intern_static_origin(
        mut self, mutability: OriginMutability
    ) -> OriginId:
        return self._intern_raw(.static_origin(mutability))

    def intern_comptime_origin(
        mut self, mutability: OriginMutability
    ) -> OriginId:
        return self._intern_raw(.comptime_origin(mutability))

    def intern_any_origin(mut self, mutability: OriginMutability) -> OriginId:
        return self._intern_raw(.any_origin(mutability))

    def intern_untracked_origin(
        mut self, mutability: OriginMutability
    ) -> OriginId:
        return self._intern_raw(.untracked_origin(mutability))

    def _intern_raw(mut self, node: OriginNode) -> OriginId:
        if case .some(existing) = self._intern.find(node):
            return existing
        var oid = OriginId(
            make_tagged_raw(self.tier_tag, UInt32(len(self._nodes)))
        )
        self._nodes.append(node)
        self._intern[node] = oid
        return oid

    def get(self, oid: OriginId) -> OriginNode:
        return self._nodes[Int(oid.local_index())]

    def mutability_of(self, oid: OriginId) -> OriginMutability:
        match self.get(oid):
            case .origin_union(_, m):
                return m
            case .origin_mut_cast(m, _):
                return m
            case .origin_subtree(_, m):
                return m
            case .origin_field(_, _, _, m):
                return m
            case .origin_element(_, _, m):
                return m
            case .interior_origin(_, _, m):
                return m
            case .param_decl_ref(_, m):
                return m
            case .param_index_ref(_, _, m):
                return m
            case .implicit_origin_ref(_, _, m):
                return m
            case .witness_origin(_, _, _, m):
                return m
            case .static_origin(m):
                return m
            case .comptime_origin(m):
                return m
            case .any_origin(m):
                return m
            case .untracked_origin(m):
                return m

    def strip_mut_cast(self, oid_in: OriginId) -> OriginId:
        var oid = oid_in
        var steps = 0
        var max_steps = len(self._nodes)
        while steps < max_steps:
            if not self.is_valid_id(oid):
                return oid
            if case .origin_mut_cast(_, inner) = self.get(oid):
                oid = inner
                steps += 1
            else:
                return oid
        return oid

    def _intern_union_slice(mut self, elems: List[OriginId]) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var elem_span = ImmSpan(elems)
        var h = hash_origin_ids(elem_span)
        var pool_span = ImmSpan(self._union_id_pool)
        ref bucket = self._union_id_buckets.setdefault(h, List[SliceSpan]())
        for i in range(len(bucket)):
            var existing = bucket[i]
            if existing.count != UInt32(len(elems)):
                continue
            var view = existing.view(pool_span)
            var same = True
            for j in range(len(elems)):
                if view[j] != elems[j]:
                    same = False
                    break
            if same:
                return existing
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self._union_id_pool))
        )
        for i in range(len(elems)):
            self._union_id_pool.append(elems[i])
        var span = SliceSpan(start, UInt32(len(elems)))
        bucket.append(span)
        return span

    def _compare_canonical(self, lhs_in: OriginId, rhs_in: OriginId) -> Int:
        """Deterministic total order matching ParameterAttr::compare (LITAttrs.cpp:253).
        """
        var lhs = self.strip_mut_cast(lhs_in)
        var rhs = self.strip_mut_cast(rhs_in)
        if lhs == rhs:
            return 0
        var rl = self._node_rank(lhs)
        var rr = self._node_rank(rhs)
        if rl != rr:
            return -1 if rl < rr else 1
        match (self.get(lhs), self.get(rhs)):
            case (.untracked_origin(ml), .untracked_origin(mr)):
                return _compare_mutability(ml, mr)
            case (.static_origin(ml), .static_origin(mr)):
                return _compare_mutability(ml, mr)
            case (.comptime_origin(ml), .comptime_origin(mr)):
                return _compare_mutability(ml, mr)
            case (.any_origin(ml), .any_origin(mr)):
                return _compare_mutability(ml, mr)
            case (.param_decl_ref(dl, ml), .param_decl_ref(dr, mr)):
                if dl.raw != dr.raw:
                    return -1 if dl.raw < dr.raw else 1
                return _compare_mutability(ml, mr)
            case (.param_index_ref(dl, il, ml), .param_index_ref(dr, ir, mr)):
                if dl != dr:
                    return -1 if dl < dr else 1
                if il != ir:
                    return -1 if il < ir else 1
                return _compare_mutability(ml, mr)
            case (
                .implicit_origin_ref(dl, il, ml),
                .implicit_origin_ref(dr, ir, mr),
            ):
                if dl != dr:
                    return -1 if dl < dr else 1
                if il != ir:
                    return -1 if il < ir else 1
                return _compare_mutability(ml, mr)
            case (
                .witness_origin(btl, adl, incl, ml),
                .witness_origin(btr, adr, incr, mr),
            ):
                if btl.raw != btr.raw:
                    return -1 if btl.raw < btr.raw else 1
                if adl.raw != adr.raw:
                    return -1 if adl.raw < adr.raw else 1
                if incl != incr:
                    return -1 if not incl else 1
                return _compare_mutability(ml, mr)
            case (
                .origin_field(bl, fl, fdl, ml),
                .origin_field(br, fr, fdr, mr),
            ):
                var cmp = self._compare_canonical(bl, br)
                if cmp != 0:
                    return cmp
                if fl != fr:
                    return -1 if fl < fr else 1
                if fdl.raw != fdr.raw:
                    return -1 if fdl.raw < fdr.raw else 1
                return _compare_mutability(ml, mr)
            case (
                .origin_element(bl, il, ml),
                .origin_element(br, ir, mr),
            ):
                var cmp = self._compare_canonical(bl, br)
                if cmp != 0:
                    return cmp
                if il.raw != ir.raw:
                    return -1 if il.raw < ir.raw else 1
                return _compare_mutability(ml, mr)
            case (.interior_origin(bl, tl, ml), .interior_origin(br, tr, mr)):
                var cmp = self._compare_canonical(bl, br)
                if cmp != 0:
                    return cmp
                if tl != tr:
                    return -1 if tl < tr else 1
                return _compare_mutability(ml, mr)
            case (.origin_subtree(bl, ml), .origin_subtree(br, mr)):
                var cmp = self._compare_canonical(bl, br)
                if cmp != 0:
                    return cmp
                return _compare_mutability(ml, mr)
            case _:
                return -1 if lhs.raw < rhs.raw else 1

    def _node_rank(self, oid: OriginId) -> UInt8:
        match self.get(oid):
            case .untracked_origin(_):
                return 0
            case .static_origin(_):
                return 1
            case .comptime_origin(_):
                return 2
            case .any_origin(_):
                return 3
            case .param_index_ref(_, _, _):
                return 4
            case .implicit_origin_ref(_, _, _):
                return 5
            case .param_decl_ref(_, _):
                return 6
            case .witness_origin(_, _, _, _):
                return 7
            case .origin_field(_, _, _, _):
                return 8
            case .origin_element(_, _, _):
                return 9
            case .interior_origin(_, _, _):
                return 10
            case .origin_subtree(_, _):
                return 11
            case .origin_mut_cast(_, _):
                return 12
            case .origin_union(_, _):
                return 13

    def _same_origin_modulo_mutability(
        self, a_in: OriginId, b_in: OriginId
    ) -> Bool:
        """Read-only structural equality modulo OriginMutability (for subtree absorption).
        """
        var a = self.strip_mut_cast(a_in)
        var b = self.strip_mut_cast(b_in)
        if a == b:
            return True
        if not self.is_valid_id(a) or not self.is_valid_id(b):
            return False
        match (self.get(a), self.get(b)):
            case (.untracked_origin(_), .untracked_origin(_)):
                return True
            case (.static_origin(_), .static_origin(_)):
                return True
            case (.comptime_origin(_), .comptime_origin(_)):
                return True
            case (.any_origin(_), .any_origin(_)):
                return True
            case (.param_decl_ref(da, _), .param_decl_ref(db, _)):
                return da == db
            case (.param_index_ref(da, ia, _), .param_index_ref(db, ib, _)):
                return da == db and ia == ib
            case (
                .implicit_origin_ref(da, ia, _),
                .implicit_origin_ref(db, ib, _),
            ):
                return da == db and ia == ib
            case (
                .witness_origin(bta, ada, inca, _),
                .witness_origin(btb, adb, incb, _),
            ):
                return bta == btb and ada == adb and inca == incb
            case (.origin_subtree(ba, _), .origin_subtree(bb, _)):
                return self._same_origin_modulo_mutability(ba, bb)
            case (
                .origin_field(ba, fa, fda, _),
                .origin_field(bb, fb, fdb, _),
            ):
                return (
                    fa == fb
                    and fda == fdb
                    and self._same_origin_modulo_mutability(ba, bb)
                )
            case (.origin_element(ba, ia, _), .origin_element(bb, ib, _)):
                return ia == ib and self._same_origin_modulo_mutability(ba, bb)
            case (.interior_origin(ba, ta, _), .interior_origin(bb, tb, _)):
                return ta == tb and self._same_origin_modulo_mutability(ba, bb)
            case (.origin_union(sa, _), .origin_union(sb, _)):
                if sa.count != sb.count:
                    return False
                var va = self.snapshot_union_ids(sa)
                var vb = self.snapshot_union_ids(sb)
                if len(va) != len(vb):
                    return False
                for i in range(len(va)):
                    if not self._same_origin_modulo_mutability(va[i], vb[i]):
                        return False
                return True
            case _:
                return False

    def _is_absorbed_by_subtrees(
        self, candidate: OriginId, subtree_bases: List[OriginId]
    ) -> Bool:
        """LITAttrs.cpp:312-333: x~ absorbs x.y.z and x.y~ (unless base == x).
        """
        var stripped = self.strip_mut_cast(candidate)
        var self_base = OriginId.INVALID
        if case .origin_subtree(b, _) = self.get(stripped):
            self_base = self.strip_mut_cast(b)

        var cur = stripped
        var steps = 0
        var max_steps = len(self._nodes) + 1
        while steps < max_steps:
            for i in range(len(subtree_bases)):
                if self._same_origin_modulo_mutability(cur, subtree_bases[i]):
                    if not (
                        self_base.is_valid()
                        and self._same_origin_modulo_mutability(cur, self_base)
                    ):
                        return True
            match self.get(cur):
                case .origin_subtree(b, _):
                    cur = self.strip_mut_cast(b)
                case .origin_field(b, _, _, _):
                    cur = self.strip_mut_cast(b)
                case .origin_element(b, _, _):
                    cur = self.strip_mut_cast(b)
                case .interior_origin(b, _, _):
                    cur = self.strip_mut_cast(b)
                case .origin_mut_cast(_, b):
                    cur = self.strip_mut_cast(b)
                case _:
                    return False
            steps += 1
        return False

    def intern_mut_cast(
        mut self, operand: OriginId, target_mut: OriginMutability
    ) -> OriginId:
        var cur_mut = self.mutability_of(operand)
        if cur_mut == target_mut:
            return operand
        match self.get(operand):
            case .origin_mut_cast(_, inner):
                return self.intern_mut_cast(inner, target_mut)
            case .any_origin(_):
                return self._intern_raw(.any_origin(target_mut))
            case .comptime_origin(_):
                return self._intern_raw(.comptime_origin(target_mut))
            case .untracked_origin(_):
                return self._intern_raw(.untracked_origin(target_mut))
            case .origin_union(span, _):
                var members = self.snapshot_union_ids(span)
                var elts = List[OriginId]()
                for i in range(len(members)):
                    elts.append(self.intern_mut_cast(members[i], target_mut))
                return self.intern_union_typed(elts, target_mut)
            case _:
                return self._intern_raw(.origin_mut_cast(target_mut, operand))

    def intern_subtree(mut self, base: OriginId) -> OriginId:
        match self.get(base):
            case .any_origin(_) | .untracked_origin(_):
                return base
            case .origin_mut_cast(m, inner):
                var sub = self.intern_subtree(inner)
                return self.intern_mut_cast(sub, m)
            case .origin_union(span, m):
                var members = self.snapshot_union_ids(span)
                var elts = List[OriginId]()
                for i in range(len(members)):
                    elts.append(self.intern_subtree(members[i]))
                return self.intern_union_typed(elts, m)
            case .origin_subtree(_, _):
                return base
            case _:
                return self._intern_raw(
                    .origin_subtree(base, self.mutability_of(base))
                )

    def intern_field(
        mut self,
        base: OriginId,
        field_sym: UInt32,
        field_decl: DeclId = DeclId.INVALID,
    ) raises -> OriginId:
        match self.get(base):
            case .any_origin(_) | .untracked_origin(_):
                return base
            case .origin_subtree(_, _):
                raise Error("field origin cannot be applied to a subtree")
            case .origin_mut_cast(m, inner):
                var f = self.intern_field(inner, field_sym, field_decl)
                return self.intern_mut_cast(f, m)
            case .origin_union(span, m):
                var members = self.snapshot_union_ids(span)
                var elts = List[OriginId]()
                for i in range(len(members)):
                    elts.append(
                        self.intern_field(members[i], field_sym, field_decl)
                    )
                return self.intern_union_typed(elts, m)
            case _:
                return self._intern_raw(
                    .origin_field(
                        base, field_sym, field_decl, self.mutability_of(base)
                    )
                )

    def intern_element(
        mut self,
        base: OriginId,
        index: ParamExprId,
    ) raises -> OriginId:
        """Canonical Layer 4 `OriginElementAttr` constructor (`LITAttrs.cpp:629`).

        Absorbs `any_origin`/`untracked_origin`, rejects `origin_subtree`,
        peels `origin_mut_cast` outside, and distributes over `origin_union`.
        """
        match self.get(base):
            case .any_origin(_) | .untracked_origin(_):
                return base
            case .origin_subtree(_, _):
                raise Error("element origin cannot be applied to a subtree")
            case .origin_mut_cast(m, inner):
                var e = self.intern_element(inner, index)
                return self.intern_mut_cast(e, m)
            case .origin_union(span, m):
                var members = self.snapshot_union_ids(span)
                var elts = List[OriginId]()
                for i in range(len(members)):
                    elts.append(self.intern_element(members[i], index))
                return self.intern_union_typed(elts, m)
            case _:
                return self._intern_raw(
                    .origin_element(base, index, self.mutability_of(base))
                )

    def _is_absorbed_element_in_union(
        self, candidate: OriginId, flat: List[OriginId]
    ) -> Bool:
        """LITAttrs.cpp:376-400: absorbs an element projection (`x[i]`,
        `x[i].f`, `x.f[i]`) when an enclosing projection (`x`, `x.f`) is also
        present in `flat`, while keeping field-only paths (`x`, `x.f`) intact.
        """
        var cur = self.strip_mut_cast(candidate)
        var has_element = False
        var steps = 0
        var max_steps = len(self._nodes) + 1
        while steps < max_steps and self.is_valid_id(cur):
            var next_base: OriginId
            match self.get(cur):
                case .origin_element(b, _, _):
                    has_element = True
                    next_base = self.strip_mut_cast(b)
                case .origin_field(b, _, _, _):
                    next_base = self.strip_mut_cast(b)
                case _:
                    break
            if not next_base.is_valid():
                break
            cur = next_base
            if has_element:
                for i in range(len(flat)):
                    if self._same_origin_modulo_mutability(cur, flat[i]):
                        return True
            steps += 1
        return False

    def intern_interior(
        mut self, base: OriginId, tag_sym: UInt32
    ) raises -> OriginId:
        match self.get(base):
            case .any_origin(_) | .untracked_origin(_):
                return base
            case .origin_subtree(_, _):
                raise Error("interior origin cannot be applied to a subtree")
            case .origin_mut_cast(m, inner):
                var iv = self.intern_interior(inner, tag_sym)
                return self.intern_mut_cast(iv, m)
            case .origin_union(span, m):
                var members = self.snapshot_union_ids(span)
                var elts = List[OriginId]()
                for i in range(len(members)):
                    elts.append(self.intern_interior(members[i], tag_sym))
                return self.intern_union_typed(elts, m)
            case _:
                return self._intern_raw(
                    .interior_origin(base, tag_sym, self.mutability_of(base))
                )

    def intern_union_typed(
        mut self, operands_in: List[OriginId], target_mut: OriginMutability
    ) -> OriginId:
        if len(operands_in) == 0:
            return self._intern_raw(.untracked_origin(target_mut))
        if len(operands_in) == 1:
            return self.intern_mut_cast(operands_in[0], target_mut)

        var flat = List[OriginId]()
        var seen = Dict[OriginId, Bool]()
        var subtree_bases = List[OriginId]()

        for i in range(len(operands_in)):
            var op = self.intern_mut_cast(operands_in[i], target_mut)
            match self.get(op):
                case .any_origin(_):
                    return op
                case .untracked_origin(_):
                    continue
                case .origin_union(span, _):
                    var members = self.snapshot_union_ids(span)
                    for j in range(len(members)):
                        var sub = self.intern_mut_cast(members[j], target_mut)
                        if case .any_origin(_) = self.get(sub):
                            return sub
                        if case .untracked_origin(_) = self.get(sub):
                            continue
                        if not seen.find(sub):
                            seen[sub] = True
                            flat.append(sub)
                            if case .origin_subtree(b, _) = self.get(
                                self.strip_mut_cast(sub)
                            ):
                                subtree_bases.append(self.strip_mut_cast(b))
                case _:
                    if not seen.find(op):
                        seen[op] = True
                        flat.append(op)
                        if case .origin_subtree(b, _) = self.get(
                            self.strip_mut_cast(op)
                        ):
                            subtree_bases.append(self.strip_mut_cast(b))

        var elem_filtered = List[OriginId](capacity=len(flat))
        for i in range(len(flat)):
            if not self._is_absorbed_element_in_union(flat[i], flat):
                elem_filtered.append(flat[i])

        var filtered = List[OriginId]()
        if len(subtree_bases) > 0:
            for i in range(len(elem_filtered)):
                if not self._is_absorbed_by_subtrees(
                    elem_filtered[i], subtree_bases
                ):
                    filtered.append(elem_filtered[i])
        else:
            filtered = elem_filtered^

        if len(filtered) == 0:
            return self._intern_raw(.untracked_origin(target_mut))
        if len(filtered) == 1:
            return filtered[0]

        for i in range(1, len(filtered)):
            var key = filtered[i]
            var j = i
            while j > 0 and self._compare_canonical(filtered[j - 1], key) > 0:
                filtered[j] = filtered[j - 1]
                j -= 1
            filtered[j] = key

        var span = self._intern_union_slice(filtered)
        return self._intern_raw(.origin_union(span, target_mut))

    def intern_union[
        F: def(ParamExprId, ParamExprId) -> ParamExprId
    ](mut self, operands: List[OriginId], make_and: F,) -> OriginId:
        if len(operands) == 0:
            return self._intern_raw(.untracked_origin(.imm()))
        if len(operands) == 1:
            return operands[0]
        var res_mut = self.mutability_of(operands[0])
        for i in range(1, len(operands)):
            res_mut = meet_mutability(
                res_mut, self.mutability_of(operands[i]), make_and
            )
        return self.intern_union_typed(operands, res_mut)

    def intern_union_default[
        F: def(ParamExprId, ParamExprId) -> ParamExprId
    ](mut self, operands: List[OriginId], make_and: F) -> OriginId:
        """Unions operands using meet mutability (`POC::And` for >= 2 parametric mutabilities).
        """
        if len(operands) == 0:
            return self._intern_raw(.untracked_origin(.imm()))
        if len(operands) == 1:
            return operands[0]
        var res_mut = self.mutability_of(operands[0])
        for i in range(1, len(operands)):
            var cur_m = self.mutability_of(operands[i])
            match res_mut:
                case .imm():
                    break
                case .mut():
                    res_mut = cur_m
                case .parametric(p1):
                    match cur_m:
                        case .imm():
                            res_mut = OriginMutability.imm()
                            break
                        case .mut():
                            pass
                        case .parametric(p2):
                            res_mut = OriginMutability.parametric(
                                p1 if p1 == p2 else make_and(p1, p2)
                            )
        return self.intern_union_typed(operands, res_mut)

    def _strip_mutability_for_covers(mut self, oid: OriginId) -> OriginId:
        match self.get(oid):
            case .origin_mut_cast(_, inner):
                return self._strip_mutability_for_covers(inner)
            case .origin_union(span, _):
                var copied = self.snapshot_union_ids(span)
                var elts = List[OriginId]()
                for i in range(len(copied)):
                    elts.append(self._strip_mutability_for_covers(copied[i]))
                return self.intern_union_typed(elts, .imm())
            case .origin_subtree(base, _):
                var sb = self._strip_mutability_for_covers(base)
                return self.intern_subtree(sb)
            case .origin_field(base, field_sym, field_decl, _):
                var sb = self._strip_mutability_for_covers(base)
                return self._intern_raw(
                    .origin_field(sb, field_sym, field_decl, .imm())
                )
            case .origin_element(base, idx, _):
                var sb = self._strip_mutability_for_covers(base)
                return self._intern_raw(.origin_element(sb, idx, .imm()))
            case .interior_origin(base, tag_sym, _):
                var sb = self._strip_mutability_for_covers(base)
                return self._intern_raw(.interior_origin(sb, tag_sym, .imm()))
            case .param_decl_ref(d, _):
                return self._intern_raw(.param_decl_ref(d, .imm()))
            case .param_index_ref(d, i, _):
                return self._intern_raw(.param_index_ref(d, i, .imm()))
            case .implicit_origin_ref(d, i, _):
                return self._intern_raw(.implicit_origin_ref(d, i, .imm()))
            case .witness_origin(bt, ad, inc, _):
                return self._intern_raw(.witness_origin(bt, ad, inc, .imm()))
            case .static_origin(_):
                return self._intern_raw(.static_origin(.imm()))
            case .comptime_origin(_):
                return self._intern_raw(.comptime_origin(.imm()))
            case .any_origin(_):
                return self._intern_raw(.any_origin(.imm()))
            case .untracked_origin(_):
                return self._intern_raw(.untracked_origin(.imm()))

    def covers_readonly(
        self, wider: OriginId, narrower: OriginId, depth: Int = 0
    ) -> Bool:
        """Pure read-only structural origin subsumption (`LITTypes.cpp:1073`).

        Compares origin sets modulo mutability with zero arena mutation:
        - `any_origin` covers everything; `untracked_origin`/empty union is
          covered by everything.
        - `origin_union` distributes: `w` covers `union(n_i)` iff `w` covers
          every `n_i`; `union(w_j)` covers `n` iff some `w_j` covers `n`.
        - `origin_subtree(wb)` covers `wb` and every field/element/interior/
          subtree projection derived from `wb`.
        - Enclosing origins cover `origin_element` and `origin_field`
          projections; `origin_element(wb, wi)` covers `origin_element(nb, ni)`
          when `wi == ni` and `wb` covers `nb`; `interior_origin` matches
          identical tag on a covered base (or enclosing `origin_subtree`).
        """
        if (
            depth > 32
            or not self.is_valid_id(wider)
            or not self.is_valid_id(narrower)
        ):
            return False

        var w = self.strip_mut_cast(wider)
        var n = self.strip_mut_cast(narrower)
        if not self.is_valid_id(w) or not self.is_valid_id(n):
            return False

        if w == n or self._same_origin_modulo_mutability(w, n):
            return True

        var wn = self.get(w)
        var nn = self.get(n)

        # `any_origin` covers every origin.
        if case .any_origin(_) = wn:
            return True

        # `untracked_origin` and empty `origin_union` are covered by every origin.
        if case .untracked_origin(_) = nn:
            return True
        if case .origin_union(nspan, _) = nn:
            if nspan.is_empty():
                return True
            var n_start = Int(nspan.local_start())
            var n_end = n_start + Int(nspan.count)
            if n_end > len(self._union_id_pool):
                return False
            for i in range(n_start, n_end):
                if not self.covers_readonly(
                    w, self._union_id_pool[i], depth + 1
                ):
                    return False
            return True

        # Non-empty `narrower` cannot be covered by `untracked_origin`.
        if case .untracked_origin(_) = wn:
            return False

        # `wider` union covers `n` if any union member covers `n`.
        if case .origin_union(wspan, _) = wn:
            if wspan.is_empty():
                return False
            var w_start = Int(wspan.local_start())
            var w_end = w_start + Int(wspan.count)
            if w_end > len(self._union_id_pool):
                return False
            for i in range(w_start, w_end):
                if self.covers_readonly(self._union_id_pool[i], n, depth + 1):
                    return True
            return False

        # `origin_subtree(wb)` covers `wb` and all projections/interiors/subtrees under `wb`.
        if case .origin_subtree(wb, _) = wn:
            var cur = n
            var steps = 0
            while steps < 64 and self.is_valid_id(cur):
                if self.covers_readonly(wb, cur, depth + 1):
                    return True
                match self.get(cur):
                    case .origin_subtree(nb, _):
                        cur = self.strip_mut_cast(nb)
                    case .origin_field(nb, _, _, _):
                        cur = self.strip_mut_cast(nb)
                    case .origin_element(nb, _, _):
                        cur = self.strip_mut_cast(nb)
                    case .interior_origin(nb, _, _):
                        cur = self.strip_mut_cast(nb)
                    case _:
                        break
                steps += 1
            return False

        # Layer 4 projections on `narrower`.
        match nn:
            case .origin_element(nb, ni, _):
                if case .origin_element(wb, wi, _) = wn:
                    if wi == ni and self.covers_readonly(wb, nb, depth + 1):
                        return True
                return self.covers_readonly(w, nb, depth + 1)
            case .origin_field(nb, nf, nd, _):
                if case .origin_field(wb, wf, wd, _) = wn:
                    if (
                        wf == nf
                        and (wd == nd or not wd.is_valid() or not nd.is_valid())
                        and self.covers_readonly(wb, nb, depth + 1)
                    ):
                        return True
                return self.covers_readonly(w, nb, depth + 1)
            case .interior_origin(nb, nt, _):
                if case .interior_origin(wb, wt, _) = wn:
                    return wt == nt and self.covers_readonly(wb, nb, depth + 1)
                return False
            case _:
                return False

    def covers(mut self, wider: OriginId, narrower: OriginId) -> Bool:
        return self.covers_readonly(wider, narrower)

    def _intern_origin_set_slice(
        mut self, elems: List[OriginSetElem]
    ) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var elem_span = ImmSpan(elems)
        var h = hash_origin_set_elems(elem_span)
        var pool_span = ImmSpan(self._origin_set_pool)
        ref bucket = self._origin_set_buckets.setdefault(h, List[SliceSpan]())
        for i in range(len(bucket)):
            var existing = bucket[i]
            if existing.count != UInt32(len(elems)):
                continue
            var view = existing.view(pool_span)
            var same = True
            for j in range(len(elems)):
                if view[j] != elems[j]:
                    same = False
                    break
            if same:
                return existing
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self._origin_set_pool))
        )
        for i in range(len(elems)):
            self._origin_set_pool.append(elems[i])
        var span = SliceSpan(start, UInt32(len(elems)))
        bucket.append(span)
        return span

    def _compare_origin_set_elem(
        self, lhs: OriginSetElem, rhs: OriginSetElem
    ) -> Int:
        var mcmp = _compare_mutability(lhs.mutability, rhs.mutability)
        if mcmp != 0:
            return mcmp
        return self._compare_canonical(lhs.origin, rhs.origin)

    def intern_origin_set(mut self, operands_in: List[OriginId]) -> SliceSpan:
        var elems = List[OriginSetElem]()
        var work = List[Tuple[OriginId, Optional[OriginMutability]]]()
        for i in range(len(operands_in) - 1, -1, -1):
            work.append((operands_in[i], Optional[OriginMutability](None)))
        while len(work) > 0:
            var item = work.pop()
            var op = item[0]
            var cast_ov = item[1]
            if not self.is_valid_id(op):
                continue
            var stripped_op = self.strip_mut_cast(op)
            if not self.is_valid_id(stripped_op):
                continue
            var eff_ov = cast_ov
            if not eff_ov and stripped_op != op:
                eff_ov = self.mutability_of(op)
            match self.get(stripped_op):
                case .any_origin(am):
                    var eff_m = eff_ov.or_else(am)
                    var casted = self.intern_mut_cast(stripped_op, eff_m)
                    elems.append(OriginSetElem(eff_m, casted))
                case .untracked_origin(_):
                    continue
                case .origin_union(span, _):
                    var members = self.snapshot_union_ids(span)
                    for j in range(len(members) - 1, -1, -1):
                        work.append((members[j], eff_ov))
                case _:
                    var member = stripped_op
                    if case .some(ov) = eff_ov:
                        member = self.intern_mut_cast(stripped_op, ov)
                    var final_stripped = self.strip_mut_cast(member)
                    if case .untracked_origin(_) = self.get(final_stripped):
                        continue
                    elems.append(
                        OriginSetElem(
                            self.mutability_of(member), final_stripped
                        )
                    )

        for i in range(1, len(elems)):
            var key = elems[i]
            var j = i
            while (
                j > 0 and self._compare_origin_set_elem(elems[j - 1], key) > 0
            ):
                elems[j] = elems[j - 1]
                j -= 1
            elems[j] = key

        var dedup = List[OriginSetElem]()
        for i in range(len(elems)):
            if len(dedup) == 0 or dedup[len(dedup) - 1] != elems[i]:
                dedup.append(elems[i])

        return self._intern_origin_set_slice(dedup)

    def snapshot_union_ids(self, union_span: SliceSpan) -> List[OriginId]:
        var out = List[OriginId]()
        var end = Int(union_span.local_start()) + Int(union_span.count)
        if union_span.is_empty() or end > len(self._union_id_pool):
            return out^
        var view = union_span.view(ImmSpan(self._union_id_pool))
        for i in range(len(view)):
            out.append(view[i])
        return out^

    def snapshot_origin_set(self, set_span: SliceSpan) -> List[OriginSetElem]:
        var out = List[OriginSetElem]()
        var end = Int(set_span.local_start()) + Int(set_span.count)
        if set_span.is_empty() or end > len(self._origin_set_pool):
            return out^
        var view = set_span.view(ImmSpan(self._origin_set_pool))
        for i in range(len(view)):
            out.append(view[i])
        return out^

    def intern_origin_set_elems(
        mut self, elems_in: List[OriginSetElem]
    ) -> SliceSpan:
        var elems = List[OriginSetElem]()
        var work = List[Tuple[OriginId, OriginMutability]]()
        for i in range(len(elems_in) - 1, -1, -1):
            work.append((elems_in[i].origin, elems_in[i].mutability))
        while len(work) > 0:
            var item = work.pop()
            var op = item[0]
            var m = item[1]
            if not self.is_valid_id(op):
                continue
            var stripped_op = self.strip_mut_cast(op)
            if not self.is_valid_id(stripped_op):
                continue
            match self.get(stripped_op):
                case .any_origin(_):
                    var casted = self.intern_mut_cast(stripped_op, m)
                    elems.append(OriginSetElem(m, casted))
                case .untracked_origin(_):
                    continue
                case .origin_union(span, _):
                    var members = self.snapshot_union_ids(span)
                    for j in range(len(members) - 1, -1, -1):
                        work.append((members[j], m))
                case _:
                    var final_elem_oid = self.strip_mut_cast(
                        self.intern_mut_cast(stripped_op, m)
                    )
                    elems.append(OriginSetElem(m, final_elem_oid))

        for i in range(1, len(elems)):
            var key = elems[i]
            var j = i
            while (
                j > 0 and self._compare_origin_set_elem(elems[j - 1], key) > 0
            ):
                elems[j] = elems[j - 1]
                j -= 1
            elems[j] = key

        var dedup = List[OriginSetElem]()
        for i in range(len(elems)):
            if len(dedup) == 0 or dedup[len(dedup) - 1] != elems[i]:
                dedup.append(elems[i])

        return self._intern_origin_set_slice(dedup)

    def intern_origin_set_union(
        mut self, set_span: SliceSpan, target_mut: OriginMutability
    ) -> OriginId:
        var copied = self.snapshot_origin_set(set_span)
        var ops = List[OriginId]()
        for i in range(len(copied)):
            ops.append(
                self.intern_mut_cast(copied[i].origin, copied[i].mutability)
            )
        return self.intern_union_typed(ops, target_mut)

    def _origin_is_subtree_for_field(self, start_oid: OriginId) -> Bool:
        var stack = List[OriginId]()
        var seen = Set[OriginId]()
        stack.append(start_oid)
        while len(stack) > 0:
            var oid = stack.pop()
            if not self.is_valid_id(oid):
                return True
            if oid in seen:
                continue
            seen.add(oid)
            var peeled = self.strip_mut_cast(oid)
            if not self.is_valid_id(peeled):
                return True
            match self.get(peeled):
                case .origin_subtree(_, _):
                    return True
                case .origin_union(span, _):
                    var s = Int(span.local_start())
                    var end = s + Int(span.count)
                    if end > len(self._union_id_pool):
                        return True
                    for i in range(s, end):
                        stack.append(self._union_id_pool[i])
                case _:
                    pass
        return False

    def is_simple_constant(self, start_oid: OriginId) -> Bool:
        """Matches LITAttrs.cpp ParameterAttr::isSimpleConstant (AnyOrigin is NOT a simple constant per LITAttrs.td:378).
        """
        if not self.is_valid_id(start_oid):
            return False
        var stack = List[OriginId]()
        var seen = Set[OriginId]()
        stack.append(start_oid)
        while len(stack) > 0:
            var oid = stack.pop()
            if not self.is_valid_id(oid):
                return False
            if oid in seen:
                continue
            seen.add(oid)
            if case .parametric(_) = self.mutability_of(oid):
                return False
            match self.get(oid):
                case (
                    .static_origin(_)
                    | .comptime_origin(_)
                    | .untracked_origin(_)
                ):
                    pass
                case .any_origin(_):
                    return False
                case .origin_mut_cast(_, inner):
                    stack.append(inner)
                case .origin_subtree(base, _):
                    stack.append(base)
                case .origin_field(base, _, _, _):
                    if self._origin_is_subtree_for_field(base):
                        return False
                    stack.append(base)
                case .origin_element(_, _, _):
                    return False
                case .interior_origin(base, _, _):
                    if self._origin_is_subtree_for_field(base):
                        return False
                    stack.append(base)
                case .origin_union(span, _):
                    var s = Int(span.local_start())
                    var end = s + Int(span.count)
                    if end > len(self._union_id_pool):
                        return False
                    for i in range(s, end):
                        stack.append(self._union_id_pool[i])
                case (
                    .param_decl_ref(_, _)
                    | .param_index_ref(_, _, _)
                    | .implicit_origin_ref(_, _, _)
                    | .witness_origin(_, _, _, _)
                ):
                    return False
        return True

    def eval_origin_eq_constant(
        self, lhs: OriginId, rhs: OriginId
    ) -> Optional[Bool]:
        """Folds #lit.origin.eq<lhs, rhs> per LITAttrs.cpp:227-240 & 07:125-127.
        """
        if not self.is_valid_id(lhs) or not self.is_valid_id(rhs):
            return None
        if lhs == rhs:
            return True
        if self.is_simple_constant(lhs) and self.is_simple_constant(rhs):
            return False
        return None
