"""Exhaustive, iterative, O(|V|) DAG-sharing IR transformer and predicate engine.

Single structural source of truth covering:
- All 43 `TypeKind` variants (`FnParamSpec`, `FnMetadata`, `ConstraintNode`)
- All 25 `ParamExprNode` variants
- All 23 `PValue` variants
- All 12 `OriginNode` variants and all 3 `OriginMutability` variants
- `TraitRefNode` (`params`, `immediate_parents`, `canonical_ancestors`)
"""

from std.collections import Dict, ImmSpan, List, Optional, Set
from .ids import (
    ConstraintId,
    DeclId,
    DiagId,
    OriginId,
    ParamExprId,
    SliceSpan,
    TraitRefId,
    TypeId,
)
from .origins import OriginArena, OriginMutability, OriginNode, OriginSetElem
from .param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
)
from .traits_ir import ConstraintArena, TraitRefArena
from .types import (
    FnMetadata,
    FnParamSpec,
    OriginAccessRoot,
    OriginAccessSetEntry,
    TypeArena,
    TypeKind,
)


comptime DAG_KIND_PE: UInt8 = 0
comptime DAG_KIND_TYPE: UInt8 = 1
comptime DAG_KIND_ORIGIN: UInt8 = 2
comptime DAG_KIND_TRAIT_REF: UInt8 = 3


@fieldwise_init
struct DagWorkItem(Equatable, Hashable, TrivialRegisterPassable):
    """Explicit heap post-order work item across IR arenas."""

    var kind: UInt8
    var depth: UInt16
    var raw_id: UInt32
    var is_post: Bool


@always_inline
def dag_memo_key(
    depth: UInt16, raw_id: UInt32, depth_sensitive: Bool
) -> UInt64:
    if depth_sensitive:
        return (UInt64(depth) << 32) | UInt64(raw_id)
    return UInt64(raw_id)


@always_inline
def dag_visit_key(
    kind: UInt8, depth: UInt16, raw_id: UInt32, depth_sensitive: Bool
) -> UInt64:
    return (UInt64(kind) << 48) | dag_memo_key(depth, raw_id, depth_sensitive)


struct DagMemo(Movable):
    """Per-pass O(|V|) memoization tables across ParamExpr, Type, Origin, and TraitRef.
    """

    var pe_memo: Dict[UInt64, ParamExprId]
    var type_memo: Dict[UInt64, TypeId]
    var origin_memo: Dict[UInt64, OriginId]
    var trait_memo: Dict[UInt64, TraitRefId]

    def __init__(out self):
        self.pe_memo = Dict[UInt64, ParamExprId]()
        self.type_memo = Dict[UInt64, TypeId]()
        self.origin_memo = Dict[UInt64, OriginId]()
        self.trait_memo = Dict[UInt64, TraitRefId]()

    def clear(mut self):
        self.pe_memo.clear()
        self.type_memo.clear()
        self.origin_memo.clear()
        self.trait_memo.clear()

    @always_inline
    def lookup_pe(
        self, depth: UInt16, pid: ParamExprId, depth_sensitive: Bool
    ) -> ParamExprId:
        if not pid.is_valid():
            return pid
        var key = dag_memo_key(depth, pid.raw, depth_sensitive)
        return self.pe_memo.find(key).or_else(pid)

    @always_inline
    def lookup_type(
        self,
        types: TypeArena,
        depth: UInt16,
        tid: TypeId,
        depth_sensitive: Bool,
    ) -> TypeId:
        if not tid.is_valid() or Int(tid.raw) >= Int(types.count()):
            return tid
        var ct = types.resolve_canonical(tid)
        if not ct.is_valid() or Int(ct.raw) >= Int(types.count()):
            return tid
        var key = dag_memo_key(depth, ct.raw, depth_sensitive)
        var mapped = self.type_memo.find(key).or_else(ct)
        return tid if mapped == ct else mapped

    @always_inline
    def lookup_origin(
        self, depth: UInt16, oid: OriginId, depth_sensitive: Bool
    ) -> OriginId:
        if not oid.is_valid():
            return oid
        var key = dag_memo_key(depth, oid.raw, depth_sensitive)
        return self.origin_memo.find(key).or_else(oid)

    @always_inline
    def lookup_trait(
        self, depth: UInt16, tref: TraitRefId, depth_sensitive: Bool
    ) -> TraitRefId:
        if not tref.is_valid():
            return tref
        var key = dag_memo_key(depth, tref.raw, depth_sensitive)
        return self.trait_memo.find(key).or_else(tref)


# ==============================================================================
# Layer-1 Canonical IR Helpers
# ==============================================================================


def normalize_mutability_expr(
    pid: ParamExprId, exprs: ParamExprStore
) -> OriginMutability:
    """Collapses constant Bool/Int mutability expressions (including stdlib
    `Bool` single-field `struct_val` / `struct_extract` wrappers) into `.mut()` / `.imm()`.
    """
    var cur = pid
    var nm_hops = 0
    while nm_hops < 6 and cur.is_valid() and Int(cur.raw) < len(exprs.nodes):
        nm_hops += 1
        var n_cur = exprs.nodes[Int(cur.raw)]
        if case .value(.bool_val(b)) = n_cur:
            return OriginMutability.mut() if b else OriginMutability.imm()
        elif case .value(.int_val(iv, _)) = n_cur:
            return OriginMutability.mut() if iv != 0 else OriginMutability.imm()
        elif case .value(.struct_val(_, fspan)) = n_cur:
            if fspan.count == 1:
                var fv = exprs.args_view(fspan)
                if len(fv) == 1 and fv[0].is_valid():
                    cur = fv[0]
                    continue
            break
        elif case .struct_extract(base_pe, fidx, _) = n_cur:
            if fidx == 0 and base_pe.is_valid():
                cur = base_pe
                continue
            break
        elif case .struct_extract_named(base_pe, _, _) = n_cur:
            if base_pe.is_valid():
                cur = base_pe
                continue
            break
        elif case .upcast(inn, _) = n_cur:
            if inn.is_valid():
                cur = inn
                continue
            break
        elif case .downcast(inn, _) = n_cur:
            if inn.is_valid():
                cur = inn
                continue
            break
        elif case .value(.symbolic_param_expr(inn)) = n_cur:
            if inn.is_valid():
                cur = inn
                continue
            break
        else:
            break
    return OriginMutability.parametric(pid)


def subst_origin_field(
    mut origins: OriginArena,
    nb: OriginId,
    fsym: UInt32,
    fdecl: DeclId,
    new_mut: OriginMutability,
) -> OriginId:
    """Canonical field-origin reconstruction preserving subtree absorption & union distribution.
    """
    if not nb.is_valid() or Int(nb.raw) >= Int(origins.count()):
        return nb
    var stripped = origins.strip_mut_cast(nb)
    if not stripped.is_valid() or Int(stripped.raw) >= Int(origins.count()):
        return origins.intern_mut_cast(nb, new_mut)
    match origins.get(stripped):
        case .origin_subtree(_, _):
            return origins.intern_mut_cast(nb, new_mut)
        case .origin_union(span, _):
            var members = origins.snapshot_union_ids(span)
            var elts = List[OriginId](capacity=len(members))
            for i in range(len(members)):
                elts.append(
                    subst_origin_field(
                        origins,
                        members[i],
                        fsym,
                        fdecl,
                        origins.mutability_of(members[i]),
                    )
                )
            return origins.intern_union_typed(elts, new_mut)
        case .origin_field(_, e_fsym, e_fdecl, _):
            if e_fsym == fsym and (
                e_fdecl == fdecl
                or not e_fdecl.is_valid()
                or not fdecl.is_valid()
            ):
                return origins.intern_mut_cast(nb, new_mut)
            try:
                var f_oid = origins.intern_field(stripped, fsym, fdecl)
                return origins.intern_mut_cast(f_oid, new_mut)
            except:
                return origins.intern_mut_cast(nb, new_mut)
        case _:
            try:
                var f_oid = origins.intern_field(stripped, fsym, fdecl)
                return origins.intern_mut_cast(f_oid, new_mut)
            except:
                return origins.intern_mut_cast(nb, new_mut)


def subst_origin_element(
    mut origins: OriginArena,
    nb: OriginId,
    idx_pe: ParamExprId,
    new_mut: OriginMutability,
) -> OriginId:
    """Canonical element-origin reconstruction preserving subtree absorption & union distribution.
    """
    if not nb.is_valid() or Int(nb.raw) >= Int(origins.count()):
        return nb
    var stripped = origins.strip_mut_cast(nb)
    if not stripped.is_valid() or Int(stripped.raw) >= Int(origins.count()):
        return origins.intern_mut_cast(nb, new_mut)
    match origins.get(stripped):
        case .origin_subtree(_, _):
            return origins.intern_mut_cast(nb, new_mut)
        case .origin_union(span, _):
            var members = origins.snapshot_union_ids(span)
            var elts = List[OriginId](capacity=len(members))
            for i in range(len(members)):
                elts.append(
                    subst_origin_element(
                        origins,
                        members[i],
                        idx_pe,
                        origins.mutability_of(members[i]),
                    )
                )
            return origins.intern_union_typed(elts, new_mut)
        case _:
            try:
                var e_oid = origins.intern_element(stripped, idx_pe)
                return origins.intern_mut_cast(e_oid, new_mut)
            except:
                return origins.intern_mut_cast(nb, new_mut)


def subst_origin_interior(
    mut origins: OriginArena,
    nb: OriginId,
    tag_sym: UInt32,
    new_mut: OriginMutability,
) -> OriginId:
    """Canonical interior-origin reconstruction preserving subtree absorption & union distribution.
    """
    if not nb.is_valid() or Int(nb.raw) >= Int(origins.count()):
        return nb
    var stripped = origins.strip_mut_cast(nb)
    if not stripped.is_valid() or Int(stripped.raw) >= Int(origins.count()):
        return origins.intern_mut_cast(nb, new_mut)
    match origins.get(stripped):
        case .origin_subtree(_, _):
            return origins.intern_mut_cast(nb, new_mut)
        case .origin_union(span, _):
            var members = origins.snapshot_union_ids(span)
            var elts = List[OriginId](capacity=len(members))
            for i in range(len(members)):
                elts.append(
                    subst_origin_interior(
                        origins,
                        members[i],
                        tag_sym,
                        origins.mutability_of(members[i]),
                    )
                )
            return origins.intern_union_typed(elts, new_mut)
        case _:
            try:
                var i_oid = origins.intern_interior(stripped, tag_sym)
                return origins.intern_mut_cast(i_oid, new_mut)
            except:
                return origins.intern_mut_cast(nb, new_mut)


def extract_type_from_param_expr(
    pe_in: ParamExprId,
    exprs: ParamExprStore,
    mut types: TypeArena,
    depth_offset: UInt16 = 0,
    unwrap_upcast: Bool = False,
) -> Optional[TypeId]:
    """Projects a replacement ParamExprId into a TypeId for `param_decl_type`/`param_index_type`.
    """
    var cur = pe_in
    for _ in range(8):
        if not cur.is_valid() or Int(cur.raw) >= len(exprs.nodes):
            return None
        match exprs.nodes[Int(cur.raw)]:
            case .value(pv):
                match pv:
                    case .type_val(rt):
                        return rt if rt.is_valid() else None
                    case .singleton_val(rt):
                        return rt if rt.is_valid() else None
                    case .error_pval(did):
                        if did.is_valid():
                            return types.make_error_type(did)
                        return None
                    case .symbolic_param_expr(se):
                        if se == cur:
                            return None
                        cur = se
                    case _:
                        return None
            case .type_param(rt, _):
                return rt if rt.is_valid() else None
            case .param_decl_ref(rpd, _):
                if rpd.is_valid():
                    return types.intern(TypeKind.param_decl_type(rpd))
                return None
            case .param_index_ref(bd, bidx, _):
                return types.intern(
                    TypeKind.param_index_type(bd + depth_offset, bidx)
                )
            case .upcast(inner, _) | .downcast(inner, _):
                if inner == cur:
                    return None
                cur = inner
            case .param_list_get(_, _, rt_n) | .struct_extract_named(
                _, _, rt_n
            ):
                var is_ty_res = False
                if rt_n.is_valid() and Int(rt_n.raw) < Int(types.count()):
                    var rtc = types.resolve_canonical(rt_n)
                    if rtc.is_valid() and Int(rtc.raw) < Int(types.count()):
                        match types.get(rtc).kind:
                            case (
                                .type_type()
                                | .meta_type(_)
                                | .trait_type(_)
                                | .trait_intersection(_)
                                | .some_trait(_)
                                | .param_decl_type(_)
                                | .param_index_type(_, _)
                            ):
                                is_ty_res = True
                            case _:
                                pass
                if is_ty_res:
                    return types.intern(
                        TypeKind.type_projection(
                            TypeId.INVALID, DeclId.INVALID, cur
                        )
                    )
                return None
            case _:
                return None
    return None


def _extract_origin_from_param_expr_impl(
    pe_in: ParamExprId,
    exprs: ParamExprStore,
    mut origins: OriginArena,
    new_mut: OriginMutability,
    depth_offset: UInt16,
    depth: Int,
) -> Optional[OriginId]:
    if depth > 6:
        return None
    var cur = pe_in
    for _ in range(8):
        if not cur.is_valid() or Int(cur.raw) >= len(exprs.nodes):
            return None
        match exprs.nodes[Int(cur.raw)]:
            case .value(pv):
                match pv:
                    case .origin_val(ov):
                        if ov.is_valid() and Int(ov.raw) < Int(origins.count()):
                            if new_mut == OriginMutability.imm():
                                return origins.intern_mut_cast(
                                    ov, OriginMutability.imm()
                                )
                            if case .parametric(_) = new_mut:
                                return ov
                            return origins.intern_mut_cast(ov, new_mut)
                        return None
                    case .struct_val(_, fspan):
                        var fv = exprs.args_view(fspan)
                        if len(fv) == 1 and fv[0].is_valid() and fv[0] != cur:
                            cur = fv[0]
                            continue
                        return None
                    case .symbolic_param_expr(se):
                        if se == cur:
                            return None
                        cur = se
                    case _:
                        return None
            case .upcast(inner, _) | .downcast(inner, _):
                if inner == cur:
                    return None
                cur = inner
            case .param_decl_ref(rpd, _):
                if rpd.is_valid():
                    return origins.intern_param_decl_ref(rpd, new_mut)
                return None
            case .param_index_ref(bd, bidx, _):
                return origins.intern_param_index_ref(
                    bd + depth_offset, bidx, new_mut
                )
            case _:
                return None
    return None


def extract_origin_from_param_expr(
    pe_in: ParamExprId,
    exprs: ParamExprStore,
    mut origins: OriginArena,
    new_mut: OriginMutability,
    depth_offset: UInt16 = 0,
    depth: Int = 0,
) -> Optional[OriginId]:
    """Projects a replacement ParamExprId into an OriginId for `OriginNode.param_*_ref`.
    """
    return _extract_origin_from_param_expr_impl(
        pe_in, exprs, origins, new_mut, depth_offset, depth
    )


def _pe_is_origin_val_or_origin_param(
    pe: ParamExprId, exprs: ParamExprStore, types: TypeArena
) -> Bool:
    """True iff `pe` (peeling symbolic/upcast/downcast wrappers) is a concrete
    `origin_val` or an `origin_type`-typed parameter reference — preventing
    `Origin[mut=b, _mlir_origin=o]` from ever misreading `mut: Bool` as an origin.
    """
    var cur = pe
    for _ in range(6):
        if not cur.is_valid() or Int(cur.raw) >= len(exprs.nodes):
            return False
        match exprs.nodes[Int(cur.raw)]:
            case .value(.origin_val(_)):
                return True
            case .value(.symbolic_param_expr(se)):
                if se == cur:
                    return False
                cur = se
            case .upcast(inner, _) | .downcast(inner, _):
                if inner == cur:
                    return False
                cur = inner
            case .param_decl_ref(_, pt) | .param_index_ref(_, _, pt):
                if not pt.is_valid() or Int(pt.raw) >= Int(types.count()):
                    return False
                var ptc = types.resolve_canonical(pt)
                if not ptc.is_valid() or Int(ptc.raw) >= Int(types.count()):
                    return False
                if case .origin_type(_) = types.get(ptc).kind:
                    return True
                return False
            case _:
                return False
    return False


def _extract_origin_from_origin_struct_type(
    st_tid: TypeId,
    types: TypeArena,
    exprs: ParamExprStore,
    mut origins: OriginArena,
    new_mut: OriginMutability,
    depth_offset: UInt16,
    depth: Int,
) -> Optional[OriginId]:
    """Unwraps zero-field singleton `Origin[mut, _mlir_origin]` `struct_type`
    parameters (e.g. `ImmutAnyOrigin` / `MutAnyOrigin` / `ImmStaticOrigin` where
    `PValue.struct_val` has empty `fspan` and carries `_mlir_origin` in `pspan`).
    Guards strictly against non-`Origin` generic views (`Span`/`Pointer`) by
    requiring `1 <= len(pspan) <= 2`, zero `type_val`/`type_param` args, and an
    `origin_val` or `origin_type`-typed param slot.
    """
    if (
        depth > 6
        or not st_tid.is_valid()
        or Int(st_tid.raw) >= Int(types.count())
    ):
        return None
    var stc = types.resolve_canonical(st_tid)
    if not stc.is_valid() or Int(stc.raw) >= Int(types.count()):
        return None
    if case .struct_type(_, pspan) = types.get(stc).kind:
        var pv = types.param_slice_view(pspan)
        if len(pv) == 0 or len(pv) > 2:
            return None
        for pi in range(len(pv)):
            var ppe = pv[pi]
            if ppe.is_valid() and Int(ppe.raw) < len(exprs.nodes):
                match exprs.nodes[Int(ppe.raw)]:
                    case .value(.type_val(_)) | .type_param(_, _):
                        return None
                    case _:
                        pass
        for pi in range(len(pv)):
            var ppe = pv[pi]
            if _pe_is_origin_val_or_origin_param(ppe, exprs, types):
                if case .some(po) = _extract_origin_from_param_expr_impl(
                    ppe,
                    exprs,
                    origins,
                    new_mut,
                    depth_offset,
                    depth + 1,
                ):
                    return po
    return None


def extract_origin_from_param_expr_with_types(
    pe_in: ParamExprId,
    exprs: ParamExprStore,
    types: TypeArena,
    mut origins: OriginArena,
    new_mut: OriginMutability,
    depth_offset: UInt16 = 0,
    depth: Int = 0,
) -> Optional[OriginId]:
    """Like `extract_origin_from_param_expr`, also unwrapping zero-field
    singleton `Origin[mut, _mlir_origin]` `struct_val` / `singleton_val` values
    whose `_mlir_origin` resides in `st_tid`'s type parameter slice."""
    if case .some(direct) = _extract_origin_from_param_expr_impl(
        pe_in, exprs, origins, new_mut, depth_offset, depth
    ):
        return direct
    if depth > 6:
        return None
    var cur = pe_in
    for _ in range(8):
        if not cur.is_valid() or Int(cur.raw) >= len(exprs.nodes):
            return None
        match exprs.nodes[Int(cur.raw)]:
            case .value(pv):
                match pv:
                    case .struct_val(st_tid, fspan):
                        if fspan.is_empty():
                            return _extract_origin_from_origin_struct_type(
                                st_tid,
                                types,
                                exprs,
                                origins,
                                new_mut,
                                depth_offset,
                                depth + 1,
                            )
                        return None
                    case .singleton_val(st_tid):
                        return _extract_origin_from_origin_struct_type(
                            st_tid,
                            types,
                            exprs,
                            origins,
                            new_mut,
                            depth_offset,
                            depth + 1,
                        )
                    case .symbolic_param_expr(se):
                        if se == cur:
                            return None
                        cur = se
                    case _:
                        return None
            case .upcast(inner, _) | .downcast(inner, _):
                if inner == cur:
                    return None
                cur = inner
            case _:
                return None
    return None


# ==============================================================================
# Composable Exhaustive Child Push Primitives (Reverse Order -> Left-to-Right)
# ==============================================================================


def _push_pe_span_rev(
    pool: List[ParamExprId],
    span: SliceSpan,
    depth: UInt16,
    mut work: List[DagWorkItem],
):
    if span.is_empty():
        return
    var base = Int(span.start)
    var end = base + Int(span.count)
    if end > len(pool):
        return
    for i in range(end - 1, base - 1, -1):
        var ch = pool[i]
        if ch.is_valid():
            work.append(DagWorkItem(DAG_KIND_PE, depth, ch.raw, False))


def _push_fn_param_span_rev(
    pool: List[FnParamSpec],
    span: SliceSpan,
    depth: UInt16,
    mut work: List[DagWorkItem],
):
    if span.is_empty():
        return
    var base = Int(span.start)
    var end = base + Int(span.count)
    if end > len(pool):
        return
    for i in range(end - 1, base - 1, -1):
        var fp = pool[i]
        if fp.default_expr.is_valid():
            work.append(
                DagWorkItem(DAG_KIND_PE, depth, fp.default_expr.raw, False)
            )
        if fp.type_id.is_valid():
            work.append(
                DagWorkItem(DAG_KIND_TYPE, depth, fp.type_id.raw, False)
            )


def _push_origin_set_span_rev(
    origins: OriginArena,
    set_span: SliceSpan,
    depth: UInt16,
    mut work: List[DagWorkItem],
):
    if set_span.is_empty():
        return
    var base = Int(set_span.start)
    var end = base + Int(set_span.count)
    if end > len(origins._origin_set_pool):
        return
    for i in range(end - 1, base - 1, -1):
        var elem = origins._origin_set_pool[i]
        if case .parametric(pe) = elem.mutability:
            if pe.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, pe.raw, False))
        if elem.origin.is_valid():
            work.append(
                DagWorkItem(DAG_KIND_ORIGIN, depth, elem.origin.raw, False)
            )


def dag_push_type_children(
    ctid: TypeId,
    depth: UInt16,
    types: TypeArena,
    constraints: ConstraintArena,
    mut work: List[DagWorkItem],
):
    """Pushes all child IR nodes of `ctid` (all 43 TypeKind variants) in reverse order.
    """
    if not ctid.is_valid() or Int(ctid.raw) >= Int(types.count()):
        return
    match types.get(ctid).kind:
        case .struct_type(_, pspan) | .fn_literal(_, pspan):
            _push_pe_span_rev(types._param_id_pool, pspan, depth, work)
        case .trait_type(tref):
            if tref.is_valid():
                work.append(
                    DagWorkItem(DAG_KIND_TRAIT_REF, depth, tref.raw, False)
                )
        case .trait_intersection(tspan):
            var base = Int(tspan.start)
            var end = base + Int(tspan.count)
            if not tspan.is_empty() and end <= len(types._trait_ref_pool):
                for i in range(end - 1, base - 1, -1):
                    var tr = types._trait_ref_pool[i]
                    if tr.is_valid():
                        work.append(
                            DagWorkItem(
                                DAG_KIND_TRAIT_REF, depth, tr.raw, False
                            )
                        )
        case .some_trait(inner) | .meta_type(inner) | .param_list_type(
            inner
        ) | .pointer_type(inner, _, _):
            if inner.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, depth, inner.raw, False))
        case .fn_type(pspan, aspan, rtid, meta_idx):
            var next_d = depth + 1
            if types.has_fn_metadata(meta_idx):
                var fm = types.fn_metadata(meta_idx)
                if not fm.access_sets.is_empty():
                    var as_base = Int(fm.access_sets.start)
                    var as_end = as_base + Int(fm.access_sets.count)
                    if as_end <= len(types._access_set_pool):
                        for i in range(as_end - 1, as_base - 1, -1):
                            var entry = types._access_set_pool[i]
                            var ao_base = Int(entry.allowed.start)
                            var ao_end = ao_base + Int(entry.allowed.count)
                            if not entry.allowed.is_empty() and ao_end <= len(
                                types._access_origin_pool
                            ):
                                for j in range(ao_end - 1, ao_base - 1, -1):
                                    var a_oid = types._access_origin_pool[j]
                                    if a_oid.is_valid():
                                        work.append(
                                            DagWorkItem(
                                                DAG_KIND_ORIGIN,
                                                next_d,
                                                a_oid.raw,
                                                False,
                                            )
                                        )
                            if case .origin_param(r_oid) = entry.root:
                                if r_oid.is_valid():
                                    work.append(
                                        DagWorkItem(
                                            DAG_KIND_ORIGIN,
                                            next_d,
                                            r_oid.raw,
                                            False,
                                        )
                                    )
                _push_pe_span_rev(
                    types._param_id_pool, fm.arg_attrs_span, next_d, work
                )
                if fm.error_type.is_valid():
                    work.append(
                        DagWorkItem(
                            DAG_KIND_TYPE, next_d, fm.error_type.raw, False
                        )
                    )
            if rtid.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, next_d, rtid.raw, False))
            _push_fn_param_span_rev(types._fn_param_pool, aspan, next_d, work)
            _push_fn_param_span_rev(types._fn_param_pool, pspan, next_d, work)
        case .generator_type(pspan, btid, cspan):
            var next_d = depth + 1
            var c_base = Int(cspan.start)
            var c_end = c_base + Int(cspan.count)
            if not cspan.is_empty() and c_end <= len(types._constraint_id_pool):
                for i in range(c_end - 1, c_base - 1, -1):
                    var cid = types._constraint_id_pool[i]
                    if constraints.is_valid_id(cid):
                        var prop = constraints.get(cid).proposition
                        if prop.is_valid():
                            work.append(
                                DagWorkItem(
                                    DAG_KIND_PE, next_d, prop.raw, False
                                )
                            )
            if btid.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, next_d, btid.raw, False))
            _push_fn_param_span_rev(types._fn_param_pool, pspan, next_d, work)
        case .func_gen_type_builder(e0, e1, e2, e3, e4, e5):
            var next_d = depth + 1
            if e5.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, next_d, e5.raw, False))
            if e4.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, next_d, e4.raw, False))
            if e3.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, next_d, e3.raw, False))
            if e2.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, next_d, e2.raw, False))
            if e1.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, next_d, e1.raw, False))
            if e0.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, next_d, e0.raw, False))
        case .type_signature(pspan):
            var next_d = depth + 1
            _push_fn_param_span_rev(types._fn_param_pool, pspan, next_d, work)
        case .tuple_type(tspan):
            var base = Int(tspan.start)
            var end = base + Int(tspan.count)
            if not tspan.is_empty() and end <= len(types._type_id_pool):
                for i in range(end - 1, base - 1, -1):
                    var ch = types._type_id_pool[i]
                    if ch.is_valid():
                        work.append(
                            DagWorkItem(DAG_KIND_TYPE, depth, ch.raw, False)
                        )
        case .ref_type(inner, oid, _):
            if oid.is_valid():
                work.append(DagWorkItem(DAG_KIND_ORIGIN, depth, oid.raw, False))
            if inner.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, depth, inner.raw, False))
        case .ref_pack(pack_e, oid, _):
            if oid.is_valid():
                work.append(DagWorkItem(DAG_KIND_ORIGIN, depth, oid.raw, False))
            if pack_e.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, pack_e.raw, False))
        case .origin_type(m):
            if case .parametric(pe) = m:
                if pe.is_valid():
                    work.append(DagWorkItem(DAG_KIND_PE, depth, pe.raw, False))
        case .type_projection(base_tid, _, arg_eid):
            if arg_eid.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, arg_eid.raw, False))
            if base_tid.is_valid():
                work.append(
                    DagWorkItem(DAG_KIND_TYPE, depth, base_tid.raw, False)
                )
        case .kgen_struct_type(e0, e1, e2, _):
            if e2.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, e2.raw, False))
            if e1.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, e1.raw, False))
            if e0.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, e0.raw, False))
        case .simd_type(dt_e, sz_e):
            if sz_e.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, sz_e.raw, False))
            if dt_e.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, dt_e.raw, False))
        case .variant_type(e) | .untagged_union_type(e) | .pop_union_type(e):
            if e.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, e.raw, False))
        case .pop_array_type(sz_e, elt_tid):
            if elt_tid.is_valid():
                work.append(
                    DagWorkItem(DAG_KIND_TYPE, depth, elt_tid.raw, False)
                )
            if sz_e.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, sz_e.raw, False))
        case (
            .param_index_type(_, _)
            | .param_decl_type(_)
            | .type_type()
            | .non_struct_type()
            | .origin_set_type()
            | .module_type(_)
            | .dtype_type()
            | .string_type()
            | .none_type()
            | .never_type()
            | .ellipsis_type()
            | .target_type()
            | .build_info_type()
            | .mlir_index_type()
            | .mlir_int_type(_, _)
            | .pop_int_literal_type()
            | .pop_float_literal_type()
            | .mlir_deferred_type(_)
            | .mlir_opaque_type(_)
            | .error_type(_)
        ):
            pass


def _capture_origins_uses_origin_pool(
    origins: OriginArena, span: SliceSpan
) -> Bool:
    return not span.is_empty() and Int(span.start) + Int(span.count) <= len(
        origins._origin_set_pool
    )


def _dag_push_type_children_with_origins(
    ctid: TypeId,
    depth: UInt16,
    types: TypeArena,
    origins: OriginArena,
    constraints: ConstraintArena,
    mut work: List[DagWorkItem],
):
    """Pushes all child IR nodes of `ctid`, including `FnMetadata.capture_origins`
    from `origins._origin_set_pool` (with fallback to `types._param_id_pool`
    only when `origins._origin_set_pool` cannot contain the span)."""
    if not ctid.is_valid() or Int(ctid.raw) >= Int(types.count()):
        return
    if case .fn_type(_, _, _, meta_idx) = types.get(ctid).kind:
        if types.has_fn_metadata(meta_idx):
            var fm = types.fn_metadata(meta_idx)
            if _capture_origins_uses_origin_pool(origins, fm.capture_origins):
                _push_origin_set_span_rev(
                    origins, fm.capture_origins, depth + 1, work
                )
            elif not fm.capture_origins.is_empty():
                _push_pe_span_rev(
                    types._param_id_pool, fm.capture_origins, depth + 1, work
                )
    dag_push_type_children(ctid, depth, types, constraints, work)


def dag_push_pe_children(
    pid: ParamExprId,
    depth: UInt16,
    exprs: ParamExprStore,
    origins: OriginArena,
    mut work: List[DagWorkItem],
):
    """Pushes all child IR nodes of `pid` (all 25 ParamExprNode & 23 PValue variants).
    """
    if not pid.is_valid() or Int(pid.raw) >= len(exprs.nodes):
        return
    match exprs.nodes[Int(pid.raw)]:
        case .value(pv):
            match pv:
                case .int_val(_, tv) | .bigint_val(_, _, tv) | .float_val(
                    _, tv
                ) | .type_val(tv) | .mem_ref_val(_, tv) | .singleton_val(tv):
                    if tv.is_valid():
                        work.append(
                            DagWorkItem(DAG_KIND_TYPE, depth, tv.raw, False)
                        )
                case .origin_val(ov):
                    if ov.is_valid():
                        work.append(
                            DagWorkItem(DAG_KIND_ORIGIN, depth, ov.raw, False)
                        )
                case .symbolic_param_expr(se):
                    if se.is_valid():
                        work.append(
                            DagWorkItem(DAG_KIND_PE, depth, se.raw, False)
                        )
                case .origin_set_val(set_span):
                    _push_origin_set_span_rev(origins, set_span, depth, work)
                case .ref_pack_val(set_span, ov):
                    if ov.is_valid():
                        work.append(
                            DagWorkItem(DAG_KIND_ORIGIN, depth, ov.raw, False)
                        )
                    _push_origin_set_span_rev(origins, set_span, depth, work)
                case .simd_val(sspan, tv) | .param_list_val(
                    tv, sspan
                ) | .struct_val(tv, sspan) | .enum_val(tv, _, sspan):
                    _push_pe_span_rev(exprs.arg_pool, sspan, depth, work)
                    if tv.is_valid():
                        work.append(
                            DagWorkItem(DAG_KIND_TYPE, depth, tv.raw, False)
                        )
                case .generator_val(_, sspan):
                    _push_pe_span_rev(exprs.arg_pool, sspan, depth, work)
                case (
                    .bool_val(_)
                    | .string_val(_)
                    | .dtype_val(_)
                    | .none_val()
                    | .ellipsis_val()
                    | .target_val(_)
                    | .build_info_val(_)
                    | .error_pval(_)
                ):
                    pass
        case .param_index_ref(_, _, ptid) | .param_decl_ref(_, ptid):
            if ptid.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, depth, ptid.raw, False))
        case .quote_node(inner):
            if inner.is_valid():
                work.append(
                    DagWorkItem(DAG_KIND_PE, depth + 1, inner.raw, False)
                )
        case .param_op(_, args_span, rtid) | .param_list_concat(
            args_span, rtid
        ):
            if rtid.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, depth, rtid.raw, False))
            _push_pe_span_rev(exprs.arg_pool, args_span, depth, work)
        case .param_identical(args_span):
            _push_pe_span_rev(exprs.arg_pool, args_span, depth, work)
        case .type_conforms_to_trait(te, tref) | .upcast(te, tref) | .downcast(
            te, tref
        ) | .is_refined_type(te, tref):
            if tref.is_valid():
                work.append(
                    DagWorkItem(DAG_KIND_TRAIT_REF, depth, tref.raw, False)
                )
            if te.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, te.raw, False))
        case .type_param(t0, t1):
            if t1.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, depth, t1.raw, False))
            if t0.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, depth, t0.raw, False))
        case .origin_eq(oa, ob):
            if ob.is_valid():
                work.append(DagWorkItem(DAG_KIND_ORIGIN, depth, ob.raw, False))
            if oa.is_valid():
                work.append(DagWorkItem(DAG_KIND_ORIGIN, depth, oa.raw, False))
        case .origin_set_union(inner) | .unpacked(inner) | .param_list_size(
            inner
        ):
            if inner.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, inner.raw, False))
        case .apply(fn_e, args_span, rtid):
            if rtid.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, depth, rtid.raw, False))
            _push_pe_span_rev(exprs.arg_pool, args_span, depth, work)
            if fn_e.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, fn_e.raw, False))
        case .struct_extract(base, _, rtid) | .struct_extract_named(
            base, _, rtid
        ):
            if rtid.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, depth, rtid.raw, False))
            if base.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, base.raw, False))
        case .reflect_query(_, base, _, aux_e, rtid):
            if rtid.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, depth, rtid.raw, False))
            if aux_e.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, aux_e.raw, False))
            if base.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, base.raw, False))
        case .get_witness(base, tref, _, rtid):
            if rtid.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, depth, rtid.raw, False))
            if tref.is_valid():
                work.append(
                    DagWorkItem(DAG_KIND_TRAIT_REF, depth, tref.raw, False)
                )
            if base.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, base.raw, False))
        case .bind_params(fn_e, aspan, bspan):
            _push_pe_span_rev(exprs.arg_pool, bspan, depth, work)
            _push_pe_span_rev(exprs.arg_pool, aspan, depth, work)
            if fn_e.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, fn_e.raw, False))
        case .param_list_get(le, ie, rtid):
            if rtid.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, depth, rtid.raw, False))
            if ie.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, ie.raw, False))
            if le.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, le.raw, False))
        case .param_list_tabulate(ce, me, rtid):
            var m_depth = (
                depth + 1 if me in exprs.inline_generator_exprs else depth
            )
            if rtid.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, depth, rtid.raw, False))
            if me.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, m_depth, me.raw, False))
            if ce.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, ce.raw, False))
        case .param_list_reduce(le, ie, me, rtid):
            var m_depth = (
                depth + 1 if me in exprs.inline_generator_exprs else depth
            )
            if rtid.is_valid():
                work.append(DagWorkItem(DAG_KIND_TYPE, depth, rtid.raw, False))
            if me.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, m_depth, me.raw, False))
            if ie.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, ie.raw, False))
            if le.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, le.raw, False))


def dag_push_origin_children(
    oid: OriginId,
    depth: UInt16,
    origins: OriginArena,
    mut work: List[DagWorkItem],
):
    """Pushes all child IR nodes of `oid` (all 12 OriginNode & 3 OriginMutability variants).
    """
    if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return
    match origins.get(oid):
        case .origin_mut_cast(_, inner) | .origin_subtree(
            inner, _
        ) | .origin_field(inner, _, _, _) | .interior_origin(inner, _, _):
            if inner.is_valid():
                work.append(
                    DagWorkItem(DAG_KIND_ORIGIN, depth, inner.raw, False)
                )
        case .origin_element(inner, idx_pe, _):
            if idx_pe.is_valid():
                work.append(DagWorkItem(DAG_KIND_PE, depth, idx_pe.raw, False))
            if inner.is_valid():
                work.append(
                    DagWorkItem(DAG_KIND_ORIGIN, depth, inner.raw, False)
                )
        case .origin_union(span, _):
            var base = Int(span.start)
            var end = base + Int(span.count)
            if not span.is_empty() and end <= len(origins._union_id_pool):
                for i in range(end - 1, base - 1, -1):
                    var m_oid = origins._union_id_pool[i]
                    if m_oid.is_valid():
                        work.append(
                            DagWorkItem(
                                DAG_KIND_ORIGIN, depth, m_oid.raw, False
                            )
                        )
        case .witness_origin(base_tid, _, _, _):
            if base_tid.is_valid():
                work.append(
                    DagWorkItem(DAG_KIND_TYPE, depth, base_tid.raw, False)
                )
        case (
            .param_decl_ref(_, _)
            | .param_index_ref(_, _, _)
            | .implicit_origin_ref(_, _, _)
            | .static_origin(_)
            | .comptime_origin(_)
            | .any_origin(_)
            | .untracked_origin(_)
        ):
            pass
    if case .parametric(pe) = origins.mutability_of(oid):
        if pe.is_valid():
            work.append(DagWorkItem(DAG_KIND_PE, depth, pe.raw, False))


def dag_push_trait_ref_children(
    tref: TraitRefId,
    depth: UInt16,
    types: TypeArena,
    traits: TraitRefArena,
    mut work: List[DagWorkItem],
):
    """Pushes `params`, `immediate_parents`, and `canonical_ancestors` of `tref`.
    """
    if not tref.is_valid() or Int(tref.raw) >= Int(traits.count()):
        return
    var params = traits.get(tref).params
    var imm_p = traits.get(tref).immediate_parents
    var canon_a = traits.get(tref).canonical_ancestors
    if params.is_empty() and imm_p.is_empty() and canon_a.is_empty():
        return
    var ca_base = Int(canon_a.start)
    var ca_end = ca_base + Int(canon_a.count)
    if not canon_a.is_empty() and ca_end <= len(traits._trait_id_pool):
        for i in range(ca_end - 1, ca_base - 1, -1):
            var tr = traits._trait_id_pool[i]
            if tr.is_valid():
                work.append(
                    DagWorkItem(DAG_KIND_TRAIT_REF, depth, tr.raw, False)
                )
    var im_base = Int(imm_p.start)
    var im_end = im_base + Int(imm_p.count)
    if not imm_p.is_empty() and im_end <= len(traits._trait_id_pool):
        for i in range(im_end - 1, im_base - 1, -1):
            var tr = traits._trait_id_pool[i]
            if tr.is_valid():
                work.append(
                    DagWorkItem(DAG_KIND_TRAIT_REF, depth, tr.raw, False)
                )
    _push_pe_span_rev(types._param_id_pool, params, depth, work)


# ==============================================================================
# Composable Exhaustive Zero-Allocation No-Op-Guarded Rebuild Primitives
# ==============================================================================


def _pe_span_changed(
    pool: List[ParamExprId],
    span: SliceSpan,
    depth: UInt16,
    ds: Bool,
    memo: DagMemo,
) -> Bool:
    if span.is_empty():
        return False
    var base = Int(span.start)
    var end = base + Int(span.count)
    if end > len(pool):
        return False
    for i in range(base, end):
        var ch = pool[i]
        if ch.is_valid() and memo.lookup_pe(depth, ch, ds) != ch:
            return True
    return False


def _rebuild_type_pe_span(
    mut types: TypeArena,
    span: SliceSpan,
    depth: UInt16,
    ds: Bool,
    memo: DagMemo,
) -> Tuple[SliceSpan, Bool]:
    if not _pe_span_changed(types._param_id_pool, span, depth, ds, memo):
        return (span, False)
    var base = Int(span.start)
    var count = Int(span.count)
    var out = List[ParamExprId](capacity=count)
    for i in range(count):
        var ch = types._param_id_pool[base + i]
        out.append(memo.lookup_pe(depth, ch, ds) if ch.is_valid() else ch)
    return (types.intern_param_slice(ImmSpan(out)), True)


def _rebuild_expr_pe_span(
    mut exprs: ParamExprStore,
    span: SliceSpan,
    depth: UInt16,
    ds: Bool,
    memo: DagMemo,
) -> Tuple[SliceSpan, Bool]:
    if not _pe_span_changed(exprs.arg_pool, span, depth, ds, memo):
        return (span, False)
    var base = Int(span.start)
    var count = Int(span.count)
    var out = List[ParamExprId](capacity=count)
    for i in range(count):
        var ch = exprs.arg_pool[base + i]
        out.append(memo.lookup_pe(depth, ch, ds) if ch.is_valid() else ch)
    return (exprs.push_args(ImmSpan(out)), True)


def _rebuild_fn_param_span(
    mut types: TypeArena,
    span: SliceSpan,
    depth: UInt16,
    ds: Bool,
    memo: DagMemo,
) -> Tuple[SliceSpan, Bool]:
    if span.is_empty():
        return (span, False)
    var base = Int(span.start)
    var count = Int(span.count)
    if base + count > len(types._fn_param_pool):
        return (span, False)
    var changed = False
    for i in range(count):
        var fp = types._fn_param_pool[base + i]
        if fp.type_id.is_valid():
            if memo.lookup_type(types, depth, fp.type_id, ds) != fp.type_id:
                changed = True
                break
        if fp.default_expr.is_valid():
            if memo.lookup_pe(depth, fp.default_expr, ds) != fp.default_expr:
                changed = True
                break
    if not changed:
        return (span, False)
    var out = List[FnParamSpec](capacity=count)
    for i in range(count):
        var fp = types._fn_param_pool[base + i]
        var nt = memo.lookup_type(
            types, depth, fp.type_id, ds
        ) if fp.type_id.is_valid() else fp.type_id
        var nd = memo.lookup_pe(
            depth, fp.default_expr, ds
        ) if fp.default_expr.is_valid() else ParamExprId.INVALID
        out.append(
            FnParamSpec(
                fp.name_sym,
                nt,
                fp.convention,
                fp.passing,
                fp.has_default,
                nd,
            )
        )
    return (types.intern_fn_param_slice(ImmSpan(out)), True)


def _rebuild_origin_set_span(
    mut origins: OriginArena,
    exprs: ParamExprStore,
    set_span: SliceSpan,
    depth: UInt16,
    ds: Bool,
    memo: DagMemo,
) -> Tuple[SliceSpan, Bool]:
    if set_span.is_empty():
        return (set_span, False)
    var base = Int(set_span.start)
    var count = Int(set_span.count)
    if base + count > len(origins._origin_set_pool):
        return (set_span, False)
    var changed = False
    for i in range(count):
        var elem = origins._origin_set_pool[base + i]
        if (
            elem.origin.is_valid()
            and memo.lookup_origin(depth, elem.origin, ds) != elem.origin
        ):
            changed = True
            break
        if case .parametric(pe) = elem.mutability:
            if pe.is_valid():
                var npe = memo.lookup_pe(depth, pe, ds)
                if normalize_mutability_expr(npe, exprs) != elem.mutability:
                    changed = True
                    break
    if not changed:
        return (set_span, False)
    var new_elems = List[OriginSetElem](capacity=count)
    for i in range(count):
        var elem = origins._origin_set_pool[base + i]
        var no = memo.lookup_origin(
            depth, elem.origin, ds
        ) if elem.origin.is_valid() else elem.origin
        var nm = elem.mutability
        if case .parametric(pe) = nm:
            if pe.is_valid():
                nm = normalize_mutability_expr(
                    memo.lookup_pe(depth, pe, ds), exprs
                )
        new_elems.append(OriginSetElem(nm, no))
    return (origins.intern_origin_set_elems(new_elems), True)


def dag_rebuild_type(
    ctid: TypeId,
    depth: UInt16,
    ds: Bool,
    memo: DagMemo,
    mut types: TypeArena,
    exprs: ParamExprStore,
    mut constraints: ConstraintArena,
) -> TypeId:
    """Bottom-up rebuild for all 43 TypeKind variants with zero-alloc no-op guards.
    """
    if not ctid.is_valid() or Int(ctid.raw) >= Int(types.count()):
        return ctid
    var tkind = types.get(ctid).kind
    match tkind:
        case .struct_type(decl, pspan):
            var rp = _rebuild_type_pe_span(types, pspan, depth, ds, memo)
            if not rp[1]:
                return ctid
            return types.intern(TypeKind.struct_type(decl, rp[0]))
        case .fn_literal(decl, pspan):
            var rp = _rebuild_type_pe_span(types, pspan, depth, ds, memo)
            if not rp[1]:
                return ctid
            return types.intern(TypeKind.fn_literal(decl, rp[0]))
        case .trait_type(tref):
            var ntr = memo.lookup_trait(depth, tref, ds)
            if ntr == tref:
                return ctid
            return types.intern(TypeKind.trait_type(ntr))
        case .trait_intersection(tspan):
            if tspan.is_empty():
                return ctid
            var base = Int(tspan.start)
            var count = Int(tspan.count)
            if base + count > len(types._trait_ref_pool):
                return ctid
            var changed = False
            for i in range(count):
                var tr = types._trait_ref_pool[base + i]
                if tr.is_valid() and memo.lookup_trait(depth, tr, ds) != tr:
                    changed = True
                    break
            if not changed:
                return ctid
            var tlist = List[TraitRefId](capacity=count)
            for i in range(count):
                var tr = types._trait_ref_pool[base + i]
                tlist.append(
                    memo.lookup_trait(depth, tr, ds) if tr.is_valid() else tr
                )
            return types.make_trait_intersection(ImmSpan(tlist))
        case .meta_type(inner):
            var ni = memo.lookup_type(types, depth, inner, ds)
            if ni == inner:
                return ctid
            return types.make_meta_type(ni)
        case .some_trait(inner):
            var ni = memo.lookup_type(types, depth, inner, ds)
            if ni == inner:
                return ctid
            return types.intern(TypeKind.some_trait(ni))
        case .param_list_type(inner):
            var ni = memo.lookup_type(types, depth, inner, ds)
            if ni == inner:
                return ctid
            return types.intern(TypeKind.param_list_type(ni))
        case .pointer_type(inner, addr, is_mut):
            var ni = memo.lookup_type(types, depth, inner, ds)
            if ni == inner:
                return ctid
            return types.intern(TypeKind.pointer_type(ni, addr, is_mut))
        case .tuple_type(tspan):
            if tspan.is_empty():
                return ctid
            var base = Int(tspan.start)
            var count = Int(tspan.count)
            if base + count > len(types._type_id_pool):
                return ctid
            var changed = False
            for i in range(count):
                var ch = types._type_id_pool[base + i]
                if (
                    ch.is_valid()
                    and memo.lookup_type(types, depth, ch, ds) != ch
                ):
                    changed = True
                    break
            if not changed:
                return ctid
            var tlist = List[TypeId](capacity=count)
            for i in range(count):
                var ch = types._type_id_pool[base + i]
                tlist.append(
                    memo.lookup_type(
                        types, depth, ch, ds
                    ) if ch.is_valid() else ch
                )
            return types.intern(
                TypeKind.tuple_type(types.intern_type_slice(ImmSpan(tlist)))
            )
        case .ref_type(inner, oid, addr):
            var ni = memo.lookup_type(types, depth, inner, ds)
            var no = memo.lookup_origin(depth, oid, ds)
            if ni == inner and no == oid:
                return ctid
            return types.intern(TypeKind.ref_type(ni, no, addr))
        case .ref_pack(pack_e, oid, addr):
            var np = memo.lookup_pe(depth, pack_e, ds)
            var no = memo.lookup_origin(depth, oid, ds)
            if np == pack_e and no == oid:
                return ctid
            return types.intern(TypeKind.ref_pack(np, no, addr))
        case .fn_type(pspan, aspan, rtid, meta_idx):
            var next_d = depth + 1
            var rp = _rebuild_fn_param_span(types, pspan, next_d, ds, memo)
            var ra = _rebuild_fn_param_span(types, aspan, next_d, ds, memo)
            var nr = memo.lookup_type(types, next_d, rtid, ds)
            var new_meta_idx = meta_idx
            var meta_changed = False
            if types.has_fn_metadata(meta_idx):
                var fm = types.fn_metadata(meta_idx)
                var new_err = memo.lookup_type(
                    types, next_d, fm.error_type, ds
                ) if fm.error_type.is_valid() else fm.error_type
                var raa = _rebuild_type_pe_span(
                    types, fm.arg_attrs_span, next_d, ds, memo
                )
                var racc = _rebuild_access_sets_span(
                    types, fm.access_sets, next_d, ds, memo
                )
                if new_err != fm.error_type or raa[1] or racc[1]:
                    meta_changed = True
                    new_meta_idx = types.intern_fn_metadata(
                        FnMetadata(
                            fm.is_raising,
                            new_err,
                            fm.is_comptime_only,
                            fm.is_static,
                            fm.is_implicit,
                            fm.is_c_abi,
                            fm.is_thin,
                            fm.is_async,
                            fm.num_implicit_origin_decls,
                            fm.capture_origins,
                            fm.defines_interior_origins,
                            fm.named_out_arg_idx,
                            fm.allow_legacy_any_origin_fields,
                            raa[0],
                            fm.nested_origin_access,
                            racc[0],
                            fm.effects_unresolved,
                        )
                    )
            if not rp[1] and not ra[1] and nr == rtid and not meta_changed:
                return ctid
            return types.intern(
                TypeKind.fn_type(rp[0], ra[0], nr, new_meta_idx)
            )
        case .generator_type(pspan, btid, cspan):
            var next_d = depth + 1
            var rp = _rebuild_fn_param_span(types, pspan, next_d, ds, memo)
            var nb = memo.lookup_type(types, next_d, btid, ds)
            var new_cspan = cspan
            var c_changed = False
            if not cspan.is_empty():
                var c_base = Int(cspan.start)
                var c_count = Int(cspan.count)
                if c_base + c_count <= len(types._constraint_id_pool):
                    for i in range(c_count):
                        var cid = types._constraint_id_pool[c_base + i]
                        if constraints.is_valid_id(cid):
                            var prop = constraints.get(cid).proposition
                            if (
                                prop.is_valid()
                                and memo.lookup_pe(next_d, prop, ds) != prop
                            ):
                                c_changed = True
                                break
                    if c_changed:
                        var c_new = List[ConstraintId](capacity=c_count)
                        for i in range(c_count):
                            var cid = types._constraint_id_pool[c_base + i]
                            if constraints.is_valid_id(cid):
                                var cnode = constraints.get(cid)
                                var nprop = memo.lookup_pe(
                                    next_d, cnode.proposition, ds
                                )
                                if nprop != cnode.proposition:
                                    c_new.append(
                                        constraints.intern(
                                            nprop,
                                            cnode.else_message_sym,
                                            cnode.loc,
                                        )
                                    )
                                else:
                                    c_new.append(cid)
                            else:
                                c_new.append(cid)
                        new_cspan = types.intern_constraint_slice(
                            ImmSpan(c_new)
                        )
            if not rp[1] and nb == btid and not c_changed:
                return ctid
            return types.intern(TypeKind.generator_type(rp[0], nb, new_cspan))
        case .type_signature(pspan):
            var next_d = depth + 1
            var rp = _rebuild_fn_param_span(types, pspan, next_d, ds, memo)
            if not rp[1]:
                return ctid
            return types.intern(TypeKind.type_signature(rp[0]))
        case .func_gen_type_builder(e0, e1, e2, e3, e4, e5):
            var next_d = depth + 1
            var ne0 = memo.lookup_pe(next_d, e0, ds)
            var ne1 = memo.lookup_pe(next_d, e1, ds)
            var ne2 = memo.lookup_pe(next_d, e2, ds)
            var ne3 = memo.lookup_pe(next_d, e3, ds)
            var ne4 = memo.lookup_pe(next_d, e4, ds)
            var ne5 = memo.lookup_pe(next_d, e5, ds)
            if (
                ne0 == e0
                and ne1 == e1
                and ne2 == e2
                and ne3 == e3
                and ne4 == e4
                and ne5 == e5
            ):
                return ctid
            return types.intern(
                TypeKind.func_gen_type_builder(ne0, ne1, ne2, ne3, ne4, ne5)
            )
        case .type_projection(base_tid, md, arg_eid):
            var nb = memo.lookup_type(types, depth, base_tid, ds)
            var na = memo.lookup_pe(
                depth, arg_eid, ds
            ) if arg_eid.is_valid() else arg_eid
            if nb == base_tid and na == arg_eid:
                return ctid
            return types.intern(TypeKind.type_projection(nb, md, na))
        case .kgen_struct_type(e0, e1, e2, dom):
            var ne0 = memo.lookup_pe(depth, e0, ds) if e0.is_valid() else e0
            var ne1 = memo.lookup_pe(depth, e1, ds) if e1.is_valid() else e1
            var ne2 = memo.lookup_pe(depth, e2, ds) if e2.is_valid() else e2
            if ne0 == e0 and ne1 == e1 and ne2 == e2:
                return ctid
            return types.intern(TypeKind.kgen_struct_type(ne0, ne1, ne2, dom))
        case .simd_type(dt_e, sz_e):
            var ndt = memo.lookup_pe(depth, dt_e, ds)
            var nsz = memo.lookup_pe(depth, sz_e, ds)
            if ndt == dt_e and nsz == sz_e:
                return ctid
            return types.intern(TypeKind.simd_type(ndt, nsz))
        case .origin_type(m):
            if case .parametric(pe) = m:
                if pe.is_valid():
                    var npe = memo.lookup_pe(depth, pe, ds)
                    var nm = normalize_mutability_expr(npe, exprs)
                    if nm != m:
                        return types.intern(TypeKind.origin_type(nm))
            return ctid
        case .variant_type(e):
            var ne = memo.lookup_pe(depth, e, ds)
            if ne == e:
                return ctid
            return types.intern(TypeKind.variant_type(ne))
        case .untagged_union_type(e):
            var ne = memo.lookup_pe(depth, e, ds)
            if ne == e:
                return ctid
            return types.intern(TypeKind.untagged_union_type(ne))
        case .pop_union_type(e):
            var ne = memo.lookup_pe(depth, e, ds)
            if ne == e:
                return ctid
            return types.intern(TypeKind.pop_union_type(ne))
        case .pop_array_type(sz_e, elt_tid):
            var nsz = memo.lookup_pe(depth, sz_e, ds)
            var nelt = memo.lookup_type(types, depth, elt_tid, ds)
            if nsz == sz_e and nelt == elt_tid:
                return ctid
            return types.intern(TypeKind.pop_array_type(nsz, nelt))
        case (
            .param_index_type(_, _)
            | .param_decl_type(_)
            | .type_type()
            | .non_struct_type()
            | .origin_set_type()
            | .module_type(_)
            | .dtype_type()
            | .string_type()
            | .none_type()
            | .never_type()
            | .ellipsis_type()
            | .target_type()
            | .build_info_type()
            | .mlir_index_type()
            | .mlir_int_type(_, _)
            | .pop_int_literal_type()
            | .pop_float_literal_type()
            | .mlir_deferred_type(_)
            | .mlir_opaque_type(_)
            | .error_type(_)
        ):
            return ctid


def _rebuild_access_sets_span(
    mut types: TypeArena,
    span: SliceSpan,
    depth: UInt16,
    ds: Bool,
    memo: DagMemo,
) -> Tuple[SliceSpan, Bool]:
    """Rebuilds `SliceSpan[OriginAccessSetEntry]` with zero-alloc no-op guard.
    """
    if span.is_empty():
        return (span, False)
    var base = Int(span.start)
    var count = Int(span.count)
    if base + count > len(types._access_set_pool):
        return (span, False)
    var any_changed = False
    for i in range(count):
        var entry = types._access_set_pool[base + i]
        if case .origin_param(r_oid) = entry.root:
            if (
                r_oid.is_valid()
                and memo.lookup_origin(depth, r_oid, ds) != r_oid
            ):
                any_changed = True
                break
        if not entry.allowed.is_empty():
            var ao_base = Int(entry.allowed.start)
            var ao_count = Int(entry.allowed.count)
            if ao_base + ao_count <= len(types._access_origin_pool):
                for j in range(ao_count):
                    var a_oid = types._access_origin_pool[ao_base + j]
                    if (
                        a_oid.is_valid()
                        and memo.lookup_origin(depth, a_oid, ds) != a_oid
                    ):
                        any_changed = True
                        break
        if any_changed:
            break
    if not any_changed:
        return (span, False)
    var out = List[OriginAccessSetEntry](capacity=count)
    for i in range(count):
        var entry = types._access_set_pool[base + i]
        var new_root = entry.root
        if case .origin_param(r_oid) = entry.root:
            if r_oid.is_valid():
                new_root = OriginAccessRoot.origin_param(
                    memo.lookup_origin(depth, r_oid, ds)
                )
        var new_allowed = entry.allowed
        if not entry.allowed.is_empty():
            var ao_base = Int(entry.allowed.start)
            var ao_count = Int(entry.allowed.count)
            if ao_base + ao_count <= len(types._access_origin_pool):
                var ao_ch = False
                for j in range(ao_count):
                    var a_oid = types._access_origin_pool[ao_base + j]
                    if (
                        a_oid.is_valid()
                        and memo.lookup_origin(depth, a_oid, ds) != a_oid
                    ):
                        ao_ch = True
                        break
                if ao_ch:
                    var a_list = List[OriginId](capacity=ao_count)
                    for j in range(ao_count):
                        var a_oid = types._access_origin_pool[ao_base + j]
                        a_list.append(
                            memo.lookup_origin(
                                depth, a_oid, ds
                            ) if a_oid.is_valid() else a_oid
                        )
                    new_allowed = types.intern_access_origins(ImmSpan(a_list))
        out.append(OriginAccessSetEntry(new_root, new_allowed))
    return (types.intern_access_sets(ImmSpan(out)), True)


def _dag_rebuild_type_with_origins(
    ctid: TypeId,
    depth: UInt16,
    ds: Bool,
    memo: DagMemo,
    mut types: TypeArena,
    exprs: ParamExprStore,
    mut origins: OriginArena,
    mut constraints: ConstraintArena,
) -> TypeId:
    """Bottom-up type rebuild that also transforms `FnMetadata.capture_origins`
    through `origins._origin_set_pool` and `FnMetadata.access_sets`."""
    if not ctid.is_valid() or Int(ctid.raw) >= Int(types.count()):
        return ctid
    var tkind = types.get(ctid).kind
    if case .fn_type(pspan, aspan, rtid, meta_idx) = tkind:
        var next_d = depth + 1
        var rp = _rebuild_fn_param_span(types, pspan, next_d, ds, memo)
        var ra = _rebuild_fn_param_span(types, aspan, next_d, ds, memo)
        var nr = memo.lookup_type(types, next_d, rtid, ds)
        var new_meta_idx = meta_idx
        var meta_changed = False
        if types.has_fn_metadata(meta_idx):
            var fm = types.fn_metadata(meta_idx)
            var new_err = memo.lookup_type(
                types, next_d, fm.error_type, ds
            ) if fm.error_type.is_valid() else fm.error_type
            var rcap: Tuple[SliceSpan, Bool]
            if _capture_origins_uses_origin_pool(origins, fm.capture_origins):
                rcap = _rebuild_origin_set_span(
                    origins, exprs, fm.capture_origins, next_d, ds, memo
                )
            elif not fm.capture_origins.is_empty():
                rcap = _rebuild_type_pe_span(
                    types, fm.capture_origins, next_d, ds, memo
                )
            else:
                rcap = (fm.capture_origins, False)
            var raa = _rebuild_type_pe_span(
                types, fm.arg_attrs_span, next_d, ds, memo
            )
            var racc = _rebuild_access_sets_span(
                types, fm.access_sets, next_d, ds, memo
            )
            if new_err != fm.error_type or rcap[1] or raa[1] or racc[1]:
                meta_changed = True
                new_meta_idx = types.intern_fn_metadata(
                    FnMetadata(
                        fm.is_raising,
                        new_err,
                        fm.is_comptime_only,
                        fm.is_static,
                        fm.is_implicit,
                        fm.is_c_abi,
                        fm.is_thin,
                        fm.is_async,
                        fm.num_implicit_origin_decls,
                        rcap[0],
                        fm.defines_interior_origins,
                        fm.named_out_arg_idx,
                        fm.allow_legacy_any_origin_fields,
                        raa[0],
                        fm.nested_origin_access,
                        racc[0],
                        fm.effects_unresolved,
                    )
                )
        if not rp[1] and not ra[1] and nr == rtid and not meta_changed:
            return ctid
        return types.intern(TypeKind.fn_type(rp[0], ra[0], nr, new_meta_idx))
    return dag_rebuild_type(ctid, depth, ds, memo, types, exprs, constraints)


def dag_rebuild_pe(
    pid: ParamExprId,
    depth: UInt16,
    ds: Bool,
    fold_ops: Bool,
    memo: DagMemo,
    types: TypeArena,
    mut exprs: ParamExprStore,
    mut origins: OriginArena,
) -> ParamExprId:
    """Bottom-up rebuild for all 25 ParamExprNode & 23 PValue variants with zero-alloc no-op guards.
    """
    if not pid.is_valid() or Int(pid.raw) >= len(exprs.nodes):
        return pid
    var node = exprs.nodes[Int(pid.raw)]
    match node:
        case .value(pv):
            match pv:
                case .type_val(tv):
                    var nt = memo.lookup_type(types, depth, tv, ds)
                    if nt == tv:
                        return pid
                    return exprs.make_type(nt)
                case .origin_val(ov):
                    var no = memo.lookup_origin(depth, ov, ds)
                    if no == ov:
                        return pid
                    return exprs.intern(
                        ParamExprNode.value(PValue.origin_val(no))
                    )
                case .symbolic_param_expr(se):
                    var nse = memo.lookup_pe(depth, se, ds)
                    if nse == se:
                        return pid
                    return exprs.intern(
                        ParamExprNode.value(PValue.symbolic_param_expr(nse))
                    )
                case .int_val(iv, tv):
                    var nt = memo.lookup_type(types, depth, tv, ds)
                    if nt == tv:
                        return pid
                    return exprs.intern(
                        ParamExprNode.value(PValue.int_val(iv, nt))
                    )
                case .bigint_val(bs, neg, tv):
                    var nt = memo.lookup_type(types, depth, tv, ds)
                    if nt == tv:
                        return pid
                    return exprs.intern(
                        ParamExprNode.value(PValue.bigint_val(bs, neg, nt))
                    )
                case .float_val(fb, tv):
                    var nt = memo.lookup_type(types, depth, tv, ds)
                    if nt == tv:
                        return pid
                    return exprs.intern(
                        ParamExprNode.value(PValue.float_val(fb, nt))
                    )
                case .mem_ref_val(bi, tv):
                    var nt = memo.lookup_type(types, depth, tv, ds)
                    if nt == tv:
                        return pid
                    return exprs.intern(
                        ParamExprNode.value(PValue.mem_ref_val(bi, nt))
                    )
                case .singleton_val(tv):
                    var nt = memo.lookup_type(types, depth, tv, ds)
                    if nt == tv:
                        return pid
                    return exprs.intern(
                        ParamExprNode.value(PValue.singleton_val(nt))
                    )
                case .origin_set_val(set_span):
                    var ros = _rebuild_origin_set_span(
                        origins, exprs, set_span, depth, ds, memo
                    )
                    if not ros[1]:
                        return pid
                    return exprs.intern(
                        ParamExprNode.value(PValue.origin_set_val(ros[0]))
                    )
                case .ref_pack_val(set_span, ov):
                    var no = memo.lookup_origin(depth, ov, ds)
                    var ros = _rebuild_origin_set_span(
                        origins, exprs, set_span, depth, ds, memo
                    )
                    if no == ov and not ros[1]:
                        return pid
                    return exprs.intern(
                        ParamExprNode.value(PValue.ref_pack_val(ros[0], no))
                    )
                case .param_list_val(tv, sspan):
                    var nt = memo.lookup_type(types, depth, tv, ds)
                    var ra = _rebuild_expr_pe_span(
                        exprs, sspan, depth, ds, memo
                    )
                    if nt == tv and not ra[1]:
                        return pid
                    return exprs.intern(
                        ParamExprNode.value(PValue.param_list_val(nt, ra[0]))
                    )
                case .struct_val(tv, sspan):
                    var nt = memo.lookup_type(types, depth, tv, ds)
                    var ra = _rebuild_expr_pe_span(
                        exprs, sspan, depth, ds, memo
                    )
                    if nt == tv and not ra[1]:
                        return pid
                    return exprs.intern(
                        ParamExprNode.value(PValue.struct_val(nt, ra[0]))
                    )
                case .enum_val(tv, tag, sspan):
                    var nt = memo.lookup_type(types, depth, tv, ds)
                    var ra = _rebuild_expr_pe_span(
                        exprs, sspan, depth, ds, memo
                    )
                    if nt == tv and not ra[1]:
                        return pid
                    return exprs.intern(
                        ParamExprNode.value(PValue.enum_val(nt, tag, ra[0]))
                    )
                case .simd_val(sspan, tv):
                    var nt = memo.lookup_type(types, depth, tv, ds)
                    var ra = _rebuild_expr_pe_span(
                        exprs, sspan, depth, ds, memo
                    )
                    if nt == tv and not ra[1]:
                        return pid
                    return exprs.intern(
                        ParamExprNode.value(PValue.simd_val(ra[0], nt))
                    )
                case .generator_val(gdecl, sspan):
                    var ra = _rebuild_expr_pe_span(
                        exprs, sspan, depth, ds, memo
                    )
                    if not ra[1]:
                        return pid
                    return exprs.intern(
                        ParamExprNode.value(PValue.generator_val(gdecl, ra[0]))
                    )
                case (
                    .bool_val(_)
                    | .string_val(_)
                    | .dtype_val(_)
                    | .none_val()
                    | .ellipsis_val()
                    | .target_val(_)
                    | .build_info_val(_)
                    | .error_pval(_)
                ):
                    return pid
        case .param_index_ref(d, idx, ptid):
            var nptid = memo.lookup_type(types, depth, ptid, ds)
            if nptid == ptid:
                return pid
            return exprs.intern(ParamExprNode.param_index_ref(d, idx, nptid))
        case .param_decl_ref(decl, ptid):
            var nptid = memo.lookup_type(types, depth, ptid, ds)
            if nptid == ptid:
                return pid
            return exprs.intern(ParamExprNode.param_decl_ref(decl, nptid))
        case .quote_node(inner):
            var ni = memo.lookup_pe(depth + 1, inner, ds)
            if ni == inner:
                return pid
            return exprs.intern(ParamExprNode.quote_node(ni))
        case .param_op(op, args_span, rtid):
            var nr = memo.lookup_type(types, depth, rtid, ds)
            var ra = _rebuild_expr_pe_span(exprs, args_span, depth, ds, memo)
            if nr == rtid and not ra[1]:
                return pid
            if fold_ops:
                return exprs.fold_param_op(op, ra[0], nr)
            return exprs.intern(ParamExprNode.param_op(op, ra[0], nr))
        case .param_identical(args_span):
            var ra = _rebuild_expr_pe_span(exprs, args_span, depth, ds, memo)
            if not ra[1]:
                return pid
            if fold_ops:
                return exprs.fold_canon(ParamExprNode.param_identical(ra[0]))
            return exprs.intern(ParamExprNode.param_identical(ra[0]))
        case .type_conforms_to_trait(te, tref):
            var nte = memo.lookup_pe(depth, te, ds)
            var ntr = memo.lookup_trait(depth, tref, ds)
            if nte == te and ntr == tref:
                return pid
            return exprs.intern(ParamExprNode.type_conforms_to_trait(nte, ntr))
        case .upcast(te, tref):
            var nte = memo.lookup_pe(depth, te, ds)
            var ntr = memo.lookup_trait(depth, tref, ds)
            if nte == te and ntr == tref:
                return pid
            return exprs.intern(ParamExprNode.upcast(nte, ntr))
        case .downcast(te, tref):
            var nte = memo.lookup_pe(depth, te, ds)
            var ntr = memo.lookup_trait(depth, tref, ds)
            if nte == te and ntr == tref:
                return pid
            return exprs.intern(ParamExprNode.downcast(nte, ntr))
        case .is_refined_type(te, tref):
            var nte = memo.lookup_pe(depth, te, ds)
            var ntr = memo.lookup_trait(depth, tref, ds)
            if nte == te and ntr == tref:
                return pid
            return exprs.intern(ParamExprNode.is_refined_type(nte, ntr))
        case .type_param(t0, t1):
            var nt0 = memo.lookup_type(types, depth, t0, ds)
            var nt1 = memo.lookup_type(types, depth, t1, ds)
            if nt0 == t0 and nt1 == t1:
                return pid
            return exprs.intern(ParamExprNode.type_param(nt0, nt1))
        case .origin_eq(oa, ob):
            var noa = memo.lookup_origin(depth, oa, ds)
            var nob = memo.lookup_origin(depth, ob, ds)
            if noa == oa and nob == ob:
                return pid
            return exprs.intern(ParamExprNode.origin_eq(noa, nob))
        case .origin_set_union(inner):
            var ni = memo.lookup_pe(depth, inner, ds)
            if ni == inner:
                return pid
            return exprs.intern(ParamExprNode.origin_set_union(ni))
        case .unpacked(inner):
            var ni = memo.lookup_pe(depth, inner, ds)
            if ni == inner:
                return pid
            return exprs.intern(ParamExprNode.unpacked(ni))
        case .apply(fn_e, args_span, rtid):
            var nf = memo.lookup_pe(depth, fn_e, ds)
            var nr = memo.lookup_type(types, depth, rtid, ds)
            var ra = _rebuild_expr_pe_span(exprs, args_span, depth, ds, memo)
            if nf == fn_e and nr == rtid and not ra[1]:
                return pid
            return exprs.intern(ParamExprNode.apply(nf, ra[0], nr))
        case .struct_extract(base, fidx, rtid):
            var nb = memo.lookup_pe(depth, base, ds)
            var nr = memo.lookup_type(types, depth, rtid, ds)
            if nb == base and nr == rtid:
                return pid
            return exprs.intern(ParamExprNode.struct_extract(nb, fidx, nr))
        case .struct_extract_named(base, fsym, rtid):
            var nb = memo.lookup_pe(depth, base, ds)
            var nr = memo.lookup_type(types, depth, rtid, ds)
            if nb == base and nr == rtid:
                return pid
            return exprs.intern(
                ParamExprNode.struct_extract_named(nb, fsym, nr)
            )
        case .get_witness(base, tref, mdecl, rtid):
            var nb = memo.lookup_pe(depth, base, ds)
            var ntr = memo.lookup_trait(depth, tref, ds)
            var nr = memo.lookup_type(types, depth, rtid, ds)
            if nb == base and ntr == tref and nr == rtid:
                return pid
            return exprs.intern(ParamExprNode.get_witness(nb, ntr, mdecl, nr))
        case .reflect_query(rop, base, sym, aux_e, rtid):
            var nb = memo.lookup_pe(depth, base, ds)
            var nr = memo.lookup_type(types, depth, rtid, ds)
            var na = memo.lookup_pe(
                depth, aux_e, ds
            ) if aux_e.is_valid() else aux_e
            if nb == base and nr == rtid and na == aux_e:
                return pid
            return exprs.intern(
                ParamExprNode.reflect_query(rop, nb, sym, na, nr)
            )
        case .bind_params(fn_e, aspan, bspan):
            var nf = memo.lookup_pe(depth, fn_e, ds)
            var ra = _rebuild_expr_pe_span(exprs, aspan, depth, ds, memo)
            var rb = _rebuild_expr_pe_span(exprs, bspan, depth, ds, memo)
            if nf == fn_e and not ra[1] and not rb[1]:
                return pid
            return exprs.intern(ParamExprNode.bind_params(nf, ra[0], rb[0]))
        case .param_list_concat(args_span, rtid):
            var nr = memo.lookup_type(types, depth, rtid, ds)
            var ra = _rebuild_expr_pe_span(exprs, args_span, depth, ds, memo)
            if nr == rtid and not ra[1]:
                return pid
            return exprs.intern(ParamExprNode.param_list_concat(ra[0], nr))
        case .param_list_size(le):
            var nl = memo.lookup_pe(depth, le, ds)
            if nl == le:
                return pid
            return exprs.intern(ParamExprNode.param_list_size(nl))
        case .param_list_get(le, ie, rtid):
            var nl = memo.lookup_pe(depth, le, ds)
            var ni = memo.lookup_pe(depth, ie, ds)
            var nr = memo.lookup_type(types, depth, rtid, ds)
            if nl == le and ni == ie and nr == rtid:
                return pid
            return exprs.intern(ParamExprNode.param_list_get(nl, ni, nr))
        case .param_list_tabulate(ce, me, rtid):
            var nc = memo.lookup_pe(depth, ce, ds)
            var me_is_inline = me in exprs.inline_generator_exprs
            var m_depth = depth + 1 if me_is_inline else depth
            var nm = memo.lookup_pe(m_depth, me, ds)
            var nr = memo.lookup_type(types, depth, rtid, ds)
            if nc == ce and nm == me and nr == rtid:
                return pid
            if me_is_inline and nm != me and nm.is_valid():
                exprs.inline_generator_exprs.add(nm)
            return exprs.intern(ParamExprNode.param_list_tabulate(nc, nm, nr))
        case .param_list_reduce(le, ie, me, rtid):
            var nl = memo.lookup_pe(depth, le, ds)
            var ni = memo.lookup_pe(depth, ie, ds)
            var me_is_inline = me in exprs.inline_generator_exprs
            var m_depth = depth + 1 if me_is_inline else depth
            var nm = memo.lookup_pe(m_depth, me, ds)
            var nr = memo.lookup_type(types, depth, rtid, ds)
            if nl == le and ni == ie and nm == me and nr == rtid:
                return pid
            if me_is_inline and nm != me and nm.is_valid():
                exprs.inline_generator_exprs.add(nm)
            return exprs.intern(ParamExprNode.param_list_reduce(nl, ni, nm, nr))


def dag_rebuild_origin(
    oid: OriginId,
    depth: UInt16,
    ds: Bool,
    memo: DagMemo,
    mut origins: OriginArena,
    exprs: ParamExprStore,
    types: TypeArena,
) -> OriginId:
    """Bottom-up canonical rebuild for all 14 OriginNode & 3 OriginMutability variants.
    """
    if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return oid
    var cur_m = origins.mutability_of(oid)
    var new_m = cur_m
    var mut_changed = False
    if case .parametric(pe) = cur_m:
        if pe.is_valid():
            var npe = memo.lookup_pe(depth, pe, ds)
            new_m = normalize_mutability_expr(npe, exprs)
            if new_m != cur_m:
                mut_changed = True
    match origins.get(oid):
        case .origin_mut_cast(_, inner):
            var ni = memo.lookup_origin(depth, inner, ds)
            if not mut_changed and ni == inner:
                return oid
            return origins.intern_mut_cast(ni, new_m)
        case .origin_subtree(base, _):
            var nb = memo.lookup_origin(depth, base, ds)
            if not mut_changed and nb == base:
                return oid
            var eff_m = origins.mutability_of(nb) if (
                not mut_changed
                and nb != base
                and cur_m == origins.mutability_of(base)
            ) else new_m
            return origins.intern_mut_cast(origins.intern_subtree(nb), eff_m)
        case .origin_field(base, fsym, fdecl, _):
            var nb = memo.lookup_origin(depth, base, ds)
            if not mut_changed and nb == base:
                return oid
            var eff_m = origins.mutability_of(nb) if (
                not mut_changed
                and nb != base
                and cur_m == origins.mutability_of(base)
            ) else new_m
            return subst_origin_field(origins, nb, fsym, fdecl, eff_m)
        case .origin_element(base, idx_pe, _):
            var nb = memo.lookup_origin(depth, base, ds)
            var nidx = memo.lookup_pe(
                depth, idx_pe, ds
            ) if idx_pe.is_valid() else idx_pe
            if not mut_changed and nb == base and nidx == idx_pe:
                return oid
            var eff_m = origins.mutability_of(nb) if (
                not mut_changed
                and nb != base
                and cur_m == origins.mutability_of(base)
            ) else new_m
            return subst_origin_element(origins, nb, nidx, eff_m)
        case .interior_origin(base, tag_sym, _):
            var nb = memo.lookup_origin(depth, base, ds)
            if not mut_changed and nb == base:
                return oid
            var eff_m = origins.mutability_of(nb) if (
                not mut_changed
                and nb != base
                and cur_m == origins.mutability_of(base)
            ) else new_m
            return subst_origin_interior(origins, nb, tag_sym, eff_m)
        case .origin_union(span, _):
            var base = Int(span.start)
            var count = Int(span.count)
            var any_ch = False
            if not span.is_empty() and base + count <= len(
                origins._union_id_pool
            ):
                for i in range(count):
                    var m_oid = origins._union_id_pool[base + i]
                    if (
                        m_oid.is_valid()
                        and memo.lookup_origin(depth, m_oid, ds) != m_oid
                    ):
                        any_ch = True
                        break
            if not mut_changed and not any_ch:
                return oid
            var elts = List[OriginId](capacity=count)
            if not span.is_empty() and base + count <= len(
                origins._union_id_pool
            ):
                for i in range(count):
                    var m_oid = origins._union_id_pool[base + i]
                    elts.append(
                        memo.lookup_origin(
                            depth, m_oid, ds
                        ) if m_oid.is_valid() else m_oid
                    )
            var eff_m = new_m
            if case .parametric(mpe_u) = new_m:
                if not mpe_u.is_valid() and len(elts) > 0:
                    var any_imm = False
                    var all_mut = True
                    for i in range(len(elts)):
                        var om_i = origins.mutability_of(elts[i])
                        if om_i == OriginMutability.imm():
                            any_imm = True
                            all_mut = False
                            break
                        elif om_i != OriginMutability.mut():
                            all_mut = False
                    if any_imm:
                        eff_m = OriginMutability.imm()
                    elif all_mut:
                        eff_m = OriginMutability.mut()
            return origins.intern_union_typed(elts, eff_m)
        case .param_decl_ref(decl, _):
            if not mut_changed:
                return oid
            return origins.intern_param_decl_ref(decl, new_m)
        case .param_index_ref(d, idx, _):
            if not mut_changed:
                return oid
            return origins.intern_param_index_ref(d, idx, new_m)
        case .implicit_origin_ref(d, idx, _):
            if not mut_changed:
                return oid
            return origins.intern_implicit_origin_ref(d, idx, new_m)
        case .witness_origin(base_tid, assoc_decl, is_incoming, _):
            var nbt = memo.lookup_type(
                types, depth, base_tid, ds
            ) if base_tid.is_valid() else base_tid
            if not mut_changed and nbt == base_tid:
                return oid
            return origins.intern_witness_origin(
                nbt, assoc_decl, is_incoming, new_m
            )
        case .static_origin(_):
            if not mut_changed:
                return oid
            return origins.intern_static_origin(new_m)
        case .comptime_origin(_):
            if not mut_changed:
                return oid
            return origins.intern_comptime_origin(new_m)
        case .any_origin(_):
            if not mut_changed:
                return oid
            return origins.intern_any_origin(new_m)
        case .untracked_origin(_):
            if not mut_changed:
                return oid
            return origins.intern_untracked_origin(new_m)


def dag_rebuild_trait_ref(
    tref: TraitRefId,
    depth: UInt16,
    ds: Bool,
    memo: DagMemo,
    mut types: TypeArena,
    mut traits: TraitRefArena,
) -> TraitRefId:
    """Bottom-up rebuild for TraitRefNode (`params`, `immediate_parents`, `canonical_ancestors`).
    """
    if not tref.is_valid() or Int(tref.raw) >= Int(traits.count()):
        return tref
    var decl = traits.get(tref).decl
    var params = traits.get(tref).params
    var imm_p = traits.get(tref).immediate_parents
    var canon_a = traits.get(tref).canonical_ancestors
    var is_closure = traits.get(tref).is_closure_trait
    if params.is_empty() and imm_p.is_empty() and canon_a.is_empty():
        return tref

    var rp = _rebuild_type_pe_span(types, params, depth, ds, memo)
    var imm_changed = False
    var im_base = Int(imm_p.start)
    var im_count = Int(imm_p.count)
    if not imm_p.is_empty() and im_base + im_count <= len(
        traits._trait_id_pool
    ):
        for i in range(im_count):
            var tr = traits._trait_id_pool[im_base + i]
            if tr.is_valid() and memo.lookup_trait(depth, tr, ds) != tr:
                imm_changed = True
                break
    var canon_changed = False
    var ca_base = Int(canon_a.start)
    var ca_count = Int(canon_a.count)
    if not canon_a.is_empty() and ca_base + ca_count <= len(
        traits._trait_id_pool
    ):
        for i in range(ca_count):
            var tr = traits._trait_id_pool[ca_base + i]
            if tr.is_valid() and memo.lookup_trait(depth, tr, ds) != tr:
                canon_changed = True
                break
    if not rp[1] and not imm_changed and not canon_changed:
        return tref

    var new_imm = List[TraitRefId](capacity=im_count)
    if not imm_p.is_empty() and im_base + im_count <= len(
        traits._trait_id_pool
    ):
        for i in range(im_count):
            var tr = traits._trait_id_pool[im_base + i]
            new_imm.append(
                memo.lookup_trait(depth, tr, ds) if tr.is_valid() else tr
            )
    var new_canon = List[TraitRefId](capacity=ca_count)
    if not canon_a.is_empty() and ca_base + ca_count <= len(
        traits._trait_id_pool
    ):
        for i in range(ca_count):
            var tr = traits._trait_id_pool[ca_base + i]
            new_canon.append(
                memo.lookup_trait(depth, tr, ds) if tr.is_valid() else tr
            )
    return traits.intern_trait_ref(
        decl, rp[0], ImmSpan(new_imm), ImmSpan(new_canon), is_closure
    )


# ==============================================================================
# Generic Iterative Post-Order IR DAG Transformer Engine
# ==============================================================================


trait IrRewriteHook:
    """Hook interface for `run_ir_transform` with zero-boilerplate defaults."""

    def depth_sensitive(self) -> Bool:
        return False

    def fold_param_ops(self) -> Bool:
        return False

    def pre_pe(
        mut self,
        pid: ParamExprId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[ParamExprId]:
        return None

    def pre_type(
        mut self,
        tid: TypeId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[TypeId]:
        return None

    def pre_origin(
        mut self,
        oid: OriginId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[OriginId]:
        return None

    def post_pe(
        mut self,
        orig_pid: ParamExprId,
        rebuilt_pid: ParamExprId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> ParamExprId:
        return rebuilt_pid

    def post_type(
        mut self,
        orig_tid: TypeId,
        rebuilt_tid: TypeId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> TypeId:
        return rebuilt_tid

    def post_origin(
        mut self,
        orig_oid: OriginId,
        rebuilt_oid: OriginId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> OriginId:
        return rebuilt_oid


def run_ir_transform_with_memo[
    H: IrRewriteHook
](
    start_kind: UInt8,
    start_raw: UInt32,
    mut types: TypeArena,
    mut exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut hook: H,
    mut memo: DagMemo,
    start_depth: UInt16 = 0,
):
    """Iterative, cycle-safe, O(|V|) DAG-sharing post-order transformer into `memo`.
    """
    var ds = hook.depth_sensitive()
    var fold_ops = hook.fold_param_ops()
    var work = List[DagWorkItem]()
    var visiting = Set[UInt64]()
    work.append(DagWorkItem(start_kind, start_depth, start_raw, False))

    while len(work) > 0:
        var item = work.pop()
        var k = item.kind
        var depth = item.depth
        var raw_id = item.raw_id
        var is_post = item.is_post

        if k == DAG_KIND_PE:
            var pid = ParamExprId(raw_id)
            if not pid.is_valid() or Int(pid.raw) >= len(exprs.nodes):
                continue
            var mkey = dag_memo_key(depth, pid.raw, ds)
            var vkey = dag_visit_key(DAG_KIND_PE, depth, pid.raw, ds)
            if not is_post:
                if mkey in memo.pe_memo or vkey in visiting:
                    continue
                if case .some(pre_res) = hook.pre_pe(
                    pid, depth, types, exprs, origins, traits, constraints
                ):
                    memo.pe_memo[mkey] = pre_res
                    continue
                visiting.add(vkey)
                work.append(DagWorkItem(DAG_KIND_PE, depth, pid.raw, True))
                dag_push_pe_children(pid, depth, exprs, origins, work)
            else:
                visiting.discard(vkey)
                if mkey in memo.pe_memo:
                    continue
                var rebuilt = dag_rebuild_pe(
                    pid, depth, ds, fold_ops, memo, types, exprs, origins
                )
                var final_pe = hook.post_pe(
                    pid,
                    rebuilt,
                    depth,
                    types,
                    exprs,
                    origins,
                    traits,
                    constraints,
                )
                memo.pe_memo[mkey] = final_pe

        elif k == DAG_KIND_TYPE:
            var tid = TypeId(raw_id)
            if not tid.is_valid() or Int(tid.raw) >= Int(types.count()):
                continue
            var ct = types.resolve_canonical(tid)
            if not ct.is_valid() or Int(ct.raw) >= Int(types.count()):
                continue
            var mkey = dag_memo_key(depth, ct.raw, ds)
            var vkey = dag_visit_key(DAG_KIND_TYPE, depth, ct.raw, ds)
            if not is_post:
                if mkey in memo.type_memo or vkey in visiting:
                    continue
                if case .some(pre_res) = hook.pre_type(
                    ct, depth, types, exprs, origins, traits, constraints
                ):
                    memo.type_memo[mkey] = pre_res
                    continue
                visiting.add(vkey)
                work.append(DagWorkItem(DAG_KIND_TYPE, depth, ct.raw, True))
                _dag_push_type_children_with_origins(
                    ct, depth, types, origins, constraints, work
                )
            else:
                visiting.discard(vkey)
                if mkey in memo.type_memo:
                    continue
                var rebuilt = _dag_rebuild_type_with_origins(
                    ct, depth, ds, memo, types, exprs, origins, constraints
                )
                var final_t = hook.post_type(
                    ct,
                    rebuilt,
                    depth,
                    types,
                    exprs,
                    origins,
                    traits,
                    constraints,
                )
                memo.type_memo[mkey] = final_t

        elif k == DAG_KIND_ORIGIN:
            var oid = OriginId(raw_id)
            if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
                continue
            var mkey = dag_memo_key(depth, oid.raw, ds)
            var vkey = dag_visit_key(DAG_KIND_ORIGIN, depth, oid.raw, ds)
            if not is_post:
                if mkey in memo.origin_memo or vkey in visiting:
                    continue
                if case .some(pre_res) = hook.pre_origin(
                    oid, depth, types, exprs, origins, traits, constraints
                ):
                    memo.origin_memo[mkey] = pre_res
                    continue
                visiting.add(vkey)
                work.append(DagWorkItem(DAG_KIND_ORIGIN, depth, oid.raw, True))
                dag_push_origin_children(oid, depth, origins, work)
            else:
                visiting.discard(vkey)
                if mkey in memo.origin_memo:
                    continue
                var rebuilt = dag_rebuild_origin(
                    oid, depth, ds, memo, origins, exprs, types
                )
                var final_o = hook.post_origin(
                    oid,
                    rebuilt,
                    depth,
                    types,
                    exprs,
                    origins,
                    traits,
                    constraints,
                )
                memo.origin_memo[mkey] = final_o

        elif k == DAG_KIND_TRAIT_REF:
            var tref = TraitRefId(raw_id)
            if not tref.is_valid() or Int(tref.raw) >= Int(traits.count()):
                continue
            var mkey = dag_memo_key(depth, tref.raw, ds)
            var vkey = dag_visit_key(DAG_KIND_TRAIT_REF, depth, tref.raw, ds)
            if not is_post:
                if mkey in memo.trait_memo or vkey in visiting:
                    continue
                var tn_p = traits.get(tref).params
                var tn_i = traits.get(tref).immediate_parents
                var tn_c = traits.get(tref).canonical_ancestors
                if tn_p.is_empty() and tn_i.is_empty() and tn_c.is_empty():
                    memo.trait_memo[mkey] = tref
                    continue
                visiting.add(vkey)
                work.append(
                    DagWorkItem(DAG_KIND_TRAIT_REF, depth, tref.raw, True)
                )
                dag_push_trait_ref_children(tref, depth, types, traits, work)
            else:
                visiting.discard(vkey)
                if mkey in memo.trait_memo:
                    continue
                var rebuilt = dag_rebuild_trait_ref(
                    tref, depth, ds, memo, types, traits
                )
                memo.trait_memo[mkey] = rebuilt


def run_ir_transform[
    H: IrRewriteHook
](
    start_kind: UInt8,
    start_raw: UInt32,
    mut types: TypeArena,
    mut exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut hook: H,
    start_depth: UInt16 = 0,
) -> UInt32:
    """Runs an iterative DAG transform with a fresh call-local `DagMemo`."""
    var memo = DagMemo()
    run_ir_transform_with_memo(
        start_kind,
        start_raw,
        types,
        exprs,
        origins,
        traits,
        constraints,
        hook,
        memo,
        start_depth,
    )
    var ds = hook.depth_sensitive()
    if start_kind == DAG_KIND_PE:
        return memo.lookup_pe(start_depth, ParamExprId(start_raw), ds).raw
    if start_kind == DAG_KIND_TYPE:
        return memo.lookup_type(types, start_depth, TypeId(start_raw), ds).raw
    if start_kind == DAG_KIND_ORIGIN:
        return memo.lookup_origin(start_depth, OriginId(start_raw), ds).raw
    if start_kind == DAG_KIND_TRAIT_REF:
        return memo.lookup_trait(start_depth, TraitRefId(start_raw), ds).raw
    return start_raw


def run_ir_transform_pe[
    H: IrRewriteHook
](
    pid: ParamExprId,
    mut types: TypeArena,
    mut exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut hook: H,
    start_depth: UInt16 = 0,
) -> ParamExprId:
    if not pid.is_valid():
        return pid
    return ParamExprId(
        run_ir_transform(
            DAG_KIND_PE,
            pid.raw,
            types,
            exprs,
            origins,
            traits,
            constraints,
            hook,
            start_depth,
        )
    )


def run_ir_transform_type[
    H: IrRewriteHook
](
    tid: TypeId,
    mut types: TypeArena,
    mut exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut hook: H,
    start_depth: UInt16 = 0,
) -> TypeId:
    if not tid.is_valid():
        return tid
    return TypeId(
        run_ir_transform(
            DAG_KIND_TYPE,
            tid.raw,
            types,
            exprs,
            origins,
            traits,
            constraints,
            hook,
            start_depth,
        )
    )


def run_ir_transform_origin[
    H: IrRewriteHook
](
    oid: OriginId,
    mut types: TypeArena,
    mut exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut hook: H,
    start_depth: UInt16 = 0,
) -> OriginId:
    if not oid.is_valid():
        return oid
    return OriginId(
        run_ir_transform(
            DAG_KIND_ORIGIN,
            oid.raw,
            types,
            exprs,
            origins,
            traits,
            constraints,
            hook,
            start_depth,
        )
    )


# ==============================================================================
# Generic Iterative Bottom-Up IR Predicate Engine (with Optional Clean Caches)
# ==============================================================================


trait IrPredicateHook:
    """Hook interface for `run_ir_predicate` / `run_ir_predicate_cached`.

    Return value semantics:
    - `Some(True)`: predicate matched; short-circuit and return `True` immediately.
    - `Some(False)`: prune this subtree (guaranteed `False`, do not push children).
    - `None`: descend into all children.
    """

    def ignore_meta_type_slots(self) -> Bool:
        return False

    def ignore_struct_val_type_slot(self) -> Bool:
        return False

    def check_pe(
        self,
        pid: ParamExprId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        return None

    def check_type(
        self,
        tid: TypeId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        return None

    def check_origin(
        self,
        oid: OriginId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        return None

    def check_trait_ref(
        self,
        tref: TraitRefId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        return None


def _dag_push_pe_children_for_pred(
    pid: ParamExprId,
    exprs: ParamExprStore,
    origins: OriginArena,
    ignore_meta: Bool,
    ignore_struct_val_type: Bool,
    mut work: List[DagWorkItem],
):
    if not ignore_meta and not ignore_struct_val_type:
        dag_push_pe_children(pid, 0, exprs, origins, work)
        return
    if not pid.is_valid() or Int(pid.raw) >= len(exprs.nodes):
        return
    match exprs.nodes[Int(pid.raw)]:
        case .type_param(t0, _):
            if ignore_meta:
                if t0.is_valid():
                    work.append(DagWorkItem(DAG_KIND_TYPE, 0, t0.raw, False))
            else:
                dag_push_pe_children(pid, 0, exprs, origins, work)
        case .value(.param_list_val(_, sspan)):
            if ignore_meta:
                _push_pe_span_rev(exprs.arg_pool, sspan, 0, work)
            else:
                dag_push_pe_children(pid, 0, exprs, origins, work)
        case .value(.struct_val(_, sspan)):
            if ignore_struct_val_type:
                _push_pe_span_rev(exprs.arg_pool, sspan, 0, work)
            else:
                dag_push_pe_children(pid, 0, exprs, origins, work)
        case .param_list_concat(args_span, _) | .param_op(_, args_span, _):
            if ignore_meta:
                _push_pe_span_rev(exprs.arg_pool, args_span, 0, work)
            else:
                dag_push_pe_children(pid, 0, exprs, origins, work)
        case .struct_extract(base, _, _) | .struct_extract_named(base, _, _):
            if ignore_meta:
                if base.is_valid():
                    work.append(DagWorkItem(DAG_KIND_PE, 0, base.raw, False))
            else:
                dag_push_pe_children(pid, 0, exprs, origins, work)
        case _:
            dag_push_pe_children(pid, 0, exprs, origins, work)


def run_ir_predicate[
    P: IrPredicateHook
](
    start_kind: UInt8,
    start_raw: UInt32,
    types: TypeArena,
    exprs: ParamExprStore,
    origins: OriginArena,
    traits: TraitRefArena,
    constraints: ConstraintArena,
    hook: P,
) -> Bool:
    """Iterative, cycle-safe O(|V|) read-only IR DAG predicate."""
    var ignore_meta = hook.ignore_meta_type_slots()
    var ignore_struct_val_type = hook.ignore_struct_val_type_slot()
    var work = List[DagWorkItem]()
    var seen = Set[UInt64]()
    work.append(DagWorkItem(start_kind, 0, start_raw, False))

    while len(work) > 0:
        var item = work.pop()
        var k = item.kind
        var raw_id = item.raw_id

        if k == DAG_KIND_PE:
            var pid = ParamExprId(raw_id)
            if not pid.is_valid() or Int(pid.raw) >= len(exprs.nodes):
                continue
            var vkey = dag_visit_key(DAG_KIND_PE, 0, pid.raw, False)
            if vkey in seen:
                continue
            seen.add(vkey)
            if case .some(verdict) = hook.check_pe(
                pid, types, exprs, origins, traits, constraints
            ):
                if verdict:
                    return True
                continue
            _dag_push_pe_children_for_pred(
                pid, exprs, origins, ignore_meta, ignore_struct_val_type, work
            )

        elif k == DAG_KIND_TYPE:
            var tid = TypeId(raw_id)
            if not tid.is_valid() or Int(tid.raw) >= Int(types.count()):
                continue
            var ct = types.resolve_canonical(tid)
            if not ct.is_valid() or Int(ct.raw) >= Int(types.count()):
                continue
            var vkey = dag_visit_key(DAG_KIND_TYPE, 0, ct.raw, False)
            if vkey in seen:
                continue
            seen.add(vkey)
            if case .some(verdict) = hook.check_type(
                ct, types, exprs, origins, traits, constraints
            ):
                if verdict:
                    return True
                continue
            _dag_push_type_children_with_origins(
                ct, 0, types, origins, constraints, work
            )

        elif k == DAG_KIND_ORIGIN:
            var oid = OriginId(raw_id)
            if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
                continue
            var vkey = dag_visit_key(DAG_KIND_ORIGIN, 0, oid.raw, False)
            if vkey in seen:
                continue
            seen.add(vkey)
            if case .some(verdict) = hook.check_origin(
                oid, types, exprs, origins, traits, constraints
            ):
                if verdict:
                    return True
                continue
            dag_push_origin_children(oid, 0, origins, work)

        elif k == DAG_KIND_TRAIT_REF:
            var tref = TraitRefId(raw_id)
            if not tref.is_valid() or Int(tref.raw) >= Int(traits.count()):
                continue
            var vkey = dag_visit_key(DAG_KIND_TRAIT_REF, 0, tref.raw, False)
            if vkey in seen:
                continue
            seen.add(vkey)
            if case .some(verdict) = hook.check_trait_ref(
                tref, types, exprs, origins, traits, constraints
            ):
                if verdict:
                    return True
                continue
            dag_push_trait_ref_children(tref, 0, types, traits, work)

    return False


def run_ir_predicate_cached[
    P: IrPredicateHook
](
    start_kind: UInt8,
    start_raw: UInt32,
    types: TypeArena,
    exprs: ParamExprStore,
    origins: OriginArena,
    traits: TraitRefArena,
    constraints: ConstraintArena,
    hook: P,
    mut clean_types: Set[TypeId],
    mut clean_pes: Set[ParamExprId],
) -> Bool:
    """Iterative bottom-up IR predicate populating persistent context-free clean sets.

    Clean-set soundness invariant:
    - MUST only be called with context-free immutable arena predicates.
    - Nodes are added to `clean_types`/`clean_pes` strictly on post-visit when
      all descendants proved `False` (and deferred to root completion if any
      cycle back-edge was encountered).
    """
    if start_kind == DAG_KIND_TYPE:
        var tid0 = TypeId(start_raw)
        if tid0.is_valid() and Int(tid0.raw) < Int(types.count()):
            var ct0 = types.resolve_canonical(tid0)
            if ct0 in clean_types:
                return False
    elif start_kind == DAG_KIND_PE:
        var pid0 = ParamExprId(start_raw)
        if pid0.is_valid() and pid0 in clean_pes:
            return False

    var ignore_meta = hook.ignore_meta_type_slots()
    var ignore_struct_val_type = hook.ignore_struct_val_type_slot()
    var work = List[DagWorkItem]()
    var visiting = Set[UInt64]()
    var finished_local = Set[UInt64]()
    var deferred_clean_t = List[TypeId]()
    var deferred_clean_p = List[ParamExprId]()
    var saw_cycle = False
    work.append(DagWorkItem(start_kind, 0, start_raw, False))

    while len(work) > 0:
        var item = work.pop()
        var k = item.kind
        var raw_id = item.raw_id
        var is_post = item.is_post

        if k == DAG_KIND_PE:
            var pid = ParamExprId(raw_id)
            if not pid.is_valid() or Int(pid.raw) >= len(exprs.nodes):
                continue
            var vkey = dag_visit_key(DAG_KIND_PE, 0, pid.raw, False)
            if not is_post:
                if pid in clean_pes or vkey in finished_local:
                    continue
                if vkey in visiting:
                    saw_cycle = True
                    continue
                if case .some(verdict) = hook.check_pe(
                    pid, types, exprs, origins, traits, constraints
                ):
                    if verdict:
                        return True
                    finished_local.add(vkey)
                    if not saw_cycle:
                        clean_pes.add(pid)
                    else:
                        deferred_clean_p.append(pid)
                    continue
                visiting.add(vkey)
                work.append(DagWorkItem(DAG_KIND_PE, 0, pid.raw, True))
                _dag_push_pe_children_for_pred(
                    pid,
                    exprs,
                    origins,
                    ignore_meta,
                    ignore_struct_val_type,
                    work,
                )
            else:
                visiting.discard(vkey)
                finished_local.add(vkey)
                if not saw_cycle:
                    clean_pes.add(pid)
                else:
                    deferred_clean_p.append(pid)

        elif k == DAG_KIND_TYPE:
            var tid = TypeId(raw_id)
            if not tid.is_valid() or Int(tid.raw) >= Int(types.count()):
                continue
            var ct = types.resolve_canonical(tid)
            if not ct.is_valid() or Int(ct.raw) >= Int(types.count()):
                continue
            var vkey = dag_visit_key(DAG_KIND_TYPE, 0, ct.raw, False)
            if not is_post:
                if ct in clean_types or vkey in finished_local:
                    continue
                if vkey in visiting:
                    saw_cycle = True
                    continue
                if case .some(verdict) = hook.check_type(
                    ct, types, exprs, origins, traits, constraints
                ):
                    if verdict:
                        return True
                    finished_local.add(vkey)
                    if not saw_cycle:
                        clean_types.add(ct)
                    else:
                        deferred_clean_t.append(ct)
                    continue
                visiting.add(vkey)
                work.append(DagWorkItem(DAG_KIND_TYPE, 0, ct.raw, True))
                _dag_push_type_children_with_origins(
                    ct, 0, types, origins, constraints, work
                )
            else:
                visiting.discard(vkey)
                finished_local.add(vkey)
                if not saw_cycle:
                    clean_types.add(ct)
                else:
                    deferred_clean_t.append(ct)

        elif k == DAG_KIND_ORIGIN:
            var oid = OriginId(raw_id)
            if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
                continue
            var vkey = dag_visit_key(DAG_KIND_ORIGIN, 0, oid.raw, False)
            if not is_post:
                if vkey in finished_local:
                    continue
                if vkey in visiting:
                    saw_cycle = True
                    continue
                if case .some(verdict) = hook.check_origin(
                    oid, types, exprs, origins, traits, constraints
                ):
                    if verdict:
                        return True
                    finished_local.add(vkey)
                    continue
                visiting.add(vkey)
                work.append(DagWorkItem(DAG_KIND_ORIGIN, 0, oid.raw, True))
                dag_push_origin_children(oid, 0, origins, work)
            else:
                visiting.discard(vkey)
                finished_local.add(vkey)

        elif k == DAG_KIND_TRAIT_REF:
            var tref = TraitRefId(raw_id)
            if not tref.is_valid() or Int(tref.raw) >= Int(traits.count()):
                continue
            var vkey = dag_visit_key(DAG_KIND_TRAIT_REF, 0, tref.raw, False)
            if not is_post:
                if vkey in finished_local:
                    continue
                if vkey in visiting:
                    saw_cycle = True
                    continue
                if case .some(verdict) = hook.check_trait_ref(
                    tref, types, exprs, origins, traits, constraints
                ):
                    if verdict:
                        return True
                    finished_local.add(vkey)
                    continue
                visiting.add(vkey)
                work.append(DagWorkItem(DAG_KIND_TRAIT_REF, 0, tref.raw, True))
                dag_push_trait_ref_children(tref, 0, types, traits, work)
            else:
                visiting.discard(vkey)
                finished_local.add(vkey)

    if saw_cycle:
        for i in range(len(deferred_clean_t)):
            clean_types.add(deferred_clean_t[i])
        for i in range(len(deferred_clean_p)):
            clean_pes.add(deferred_clean_p[i])
    return False


# ==============================================================================
# Built-In Pure IR Hooks
# ==============================================================================


struct DeclMapSubstHook(IrRewriteHook, Movable):
    """Substitutes `param_decl_ref`, `param_decl_type`, and origin `param_decl_ref`
    from an explicit `Dict[DeclId, ParamExprId]`. Never shares persistent clean sets.
    """

    var d_map: Dict[DeclId, ParamExprId]
    var fold_ops: Bool
    var unwrap_upcast: Bool
    var substitute_origins: Bool

    def __init__(
        out self,
        d_map: Dict[DeclId, ParamExprId],
        fold_ops: Bool = True,
        unwrap_upcast: Bool = False,
        substitute_origins: Bool = True,
    ):
        self.d_map = d_map.copy()
        self.fold_ops = fold_ops
        self.unwrap_upcast = unwrap_upcast
        self.substitute_origins = substitute_origins

    def fold_param_ops(self) -> Bool:
        return self.fold_ops

    def pre_pe(
        mut self,
        pid: ParamExprId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[ParamExprId]:
        if case .param_decl_ref(pd, _) = exprs.nodes[Int(pid.raw)]:
            if case .some(rep) = self.d_map.find(pd):
                if rep.is_valid():
                    return rep
        return None

    def pre_type(
        mut self,
        tid: TypeId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[TypeId]:
        if case .param_decl_type(pd) = types.get(tid).kind:
            if case .some(rep) = self.d_map.find(pd):
                if case .some(rt) = extract_type_from_param_expr(
                    rep, exprs, types, 0, self.unwrap_upcast
                ):
                    return rt
                return tid
        return None

    def post_origin(
        mut self,
        orig_oid: OriginId,
        rebuilt_oid: OriginId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> OriginId:
        if not self.substitute_origins:
            return rebuilt_oid
        if case .param_decl_ref(pd, new_m) = origins.get(rebuilt_oid):
            if case .some(rep) = self.d_map.find(pd):
                if case .some(ro) = extract_origin_from_param_expr_with_types(
                    rep, exprs, types, origins, new_m, 0
                ):
                    return ro
        return rebuilt_oid


def subst_decl_refs_in_type(
    tid: TypeId,
    d_map: Dict[DeclId, ParamExprId],
    mut types: TypeArena,
    mut exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    fold_ops: Bool = True,
    unwrap_upcast: Bool = False,
) -> TypeId:
    if not tid.is_valid() or len(d_map) == 0:
        return tid
    var hook = DeclMapSubstHook(d_map, fold_ops, unwrap_upcast)
    return run_ir_transform_type(
        tid, types, exprs, origins, traits, constraints, hook
    )


def subst_decl_refs_in_pe(
    pid: ParamExprId,
    d_map: Dict[DeclId, ParamExprId],
    mut types: TypeArena,
    mut exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    fold_ops: Bool = True,
    unwrap_upcast: Bool = False,
) -> ParamExprId:
    if not pid.is_valid() or len(d_map) == 0:
        return pid
    var hook = DeclMapSubstHook(d_map, fold_ops, unwrap_upcast)
    return run_ir_transform_pe(
        pid, types, exprs, origins, traits, constraints, hook
    )


struct IndexToDeclHook(IrRewriteHook, Movable):
    """Rewrites De Bruijn `param_index_{type,ref}` at `target_depth` to `param_decl_{type,ref}`.
    """

    var target_depth: UInt16
    var decls: List[DeclId]
    var track_depth: Bool
    var unwrap_upcast_downcast: Bool

    def __init__(
        out self,
        decls: ImmSpan[DeclId, _],
        target_depth: UInt16 = 1,
        track_depth: Bool = False,
        unwrap_upcast_downcast: Bool = False,
    ):
        self.target_depth = target_depth
        self.decls = List[DeclId](capacity=len(decls))
        for i in range(len(decls)):
            self.decls.append(decls[i])
        self.track_depth = track_depth
        self.unwrap_upcast_downcast = unwrap_upcast_downcast

    def depth_sensitive(self) -> Bool:
        return self.track_depth

    def pre_pe(
        mut self,
        pid: ParamExprId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[ParamExprId]:
        if self.target_depth == 0 and Int(pid.raw) < len(exprs.nodes):
            if case .param_decl_ref(pd, _) = exprs.nodes[Int(pid.raw)]:
                var is_own = False
                for i in range(len(self.decls)):
                    if self.decls[i] == pd:
                        is_own = True
                        break
                if not is_own:
                    return pid
        return None

    def pre_type(
        mut self,
        tid: TypeId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[TypeId]:
        if case .param_index_type(d, idx) = types.get(tid).kind:
            var match_d = (
                self.target_depth
                + depth if self.track_depth else self.target_depth
            )
            if (
                d == match_d
                and Int(idx) < len(self.decls)
                and self.decls[Int(idx)].is_valid()
            ):
                return types.intern(
                    TypeKind.param_decl_type(self.decls[Int(idx)])
                )
            return tid
        return None

    def post_pe(
        mut self,
        orig_pid: ParamExprId,
        rebuilt_pid: ParamExprId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> ParamExprId:
        var cur = rebuilt_pid
        if self.unwrap_upcast_downcast:
            while cur.is_valid() and Int(cur.raw) < len(exprs.nodes):
                if case .upcast(inner, _) = exprs.nodes[Int(cur.raw)]:
                    cur = inner
                elif case .downcast(inner, _) = exprs.nodes[Int(cur.raw)]:
                    cur = inner
                else:
                    break
        if cur.is_valid() and Int(cur.raw) < len(exprs.nodes):
            if case .param_index_ref(d, idx, nptid) = exprs.nodes[Int(cur.raw)]:
                var match_d = (
                    self.target_depth
                    + depth if self.track_depth else self.target_depth
                )
                if (
                    d == match_d
                    and Int(idx) < len(self.decls)
                    and self.decls[Int(idx)].is_valid()
                ):
                    return exprs.intern(
                        ParamExprNode.param_decl_ref(
                            self.decls[Int(idx)], nptid
                        )
                    )
        return cur

    def post_origin(
        mut self,
        orig_oid: OriginId,
        rebuilt_oid: OriginId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> OriginId:
        if case .param_index_ref(d, idx, new_m) = origins.get(rebuilt_oid):
            var match_d = (
                self.target_depth
                + depth if self.track_depth else self.target_depth
            )
            if (
                d == match_d
                and Int(idx) < len(self.decls)
                and self.decls[Int(idx)].is_valid()
            ):
                return origins.intern_param_decl_ref(
                    self.decls[Int(idx)], new_m
                )
        return rebuilt_oid


trait TraitSelfMatcher(Deinitable, Movable):
    """Predicate matching trait `Self` param declarations and trait declarations.
    """

    def is_self_param_decl(self, pd: DeclId, is_pe: Bool) -> Bool:
        ...

    def is_matching_trait_decl(self, td: DeclId) -> Bool:
        ...


struct SetTraitSelfMatcher(Movable, TraitSelfMatcher):
    """Pure IR `Set[DeclId]`-backed matcher for `TraitSelfSubstHook`."""

    var self_param_decls: Set[DeclId]
    var trait_decls: Set[DeclId]

    def __init__(
        out self,
        var self_param_decls: Set[DeclId],
        var trait_decls: Set[DeclId],
    ):
        self.self_param_decls = self_param_decls^
        self.trait_decls = trait_decls^

    def is_self_param_decl(self, pd: DeclId, is_pe: Bool) -> Bool:
        _ = is_pe
        return pd in self.self_param_decls

    def is_matching_trait_decl(self, td: DeclId) -> Bool:
        return td in self.trait_decls


struct TraitSelfSubstHook[M: TraitSelfMatcher = SetTraitSelfMatcher](
    IrRewriteHook, Movable
):
    """Unified O(|V|) trait-`Self` substituter across all IR variants."""

    var target_type: TypeId
    var matcher: Self.M
    var self_index_depth: Optional[UInt16]
    var replace_struct_matching_trait: Bool
    var preserve_some_trait_of_trait_type: Bool

    def __init__(
        out self,
        target_type: TypeId,
        var matcher: Self.M,
        self_index_depth: Optional[UInt16] = None,
        replace_struct_matching_trait: Bool = False,
        preserve_some_trait_of_trait_type: Bool = False,
    ):
        self.target_type = target_type
        self.matcher = matcher^
        self.self_index_depth = self_index_depth
        self.replace_struct_matching_trait = replace_struct_matching_trait
        self.preserve_some_trait_of_trait_type = (
            preserve_some_trait_of_trait_type
        )

    def depth_sensitive(self) -> Bool:
        return Bool(self.self_index_depth)

    def pre_pe(
        mut self,
        pid: ParamExprId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[ParamExprId]:
        match exprs.nodes[Int(pid.raw)]:
            case .param_decl_ref(pd, _):
                if self.matcher.is_self_param_decl(pd, True):
                    return exprs.make_type(self.target_type)
            case .param_index_ref(d, idx, _):
                if case .some(sd) = self.self_index_depth:
                    if d == sd + depth and idx == 0:
                        return exprs.make_type(self.target_type)
            case _:
                pass
        return None

    def pre_type(
        mut self,
        tid: TypeId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[TypeId]:
        match types.get(tid).kind:
            case .param_decl_type(pd):
                if self.matcher.is_self_param_decl(pd, False):
                    return self.target_type
                return tid
            case .param_index_type(d, idx):
                if case .some(sd) = self.self_index_depth:
                    if d == sd + depth and idx == 0:
                        return self.target_type
                return tid
            case .trait_type(tref):
                if tref.is_valid() and Int(tref.raw) < Int(traits.count()):
                    if self.matcher.is_matching_trait_decl(
                        traits.get(tref).decl
                    ):
                        return self.target_type
            case .struct_type(sd, _):
                if (
                    self.replace_struct_matching_trait
                    and self.matcher.is_matching_trait_decl(sd)
                ):
                    return self.target_type
            case .some_trait(inner):
                if self.preserve_some_trait_of_trait_type:
                    var ic = types.resolve_canonical(inner)
                    if ic.is_valid() and Int(ic.raw) < Int(types.count()):
                        if case .trait_type(tref) = types.get(ic).kind:
                            if not (
                                tref.is_valid()
                                and Int(tref.raw) < Int(traits.count())
                                and traits.get(tref).is_closure_trait
                            ):
                                return tid
            case _:
                pass
        return None


@fieldwise_init
struct ContainsErrorPredHook(IrPredicateHook, TrivialRegisterPassable):
    """Exhaustive read-only predicate checking for any `error_type` or `error_pval`.
    """

    def check_pe(
        self,
        pid: ParamExprId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        if case .value(.error_pval(_)) = exprs.nodes[Int(pid.raw)]:
            return True
        return None

    def check_type(
        self,
        tid: TypeId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        if case .error_type(_) = types.get(tid).kind:
            return True
        return None


def type_contains_error(
    tid: TypeId,
    types: TypeArena,
    exprs: ParamExprStore,
    origins: OriginArena,
    traits: TraitRefArena,
    constraints: ConstraintArena,
    invalid_is_error: Bool = False,
) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(types.count()):
        return invalid_is_error
    return run_ir_predicate(
        DAG_KIND_TYPE,
        tid.raw,
        types,
        exprs,
        origins,
        traits,
        constraints,
        ContainsErrorPredHook(),
    )


def pe_contains_error(
    pid: ParamExprId,
    types: TypeArena,
    exprs: ParamExprStore,
    origins: OriginArena,
    traits: TraitRefArena,
    constraints: ConstraintArena,
) -> Bool:
    if not pid.is_valid() or Int(pid.raw) >= len(exprs.nodes):
        return False
    return run_ir_predicate(
        DAG_KIND_PE,
        pid.raw,
        types,
        exprs,
        origins,
        traits,
        constraints,
        ContainsErrorPredHook(),
    )


def type_contains_error_cached(
    tid: TypeId,
    types: TypeArena,
    exprs: ParamExprStore,
    origins: OriginArena,
    traits: TraitRefArena,
    constraints: ConstraintArena,
    mut clean_types: Set[TypeId],
    mut clean_pes: Set[ParamExprId],
    invalid_is_error: Bool = False,
) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(types.count()):
        return invalid_is_error
    return run_ir_predicate_cached(
        DAG_KIND_TYPE,
        tid.raw,
        types,
        exprs,
        origins,
        traits,
        constraints,
        ContainsErrorPredHook(),
        clean_types,
        clean_pes,
    )


def pe_contains_error_cached(
    pid: ParamExprId,
    types: TypeArena,
    exprs: ParamExprStore,
    origins: OriginArena,
    traits: TraitRefArena,
    constraints: ConstraintArena,
    mut clean_types: Set[TypeId],
    mut clean_pes: Set[ParamExprId],
) -> Bool:
    if not pid.is_valid() or Int(pid.raw) >= len(exprs.nodes):
        return False
    return run_ir_predicate_cached(
        DAG_KIND_PE,
        pid.raw,
        types,
        exprs,
        origins,
        traits,
        constraints,
        ContainsErrorPredHook(),
        clean_types,
        clean_pes,
    )
