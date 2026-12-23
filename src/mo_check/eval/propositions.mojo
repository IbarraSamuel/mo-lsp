"""Layer 2 proposition folding, conditional conformances, type refinement, and constraint discharge."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.ir.decls import DeclArena, DeclKind, DeclOriginSource
from mo_check.ir.ids import (
    ConformanceId,
    ConstraintId,
    DeclId,
    DiagId,
    FileSpan,
    OriginId,
    ParamExprId,
    SliceSpan,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.traits_ir import (
    ConformanceArena,
    ConformanceCacheKey,
    ConformanceSpec,
    ConstraintArena,
    ConstraintNode,
    TraitRefArena,
)
from mo_check.ir.types import FnParamSpec, PassingKind, TypeArena, TypeKind
from .assumptions import (
    AssumptionGuard,
    ConstraintExpr,
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
    IntCmpOp,
    prove_bool_expr,
    unify_types,
)
from .stage1_fold import (
    ApplyInlinerMemo,
    GeneratorPartialState,
    IndexParameterReplacer,
    ParamBindingMode,
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
    specialize_generator_staged,
)


@fieldwise_init
struct ConstraintCheckOutcome(Copyable, Deinitable):
    """Result of discharging a `where` constraint slice (Rule E4 single-site attribution).
    """

    var verdict: TriBool
    var failed_constraint: ConstraintId
    var deferred_constraints: List[ConstraintId]
    var emitted_diag: DiagId


def _expr_contains_symbolic_apply(
    eid: ParamExprId, expr_store: ParamExprStore
) -> Bool:
    """Returns True if `eid` contains an unresolved `ParamExprNode.apply`."""
    if not eid.is_valid() or Int(eid.raw) >= len(expr_store.nodes):
        return False
    var stack: List[ParamExprId] = [eid]
    var seen = Set[ParamExprId]()
    while len(stack) > 0:
        var cur = stack.pop()
        if (
            not cur.is_valid()
            or Int(cur.raw) >= len(expr_store.nodes)
            or cur in seen
        ):
            continue
        seen.add(cur)
        match expr_store.nodes[Int(cur.raw)]:
            case .apply(_, _, _):
                return True
            case .value(pv):
                if case .symbolic_param_expr(inner) = pv:
                    stack.append(inner)
            case .param_op(_, args_span, _):
                var args = expr_store._snapshot_args(args_span)
                for i in range(len(args)):
                    stack.append(args[i])
            case .param_identical(args_span):
                var args = expr_store._snapshot_args(args_span)
                for i in range(len(args)):
                    stack.append(args[i])
            case .type_conforms_to_trait(tgt, _):
                stack.append(tgt)
            case .param_list_size(lst):
                stack.append(lst)
            case .param_list_get(lst, idx_e, _):
                stack.append(lst)
                stack.append(idx_e)
            case .param_list_tabulate(cnt, mp, _):
                stack.append(cnt)
                stack.append(mp)
            case .param_list_reduce(init_e, lst, red, _):
                stack.append(init_e)
                stack.append(lst)
                stack.append(red)
            case _:
                pass
    return False


def _eval_registered_constraint_expr(
    cid: ConstraintId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    depth: Int = 0,
) -> TriBool:
    if depth > 32 or not cid.is_valid():
        return TriBool.unknown
    if case .some(ce) = ctx.assumptions.constraint_specs.find(cid):
        match ce:
            case .bool_const(b):
                return TriBool.yes if b else TriBool.no
            case .identical(a, b):
                if ctx.assumptions.are_identical_under_assumptions(a, b):
                    return TriBool.yes
                if ctx.assumptions.is_negated_identical(a, b):
                    return TriBool.no
                return TriBool.unknown
            case .trait_conformance(target_e, tref):
                return ctx.assumptions.conforms_under_assumptions(
                    target_e, tref, trait_arena
                )
            case .int_cmp(op, lhs, rhs_c):
                var root = ctx.assumptions.find_eq_root(lhs)
                if case .some(fact) = ctx.assumptions.int_facts.find(root):
                    if op == IntCmpOp.eq:
                        return fact.proves_eq(rhs_c)
                    if op == IntCmpOp.ne:
                        return fact.proves_ne(rhs_c)
                    if op == IntCmpOp.lt:
                        return fact.proves_lt(rhs_c)
                    if op == IntCmpOp.le:
                        return fact.proves_le(rhs_c)
                    if op == IntCmpOp.gt:
                        return fact.proves_gt(rhs_c)
                    return fact.proves_ge(rhs_c)
                return TriBool.unknown
            case .int_mod_eq(expr, d, r):
                var root = ctx.assumptions.find_eq_root(expr)
                if case .some(fact) = ctx.assumptions.int_facts.find(root):
                    return fact.proves_mod_eq(d, r)
                return TriBool.unknown
            case .conj(a, b):
                var va = _eval_registered_constraint_expr(
                    a,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    depth + 1,
                )
                if va == TriBool.no:
                    return TriBool.no
                var vb = _eval_registered_constraint_expr(
                    b,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    depth + 1,
                )
                return va.logical_and(vb)
            case .disj(a, b):
                var va = _eval_registered_constraint_expr(
                    a,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    depth + 1,
                )
                if va == TriBool.yes:
                    return TriBool.yes
                var vb = _eval_registered_constraint_expr(
                    b,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    depth + 1,
                )
                return va.logical_or(vb)
            case .neg(inner):
                return _eval_registered_constraint_expr(
                    inner,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    depth + 1,
                ).logical_not()
    return TriBool.unknown


def _expr_for_type_id(
    tid: TypeId, mut type_arena: TypeArena, mut expr_store: ParamExprStore
) -> ParamExprId:
    var c = type_arena.resolve_canonical(tid)
    var tt = type_arena.type_type()
    if c.is_valid() and Int(c.raw) < Int(type_arena.count()):
        match type_arena.get(c).kind:
            case .param_decl_type(did):
                return expr_store.intern(ParamExprNode.param_decl_ref(did, tt))
            case .param_index_type(d, i):
                return expr_store.intern(
                    ParamExprNode.param_index_ref(d, i, tt)
                )
            case _:
                pass
    return expr_store.make_type(c)


def eval_conformance_condition_expr(
    prop: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
    mut constraint_arena: ConstraintArena,
    decl_arena: DeclArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TriBool:
    var active_queries = Set[Tuple[TypeId, TraitRefId]]()
    return _eval_conformance_condition_expr(
        prop,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        conformance_arena,
        constraint_arena,
        decl_arena,
        inliner,
        diag,
        span,
        active_queries,
    )


def _pe_is_variadic_pack_arg(
    pe: ParamExprId, expr_store: ParamExprStore, type_arena: TypeArena
) -> Bool:
    if not pe.is_valid() or Int(pe.raw) >= len(expr_store.nodes):
        return False
    var cur = pe
    for _ in range(4):
        if not cur.is_valid() or Int(cur.raw) >= len(expr_store.nodes):
            return False
        match expr_store.nodes[Int(cur.raw)]:
            case .upcast(inner, _) | .downcast(inner, _):
                cur = inner
            case _:
                break
    match expr_store.nodes[Int(cur.raw)]:
        case (
            .value(.param_list_val(_, _))
            | .value(.ellipsis_val())
            | .value(.struct_val(_, _))
            | .value(.symbolic_param_expr(_))
            | .unpacked(_)
            | .param_list_concat(_, _)
            | .param_list_tabulate(_, _, _)
            | .param_list_reduce(_, _, _, _)
            | .struct_extract(_, _, _)
            | .struct_extract_named(_, _, _)
            | .apply(_, _, _)
        ):
            return True
        case .param_decl_ref(_, ptid) | .param_index_ref(_, _, ptid):
            if ptid.is_valid() and Int(ptid.raw) < Int(type_arena.count()):
                var pc = type_arena.resolve_canonical(ptid)
                if pc.is_valid() and Int(pc.raw) < Int(type_arena.count()):
                    if case .param_list_type(_) = type_arena.get(pc).kind:
                        return True
            return False
        case _:
            return False


def _is_param_list_infer_companion(
    spec: FnParamSpec,
    decl_arena: DeclArena,
    pdecls_v: Span[DeclId, _],
    slot_idx: Int,
    type_arena: TypeArena,
) -> Bool:
    if spec.passing != PassingKind.infer_only:
        return False
    if spec.type_id.is_valid() and Int(spec.type_id.raw) < Int(
        type_arena.count()
    ):
        var sc = type_arena.resolve_canonical(spec.type_id)
        if sc.is_valid() and Int(sc.raw) < Int(type_arena.count()):
            if case .param_list_type(_) = type_arena.get(sc).kind:
                return True
    if slot_idx < len(pdecls_v):
        var pd = pdecls_v[slot_idx]
        if decl_arena.is_valid_id(pd) and decl_arena.has_signature(pd):
            var pt = type_arena.resolve_canonical(
                decl_arena.get_signature(pd).type_id
            )
            if pt.is_valid() and Int(pt.raw) < Int(type_arena.count()):
                if case .param_list_type(_) = type_arena.get(pt).kind:
                    return True
    return False


def normalize_conformance_param_args(
    target_decl: DeclId,
    mut param_args: List[ParamExprId],
    decl_arena: DeclArena,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
):
    """Aligns `param_args` for trailing-variadic structs (`Tuple`, `Variant`,
    `OneOf`, etc.) so companion `infer_only` `.values` slots hold the variadic
    pack instead of `ellipsis_val()`, and unpacked variadic args are packed into
    `param_list_val` before evaluating conditional conformance `where` clauses.
    """
    if (
        len(param_args) == 0
        or not decl_arena.is_valid_id(target_decl)
        or not decl_arena.has_signature(target_decl)
    ):
        return
    var ps_span = decl_arena.get_param_specs(target_decl)
    if ps_span.is_empty():
        return
    var vgv_v = type_arena.fn_param_slice_view(ps_span)
    var n_specs = len(vgv_v)
    if n_specs == 0:
        return
    var vgv = List[FnParamSpec](capacity=n_specs)
    for i in range(n_specs):
        vgv.append(vgv_v[i])
    var v_idx = -1
    var n_pos_before = 0
    for vpi in range(n_specs):
        var vpk = vgv[vpi].passing
        if (
            vpk == PassingKind.variadic_types
            or vpk == PassingKind.variadic_vals
        ):
            if v_idx >= 0 or vpi != n_specs - 1:
                return
            v_idx = vpi
        elif vpk == PassingKind.infer_only:
            pass
        elif vpk == PassingKind.pos_or_kw or vpk == PassingKind.pos_only:
            n_pos_before += 1
        else:
            return
    if v_idx < 0 or len(param_args) < n_pos_before:
        return
    var pdecls_v = decl_arena.decl_ids_view(
        decl_arena.get_signature(target_decl).param_decls
    )
    var already_packed = False
    for i in range(len(param_args)):
        if _pe_is_variadic_pack_arg(param_args[i], expr_store, type_arena):
            already_packed = True
            break
    if already_packed and len(param_args) == n_specs:
        var v_pe = param_args[v_idx]
        var v_is_ell = not v_pe.is_valid() or Int(v_pe.raw) >= len(
            expr_store.nodes
        )
        if not v_is_ell:
            if case .value(.ellipsis_val()) = expr_store.nodes[Int(v_pe.raw)]:
                v_is_ell = True
        if not v_is_ell:
            for vpi in range(n_specs):
                if not _is_param_list_infer_companion(
                    vgv[vpi], decl_arena, pdecls_v, vpi, type_arena
                ):
                    continue
                var cur_vp = param_args[vpi]
                var needs_fill = not cur_vp.is_valid() or Int(
                    cur_vp.raw
                ) >= len(expr_store.nodes)
                if not needs_fill:
                    if case .value(.ellipsis_val()) = expr_store.nodes[
                        Int(cur_vp.raw)
                    ]:
                        needs_fill = True
                if needs_fill:
                    param_args[vpi] = v_pe
        return
    var pack_pe = ParamExprId.INVALID
    if already_packed and len(param_args) == n_pos_before + 1:
        pack_pe = param_args[n_pos_before]
    elif not already_packed:
        var tail = List[ParamExprId](
            capacity=max(0, len(param_args) - n_pos_before)
        )
        for k in range(n_pos_before, len(param_args)):
            tail.append(param_args[k])
        var elem_tid = (
            type_arena.type_type() if vgv[v_idx].passing
            == PassingKind.variadic_types else vgv[v_idx].type_id
        )
        pack_pe = expr_store.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    elem_tid, expr_store.push_args(ImmSpan(tail))
                )
            )
        )
    if not pack_pe.is_valid():
        return
    var ell_pe = expr_store.intern(ParamExprNode.value(PValue.ellipsis_val()))
    var rebuilt = List[ParamExprId](capacity=n_specs)
    var pos_cur = 0
    for vpi in range(n_specs):
        var vpk = vgv[vpi].passing
        if vpk == PassingKind.infer_only:
            if _is_param_list_infer_companion(
                vgv[vpi], decl_arena, pdecls_v, vpi, type_arena
            ):
                rebuilt.append(pack_pe)
            else:
                rebuilt.append(ell_pe)
        elif vpi == v_idx:
            rebuilt.append(pack_pe)
        else:
            rebuilt.append(param_args[pos_cur])
            pos_cur += 1
    param_args = rebuilt^


def _trait_ref_implies(
    src_tref: TraitRefId, dst_tref: TraitRefId, trait_arena: TraitRefArena
) -> Bool:
    if not src_tref.is_valid() or not dst_tref.is_valid():
        return False
    if src_tref == dst_tref:
        return True
    var anc = trait_arena.snapshot_canonical_ancestors(src_tref)
    return dst_tref in anc


def _check_param_list_type_elem_bound(
    tid: TypeId,
    tr_id: TraitRefId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
    mut constraint_arena: ConstraintArena,
    decl_arena: DeclArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    mut active_queries: Set[Tuple[TypeId, TraitRefId]],
) -> TriBool:
    if not tid.is_valid():
        return TriBool.unknown
    var ct = type_arena.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(type_arena.count()):
        return TriBool.unknown
    if case .meta_type(mt_in) = type_arena.get(ct).kind:
        ct = type_arena.resolve_canonical(mt_in)
    if not ct.is_valid() or Int(ct.raw) >= Int(type_arena.count()):
        return TriBool.unknown
    if case .param_list_type(elem_t) = type_arena.get(ct).kind:
        var ev = _check_single_trait_conformance(
            elem_t,
            tr_id,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            conformance_arena,
            constraint_arena,
            decl_arena,
            inliner,
            diag,
            span,
            active_queries,
        )
        if ev == TriBool.yes:
            return TriBool.yes
    return TriBool.unknown


def _check_param_list_wrapper_struct_conforms(
    st_tid: TypeId,
    tr_id: TraitRefId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
    mut constraint_arena: ConstraintArena,
    decl_arena: DeclArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    mut active_queries: Set[Tuple[TypeId, TraitRefId]],
    depth: Int,
) -> TriBool:
    """Checks element conformance on a `TypeList[Trait, values]`-shaped struct
    (structurally identified by having a `param_list_type` parameter decl).
    Checks `values` first (preserving `no` for non-conforming concrete elements)
    and falls back to `Trait` implication (`yes` only)."""
    if depth > 16 or not st_tid.is_valid():
        return TriBool.unknown
    var ct = type_arena.resolve_canonical(st_tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(type_arena.count()):
        return TriBool.unknown
    if case .struct_type(sd, pspan) = type_arena.get(ct).kind:
        if (
            not decl_arena.is_valid_id(sd)
            or not decl_arena.has_signature(sd)
            or pspan.is_empty()
        ):
            return TriBool.unknown
        var pdecls_v = decl_arena.decl_ids_view(
            decl_arena.get_signature(sd).param_decls
        )
        var pv = type_arena.param_slice_view(pspan)
        var values_idx = -1
        var values_elem_tid = TypeId.INVALID
        for pi in range(min(len(pdecls_v), len(pv))):
            var pd = pdecls_v[pi]
            if decl_arena.is_valid_id(pd) and decl_arena.has_signature(pd):
                var pt = type_arena.resolve_canonical(
                    decl_arena.get_signature(pd).type_id
                )
                if pt.is_valid() and Int(pt.raw) < Int(type_arena.count()):
                    if case .param_list_type(elt_t) = type_arena.get(pt).kind:
                        values_idx = pi
                        values_elem_tid = elt_t
                        break
        if values_idx < 0:
            return TriBool.unknown
        var vals_pe = pv[values_idx]
        var trait_pe = ParamExprId.INVALID
        if values_idx == 1 and len(pv) == 2 and len(pdecls_v) >= 2:
            var binds_p0 = False
            if values_elem_tid.is_valid() and Int(values_elem_tid.raw) < Int(
                type_arena.count()
            ):
                var ec = type_arena.resolve_canonical(values_elem_tid)
                if ec.is_valid() and Int(ec.raw) < Int(type_arena.count()):
                    match type_arena.get(ec).kind:
                        case .param_decl_type(epd):
                            if epd == pdecls_v[0]:
                                binds_p0 = True
                        case .param_index_type(ed, eidx):
                            if ed == 0 and eidx == 0:
                                binds_p0 = True
                        case _:
                            pass
            if (
                binds_p0
                and pv[0].is_valid()
                and Int(pv[0].raw) < len(expr_store.nodes)
            ):
                var p0_tv = TypeId.INVALID
                match expr_store.nodes[Int(pv[0].raw)]:
                    case .value(.type_val(tv)) | .value(
                        .singleton_val(tv)
                    ) | .type_param(tv, _):
                        p0_tv = tv
                    case _:
                        pass
                if p0_tv.is_valid() and Int(p0_tv.raw) < Int(
                    type_arena.count()
                ):
                    var p0c = type_arena.resolve_canonical(p0_tv)
                    if p0c.is_valid() and Int(p0c.raw) < Int(
                        type_arena.count()
                    ):
                        match type_arena.get(p0c).kind:
                            case (
                                .trait_type(_)
                                | .trait_intersection(_)
                                | .some_trait(_)
                            ):
                                trait_pe = pv[0]
                            case _:
                                pass
        var vv = _check_param_expr_conforms_to_trait(
            vals_pe,
            tr_id,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            conformance_arena,
            constraint_arena,
            decl_arena,
            inliner,
            diag,
            span,
            active_queries,
            depth + 1,
        )
        if vv != TriBool.unknown:
            return vv
        if trait_pe.is_valid():
            var tv = _check_param_expr_conforms_to_trait(
                trait_pe,
                tr_id,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                conformance_arena,
                constraint_arena,
                decl_arena,
                inliner,
                diag,
                span,
                active_queries,
                depth + 1,
            )
            if tv == TriBool.yes:
                return TriBool.yes
    return TriBool.unknown


def _check_param_expr_conforms_to_trait(
    te_id: ParamExprId,
    tr_id: TraitRefId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
    mut constraint_arena: ConstraintArena,
    decl_arena: DeclArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    mut active_queries: Set[Tuple[TypeId, TraitRefId]],
    depth: Int = 0,
    use_conformance_arena: Bool = True,
) -> TriBool:
    """Evaluates whether `te_id` (a single type or variadic type pack expression)
    conforms to `tr_id`, algebraically handling `param_list_val`,
    `param_list_concat`, `unpacked`, `upcast`/`downcast`, `TypeList` wrappers,
    `struct_extract*`, `param_list_get`, and `param_decl_ref` bounds."""
    if (
        depth > 16
        or not te_id.is_valid()
        or Int(te_id.raw) >= len(expr_store.nodes)
    ):
        return TriBool.unknown
    var av = ctx.assumptions.conforms_under_assumptions(
        te_id, tr_id, trait_arena
    )
    if av != TriBool.unknown:
        return av
    var sub_tid = TypeId.INVALID
    match expr_store.nodes[Int(te_id.raw)]:
        case .value(pv):
            if case .type_val(tv) = pv:
                sub_tid = tv
            elif case .singleton_val(tv) = pv:
                sub_tid = tv
            elif case .symbolic_param_expr(inner_pe) = pv:
                var inner_pe_c = inner_pe
                return _check_param_expr_conforms_to_trait(
                    inner_pe_c,
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                    depth + 1,
                    use_conformance_arena,
                )
            elif case .param_list_val(_, esp) = pv:
                var pl_elems = expr_store._snapshot_args(esp)
                var pl_acc = TriBool.yes
                for pei in range(len(pl_elems)):
                    var ev_elem = _check_param_expr_conforms_to_trait(
                        pl_elems[pei],
                        tr_id,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        conformance_arena,
                        constraint_arena,
                        decl_arena,
                        inliner,
                        diag,
                        span,
                        active_queries,
                        depth + 1,
                        use_conformance_arena,
                    )
                    pl_acc = pl_acc.logical_and(ev_elem)
                    if pl_acc == TriBool.no:
                        return TriBool.no
                return pl_acc
            elif case .struct_val(st_tid, _) = pv:
                var st_tid_c = st_tid
                var wv = _check_param_list_wrapper_struct_conforms(
                    st_tid_c,
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                    depth + 1,
                )
                if wv != TriBool.unknown:
                    return wv
                sub_tid = st_tid_c
        case .type_param(tv, _):
            sub_tid = tv
        case .unpacked(inner_pe):
            var inner_c = inner_pe
            return _check_param_expr_conforms_to_trait(
                inner_c,
                tr_id,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                conformance_arena,
                constraint_arena,
                decl_arena,
                inliner,
                diag,
                span,
                active_queries,
                depth + 1,
                use_conformance_arena,
            )
        case .upcast(inner_pe, t_ref) | .downcast(inner_pe, t_ref):
            var inner_c = inner_pe
            var t_ref_c = t_ref
            var iv = _check_param_expr_conforms_to_trait(
                inner_c,
                tr_id,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                conformance_arena,
                constraint_arena,
                decl_arena,
                inliner,
                diag,
                span,
                active_queries,
                depth + 1,
                use_conformance_arena,
            )
            if iv != TriBool.unknown:
                return iv
            if _trait_ref_implies(t_ref_c, tr_id, trait_arena):
                return TriBool.yes
            return TriBool.unknown
        case .param_list_concat(args_span, res_tid):
            var res_tid_c = res_tid
            var cargs = expr_store._snapshot_args(args_span)
            var c_acc = TriBool.yes
            for ci in range(len(cargs)):
                var ev_c = _check_param_expr_conforms_to_trait(
                    cargs[ci],
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                    depth + 1,
                    use_conformance_arena,
                )
                c_acc = c_acc.logical_and(ev_c)
                if c_acc == TriBool.no:
                    return TriBool.no
            if c_acc != TriBool.unknown:
                return c_acc
            if use_conformance_arena:
                return _check_param_list_type_elem_bound(
                    res_tid_c,
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                )
            return TriBool.unknown
        case (
            .struct_extract(base_e, _, res_tid)
            | .struct_extract_named(base_e, _, res_tid)
        ):
            var base_c = base_e
            var res_tid_c = res_tid
            var is_pl_extract = False
            if res_tid_c.is_valid() and Int(res_tid_c.raw) < Int(
                type_arena.count()
            ):
                var rc_se = type_arena.resolve_canonical(res_tid_c)
                if rc_se.is_valid() and Int(rc_se.raw) < Int(
                    type_arena.count()
                ):
                    match type_arena.get(rc_se).kind:
                        case .param_list_type(_):
                            is_pl_extract = True
                        case .type_type():
                            is_pl_extract = _pe_is_variadic_pack_arg(
                                base_c, expr_store, type_arena
                            )
                        case _:
                            pass
            else:
                is_pl_extract = _pe_is_variadic_pack_arg(
                    base_c, expr_store, type_arena
                )
            if is_pl_extract:
                var bv = _check_param_expr_conforms_to_trait(
                    base_c,
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                    depth + 1,
                    use_conformance_arena,
                )
                if bv != TriBool.unknown:
                    return bv
            if use_conformance_arena:
                return _check_param_list_type_elem_bound(
                    res_tid_c,
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                )
            return TriBool.unknown
        case .apply(_, _, res_tid) | .param_list_tabulate(_, _, res_tid):
            var res_tid_c = res_tid
            if use_conformance_arena:
                var wv = _check_param_list_wrapper_struct_conforms(
                    res_tid_c,
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                    depth + 1,
                )
                if wv != TriBool.unknown:
                    return wv
                return _check_param_list_type_elem_bound(
                    res_tid_c,
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                )
            return TriBool.unknown
        case .param_list_get(list_e, _, res_tid):
            var list_c = list_e
            var res_tid_c = res_tid
            var lv = _check_param_expr_conforms_to_trait(
                list_c,
                tr_id,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                conformance_arena,
                constraint_arena,
                decl_arena,
                inliner,
                diag,
                span,
                active_queries,
                depth + 1,
                use_conformance_arena,
            )
            if lv == TriBool.yes:
                return TriBool.yes
            if use_conformance_arena and res_tid_c.is_valid():
                var rv = _check_single_trait_conformance(
                    res_tid_c,
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                )
                if rv == TriBool.yes:
                    return TriBool.yes
            return TriBool.unknown
        case .param_decl_ref(pd, ptid):
            var pd_c = pd
            var ptid_c = ptid
            if case .some(bv) = ctx.lookup_decl(pd_c):
                var bv_pe = expr_store.intern(ParamExprNode.value(bv))
                if bv_pe != te_id:
                    var bv_res = _check_param_expr_conforms_to_trait(
                        bv_pe,
                        tr_id,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        conformance_arena,
                        constraint_arena,
                        decl_arena,
                        inliner,
                        diag,
                        span,
                        active_queries,
                        depth + 1,
                        use_conformance_arena,
                    )
                    if bv_res != TriBool.unknown:
                        return bv_res
            var pd_tid = type_arena.intern(TypeKind.param_decl_type(pd_c))
            if use_conformance_arena:
                var pd_v = _check_single_trait_conformance(
                    pd_tid,
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                )
                if pd_v != TriBool.unknown:
                    return pd_v
                var wv = _check_param_list_wrapper_struct_conforms(
                    ptid_c,
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                    depth + 1,
                )
                if wv != TriBool.unknown:
                    return wv
                var eb = _check_param_list_type_elem_bound(
                    ptid_c,
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                )
                if eb != TriBool.unknown:
                    return eb
                if decl_arena.is_valid_id(pd_c) and decl_arena.has_signature(
                    pd_c
                ):
                    var sig_t = decl_arena.get_signature(pd_c).type_id
                    if sig_t != ptid_c:
                        var sw = _check_param_list_wrapper_struct_conforms(
                            sig_t,
                            tr_id,
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            trait_arena,
                            conformance_arena,
                            constraint_arena,
                            decl_arena,
                            inliner,
                            diag,
                            span,
                            active_queries,
                            depth + 1,
                        )
                        if sw != TriBool.unknown:
                            return sw
            return TriBool.unknown
        case .param_index_ref(d, i, ptid):
            var ptid_c = ptid
            sub_tid = type_arena.intern(TypeKind.param_index_type(d, i))
            if use_conformance_arena:
                var iv = _check_single_trait_conformance(
                    sub_tid,
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                )
                if iv != TriBool.unknown:
                    return iv
                var wv = _check_param_list_wrapper_struct_conforms(
                    ptid_c,
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                    depth + 1,
                )
                if wv != TriBool.unknown:
                    return wv
                return _check_param_list_type_elem_bound(
                    ptid_c,
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                )
            return TriBool.unknown
        case _:
            return TriBool.unknown
    if not sub_tid.is_valid():
        return TriBool.unknown
    var c_sub = type_arena.resolve_canonical(sub_tid)
    if case .tuple_type(tspan) = type_arena.get(c_sub).kind:
        var tv = type_arena.type_slice_view(tspan)
        var tlist = List[TypeId](capacity=len(tv))
        for ti in range(len(tv)):
            tlist.append(tv[ti])
        var acc = TriBool.yes
        for ti in range(len(tlist)):
            var te = _expr_for_type_id(tlist[ti], type_arena, expr_store)
            var sv = ctx.assumptions.conforms_under_assumptions(
                te, tr_id, trait_arena
            )
            if sv == TriBool.unknown and use_conformance_arena:
                sv = _check_single_trait_conformance(
                    tlist[ti],
                    tr_id,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                )
            acc = acc.logical_and(sv)
            if acc == TriBool.no:
                return TriBool.no
        return acc
    if not use_conformance_arena:
        return TriBool.unknown
    var qkey = (c_sub, tr_id)
    if qkey in active_queries:
        return TriBool.unknown
    return _check_single_trait_conformance(
        c_sub,
        tr_id,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        conformance_arena,
        constraint_arena,
        decl_arena,
        inliner,
        diag,
        span,
        active_queries,
    )


def _eval_conformance_condition_expr(
    prop: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
    mut constraint_arena: ConstraintArena,
    decl_arena: DeclArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    mut active_queries: Set[Tuple[TypeId, TraitRefId]],
    depth: Int = 0,
) -> TriBool:
    if (
        depth > 32
        or not prop.is_valid()
        or Int(prop.raw) >= len(expr_store.nodes)
    ):
        return TriBool.unknown
    var res = _fold_proposition_impl(
        prop,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        conformance_arena,
        constraint_arena,
        decl_arena,
        inliner,
        diag,
        span,
        active_queries,
        use_conformance_arena=True,
    )
    if res[1].kind == EvalOutcomeKind.error_poisoned:
        return TriBool.no if res[0] == TriBool.no else TriBool.unknown
    if res[0] != TriBool.unknown:
        return res[0]
    var se = prop
    if case .symbolic_param_expr(inner_se) = res[1].value:
        se = inner_se
    if not se.is_valid() or Int(se.raw) >= len(expr_store.nodes):
        return TriBool.unknown
    match expr_store.nodes[Int(se.raw)]:
        case .type_conforms_to_trait(target_e, sub_tref):
            var te_id = target_e
            var tr_id = sub_tref
            return _check_param_expr_conforms_to_trait(
                te_id,
                tr_id,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                conformance_arena,
                constraint_arena,
                decl_arena,
                inliner,
                diag,
                span,
                active_queries,
                depth + 1,
                use_conformance_arena=True,
            )
        case .param_op(op, args_span, _):
            var args = expr_store._snapshot_args(args_span)
            if op == ParamOpCode.logical_not and len(args) == 1:
                return _eval_conformance_condition_expr(
                    args[0],
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                    depth + 1,
                ).logical_not()
            if op == ParamOpCode.logical_and and len(args) >= 2:
                var acc = TriBool.yes
                var pushed_scope = False
                var scope_guard = AssumptionGuard(0)
                for ai in range(len(args)):
                    var av = _eval_conformance_condition_expr(
                        args[ai],
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        conformance_arena,
                        constraint_arena,
                        decl_arena,
                        inliner,
                        diag,
                        span,
                        active_queries,
                        depth + 1,
                    )
                    acc = acc.logical_and(av)
                    if acc == TriBool.no:
                        break
                    if ai + 1 < len(args):
                        var skip_push_conf = False
                        if (
                            av == TriBool.yes
                            and args[ai].is_valid()
                            and Int(args[ai].raw) < len(expr_store.nodes)
                        ):
                            if case .type_conforms_to_trait(_, _) = (
                                expr_store.nodes[Int(args[ai].raw)]
                            ):
                                skip_push_conf = True
                        if not skip_push_conf:
                            if not pushed_scope:
                                scope_guard = ctx.push_assumption_scope()
                                pushed_scope = True
                            ctx.assumptions.push_cond_assumptions(
                                args[ai], expr_store, trait_arena, invert=False
                            )
                if pushed_scope:
                    ctx.pop_assumption_scope(scope_guard)
                return acc
            if op == ParamOpCode.logical_or and len(args) >= 2:
                var acc = TriBool.no
                var scope_guard = ctx.push_assumption_scope()
                for ai in range(len(args)):
                    var av = _eval_conformance_condition_expr(
                        args[ai],
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        conformance_arena,
                        constraint_arena,
                        decl_arena,
                        inliner,
                        diag,
                        span,
                        active_queries,
                        depth + 1,
                    )
                    acc = acc.logical_or(av)
                    if acc == TriBool.yes:
                        break
                    if ai + 1 < len(args):
                        ctx.assumptions.push_cond_assumptions(
                            args[ai], expr_store, trait_arena, invert=True
                        )
                ctx.pop_assumption_scope(scope_guard)
                return acc
        case _:
            pass
    return TriBool.unknown


def _unwrap_assump_pe(
    expr_store: ParamExprStore, pe: ParamExprId
) -> ParamExprId:
    var cur = pe
    var step = 0
    while step < 8 and cur.is_valid() and Int(cur.raw) < len(expr_store.nodes):
        var nxt = ParamExprId.INVALID
        match expr_store.nodes[Int(cur.raw)]:
            case (
                .upcast(inner, _)
                | .downcast(inner, _)
                | .unpacked(inner)
                | .value(.symbolic_param_expr(inner))
            ):
                nxt = inner
            case .value(.param_list_val(_, pl_span)):
                var pl_v = expr_store.args_view(pl_span)
                if len(pl_v) == 1:
                    nxt = pl_v[0]
            case _:
                pass
        if not nxt.is_valid() or nxt == cur:
            break
        cur = nxt
        step += 1
    return cur


def _struct_param_pe_equiv_under_assumptions(
    pa: ParamExprId,
    pb: ParamExprId,
    ctx: EvalContext,
    expr_store: ParamExprStore,
    type_arena: TypeArena,
    decl_arena: DeclArena,
) -> Bool:
    if pa == pb:
        return True
    var ua = _unwrap_assump_pe(expr_store, pa)
    var ub = _unwrap_assump_pe(expr_store, pb)
    if ua == ub:
        return True
    if not ua.is_valid() or not ub.is_valid():
        return False
    if Int(ua.raw) >= len(expr_store.nodes) or Int(ub.raw) >= len(
        expr_store.nodes
    ):
        return False
    if ctx.assumptions.find_eq_root(ua) == ctx.assumptions.find_eq_root(ub):
        return True
    var da = DeclId.INVALID
    var db = DeclId.INVALID
    var ma_sym = UInt32(0)
    var mb_sym = UInt32(0)
    var base_a = ParamExprId.INVALID
    var base_b = ParamExprId.INVALID
    match expr_store.nodes[Int(ua.raw)]:
        case .param_decl_ref(d_a, _):
            da = d_a
        case .value(.type_val(ta_v)) | .type_param(ta_v, _):
            var cta = type_arena.resolve_canonical(ta_v)
            if cta.is_valid() and Int(cta.raw) < Int(type_arena.count()):
                if case .param_decl_type(d_a2) = type_arena.get(cta).kind:
                    da = d_a2
        case .struct_extract_named(ba_s, s_a, _):
            base_a = ba_s
            ma_sym = s_a
        case _:
            pass
    match expr_store.nodes[Int(ub.raw)]:
        case .param_decl_ref(d_b, _):
            db = d_b
        case .value(.type_val(tb_v)) | .type_param(tb_v, _):
            var ctb = type_arena.resolve_canonical(tb_v)
            if ctb.is_valid() and Int(ctb.raw) < Int(type_arena.count()):
                if case .param_decl_type(d_b2) = type_arena.get(ctb).kind:
                    db = d_b2
        case .struct_extract_named(bb_s, s_b, _):
            base_b = bb_s
            mb_sym = s_b
        case _:
            pass
    if da.is_valid() and db.is_valid() and da == db:
        return True
    if (
        da.is_valid()
        and mb_sym != 0
        and decl_arena.is_valid_id(da)
        and decl_arena.get_entry(da).name_sym == mb_sym
    ):
        var par_a = decl_arena.get_entry(da).parent_decl
        var owner_ok_b = True
        if (
            par_a.is_valid()
            and base_b.is_valid()
            and Int(base_b.raw) < len(expr_store.nodes)
        ):
            match expr_store.nodes[Int(base_b.raw)]:
                case .value(.type_val(bt_b)) | .type_param(bt_b, _):
                    var cbt_b = type_arena.resolve_canonical(bt_b)
                    if cbt_b.is_valid() and Int(cbt_b.raw) < Int(
                        type_arena.count()
                    ):
                        if case .struct_type(sd_b, _) = type_arena.get(
                            cbt_b
                        ).kind:
                            owner_ok_b = sd_b == par_a
                case .param_decl_ref(pd_b, _):
                    owner_ok_b = pd_b == par_a
                case _:
                    pass
        if owner_ok_b:
            return True
    if (
        db.is_valid()
        and ma_sym != 0
        and decl_arena.is_valid_id(db)
        and decl_arena.get_entry(db).name_sym == ma_sym
    ):
        var par_b = decl_arena.get_entry(db).parent_decl
        var owner_ok_a = True
        if (
            par_b.is_valid()
            and base_a.is_valid()
            and Int(base_a.raw) < len(expr_store.nodes)
        ):
            match expr_store.nodes[Int(base_a.raw)]:
                case .value(.type_val(bt_a)) | .type_param(bt_a, _):
                    var cbt_a = type_arena.resolve_canonical(bt_a)
                    if cbt_a.is_valid() and Int(cbt_a.raw) < Int(
                        type_arena.count()
                    ):
                        if case .struct_type(sd_a, _) = type_arena.get(
                            cbt_a
                        ).kind:
                            owner_ok_a = sd_a == par_b
                case .param_decl_ref(pd_a, _):
                    owner_ok_a = pd_a == par_b
                case _:
                    pass
        if owner_ok_a:
            return True
    return False


def _check_struct_conforms_via_assumptions(
    c_tid: TypeId,
    trait_ref: TraitRefId,
    ctx: EvalContext,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    trait_arena: TraitRefArena,
    decl_arena: DeclArena,
) -> TriBool:
    """Matches assumed `conforms_to(Struct[*Ts], Trait)` against structurally
    identical `Struct[*Self.Ts]` when param decl refs carry differing metadata
    types or leading ellipsis slots (e.g. `Tuple[*Self.Ts]` vs `Tuple[*Ts]`)."""
    if not ctx.assumptions.has_assumptions():
        return TriBool.unknown
    if not c_tid.is_valid() or Int(c_tid.raw) >= Int(type_arena.count()):
        return TriBool.unknown
    var q_sd: DeclId
    var q_pspan: SliceSpan
    if case .struct_type(sd_c, ps_c) = type_arena.get(c_tid).kind:
        q_sd = sd_c
        q_pspan = ps_c
    else:
        return TriBool.unknown
    var q_pv_raw = type_arena.param_slice_view(q_pspan)
    var q_pes = List[ParamExprId](capacity=len(q_pv_raw))
    for qi in range(len(q_pv_raw)):
        var qpe = q_pv_raw[qi]
        var q_is_el = False
        if qpe.is_valid() and Int(qpe.raw) < len(expr_store.nodes):
            if case .value(.ellipsis_val()) = expr_store.nodes[Int(qpe.raw)]:
                q_is_el = True
        if not q_is_el:
            q_pes.append(qpe)
    for entry in ctx.assumptions.trait_bounds.items():
        var k_pe = entry.key
        if not k_pe.is_valid() or Int(k_pe.raw) >= len(expr_store.nodes):
            continue
        var k_tid = TypeId.INVALID
        match expr_store.nodes[Int(k_pe.raw)]:
            case .value(.type_val(kt)) | .type_param(kt, _):
                k_tid = type_arena.resolve_canonical(kt)
            case _:
                pass
        if not k_tid.is_valid() or Int(k_tid.raw) >= Int(type_arena.count()):
            continue
        if case .struct_type(k_sd, k_pspan) = type_arena.get(k_tid).kind:
            var sd_eq = k_sd == q_sd
            if (
                not sd_eq
                and decl_arena.is_valid_id(k_sd)
                and decl_arena.is_valid_id(q_sd)
            ):
                var ke = decl_arena.get_entry(k_sd).copy()
                var qe = decl_arena.get_entry(q_sd).copy()
                if (
                    ke.kind == DeclKind.import_decl
                    or qe.kind == DeclKind.import_decl
                ) and ke.name_sym == qe.name_sym:
                    sd_eq = True
            if not sd_eq:
                continue
            var k_pv_raw = type_arena.param_slice_view(k_pspan)
            var k_pes = List[ParamExprId](capacity=len(k_pv_raw))
            for ki in range(len(k_pv_raw)):
                var kpe = k_pv_raw[ki]
                var k_is_el = False
                if kpe.is_valid() and Int(kpe.raw) < len(expr_store.nodes):
                    if case .value(.ellipsis_val()) = expr_store.nodes[
                        Int(kpe.raw)
                    ]:
                        k_is_el = True
                if not k_is_el:
                    k_pes.append(kpe)
            if len(k_pes) != len(q_pes):
                continue
            var all_eq = True
            for pi in range(len(q_pes)):
                if not _struct_param_pe_equiv_under_assumptions(
                    q_pes[pi],
                    k_pes[pi],
                    ctx,
                    expr_store,
                    type_arena,
                    decl_arena,
                ):
                    all_eq = False
                    break
            if all_eq:
                var eff_k = ctx.assumptions.effective_trait_bounds(
                    k_pe, trait_arena
                )
                if trait_ref in eff_k:
                    return TriBool.yes
                if trait_ref.is_valid() and Int(trait_ref.raw) < Int(
                    trait_arena.count()
                ):
                    var tgt_td = trait_arena.get(trait_ref).decl
                    var tgt_nsym = decl_arena.get_entry(
                        tgt_td
                    ).name_sym if decl_arena.is_valid_id(tgt_td) else UInt32(0)
                    for eff_tr in eff_k:
                        if eff_tr.is_valid() and Int(eff_tr.raw) < Int(
                            trait_arena.count()
                        ):
                            var ek_td = trait_arena.get(eff_tr).decl
                            if ek_td == tgt_td:
                                return TriBool.yes
                            if (
                                tgt_nsym != 0
                                and decl_arena.is_valid_id(ek_td)
                                and decl_arena.is_valid_id(tgt_td)
                                and decl_arena.get_entry(ek_td).name_sym
                                == tgt_nsym
                                and (
                                    decl_arena.get_entry(ek_td).kind
                                    == DeclKind.import_decl
                                    or decl_arena.get_entry(tgt_td).kind
                                    == DeclKind.import_decl
                                )
                            ):
                                return TriBool.yes
    return TriBool.unknown


def _check_single_trait_conformance(
    target_tid: TypeId,
    trait_ref: TraitRefId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
    mut constraint_arena: ConstraintArena,
    decl_arena: DeclArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    mut active_queries: Set[Tuple[TypeId, TraitRefId]],
) -> TriBool:
    var c_tid = type_arena.resolve_canonical(target_tid)
    if not c_tid.is_valid() or Int(c_tid.raw) >= Int(type_arena.count()):
        return TriBool.unknown
    if type_arena.is_error_type(c_tid):
        return TriBool.unknown
    if len(active_queries) >= 32:
        return TriBool.unknown
    var outer_qkey = (c_tid, trait_ref)
    if outer_qkey in active_queries:
        return TriBool.unknown

    # MOCO-4308: check WhereAssumptionSet effective_trait_bounds across eq_parent + transitive ancestors
    var t_expr = _expr_for_type_id(c_tid, type_arena, expr_store)
    var t_val_expr = expr_store.make_type(c_tid)
    var a_verdict = ctx.assumptions.conforms_under_assumptions(
        t_expr, trait_ref, trait_arena
    )
    if a_verdict != TriBool.unknown:
        return a_verdict
    if t_val_expr != t_expr:
        var v2 = ctx.assumptions.conforms_under_assumptions(
            t_val_expr, trait_ref, trait_arena
        )
        if v2 != TriBool.unknown:
            return v2
    if ctx.assumptions.has_assumptions():
        var v_st = _check_struct_conforms_via_assumptions(
            c_tid,
            trait_ref,
            ctx,
            type_arena,
            expr_store,
            trait_arena,
            decl_arena,
        )
        if v_st != TriBool.unknown:
            return v_st
    if case .param_decl_type(pd_a) = type_arena.get(c_tid).kind:
        if decl_arena.is_valid_id(pd_a) and decl_arena.has_signature(pd_a):
            var pd_sig_t = decl_arena.get_signature(pd_a).type_id
            if pd_sig_t.is_valid():
                var t_sig_e = expr_store.intern(
                    ParamExprNode.param_decl_ref(pd_a, pd_sig_t)
                )
                var v3 = ctx.assumptions.conforms_under_assumptions(
                    t_sig_e, trait_ref, trait_arena
                )
                if v3 != TriBool.unknown:
                    return v3
                var t_tp_e = expr_store.intern(
                    ParamExprNode.type_param(c_tid, pd_sig_t)
                )
                var v4 = ctx.assumptions.conforms_under_assumptions(
                    t_tp_e, trait_ref, trait_arena
                )
                if v4 != TriBool.unknown:
                    return v4
        var t_tp_tt = expr_store.intern(
            ParamExprNode.type_param(c_tid, type_arena.type_type())
        )
        var v5 = ctx.assumptions.conforms_under_assumptions(
            t_tp_tt, trait_ref, trait_arena
        )
        if v5 != TriBool.unknown:
            return v5

    # Check if eq_parent refines target_tid to another concrete/symbolic type (MOCO-4355)
    var root = ctx.assumptions.find_eq_root(t_expr)
    if root.is_valid() and Int(root.raw) < len(expr_store.nodes):
        if case .value(rpv) = expr_store.nodes[Int(root.raw)]:
            if case .type_val(rtid) = rpv:
                var cr = type_arena.resolve_canonical(rtid)
                if cr != c_tid:
                    active_queries.add(outer_qkey)
                    var eq_v = _check_single_trait_conformance(
                        cr,
                        trait_ref,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        conformance_arena,
                        constraint_arena,
                        decl_arena,
                        inliner,
                        diag,
                        span,
                        active_queries,
                    )
                    active_queries.discard(outer_qkey)
                    return eq_v

    var tkind = type_arena.get(c_tid).kind
    if case .trait_type(self_tref) = tkind:
        if self_tref == trait_ref:
            return TriBool.yes
        var anc = trait_arena.snapshot_canonical_ancestors(self_tref)
        if trait_ref in anc:
            return TriBool.yes
        if (
            self_tref.is_valid()
            and Int(self_tref.raw) < Int(trait_arena.count())
            and trait_ref.is_valid()
            and Int(trait_ref.raw) < Int(trait_arena.count())
        ):
            ref stn = trait_arena.get(self_tref)
            ref qtn = trait_arena.get(trait_ref)
            if (
                stn.decl.is_valid()
                and stn.decl == qtn.decl
                and stn.params.is_empty()
                and qtn.params.is_empty()
            ):
                return TriBool.yes
            if (
                decl_arena.is_valid_id(stn.decl)
                and decl_arena.get_entry(stn.decl).kind == DeclKind.import_decl
            ) or (
                decl_arena.is_valid_id(qtn.decl)
                and decl_arena.get_entry(qtn.decl).kind == DeclKind.import_decl
            ):
                return TriBool.unknown
        return TriBool.no
    if case .trait_intersection(tspan) = tkind:
        var tv = type_arena.trait_ref_slice_view(tspan)
        var saw_imp_tr = False
        var qtn_decl = trait_arena.get(trait_ref).decl if (
            trait_ref.is_valid()
            and Int(trait_ref.raw) < Int(trait_arena.count())
        ) else DeclId.INVALID
        var qtn_empty = trait_arena.get(trait_ref).params.is_empty() if (
            trait_ref.is_valid()
            and Int(trait_ref.raw) < Int(trait_arena.count())
        ) else True
        if (
            decl_arena.is_valid_id(qtn_decl)
            and decl_arena.get_entry(qtn_decl).kind == DeclKind.import_decl
        ):
            saw_imp_tr = True
        for ti in range(len(tv)):
            if tv[ti] == trait_ref:
                return TriBool.yes
            var anc = trait_arena.snapshot_canonical_ancestors(tv[ti])
            if trait_ref in anc:
                return TriBool.yes
            if tv[ti].is_valid() and Int(tv[ti].raw) < Int(trait_arena.count()):
                ref ctn = trait_arena.get(tv[ti])
                if (
                    ctn.decl.is_valid()
                    and ctn.decl == qtn_decl
                    and ctn.params.is_empty()
                    and qtn_empty
                ):
                    return TriBool.yes
                if (
                    decl_arena.is_valid_id(ctn.decl)
                    and decl_arena.get_entry(ctn.decl).kind
                    == DeclKind.import_decl
                ):
                    saw_imp_tr = True
        if saw_imp_tr:
            return TriBool.unknown
        return TriBool.no
    if case .some_trait(inner_tid) = tkind:
        if ctx.assumptions.has_assumptions():
            var st_pe = expr_store.make_type(c_tid)
            var st_av = ctx.assumptions.conforms_under_assumptions(
                st_pe, trait_ref, trait_arena
            )
            if st_av != TriBool.unknown:
                return st_av
        active_queries.add(outer_qkey)
        var st_v = _check_single_trait_conformance(
            inner_tid,
            trait_ref,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            conformance_arena,
            constraint_arena,
            decl_arena,
            inliner,
            diag,
            span,
            active_queries,
        )
        active_queries.discard(outer_qkey)
        return st_v

    if case .type_projection(_, tp_md, tp_pe) = tkind:
        if decl_arena.is_valid_id(tp_md) and decl_arena.has_signature(tp_md):
            var tp_tid = type_arena.resolve_canonical(
                decl_arena.get_signature(tp_md).type_id
            )
            var tp_hops_p = 0
            while (
                tp_hops_p < 4
                and tp_tid.is_valid()
                and Int(tp_tid.raw) < Int(type_arena.count())
            ):
                tp_hops_p += 1
                var tp_tk_p = type_arena.get(tp_tid).kind
                if case .generator_type(_, gb_tp, _) = tp_tk_p:
                    tp_tid = type_arena.resolve_canonical(gb_tp)
                elif case .meta_type(mi_tp) = tp_tk_p:
                    tp_tid = type_arena.resolve_canonical(mi_tp)
                elif case .param_list_type(pl_tp) = tp_tk_p:
                    tp_tid = type_arena.resolve_canonical(pl_tp)
                else:
                    break
            if (
                tp_tid.is_valid()
                and tp_tid != c_tid
                and tp_tid != type_arena.type_type()
            ):
                active_queries.add(outer_qkey)
                var tp_v = _check_single_trait_conformance(
                    tp_tid,
                    trait_ref,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                )
                active_queries.discard(outer_qkey)
                if tp_v == TriBool.yes:
                    return TriBool.yes
        if tp_pe.is_valid() and Int(tp_pe.raw) < len(expr_store.nodes):
            var pl_pe = tp_pe
            if case .value(.symbolic_param_expr(spe_tp)) = expr_store.nodes[
                Int(pl_pe.raw)
            ]:
                if spe_tp.is_valid() and Int(spe_tp.raw) < len(
                    expr_store.nodes
                ):
                    pl_pe = spe_tp
            if case .param_list_get(pl_base_p, _, _) = expr_store.nodes[
                Int(pl_pe.raw)
            ]:
                var pl_el_t = TypeId.INVALID
                var pl_cur = pl_base_p
                var pl_hops_p = 0
                while (
                    pl_hops_p < 4
                    and pl_cur.is_valid()
                    and Int(pl_cur.raw) < len(expr_store.nodes)
                ):
                    pl_hops_p += 1
                    var pl_nk_p = expr_store.nodes[Int(pl_cur.raw)]
                    if case .struct_extract_named(se_in, _, _) = pl_nk_p:
                        pl_cur = se_in
                    elif case .upcast(se_in, _) = pl_nk_p:
                        pl_cur = se_in
                    elif case .downcast(se_in, _) = pl_nk_p:
                        pl_cur = se_in
                    elif case .value(.symbolic_param_expr(se_in)) = pl_nk_p:
                        pl_cur = se_in
                    else:
                        break
                if pl_cur.is_valid() and Int(pl_cur.raw) < len(
                    expr_store.nodes
                ):
                    var pl_tid = TypeId.INVALID
                    var pl_pd = DeclId.INVALID
                    match expr_store.nodes[Int(pl_cur.raw)]:
                        case .param_decl_ref(pd_p, pt_p):
                            pl_pd = pd_p
                            pl_tid = pt_p
                        case .param_index_ref(_, _, pt_p):
                            pl_tid = pt_p
                        case .value(.param_list_val(el_p, _)):
                            pl_el_t = el_p
                        case _:
                            pass
                    if (
                        not pl_el_t.is_valid()
                        and not pl_tid.is_valid()
                        and decl_arena.is_valid_id(pl_pd)
                        and decl_arena.has_signature(pl_pd)
                    ):
                        pl_tid = decl_arena.get_signature(pl_pd).type_id
                    if not pl_el_t.is_valid() and pl_tid.is_valid():
                        var pl_tc = type_arena.resolve_canonical(pl_tid)
                        if pl_tc.is_valid() and Int(pl_tc.raw) < Int(
                            type_arena.count()
                        ):
                            match type_arena.get(pl_tc).kind:
                                case .param_list_type(el_p2):
                                    pl_el_t = el_p2
                                case .struct_type(_, tl_psp):
                                    if not tl_psp.is_empty():
                                        var tl_pv = type_arena.param_slice_view(
                                            tl_psp
                                        )
                                        if (
                                            len(tl_pv) > 0
                                            and tl_pv[0].is_valid()
                                            and Int(tl_pv[0].raw)
                                            < len(expr_store.nodes)
                                        ):
                                            match expr_store.nodes[
                                                Int(tl_pv[0].raw)
                                            ]:
                                                case .value(
                                                    .type_val(tr_el)
                                                ) | .value(
                                                    .singleton_val(tr_el)
                                                ):
                                                    pl_el_t = tr_el
                                                case _:
                                                    pass
                                case _:
                                    pass
                if pl_el_t.is_valid():
                    var pl_el_c = type_arena.resolve_canonical(pl_el_t)
                    if pl_el_c.is_valid() and Int(pl_el_c.raw) < Int(
                        type_arena.count()
                    ):
                        if case .meta_type(pl_mi) = type_arena.get(
                            pl_el_c
                        ).kind:
                            pl_el_c = type_arena.resolve_canonical(pl_mi)
                    if (
                        pl_el_c.is_valid()
                        and pl_el_c != c_tid
                        and pl_el_c != type_arena.type_type()
                    ):
                        active_queries.add(outer_qkey)
                        var pl_v = _check_single_trait_conformance(
                            pl_el_c,
                            trait_ref,
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            trait_arena,
                            conformance_arena,
                            constraint_arena,
                            decl_arena,
                            inliner,
                            diag,
                            span,
                            active_queries,
                        )
                        active_queries.discard(outer_qkey)
                        if pl_v == TriBool.yes:
                            return TriBool.yes
        return TriBool.unknown

    if case .param_decl_type(pd) = tkind:
        if decl_arena.is_valid_id(pd) and decl_arena.has_signature(pd):
            var pd_tid = type_arena.resolve_canonical(
                decl_arena.get_signature(pd).type_id
            )
            if pd_tid.is_valid() and Int(pd_tid.raw) < Int(type_arena.count()):
                if case .meta_type(mt_inner) = type_arena.get(pd_tid).kind:
                    pd_tid = type_arena.resolve_canonical(mt_inner)
                if pd_tid.is_valid() and Int(pd_tid.raw) < Int(
                    type_arena.count()
                ):
                    if case .param_list_type(pl_inner) = type_arena.get(
                        pd_tid
                    ).kind:
                        pd_tid = type_arena.resolve_canonical(pl_inner)
                if pd_tid.is_valid() and pd_tid != c_tid:
                    active_queries.add(outer_qkey)
                    var pd_v = _check_single_trait_conformance(
                        pd_tid,
                        trait_ref,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        conformance_arena,
                        constraint_arena,
                        decl_arena,
                        inliner,
                        diag,
                        span,
                        active_queries,
                    )
                    active_queries.discard(outer_qkey)
                    if pd_v == TriBool.yes:
                        return TriBool.yes
        return TriBool.unknown

    var target_decl: DeclId
    var param_args = List[ParamExprId]()
    if case .struct_type(did, pspan) = tkind:
        target_decl = did
        var pv = type_arena.param_slice_view(pspan)
        for pi in range(len(pv)):
            param_args.append(pv[pi])
        normalize_conformance_param_args(
            target_decl, param_args, decl_arena, type_arena, expr_store
        )
    elif case .fn_literal(did, pspan) = tkind:
        target_decl = did
        var pv = type_arena.param_slice_view(pspan)
        for pi in range(len(pv)):
            param_args.append(pv[pi])
    else:
        return TriBool.unknown

    var has_assump = ctx.assumptions.has_assumptions()
    var cache_key = ConformanceCacheKey(target_decl, trait_ref, c_tid)
    if not has_assump:
        if case .some(cached) = conformance_arena.cache.find(cache_key):
            return cached
    else:
        if case .some(local_cached) = ctx.lookup_local_conf(
            target_decl, trait_ref, c_tid
        ):
            return local_cached

    var is_top_level = len(active_queries) == 0
    active_queries.add(outer_qkey)
    var conf_ids = conformance_arena.conformances_for_target(target_decl)
    var specs = List[ConformanceSpec](capacity=len(conf_ids))
    for ci in range(len(conf_ids)):
        var rec = conformance_arena.get(conf_ids[ci]).copy()
        if not rec.is_erroneous:
            specs.append(rec.spec)
    if len(specs) == 0 and decl_arena.is_valid_id(target_decl):
        var te = decl_arena.get_entry(target_decl).copy()
        if (
            te.source_kind != DeclOriginSource.mojo_source
            and te.kind == DeclKind.alias_decl
        ):
            active_queries.discard(outer_qkey)
            return TriBool.unknown
        if decl_arena.has_signature(target_decl):
            var sig_confs = decl_arena.conformance_specs_view(
                decl_arena.get_signature(target_decl).conformances
            )
            for si in range(len(sig_confs)):
                specs.append(sig_confs[si])
        elif te.source_kind != DeclOriginSource.mojo_source:
            active_queries.discard(outer_qkey)
            return TriBool.unknown
    var q_tdecl = trait_arena.get(trait_ref).decl if (
        trait_ref.is_valid() and Int(trait_ref.raw) < Int(trait_arena.count())
    ) else DeclId.INVALID
    var q_tparams_empty = trait_arena.get(trait_ref).params.is_empty() if (
        trait_ref.is_valid() and Int(trait_ref.raw) < Int(trait_arena.count())
    ) else True
    var verdict = TriBool.no
    var saw_unknown = False
    for ci in range(len(specs)):
        var spec = specs[ci]
        var matches_trait = spec.trait_ref == trait_ref
        if (
            not matches_trait
            and spec.trait_ref.is_valid()
            and Int(spec.trait_ref.raw) < Int(trait_arena.count())
        ):
            ref s_tnode = trait_arena.get(spec.trait_ref)
            if (
                q_tdecl.is_valid()
                and q_tparams_empty
                and s_tnode.params.is_empty()
                and s_tnode.decl == q_tdecl
            ):
                matches_trait = True
        if not matches_trait and not spec.is_negated:
            if spec.trait_ref.is_valid() and Int(spec.trait_ref.raw) < Int(
                trait_arena.count()
            ):
                var anc = trait_arena.snapshot_canonical_ancestors(
                    spec.trait_ref
                )
                if trait_ref in anc:
                    matches_trait = True
                elif q_tdecl.is_valid() and q_tparams_empty:
                    for ai in range(len(anc)):
                        var a_tr = anc[ai]
                        if (
                            a_tr.is_valid()
                            and Int(a_tr.raw) < Int(trait_arena.count())
                            and trait_arena.get(a_tr).decl == q_tdecl
                        ):
                            matches_trait = True
                            break
                if not matches_trait and q_tdecl.is_valid() and q_tparams_empty:
                    var start_td = trait_arena.get(spec.trait_ref).decl
                    if decl_arena.is_valid_id(start_td):
                        var bfs = List[DeclId]()
                        var bfs_seen = Set[DeclId]()
                        bfs.append(start_td)
                        bfs_seen.add(start_td)
                        var bi = 0
                        while bi < len(bfs) and bi < 64:
                            var cur_td = bfs[bi]
                            bi += 1
                            if cur_td == q_tdecl:
                                matches_trait = True
                                break
                            if decl_arena.has_signature(cur_td):
                                var p_confs = decl_arena.conformance_specs_view(
                                    decl_arena.get_signature(
                                        cur_td
                                    ).conformances
                                )
                                for pci in range(len(p_confs)):
                                    if p_confs[pci].is_negated:
                                        continue
                                    var ptr = p_confs[pci].trait_ref
                                    if ptr.is_valid() and Int(ptr.raw) < Int(
                                        trait_arena.count()
                                    ):
                                        var ptd = trait_arena.get(ptr).decl
                                        if (
                                            decl_arena.is_valid_id(ptd)
                                            and ptd not in bfs_seen
                                        ):
                                            bfs_seen.add(ptd)
                                            bfs.append(ptd)
        if not matches_trait:
            continue

        var cond_verdict = TriBool.yes
        if spec.condition.is_valid():
            if constraint_arena.is_valid_id(spec.condition):
                var cond_prop = constraint_arena.get(spec.condition).proposition
                if len(param_args) > 0:
                    var repl = IndexParameterReplacer.full(ImmSpan(param_args))
                    cond_prop = repl.replace_expr(
                        cond_prop,
                        expr_store,
                        type_arena,
                        origin_arena,
                        constraint_arena,
                        diag,
                        span,
                    )
                var pushed_frame = False
                var frame_idx = 0
                if (
                    len(param_args) > 0
                    and decl_arena.is_valid_id(target_decl)
                    and decl_arena.has_signature(target_decl)
                ):
                    var pdecls = decl_arena.decl_ids_view(
                        decl_arena.get_signature(target_decl).param_decls
                    )
                    if len(pdecls) > 0:
                        frame_idx = ctx.push_frame()
                        pushed_frame = True
                        for pi in range(min(len(pdecls), len(param_args))):
                            var pev = eval_param_expr_with_inliner(
                                param_args[pi],
                                ctx,
                                type_arena,
                                expr_store,
                                origin_arena,
                                trait_arena,
                                inliner,
                                diag,
                                span,
                                emit_div_zero_error=False,
                            )
                            if pev.kind != EvalOutcomeKind.error_poisoned:
                                ctx.bind_decl(pdecls[pi], pev.value)
                cond_verdict = _eval_conformance_condition_expr(
                    cond_prop,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                    active_queries,
                )
                if pushed_frame:
                    ctx.pop_frame(frame_idx)
            elif spec.condition in ctx.assumptions.constraint_specs:
                cond_verdict = _eval_registered_constraint_expr(
                    spec.condition,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                )
            else:
                cond_verdict = TriBool.unknown

        if spec.is_negated:
            if cond_verdict == TriBool.yes:
                verdict = TriBool.no
                saw_unknown = False
                break
            elif cond_verdict == TriBool.unknown:
                saw_unknown = True
        else:
            if cond_verdict == TriBool.yes:
                verdict = TriBool.yes
                saw_unknown = False
                break
            elif cond_verdict == TriBool.unknown:
                saw_unknown = True

    active_queries.discard(outer_qkey)
    if verdict == TriBool.no and saw_unknown:
        verdict = TriBool.unknown
    if is_top_level and verdict != TriBool.unknown:
        if not has_assump:
            conformance_arena.cache[cache_key] = verdict
        else:
            ctx.store_local_conf(target_decl, trait_ref, c_tid, verdict)
    return verdict


def check_conformance_with_assumptions(
    target_tid: TypeId,
    trait_ref: TraitRefId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
) -> TriBool:
    """MOCO-4308 conformance solver with trait_intersection & assumption-gated ConformanceArena cache.
    """
    var dummy_origins = OriginArena(0, 0)
    var dummy_inliner = ApplyInlinerMemo()
    var dummy_diag = DiagnosticEngine()
    return check_conformance_with_assumptions(
        target_tid,
        trait_ref,
        ctx,
        type_arena,
        expr_store,
        dummy_origins,
        trait_arena,
        conformance_arena,
        dummy_inliner,
        dummy_diag,
        FileSpan.INVALID,
    )


def check_conformance_with_assumptions(
    target_tid: TypeId,
    trait_ref: TraitRefId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> TriBool:
    """MOCO-4308 conformance solver with WhereAssumptionSet cache bypass and conditional conformances.
    """
    var dummy_constraints = ConstraintArena()
    var dummy_decls = DeclArena()
    return check_conformance_with_assumptions(
        target_tid,
        trait_ref,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        conformance_arena,
        dummy_constraints,
        dummy_decls,
        inliner,
        diag,
        span,
    )


def check_conformance_with_assumptions(
    target_tid: TypeId,
    trait_ref: TraitRefId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
    mut constraint_arena: ConstraintArena,
    decl_arena: DeclArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> TriBool:
    """MOCO-4308 conformance solver with conditional conformance substitution and cycle guard.
    """
    if not trait_ref.is_valid():
        return TriBool.unknown
    var active_queries = Set[Tuple[TypeId, TraitRefId]]()
    return _check_single_trait_conformance(
        target_tid,
        trait_ref,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        conformance_arena,
        constraint_arena,
        decl_arena,
        inliner,
        diag,
        span,
        active_queries,
    )


def check_trait_type_conformance(
    target_tid: TypeId,
    trait_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> TriBool:
    """Checks conformance against either a single `trait_type` or a `trait_intersection` (`A & B`).
    """
    var dummy_constraints = ConstraintArena()
    var dummy_decls = DeclArena()
    return check_trait_type_conformance(
        target_tid,
        trait_tid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        conformance_arena,
        dummy_constraints,
        dummy_decls,
        inliner,
        diag,
        span,
    )


def check_trait_type_conformance(
    target_tid: TypeId,
    trait_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
    mut constraint_arena: ConstraintArena,
    decl_arena: DeclArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> TriBool:
    """Checks conformance against either a single `trait_type` or a `trait_intersection` (`A & B`).
    """
    var ct = type_arena.resolve_canonical(trait_tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(type_arena.count()):
        return TriBool.unknown
    match type_arena.get(ct).kind:
        case .trait_type(tref):
            return check_conformance_with_assumptions(
                target_tid,
                tref,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                conformance_arena,
                constraint_arena,
                decl_arena,
                inliner,
                diag,
                span,
            )
        case .trait_intersection(tspan):
            var tv = type_arena.trait_ref_slice_view(tspan)
            var tlist = List[TraitRefId](capacity=len(tv))
            for i in range(len(tv)):
                tlist.append(tv[i])
            var acc = TriBool.yes
            for i in range(len(tlist)):
                var sub = check_conformance_with_assumptions(
                    target_tid,
                    tlist[i],
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    conformance_arena,
                    constraint_arena,
                    decl_arena,
                    inliner,
                    diag,
                    span,
                )
                acc = acc.logical_and(sub)
                if acc == TriBool.no:
                    return TriBool.no
            return acc
        case _:
            return TriBool.unknown


def refine_type_with_assumptions(
    tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    trait_arena: TraitRefArena,
) -> Tuple[TypeId, List[TraitRefId]]:
    """MOCO-4355 + MOCO-3531: refines `tid` via `eq_parent` and returns active `effective_trait_bounds`.
    """
    var cur = type_arena.resolve_canonical(tid)
    var refined = cur
    var expr = _expr_for_type_id(cur, type_arena, expr_store)
    var root = ctx.assumptions.find_eq_root(expr)

    if root.is_valid() and Int(root.raw) < len(expr_store.nodes):
        if case .value(pv) = expr_store.nodes[Int(root.raw)]:
            if case .type_val(ctid) = pv:
                var rc = type_arena.resolve_canonical(ctid)
                var r_is_sym = False
                if rc.is_valid() and Int(rc.raw) < Int(type_arena.count()):
                    var rk = type_arena.get(rc).kind
                    if case .param_decl_type(_) = rk:
                        r_is_sym = True
                    elif case .param_index_type(_, _) = rk:
                        r_is_sym = True
                    elif case .type_projection(_, _, _) = rk:
                        r_is_sym = True
                if not r_is_sym:
                    refined = rc
    if refined == cur:
        for entry in ctx.assumptions.eq_parent.items():
            if ctx.assumptions.find_eq_root(entry.key) == root:
                if entry.key.is_valid() and Int(entry.key.raw) < len(
                    expr_store.nodes
                ):
                    if case .value(epv) = expr_store.nodes[Int(entry.key.raw)]:
                        if case .type_val(etid) = epv:
                            var ce = type_arena.resolve_canonical(etid)
                            var ek = type_arena.get(ce).kind
                            var is_sym = False
                            if case .param_decl_type(_) = ek:
                                is_sym = True
                            elif case .param_index_type(_, _) = ek:
                                is_sym = True
                            elif case .type_projection(_, _, _) = ek:
                                is_sym = True
                            if not is_sym:
                                refined = ce
                                break
    if refined == cur:
        if case .some(fv) = ctx.assumptions.fixed_values.find(root):
            if case .type_val(ftid) = fv:
                var fc = type_arena.resolve_canonical(ftid)
                var f_is_sym = False
                if fc.is_valid() and Int(fc.raw) < Int(type_arena.count()):
                    var fk = type_arena.get(fc).kind
                    if case .param_decl_type(_) = fk:
                        f_is_sym = True
                    elif case .param_index_type(_, _) = fk:
                        f_is_sym = True
                    elif case .type_projection(_, _, _) = fk:
                        f_is_sym = True
                if not f_is_sym:
                    refined = fc

    var bounds_set = ctx.assumptions.effective_trait_bounds(expr, trait_arena)
    var ref_expr = _expr_for_type_id(refined, type_arena, expr_store)
    if ref_expr != expr:
        var more = ctx.assumptions.effective_trait_bounds(ref_expr, trait_arena)
        for tr in more:
            bounds_set.add(tr)

    var bounds_list = List[TraitRefId]()
    for tr in bounds_set:
        bounds_list.append(tr)
    for i in range(1, len(bounds_list)):
        var key = bounds_list[i]
        var j = i
        while j > 0 and bounds_list[j - 1].raw > key.raw:
            bounds_list[j] = bounds_list[j - 1]
            j -= 1
        bounds_list[j] = key
    return (refined, bounds_list^)


def _fold_proposition_impl(
    prop: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
    mut constraint_arena: ConstraintArena,
    decl_arena: DeclArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    mut active_queries: Set[Tuple[TypeId, TraitRefId]],
    use_conformance_arena: Bool,
    depth: Int = 0,
) -> Tuple[TriBool, EvalResult]:
    """Unified Layer 2 proposition evaluator & prover over `WhereAssumptionSet`.
    """
    if depth > 16:
        return (
            TriBool.unknown,
            EvalResult.ok(PValue.symbolic_param_expr(prop)),
        )
    var ev = eval_param_expr_with_inliner(
        prop,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
        emit_div_zero_error=True,
    )
    if ev.kind == EvalOutcomeKind.error_poisoned:
        return (TriBool.unknown, ev^)

    var verdict = prove_bool_expr(
        ctx, type_arena, expr_store, origin_arena, trait_arena, ev.value
    )
    if verdict != TriBool.unknown:
        return (verdict, ev^)

    if case .symbolic_param_expr(se) = ev.value:
        if se.is_valid() and Int(se.raw) < len(expr_store.nodes):
            if case .some(cid) = ctx.assumptions.bool_constraints.find(se):
                var cv = _eval_registered_constraint_expr(
                    cid,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                )
                if cv != TriBool.unknown:
                    return (cv, ev^)

            match expr_store.nodes[Int(se.raw)]:
                case .type_conforms_to_trait(target_e, tref):
                    var te_id = target_e
                    var tr_id = tref
                    var cv_conf = _check_param_expr_conforms_to_trait(
                        te_id,
                        tr_id,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        conformance_arena,
                        constraint_arena,
                        decl_arena,
                        inliner,
                        diag,
                        span,
                        active_queries,
                        depth + 1,
                        use_conformance_arena=use_conformance_arena,
                    )
                    if cv_conf != TriBool.unknown:
                        return (cv_conf, ev^)

                case .param_op(op, args_span, _):
                    var args = expr_store._snapshot_args(args_span)
                    if op == ParamOpCode.logical_not and len(args) == 1:
                        var inner_r = _fold_proposition_impl(
                            args[0],
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            trait_arena,
                            conformance_arena,
                            constraint_arena,
                            decl_arena,
                            inliner,
                            diag,
                            span,
                            active_queries,
                            use_conformance_arena,
                        )
                        if inner_r[0] != TriBool.unknown:
                            return (inner_r[0].logical_not(), ev^)
                    elif op == ParamOpCode.logical_and and len(args) >= 2:
                        var acc_and = TriBool.yes
                        var scope_guard = ctx.push_assumption_scope()
                        var short_ev = ev.copy()
                        var hit_no = False
                        for ai in range(len(args)):
                            var ar = _fold_proposition_impl(
                                args[ai],
                                ctx,
                                type_arena,
                                expr_store,
                                origin_arena,
                                trait_arena,
                                conformance_arena,
                                constraint_arena,
                                decl_arena,
                                inliner,
                                diag,
                                span,
                                active_queries,
                                use_conformance_arena,
                            )
                            acc_and = acc_and.logical_and(ar[0])
                            if acc_and == TriBool.no:
                                short_ev = ar[1].copy()
                                hit_no = True
                                break
                            if ai + 1 < len(args):
                                ctx.assumptions.push_cond_assumptions(
                                    args[ai],
                                    expr_store,
                                    trait_arena,
                                    invert=False,
                                )
                        ctx.pop_assumption_scope(scope_guard)
                        if hit_no:
                            return (TriBool.no, short_ev^)
                        return (acc_and, ev^)
                    elif op == ParamOpCode.logical_or and len(args) >= 2:
                        var acc_or = TriBool.no
                        var scope_guard = ctx.push_assumption_scope()
                        var short_ev_o = ev.copy()
                        var hit_yes = False
                        for ai in range(len(args)):
                            var ar = _fold_proposition_impl(
                                args[ai],
                                ctx,
                                type_arena,
                                expr_store,
                                origin_arena,
                                trait_arena,
                                conformance_arena,
                                constraint_arena,
                                decl_arena,
                                inliner,
                                diag,
                                span,
                                active_queries,
                                use_conformance_arena,
                            )
                            acc_or = acc_or.logical_or(ar[0])
                            if acc_or == TriBool.yes:
                                short_ev_o = ar[1].copy()
                                hit_yes = True
                                break
                            if ai + 1 < len(args):
                                ctx.assumptions.push_cond_assumptions(
                                    args[ai],
                                    expr_store,
                                    trait_arena,
                                    invert=True,
                                )
                        ctx.pop_assumption_scope(scope_guard)
                        if hit_yes:
                            return (TriBool.yes, short_ev_o^)
                        return (acc_or, ev^)
                case _:
                    pass

    return (TriBool.unknown, ev^)


def fold_proposition(
    prop: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> Tuple[TriBool, EvalResult]:
    """Unified Layer 2 proposition evaluator & prover over `WhereAssumptionSet`.
    """
    var dummy_conf = ConformanceArena()
    var dummy_constraints = ConstraintArena()
    var dummy_decls = DeclArena()
    var active_queries = Set[Tuple[TypeId, TraitRefId]]()
    return _fold_proposition_impl(
        prop,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        dummy_conf,
        dummy_constraints,
        dummy_decls,
        inliner,
        diag,
        span,
        active_queries,
        use_conformance_arena=False,
    )


def fold_proposition(
    prop: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
    decl_arena: DeclArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> Tuple[TriBool, EvalResult]:
    """Unified Layer 2 proposition evaluator & prover with `ConformanceArena` resolution.
    """
    var dummy_constraints = ConstraintArena()
    var active_queries = Set[Tuple[TypeId, TraitRefId]]()
    return _fold_proposition_impl(
        prop,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        conformance_arena,
        dummy_constraints,
        decl_arena,
        inliner,
        diag,
        span,
        active_queries,
        use_conformance_arena=True,
    )


def fold_proposition(
    prop: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
    mut constraint_arena: ConstraintArena,
    decl_arena: DeclArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> Tuple[TriBool, EvalResult]:
    """Unified Layer 2 proposition evaluator & prover with `ConformanceArena` + `ConstraintArena`.
    """
    var active_queries = Set[Tuple[TypeId, TraitRefId]]()
    return _fold_proposition_impl(
        prop,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        conformance_arena,
        constraint_arena,
        decl_arena,
        inliner,
        diag,
        span,
        active_queries,
        use_conformance_arena=True,
    )


def discharge_constraints(
    constraints: SliceSpan,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    constraint_arena: ConstraintArena,
    mut inliner: ApplyInlinerMemo,
    interner: StringInterner,
    mut diag: DiagnosticEngine,
    call_site: FileSpan,
    allow_deferral: Bool = False,
) -> ConstraintCheckOutcome:
    """Discharges `where` constraints left-to-right with Rule E4 single-site attribution and `else` msgs.
    """
    var cids = List[ConstraintId]()
    var end = Int(constraints.start) + Int(constraints.count)
    if constraints.is_empty():
        return ConstraintCheckOutcome(
            TriBool.yes,
            ConstraintId.INVALID,
            List[ConstraintId](),
            DiagId.INVALID,
        )

    var scope_guard = ctx.push_assumption_scope()
    var deferred = List[ConstraintId]()
    var overall = TriBool.yes

    for idx in range(Int(constraints.start), end):
        var cid = ConstraintId(UInt32(idx))
        if not constraint_arena.is_valid_id(cid):
            continue
        cids.append(cid)

    for ci in range(len(cids)):
        var cid = cids[ci]
        var cnode = constraint_arena.get(cid)
        var res = fold_proposition(
            cnode.proposition,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            call_site,
        )
        if res[1].kind == EvalOutcomeKind.error_poisoned:
            ctx.pop_assumption_scope(scope_guard)
            var edid = DiagId.INVALID
            if case .error_pval(d) = res[1].value:
                edid = d
            return ConstraintCheckOutcome(
                TriBool.no,
                cid,
                List[ConstraintId](),
                edid,
            )
        var v = res[0]
        if v == TriBool.yes:
            ctx.assumptions.push_cond_assumptions(
                cnode.proposition, expr_store, trait_arena, invert=False
            )
            continue
        if v == TriBool.no:
            var custom_msg = String("")
            var has_custom = cnode.else_message_sym != 0
            if has_custom:
                custom_msg = String(
                    interner.resolve_ref(cnode.else_message_sym)
                )
            var msg = (
                "violated constraint(s): "
                + custom_msg if has_custom else String("violated constraint(s)")
            )
            var did = ctx._emit_diag(
                diag,
                "where-violated",
                call_site,
                msg,
            )
            if has_custom:
                diag.set_custom_else_msg(did, custom_msg)
            if cnode.loc.file.is_valid():
                diag.add_note(
                    did,
                    cnode.loc,
                    "constraint declared here evaluated to False",
                )
            ctx.pop_assumption_scope(scope_guard)
            return ConstraintCheckOutcome(
                TriBool.no, cid, List[ConstraintId](), did
            )
        # TriBool.unknown
        if allow_deferral:
            deferred.append(cid)
            overall = TriBool.unknown
            ctx.assumptions.push_cond_assumptions(
                cnode.proposition, expr_store, trait_arena, invert=False
            )
        else:
            var sym_apply: Bool
            if case .symbolic_param_expr(se) = res[1].value:
                sym_apply = _expr_contains_symbolic_apply(se, expr_store)
            else:
                sym_apply = _expr_contains_symbolic_apply(
                    cnode.proposition, expr_store
                )
            var did = ctx._emit_diag(
                diag,
                "where-inconclusive",
                call_site,
                "lacking evidence to prove correctness",
            )
            if len(ctx.active_spec_stack) == 0:
                if sym_apply:
                    diag.add_note(
                        did,
                        call_site,
                        "non-builtin function cannot be symbolically proven",
                    )
                if cnode.loc.file.is_valid():
                    diag.add_note(did, cnode.loc, "constraint declared here")
            ctx.pop_assumption_scope(scope_guard)
            return ConstraintCheckOutcome(
                TriBool.unknown, cid, List[ConstraintId](), did
            )

    ctx.pop_assumption_scope(scope_guard)
    return ConstraintCheckOutcome(
        overall, ConstraintId.INVALID, deferred^, DiagId.INVALID
    )


def discharge_constraint_list(
    cids: ImmSpan[ConstraintId, _],
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    constraint_arena: ConstraintArena,
    mut inliner: ApplyInlinerMemo,
    interner: StringInterner,
    mut diag: DiagnosticEngine,
    call_site: FileSpan,
    allow_deferral: Bool = False,
) -> ConstraintCheckOutcome:
    """Discharges an explicit `ImmSpan[ConstraintId]` left-to-right (Rule E4 + custom `else` msgs).
    """
    var cnodes = List[Tuple[ConstraintId, ConstraintNode]](capacity=len(cids))
    for ci in range(len(cids)):
        var cid = cids[ci]
        if constraint_arena.is_valid_id(cid):
            cnodes.append((cid, constraint_arena.get(cid)))
    var dummy_conf = ConformanceArena()
    var dummy_constraints = ConstraintArena()
    var dummy_decls = DeclArena()
    return _discharge_constraint_list_impl(
        cnodes,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        dummy_conf,
        dummy_constraints,
        dummy_decls,
        inliner,
        interner,
        diag,
        call_site,
        allow_deferral,
        use_conformance_arena=False,
    )


def discharge_constraint_list(
    cids: ImmSpan[ConstraintId, _],
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut constraint_arena: ConstraintArena,
    mut conformance_arena: ConformanceArena,
    decl_arena: DeclArena,
    mut inliner: ApplyInlinerMemo,
    interner: StringInterner,
    mut diag: DiagnosticEngine,
    call_site: FileSpan,
    allow_deferral: Bool = False,
) -> ConstraintCheckOutcome:
    """Discharges an explicit `ImmSpan[ConstraintId]` with `ConformanceArena` + `DeclArena` support.
    """
    var cnodes = List[Tuple[ConstraintId, ConstraintNode]](capacity=len(cids))
    for ci in range(len(cids)):
        var cid = cids[ci]
        if constraint_arena.is_valid_id(cid):
            cnodes.append((cid, constraint_arena.get(cid)))
    return _discharge_constraint_list_impl(
        cnodes,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        conformance_arena,
        constraint_arena,
        decl_arena,
        inliner,
        interner,
        diag,
        call_site,
        allow_deferral,
        use_conformance_arena=True,
    )


def _discharge_constraint_list_impl(
    cnodes: List[Tuple[ConstraintId, ConstraintNode]],
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut conformance_arena: ConformanceArena,
    mut mut_constraint_arena: ConstraintArena,
    decl_arena: DeclArena,
    mut inliner: ApplyInlinerMemo,
    interner: StringInterner,
    mut diag: DiagnosticEngine,
    call_site: FileSpan,
    allow_deferral: Bool,
    use_conformance_arena: Bool,
) -> ConstraintCheckOutcome:
    if len(cnodes) == 0:
        return ConstraintCheckOutcome(
            TriBool.yes,
            ConstraintId.INVALID,
            List[ConstraintId](),
            DiagId.INVALID,
        )

    var scope_guard = ctx.push_assumption_scope()
    var deferred = List[ConstraintId]()
    var overall = TriBool.yes

    for ci in range(len(cnodes)):
        var cid = cnodes[ci][0]
        var cnode = cnodes[ci][1]
        var active_queries = Set[Tuple[TypeId, TraitRefId]]()
        var res = _fold_proposition_impl(
            cnode.proposition,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            conformance_arena,
            mut_constraint_arena,
            decl_arena,
            inliner,
            diag,
            call_site,
            active_queries,
            use_conformance_arena,
        )
        if res[1].kind == EvalOutcomeKind.error_poisoned:
            ctx.pop_assumption_scope(scope_guard)
            var edid = DiagId.INVALID
            if case .error_pval(d) = res[1].value:
                edid = d
            return ConstraintCheckOutcome(
                TriBool.no,
                cid,
                List[ConstraintId](),
                edid,
            )
        var v = res[0]
        if v == TriBool.yes:
            ctx.assumptions.push_cond_assumptions(
                cnode.proposition, expr_store, trait_arena, invert=False
            )
            continue
        if v == TriBool.no:
            var custom_msg = String("")
            var has_custom = cnode.else_message_sym != 0
            if has_custom:
                custom_msg = String(
                    interner.resolve_ref(cnode.else_message_sym)
                )
            var msg = (
                "violated constraint(s): "
                + custom_msg if has_custom else String("violated constraint(s)")
            )
            var did = ctx._emit_diag(
                diag,
                "where-violated",
                call_site,
                msg,
            )
            if has_custom:
                diag.set_custom_else_msg(did, custom_msg)
            if cnode.loc.file.is_valid():
                diag.add_note(
                    did,
                    cnode.loc,
                    "constraint declared here evaluated to False",
                )
            ctx.pop_assumption_scope(scope_guard)
            return ConstraintCheckOutcome(
                TriBool.no, cid, List[ConstraintId](), did
            )
        if allow_deferral:
            deferred.append(cid)
            overall = TriBool.unknown
            ctx.assumptions.push_cond_assumptions(
                cnode.proposition, expr_store, trait_arena, invert=False
            )
        else:
            var sym_apply: Bool
            if case .symbolic_param_expr(se) = res[1].value:
                sym_apply = _expr_contains_symbolic_apply(se, expr_store)
            else:
                sym_apply = _expr_contains_symbolic_apply(
                    cnode.proposition, expr_store
                )
            var did = ctx._emit_diag(
                diag,
                "where-inconclusive",
                call_site,
                "lacking evidence to prove correctness",
            )
            if len(ctx.active_spec_stack) == 0:
                if sym_apply:
                    diag.add_note(
                        did,
                        call_site,
                        "non-builtin function cannot be symbolically proven",
                    )
                if cnode.loc.file.is_valid():
                    diag.add_note(did, cnode.loc, "constraint declared here")
            ctx.pop_assumption_scope(scope_guard)
            return ConstraintCheckOutcome(
                TriBool.unknown, cid, List[ConstraintId](), did
            )

    ctx.pop_assumption_scope(scope_guard)
    return ConstraintCheckOutcome(
        overall, ConstraintId.INVALID, deferred^, DiagId.INVALID
    )


def specialize_generator_with_propositions(
    state: GeneratorPartialState,
    args: ImmSpan[ParamExprId, _],
    binding_mode: ParamBindingMode,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut constraint_arena: ConstraintArena,
    mut inliner: ApplyInlinerMemo,
    interner: StringInterner,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Tuple[EvalResult, Optional[GeneratorPartialState]]:
    """Specializes a GeneratorType with ApplyInlinerMemo, custom `else` messages, and `where-inconclusive` checks.
    """
    var tok = ctx.begin_speculative_diags()
    var res = specialize_generator_staged(
        state,
        args,
        binding_mode,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        constraint_arena,
        inliner,
        diag,
        span,
    )
    if res[0].kind == EvalOutcomeKind.error_poisoned:
        # Re-run custom-else / where-inconclusive formatting if a where-violated was produced
        ctx.end_speculative_diags(tok, diag, commit=False)
        var slot_bindings = List[ParamExprId](capacity=len(state.param_specs))
        for i in range(len(state.param_specs)):
            if i < len(args) and args[i].is_valid():
                slot_bindings.append(args[i])
            elif state.param_specs[i].base.has_default:
                slot_bindings.append(state.param_specs[i].base.default_expr)
            else:
                slot_bindings.append(ParamExprId.INVALID)
        var repl = IndexParameterReplacer.full(ImmSpan(slot_bindings))
        var subst_cids = List[ConstraintId]()
        for ci in range(len(state.deferred_constraints)):
            var cid = state.deferred_constraints[ci]
            if constraint_arena.is_valid_id(cid):
                var cnode = constraint_arena.get(cid)
                var sp = repl.replace_expr(
                    cnode.proposition,
                    expr_store,
                    type_arena,
                    origin_arena,
                    constraint_arena,
                    diag,
                    cnode.loc,
                )
                subst_cids.append(
                    constraint_arena.intern(
                        sp, cnode.else_message_sym, cnode.loc
                    )
                )
        var out = discharge_constraint_list(
            ImmSpan(subst_cids),
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            constraint_arena,
            inliner,
            interner,
            diag,
            span,
            allow_deferral=False,
        )
        if out.emitted_diag.is_valid():
            return (EvalResult.failed(out.emitted_diag), None)
        # Re-emit original specialization failure if not a constraint failure
        var retry = specialize_generator_staged(
            state,
            args,
            binding_mode,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            constraint_arena,
            inliner,
            diag,
            span,
        )
        return retry^

    ctx.end_speculative_diags(tok, diag, commit=True)
    # Check concrete `where-inconclusive` when fully specialized (res[1] is None)
    if not res[1] and len(state.deferred_constraints) > 0:
        var slot_bindings = List[ParamExprId](capacity=len(state.param_specs))
        for i in range(len(state.param_specs)):
            if i < len(args) and args[i].is_valid():
                slot_bindings.append(args[i])
            elif state.param_specs[i].base.has_default:
                slot_bindings.append(state.param_specs[i].base.default_expr)
            else:
                slot_bindings.append(ParamExprId.INVALID)
        var repl = IndexParameterReplacer.full(ImmSpan(slot_bindings))
        var subst_cids = List[ConstraintId]()
        for ci in range(len(state.deferred_constraints)):
            var cid = state.deferred_constraints[ci]
            if constraint_arena.is_valid_id(cid):
                var cnode = constraint_arena.get(cid)
                var sp = repl.replace_expr(
                    cnode.proposition,
                    expr_store,
                    type_arena,
                    origin_arena,
                    constraint_arena,
                    diag,
                    cnode.loc,
                )
                subst_cids.append(
                    constraint_arena.intern(
                        sp, cnode.else_message_sym, cnode.loc
                    )
                )
        var out = discharge_constraint_list(
            ImmSpan(subst_cids),
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            constraint_arena,
            inliner,
            interner,
            diag,
            span,
            allow_deferral=False,
        )
        if out.verdict != TriBool.yes:
            return (EvalResult.failed(out.emitted_diag), None)

    return res^
