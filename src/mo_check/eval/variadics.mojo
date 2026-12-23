"""TypeList, ParameterList, VariadicPack/List (MOCO-5418), reflect[T] (18 ops), and Phase B1 Partitioner (Deferred Finding 1)."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import DeclArena, DeclKind, DeclResolvedness
from mo_check.ir.ids import (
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
from mo_check.ir.origins import OriginArena, OriginMutability
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
    ReflectOpKind,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import (
    ConformanceArena,
    ConstraintArena,
    TraitRefArena,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.loader.decl_bridge import DeclMaterializer, unwrap_import_decl
from .assumptions import (
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
    ReflectQueryExtra,
    prove_bool_expr,
    unify_types,
)
from .target_env import TargetDescriptor
from .propositions import check_trait_type_conformance
from .stage1_fold import (
    ApplyInlinerMemo,
    IndexParameterReplacer,
    _pvalue_to_param_expr,
    canonicalize_stage2_param_expr,
    eval_param_expr_with_inliner,
)


comptime REFLECT_EXTRA_TAG_BIT: UInt32 = 0x8000_0000
comptime REFLECT_EXTRA_INDEX_MASK: UInt32 = 0x7FFF_FFFF
comptime REFLECT_RAW_HAS_FIELD_BIT: UInt32 = 0x4000_0000


# ==============================================================================
# 1. TypeList & ParameterList (Classification + 12 Combinators + MOCO-4635/2742)
# ==============================================================================


def classify_variadic_param(
    param_tid: TypeId, type_arena: TypeArena
) -> PassingKind:
    """Classifies `*X: Bound` by canonical evaluated TypeKind (fixing TraitAlias).
    """
    var ct = type_arena.resolve_canonical(param_tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(type_arena.count()):
        return PassingKind.variadic_vals
    match type_arena.get(ct).kind:
        case (
            .trait_type(_)
            | .trait_intersection(_)
            | .type_type()
            | .non_struct_type()
            | .some_trait(_)
            | .meta_type(_)
        ):
            return PassingKind.variadic_types
        case _:
            return PassingKind.variadic_vals


def eval_param_list_empty_of(
    elem_tid: TypeId, mut expr_store: ParamExprStore
) -> EvalResult:
    return EvalResult.ok(PValue.param_list_val(elem_tid, SliceSpan.EMPTY))


def eval_param_list_of(
    elem_tid: TypeId,
    items: ImmSpan[ParamExprId, _],
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
    item_types: Optional[List[TypeId]] = None,
) -> EvalResult:
    """Evaluates homogeneous `TypeList` / `ParameterList` construction (MOCO-2742).
    """
    var evaled = List[ParamExprId](capacity=len(items))
    var c_elem = type_arena.resolve_canonical(elem_tid)
    var is_type_list = (
        classify_variadic_param(c_elem, type_arena)
        == PassingKind.variadic_types
    )

    for i in range(len(items)):
        if item_types:
            var it = type_arena.resolve_canonical(item_types.value()[i])
            if not is_type_list and it.is_valid() and c_elem.is_valid():
                var memo = Dict[UInt64, Bool]()
                if not unify_types(
                    ctx, type_arena, expr_store, origin_arena, it, c_elem, memo
                ):
                    var did = ctx._emit_diag(
                        diag,
                        "type-mismatch",
                        span,
                        (
                            "variadic element type does not match parameter"
                            " list element type"
                        ),
                    )
                    return EvalResult.failed(did)
        var er = eval_param_expr_with_inliner(
            items[i],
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
        if er.kind == EvalOutcomeKind.error_poisoned:
            return er^
        evaled.append(_pvalue_to_param_expr(expr_store, er.value))

    return EvalResult.ok(
        PValue.param_list_val(c_elem, expr_store.push_args(ImmSpan(evaled)))
    )


def _eval_to_param_list_elems(
    list_eid: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Tuple[EvalOutcomeKind, TypeId, List[ParamExprId], DiagId]:
    var lr = eval_param_expr_with_inliner(
        list_eid,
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
    if lr.kind == EvalOutcomeKind.error_poisoned:
        var ldiag = DiagId.INVALID
        if case .error_pval(d) = lr.value:
            ldiag = d
        return (
            EvalOutcomeKind.error_poisoned,
            TypeId.INVALID,
            List[ParamExprId](),
            ldiag,
        )
    if case .param_list_val(etid, elems_span) = lr.value:
        var snap = expr_store._snapshot_args(elems_span)
        var has_sym_pack = False
        for si in range(len(snap)):
            var ep_s = snap[si]
            for _ in range(4):
                if not ep_s.is_valid() or Int(ep_s.raw) >= len(
                    expr_store.nodes
                ):
                    break
                if case .value(.symbolic_param_expr(se_in)) = expr_store.nodes[
                    Int(ep_s.raw)
                ]:
                    ep_s = se_in
                    continue
                break
            if ep_s.is_valid() and Int(ep_s.raw) < len(expr_store.nodes):
                match expr_store.nodes[Int(ep_s.raw)]:
                    case .unpacked(_) | .value(.ellipsis_val()):
                        has_sym_pack = True
                        break
                    case .param_decl_ref(_, pt_s) | .param_index_ref(
                        _, _, pt_s
                    ):
                        var pt_sc = type_arena.resolve_canonical(
                            pt_s
                        ) if pt_s.is_valid() else TypeId.INVALID
                        if pt_sc.is_valid() and Int(pt_sc.raw) < Int(
                            type_arena.count()
                        ):
                            if case .param_list_type(_) = type_arena.get(
                                pt_sc
                            ).kind:
                                has_sym_pack = True
                                break
                    case _:
                        pass
        if has_sym_pack:
            return (
                EvalOutcomeKind.symbolic,
                etid,
                snap^,
                DiagId.INVALID,
            )
        return (
            EvalOutcomeKind.folded,
            etid,
            snap^,
            DiagId.INVALID,
        )
    if case .type_val(ttid) = lr.value:
        var ct = type_arena.resolve_canonical(ttid)
        if case .tuple_type(tspan) = type_arena.get(ct).kind:
            var tv = type_arena.type_slice_view(tspan)
            var out = List[ParamExprId](capacity=len(tv))
            for i in range(len(tv)):
                out.append(expr_store.make_type(tv[i]))
            return (
                EvalOutcomeKind.folded,
                type_arena.type_type(),
                out^,
                DiagId.INVALID,
            )
    return (
        EvalOutcomeKind.symbolic,
        TypeId.INVALID,
        List[ParamExprId](),
        DiagId.INVALID,
    )


def _apply_combinator_mapper(
    mapper_eid: ParamExprId,
    call_args: ImmSpan[ParamExprId, _],
    result_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> EvalResult:
    if mapper_eid.is_valid() and Int(mapper_eid.raw) < len(expr_store.nodes):
        if case .param_decl_ref(gen_decl, _) = expr_store.nodes[
            Int(mapper_eid.raw)
        ]:
            return inliner.inline_apply(
                gen_decl,
                call_args,
                ctx,
                expr_store,
                type_arena,
                origin_arena,
                trait_arena,
                diag,
                span,
                emit_div_zero_error=True,
            )
        if case .value(pv) = expr_store.nodes[Int(mapper_eid.raw)]:
            if case .generator_val(gen_decl, bound_span) = pv:
                var full_args = expr_store._snapshot_args(bound_span)
                for i in range(len(call_args)):
                    full_args.append(call_args[i])
                return inliner.inline_apply(
                    gen_decl,
                    ImmSpan(full_args),
                    ctx,
                    expr_store,
                    type_arena,
                    origin_arena,
                    trait_arena,
                    diag,
                    span,
                    emit_div_zero_error=True,
                )
    var app = expr_store.intern(
        ParamExprNode.apply(
            mapper_eid, expr_store.push_args(call_args), result_tid
        )
    )
    return eval_param_expr_with_inliner(
        app,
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


def eval_param_list_size(
    list_eid: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    var lr = _eval_to_param_list_elems(
        list_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
    )
    if lr[0] == EvalOutcomeKind.error_poisoned:
        return EvalResult.failed(lr[3])
    var idx_tid = type_arena.intern(TypeKind.mlir_index_type())
    if lr[0] == EvalOutcomeKind.folded:
        return EvalResult.ok(PValue.int_val(Int64(len(lr[2])), idx_tid))
    var eff_list_eid = list_eid
    if lr[0] == EvalOutcomeKind.symbolic and len(lr[2]) == 1:
        var el0 = lr[2][0]
        if el0.is_valid() and Int(el0.raw) < len(expr_store.nodes):
            if case .unpacked(u_in) = expr_store.nodes[Int(el0.raw)]:
                eff_list_eid = u_in
    if eff_list_eid.is_valid() and Int(eff_list_eid.raw) < len(
        expr_store.nodes
    ):
        if case .param_list_tabulate(cnt_eid, _, _) = expr_store.nodes[
            Int(eff_list_eid.raw)
        ]:
            return eval_param_expr_with_inliner(
                cnt_eid,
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
    return EvalResult.ok(
        PValue.symbolic_param_expr(
            expr_store.intern(ParamExprNode.param_list_size(eff_list_eid))
        )
    )


def eval_param_list_get(
    list_eid: ParamExprId,
    idx_eid: ParamExprId,
    elem_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    # MOCO-4635: tabulate[N, Mapper][i] -> apply(Mapper, [i]) under 0 <= i < N
    var raw_get = expr_store.intern(
        ParamExprNode.param_list_get(list_eid, idx_eid, elem_tid)
    )
    var canon_get = canonicalize_stage2_param_expr(
        raw_get,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        diag,
        span,
    )
    if canon_get != raw_get:
        if case .apply(mp_eid, a_span, r_tid) = expr_store.nodes[
            Int(canon_get.raw)
        ]:
            var a_list = expr_store._snapshot_args(a_span)
            return _apply_combinator_mapper(
                mp_eid,
                ImmSpan(a_list),
                r_tid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
            )
        return eval_param_expr_with_inliner(
            canon_get,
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

    var lr = _eval_to_param_list_elems(
        list_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
    )
    if lr[0] == EvalOutcomeKind.error_poisoned:
        return EvalResult.failed(lr[3])
    var ir = eval_param_expr_with_inliner(
        idx_eid,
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
    if ir.kind == EvalOutcomeKind.error_poisoned:
        return ir^
    if lr[0] == EvalOutcomeKind.folded:
        if case .int_val(idx_v, _) = ir.value:
            if idx_v < 0 or idx_v >= Int64(len(lr[2])):
                var did = ctx._emit_diag(
                    diag,
                    "param-list-oob",
                    span,
                    "parameter list index "
                    + String(idx_v)
                    + " out of bounds for length "
                    + String(len(lr[2])),
                )
                return EvalResult.failed(did)
            return eval_param_expr_with_inliner(
                lr[2][Int(idx_v)],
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
    var res_list_e = (
        _pvalue_to_param_expr(
            expr_store,
            PValue.param_list_val(lr[1], expr_store.push_args(ImmSpan(lr[2]))),
        ) if lr[0]
        == EvalOutcomeKind.folded else list_eid
    )
    var res_idx_e = _pvalue_to_param_expr(expr_store, ir.value)
    return EvalResult.ok(
        PValue.symbolic_param_expr(
            expr_store.intern(
                ParamExprNode.param_list_get(res_list_e, res_idx_e, elem_tid)
            )
        )
    )


def eval_param_list_tabulate(
    count_eid: ParamExprId,
    mapper_eid: ParamExprId,
    elem_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    var cr = eval_param_expr_with_inliner(
        count_eid,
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
    if cr.kind == EvalOutcomeKind.error_poisoned:
        return cr^
    if case .int_val(cnt, _) = cr.value:
        if cnt < 0:
            var did = ctx._emit_diag(
                diag,
                "param-list-negative-count",
                span,
                "tabulate count cannot be negative: " + String(cnt),
            )
            return EvalResult.failed(did)
        if UInt64(cnt) >= ctx.budget.max_loop_iters:
            var did = ctx._emit_diag(
                diag,
                "comptime-loop-limit",
                span,
                "tabulate count exceeded max comptime loop limit",
            )
            return EvalResult.failed(did)
        var idx_tid = type_arena.intern(TypeKind.mlir_index_type())
        var out = List[ParamExprId](capacity=Int(cnt))
        for i in range(Int(cnt)):
            if not ctx.budget.consume_step():
                if ctx.budget.was_cancelled:
                    return EvalResult.failed(DiagId.INVALID)
                var did = ctx._emit_diag(
                    diag,
                    "comptime-step-limit",
                    span,
                    "tabulate exceeded comptime step limit",
                )
                return EvalResult.failed(did)
            var idx_e = expr_store.make_int(Int64(i), idx_tid)
            var iargs: List[ParamExprId] = [idx_e]
            var er = _apply_combinator_mapper(
                mapper_eid,
                ImmSpan(iargs),
                elem_tid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
            )
            if er.kind == EvalOutcomeKind.error_poisoned:
                return er^
            out.append(_pvalue_to_param_expr(expr_store, er.value))
        return EvalResult.ok(
            PValue.param_list_val(elem_tid, expr_store.push_args(ImmSpan(out)))
        )
    var sym_cnt = _pvalue_to_param_expr(expr_store, cr.value)
    return EvalResult.ok(
        PValue.symbolic_param_expr(
            expr_store.intern(
                ParamExprNode.param_list_tabulate(sym_cnt, mapper_eid, elem_tid)
            )
        )
    )


def eval_param_list_splat(
    count_eid: ParamExprId,
    elem_eid: ParamExprId,
    elem_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    var cr = eval_param_expr_with_inliner(
        count_eid,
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
    if cr.kind == EvalOutcomeKind.error_poisoned:
        return cr^
    var er = eval_param_expr_with_inliner(
        elem_eid,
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
    if er.kind == EvalOutcomeKind.error_poisoned:
        return er^
    var val_pe = _pvalue_to_param_expr(expr_store, er.value)
    if case .int_val(cnt, _) = cr.value:
        if cnt < 0:
            var did = ctx._emit_diag(
                diag,
                "param-list-negative-count",
                span,
                "splat count cannot be negative: " + String(cnt),
            )
            return EvalResult.failed(did)
        if UInt64(cnt) >= ctx.budget.max_loop_iters:
            var did = ctx._emit_diag(
                diag,
                "comptime-loop-limit",
                span,
                "splat count exceeded max comptime loop limit",
            )
            return EvalResult.failed(did)
        var out = List[ParamExprId](capacity=Int(cnt))
        for _ in range(Int(cnt)):
            if not ctx.budget.consume_step():
                if ctx.budget.was_cancelled:
                    return EvalResult.failed(DiagId.INVALID)
                var did = ctx._emit_diag(
                    diag,
                    "comptime-step-limit",
                    span,
                    "splat exceeded comptime step limit",
                )
                return EvalResult.failed(did)
            out.append(val_pe)
        return EvalResult.ok(
            PValue.param_list_val(elem_tid, expr_store.push_args(ImmSpan(out)))
        )
    return EvalResult.ok(
        PValue.symbolic_param_expr(
            expr_store.intern(
                ParamExprNode.param_list_tabulate(
                    _pvalue_to_param_expr(expr_store, cr.value),
                    val_pe,
                    elem_tid,
                )
            )
        )
    )


def eval_param_list_concat(
    lists: ImmSpan[ParamExprId, _],
    elem_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    var out_elems = List[ParamExprId]()
    var residual = List[ParamExprId]()
    var all_concrete = True
    for i in range(len(lists)):
        var lr = _eval_to_param_list_elems(
            lists[i],
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
        )
        if lr[0] == EvalOutcomeKind.error_poisoned:
            return EvalResult.failed(lr[3])
        if lr[0] == EvalOutcomeKind.folded:
            for j in range(len(lr[2])):
                out_elems.append(lr[2][j])
        else:
            all_concrete = False
            if len(out_elems) > 0:
                residual.append(
                    _pvalue_to_param_expr(
                        expr_store,
                        PValue.param_list_val(
                            elem_tid, expr_store.push_args(ImmSpan(out_elems))
                        ),
                    )
                )
                out_elems.clear()
            residual.append(lists[i])

    if all_concrete:
        return EvalResult.ok(
            PValue.param_list_val(
                elem_tid, expr_store.push_args(ImmSpan(out_elems))
            )
        )
    if len(out_elems) > 0:
        residual.append(
            _pvalue_to_param_expr(
                expr_store,
                PValue.param_list_val(
                    elem_tid, expr_store.push_args(ImmSpan(out_elems))
                ),
            )
        )
    if len(residual) == 1:
        return EvalResult.ok(PValue.symbolic_param_expr(residual[0]))
    var list_tid = type_arena.intern(TypeKind.param_list_type(elem_tid))
    return EvalResult.ok(
        PValue.symbolic_param_expr(
            expr_store.intern(
                ParamExprNode.param_list_concat(
                    expr_store.push_args(ImmSpan(residual)), list_tid
                )
            )
        )
    )


def eval_param_list_map(
    src_eid: ParamExprId,
    mapper_eid: ParamExprId,
    to_elem_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    var lr = _eval_to_param_list_elems(
        src_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
    )
    if lr[0] == EvalOutcomeKind.error_poisoned:
        return EvalResult.failed(lr[3])
    if lr[0] == EvalOutcomeKind.folded:
        var out = List[ParamExprId](capacity=len(lr[2]))
        for i in range(len(lr[2])):
            if not ctx.budget.consume_step():
                if ctx.budget.was_cancelled:
                    return EvalResult.failed(DiagId.INVALID)
                var did = ctx._emit_diag(
                    diag,
                    "comptime-step-limit",
                    span,
                    "parameter list map exceeded comptime step limit",
                )
                return EvalResult.failed(did)
            var margs: List[ParamExprId] = [lr[2][i]]
            var mr = _apply_combinator_mapper(
                mapper_eid,
                ImmSpan(margs),
                to_elem_tid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
            )
            if mr.kind == EvalOutcomeKind.error_poisoned:
                return mr^
            out.append(_pvalue_to_param_expr(expr_store, mr.value))
        return EvalResult.ok(
            PValue.param_list_val(
                to_elem_tid, expr_store.push_args(ImmSpan(out))
            )
        )
    var sz_e = expr_store.intern(ParamExprNode.param_list_size(src_eid))
    return EvalResult.ok(
        PValue.symbolic_param_expr(
            expr_store.intern(
                ParamExprNode.param_list_tabulate(sz_e, mapper_eid, to_elem_tid)
            )
        )
    )


def eval_param_list_map_to_values(
    src_eid: ParamExprId,
    mapper_eid: ParamExprId,
    value_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    return eval_param_list_map(
        src_eid,
        mapper_eid,
        value_tid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
    )


def eval_param_list_map_to_type(
    src_eid: ParamExprId,
    mapper_eid: ParamExprId,
    to_trait_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    return eval_param_list_map(
        src_eid,
        mapper_eid,
        to_trait_tid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
    )


def eval_param_list_filter_idx(
    src_eid: ParamExprId,
    pred_eid: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    var lr = _eval_to_param_list_elems(
        src_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
    )
    if lr[0] == EvalOutcomeKind.error_poisoned:
        return EvalResult.failed(lr[3])
    if lr[0] == EvalOutcomeKind.symbolic:
        return EvalResult.ok(PValue.symbolic_param_expr(src_eid))
    var idx_tid = type_arena.intern(TypeKind.mlir_index_type())
    var bool_tid = type_arena.intern(TypeKind.mlir_int_type(1, False))
    var out = List[ParamExprId]()
    for i in range(len(lr[2])):
        if not ctx.budget.consume_step():
            if ctx.budget.was_cancelled:
                return EvalResult.failed(DiagId.INVALID)
            var did = ctx._emit_diag(
                diag,
                "comptime-step-limit",
                span,
                "parameter list filter_idx exceeded comptime step limit",
            )
            return EvalResult.failed(did)
        var pargs: List[ParamExprId] = [
            lr[2][i],
            expr_store.make_int(Int64(i), idx_tid),
        ]
        var pr = _apply_combinator_mapper(
            pred_eid,
            ImmSpan(pargs),
            bool_tid,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
        )
        if pr.kind == EvalOutcomeKind.error_poisoned:
            return pr^
        var pv = prove_bool_expr(
            ctx, type_arena, expr_store, origin_arena, trait_arena, pr.value
        )
        if pv == TriBool.yes:
            out.append(lr[2][i])
        elif pv == TriBool.unknown:
            return EvalResult.ok(PValue.symbolic_param_expr(src_eid))
    return EvalResult.ok(
        PValue.param_list_val(lr[1], expr_store.push_args(ImmSpan(out)))
    )


def eval_param_list_reduce(
    init_eid: ParamExprId,
    src_eid: ParamExprId,
    reducer_eid: ParamExprId,
    res_tid: TypeId,
    include_idx: Bool,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    var ir = eval_param_expr_with_inliner(
        init_eid,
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
    if ir.kind == EvalOutcomeKind.error_poisoned:
        return ir^
    var acc_e = _pvalue_to_param_expr(expr_store, ir.value)
    var lr = _eval_to_param_list_elems(
        src_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
    )
    if lr[0] == EvalOutcomeKind.error_poisoned:
        return EvalResult.failed(lr[3])
    if lr[0] == EvalOutcomeKind.symbolic:
        return EvalResult.ok(
            PValue.symbolic_param_expr(
                expr_store.intern(
                    ParamExprNode.param_list_reduce(
                        acc_e, src_eid, reducer_eid, res_tid
                    )
                )
            )
        )
    var idx_tid = type_arena.intern(TypeKind.mlir_index_type())
    var acc_val = ir.value
    for i in range(len(lr[2])):
        if not ctx.budget.consume_step():
            if ctx.budget.was_cancelled:
                return EvalResult.failed(DiagId.INVALID)
            var did = ctx._emit_diag(
                diag,
                "comptime-step-limit",
                span,
                "parameter list reduce exceeded comptime step limit",
            )
            return EvalResult.failed(did)
        var rargs = List[ParamExprId]()
        rargs.append(acc_e)
        rargs.append(lr[2][i])
        if include_idx:
            rargs.append(expr_store.make_int(Int64(i), idx_tid))
        var rr = _apply_combinator_mapper(
            reducer_eid,
            ImmSpan(rargs),
            res_tid,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
        )
        if rr.kind == EvalOutcomeKind.error_poisoned:
            return rr^
        acc_val = rr.value
        acc_e = _pvalue_to_param_expr(expr_store, acc_val)
    return EvalResult.ok(acc_val)


def eval_param_list_reverse(
    src_eid: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    var lr = _eval_to_param_list_elems(
        src_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
    )
    if lr[0] == EvalOutcomeKind.error_poisoned:
        return EvalResult.failed(lr[3])
    if lr[0] == EvalOutcomeKind.symbolic:
        return EvalResult.ok(PValue.symbolic_param_expr(src_eid))
    var rev = List[ParamExprId](capacity=len(lr[2]))
    for i in range(len(lr[2]) - 1, -1, -1):
        rev.append(lr[2][i])
    return EvalResult.ok(
        PValue.param_list_val(lr[1], expr_store.push_args(ImmSpan(rev)))
    )


def eval_param_list_slice(
    src_eid: ParamExprId,
    start_eid: ParamExprId,
    end_eid: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    var lr = _eval_to_param_list_elems(
        src_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
    )
    if lr[0] == EvalOutcomeKind.error_poisoned:
        return EvalResult.failed(lr[3])
    var sr = eval_param_expr_with_inliner(
        start_eid,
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
    if sr.kind == EvalOutcomeKind.error_poisoned:
        return sr^
    var er = eval_param_expr_with_inliner(
        end_eid,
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
    if er.kind == EvalOutcomeKind.error_poisoned:
        return er^
    if lr[0] == EvalOutcomeKind.folded:
        if case .int_val(s_v, _) = sr.value:
            if case .int_val(e_v, _) = er.value:
                var n = Int64(len(lr[2]))
                if s_v < 0 or e_v < 0 or e_v > n:
                    var did = ctx._emit_diag(
                        diag,
                        "param-list-oob",
                        span,
                        "parameter list slice ["
                        + String(s_v)
                        + ":"
                        + String(e_v)
                        + "] out of bounds for length "
                        + String(n),
                    )
                    return EvalResult.failed(did)
                var out = List[ParamExprId]()
                if s_v <= e_v:
                    for i in range(Int(s_v), Int(e_v)):
                        out.append(lr[2][i])
                return EvalResult.ok(
                    PValue.param_list_val(
                        lr[1], expr_store.push_args(ImmSpan(out))
                    )
                )
    return EvalResult.ok(PValue.symbolic_param_expr(src_eid))


def eval_param_list_any(
    src_eid: ParamExprId,
    pred_eid: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    var lr = _eval_to_param_list_elems(
        src_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
    )
    if lr[0] == EvalOutcomeKind.error_poisoned:
        return EvalResult.failed(lr[3])
    if lr[0] == EvalOutcomeKind.symbolic:
        return EvalResult.ok(PValue.symbolic_param_expr(src_eid))
    var bool_tid = type_arena.intern(TypeKind.mlir_int_type(1, False))
    var saw_unknown = False
    for i in range(len(lr[2])):
        var pargs: List[ParamExprId] = [lr[2][i]]
        var pr = _apply_combinator_mapper(
            pred_eid,
            ImmSpan(pargs),
            bool_tid,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
        )
        if pr.kind == EvalOutcomeKind.error_poisoned:
            return pr^
        var v = prove_bool_expr(
            ctx, type_arena, expr_store, origin_arena, trait_arena, pr.value
        )
        if v == TriBool.yes:
            return EvalResult.ok(PValue.bool_val(True))
        if v == TriBool.unknown:
            saw_unknown = True
    if saw_unknown:
        return EvalResult.ok(PValue.symbolic_param_expr(src_eid))
    return EvalResult.ok(PValue.bool_val(False))


def eval_param_list_all(
    src_eid: ParamExprId,
    pred_eid: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    var lr = _eval_to_param_list_elems(
        src_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
    )
    if lr[0] == EvalOutcomeKind.error_poisoned:
        return EvalResult.failed(lr[3])
    if lr[0] == EvalOutcomeKind.symbolic:
        return EvalResult.ok(PValue.symbolic_param_expr(src_eid))
    var bool_tid = type_arena.intern(TypeKind.mlir_int_type(1, False))
    var saw_unknown = False
    for i in range(len(lr[2])):
        var pargs: List[ParamExprId] = [lr[2][i]]
        var pr = _apply_combinator_mapper(
            pred_eid,
            ImmSpan(pargs),
            bool_tid,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
        )
        if pr.kind == EvalOutcomeKind.error_poisoned:
            return pr^
        var v = prove_bool_expr(
            ctx, type_arena, expr_store, origin_arena, trait_arena, pr.value
        )
        if v == TriBool.no:
            return EvalResult.ok(PValue.bool_val(False))
        if v == TriBool.unknown:
            saw_unknown = True
    if saw_unknown:
        return EvalResult.ok(PValue.symbolic_param_expr(src_eid))
    return EvalResult.ok(PValue.bool_val(True))


def eval_param_list_contains(
    src_eid: ParamExprId,
    needle_eid: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> EvalResult:
    var lr = _eval_to_param_list_elems(
        src_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
    )
    if lr[0] == EvalOutcomeKind.error_poisoned:
        return EvalResult.failed(lr[3])
    var nr = eval_param_expr_with_inliner(
        needle_eid,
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
    if nr.kind == EvalOutcomeKind.error_poisoned:
        return nr^
    if lr[0] == EvalOutcomeKind.symbolic:
        return EvalResult.ok(PValue.symbolic_param_expr(src_eid))
    var n_pe = _pvalue_to_param_expr(expr_store, nr.value)
    for i in range(len(lr[2])):
        var er = eval_param_expr_with_inliner(
            lr[2][i],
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
        if er.kind == EvalOutcomeKind.error_poisoned:
            return er^
        if case .type_val(nt) = nr.value:
            if case .type_val(et) = er.value:
                var memo = Dict[UInt64, Bool]()
                if unify_types(
                    ctx, type_arena, expr_store, origin_arena, nt, et, memo
                ):
                    return EvalResult.ok(PValue.bool_val(True))
                continue
        var e_pe = _pvalue_to_param_expr(expr_store, er.value)
        if e_pe == n_pe or ctx.assumptions.are_identical_under_assumptions(
            e_pe, n_pe
        ):
            return EvalResult.ok(PValue.bool_val(True))
    return EvalResult.ok(PValue.bool_val(False))


def eval_param_list_all_conforms_to(
    src_eid: ParamExprId,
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
) -> EvalResult:
    var dummy_constraints = ConstraintArena()
    var dummy_decls = DeclArena()
    return eval_param_list_all_conforms_to(
        src_eid,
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


def eval_param_list_all_conforms_to(
    src_eid: ParamExprId,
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
) -> EvalResult:
    var lr = _eval_to_param_list_elems(
        src_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
    )
    if lr[0] == EvalOutcomeKind.error_poisoned:
        return EvalResult.failed(lr[3])
    var ct = type_arena.resolve_canonical(trait_tid)
    if lr[0] == EvalOutcomeKind.symbolic:
        if case .trait_type(tref) = type_arena.get(ct).kind:
            return EvalResult.ok(
                PValue.symbolic_param_expr(
                    expr_store.intern(
                        ParamExprNode.type_conforms_to_trait(src_eid, tref)
                    )
                )
            )
        return EvalResult.ok(PValue.symbolic_param_expr(src_eid))

    var acc = TriBool.yes
    for i in range(len(lr[2])):
        var er = eval_param_expr_with_inliner(
            lr[2][i],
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
        if er.kind == EvalOutcomeKind.error_poisoned:
            return er^
        var etid_opt: Optional[TypeId] = None
        if case .type_val(etid) = er.value:
            etid_opt = etid
        elif case .singleton_val(etid) = er.value:
            etid_opt = etid
        if etid_opt:
            var sv = check_trait_type_conformance(
                etid_opt.value(),
                ct,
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
            acc = acc.logical_and(sv)
            if acc == TriBool.no:
                return EvalResult.ok(PValue.bool_val(False))
        else:
            acc = TriBool.unknown
    if acc == TriBool.yes:
        return EvalResult.ok(PValue.bool_val(True))
    if case .trait_type(tref) = type_arena.get(ct).kind:
        return EvalResult.ok(
            PValue.symbolic_param_expr(
                expr_store.intern(
                    ParamExprNode.type_conforms_to_trait(src_eid, tref)
                )
            )
        )
    return EvalResult.ok(PValue.symbolic_param_expr(src_eid))


def expand_unpacked_args(
    args: ImmSpan[ParamExprId, _],
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> Tuple[List[ParamExprId], Optional[DiagId]]:
    """Splices `ParamExprNode.unpacked(inner)` (`*Ts` / `*vals`) inline into surrounding arg lists.
    """
    var out = List[ParamExprId]()
    for i in range(len(args)):
        var a = args[i]
        if a.is_valid() and Int(a.raw) < len(expr_store.nodes):
            if case .unpacked(inner) = expr_store.nodes[Int(a.raw)]:
                var lr = _eval_to_param_list_elems(
                    inner,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    inliner,
                    diag,
                    span,
                )
                if lr[0] == EvalOutcomeKind.error_poisoned:
                    return (List[ParamExprId](), lr[3])
                if lr[0] == EvalOutcomeKind.folded:
                    for j in range(len(lr[2])):
                        out.append(lr[2][j])
                    continue
        out.append(a)
    return (out^, None)


# ==============================================================================
# 2. VariadicList & VariadicPack (MOCO-5418 Disjoint Per-Index Origins)
# ==============================================================================


def validate_variadic_pack_index(
    is_runtime_idx: Bool,
    span: FileSpan,
    mut diag: DiagnosticEngine,
) -> Optional[DiagId]:
    """Rejects runtime `Int` indexing into `VariadicPack` with `[variadic-pack-runtime-index]`.
    """
    if is_runtime_idx:
        return diag.emit(
            "variadic-pack-runtime-index",
            span,
            (
                "cannot index VariadicPack with runtime Int; use 'comptime for'"
                " or parameter index '__getitem_param__'"
            ),
        )
    return None


def variadic_pack_getitem_param(
    elem_types: ImmSpan[TypeId, _],
    pack_origin: OriginId,
    addr_space: UInt32,
    idx: Int64,
    mut type_arena: TypeArena,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> TypeId:
    """`VariadicPack.__getitem_param__[i]` preserving `Self.origin` (`09` §3.7 #2).
    """
    if idx < 0 or idx >= Int64(len(elem_types)):
        var did = diag.emit(
            "param-list-oob",
            span,
            "VariadicPack index "
            + String(idx)
            + " out of bounds for length "
            + String(len(elem_types)),
        )
        return type_arena.make_error_type(did)
    return type_arena.intern(
        TypeKind.ref_type(elem_types[Int(idx)], pack_origin, addr_space)
    )


def variadic_pack_element_origin_pe(
    mut origin_arena: OriginArena,
    pack_origin: OriginId,
    elem_idx_pe: ParamExprId,
    mutability: OriginMutability,
) -> OriginId:
    """MOCO-5418: first-class Layer 4 `OriginNode.origin_element` projection for
    variadic pack and tuple elements (both concrete and symbolic indices).
    """
    try:
        var elem = origin_arena.intern_element(pack_origin, elem_idx_pe)
        return origin_arena.intern_mut_cast(elem, mutability)
    except err:
        _ = err
        return pack_origin


def variadic_pack_element_origin(
    mut origin_arena: OriginArena,
    mut expr_store: ParamExprStore,
    mut type_arena: TypeArena,
    pack_origin: OriginId,
    elem_idx: UInt32,
    mutability: OriginMutability,
) -> OriginId:
    """MOCO-5418: per-index disjoint `OriginNode.origin_element` projection for
    concrete-index variadic pack / tuple elements (`0 : index`, `1 : index`, ...).
    """
    var idx_tid = type_arena.intern(TypeKind.mlir_index_type())
    var idx_pe = expr_store.make_int(Int64(elem_idx), idx_tid)
    return variadic_pack_element_origin_pe(
        origin_arena, pack_origin, idx_pe, mutability
    )


# ==============================================================================
# 3. reflect[T] (All 18 ReflectOpKind Ops, 0x8000_0000 Side Table, Zero "<unknown>")
# ==============================================================================


def register_reflect_extra(
    mut ctx: EvalContext, extra: ReflectQueryExtra
) -> UInt32:
    var idx = UInt32(len(ctx.reflect_extras))
    ctx.reflect_extras.append(extra.copy())
    return REFLECT_EXTRA_TAG_BIT | (idx & REFLECT_EXTRA_INDEX_MASK)


def resolve_reflect_extra(
    op: ReflectOpKind, aux_idx: UInt32, ctx: EvalContext
) -> ReflectQueryExtra:
    if aux_idx != 0xFFFF_FFFF and (aux_idx & REFLECT_EXTRA_TAG_BIT) != 0:
        var idx = Int(aux_idx & REFLECT_EXTRA_INDEX_MASK)
        if idx < len(ctx.reflect_extras):
            return ctx.reflect_extras[idx].copy()
    if op == ReflectOpKind.type_name:
        return ReflectQueryExtra(
            0xFFFF_FFFF, 0, ParamExprId.INVALID, aux_idx != 0
        )
    if (
        op == ReflectOpKind.annotation_value
        or op == ReflectOpKind.annotation_type
    ):
        if (aux_idx & REFLECT_RAW_HAS_FIELD_BIT) != 0:
            var fidx = (aux_idx >> 16) & 0x3FFF
            var aidx = aux_idx & 0xFFFF
            return ReflectQueryExtra(fidx, aidx, ParamExprId.INVALID, False)
        return ReflectQueryExtra(
            0xFFFF_FFFF, aux_idx, ParamExprId.INVALID, False
        )
    return ReflectQueryExtra(aux_idx, 0, ParamExprId.INVALID, False)


def _align_up_u64(offset: UInt64, align: UInt64) -> UInt64:
    if align <= 1:
        return offset
    var rem = offset % align
    if rem == 0:
        return offset
    return offset + (align - rem)


def format_base_type_name(
    tid: TypeId,
    dm: DeclMaterializer,
    qualified_builtins: Bool = False,
) -> String:
    """Canonical Mojo base type name; NEVER returns `<unknown>`."""
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return "__mlir_type.invalid"
    var k = dm.arenas.types.get(ct).kind
    match k:
        case .struct_type(did, _):
            if dm.arenas.decls.is_valid_id(did):
                var e = dm.arenas.decls.get_entry(did).copy()
                var base = String(dm.arenas.interner.resolve_ref(e.name_sym))
                if base.byte_length() > 0:
                    return base^
            return "struct"
        case .trait_type(tr):
            if tr.is_valid() and Int(tr.raw) < Int(dm.arenas.traits.count()):
                var td = dm.arenas.traits.get(tr).decl
                if dm.arenas.decls.is_valid_id(td):
                    var tn = String(
                        dm.arenas.interner.resolve_ref(
                            dm.arenas.decls.get_entry(td).name_sym
                        )
                    )
                    if tn.byte_length() > 0:
                        return tn^
            return "Trait"
        case .trait_intersection(_):
            return "TraitIntersection"
        case .kgen_struct_type(_, _, _, _):
            return "kgen_struct"
        case .some_trait(_):
            return "Some"
        case .fn_type(_, _, _, _):
            return "fn"
        case .fn_literal(did, _):
            if dm.arenas.decls.is_valid_id(did):
                return String(
                    dm.arenas.interner.resolve_ref(
                        dm.arenas.decls.get_entry(did).name_sym
                    )
                )
            return "fn_literal"
        case .generator_type(_, _, _):
            return "Generator"
        case .func_gen_type_builder(_, _, _, _, _, _):
            return "FuncGenTypeBuilder"
        case .type_signature(_):
            return "TypeSignature"
        case .tuple_type(_):
            return "Tuple"
        case .ref_type(_, _, _):
            return "ref"
        case .ref_pack(_, _, _):
            return "VariadicPack"
        case .meta_type(_):
            return "MetaType"
        case .type_type():
            return "AnyType"
        case .non_struct_type():
            return "NonStructType"
        case .origin_type(_):
            return "Origin"
        case .origin_set_type():
            return "OriginSet"
        case .param_index_type(d, idx):
            return "ParamIndex_" + String(d) + "_" + String(idx)
        case .param_decl_type(did):
            if dm.arenas.decls.is_valid_id(did):
                var n = String(
                    dm.arenas.interner.resolve_ref(
                        dm.arenas.decls.get_entry(did).name_sym
                    )
                )
                if n.byte_length() > 0:
                    return n^
            return "ParamDecl"
        case .type_projection(_, md, _):
            if dm.arenas.decls.is_valid_id(md):
                return String(
                    dm.arenas.interner.resolve_ref(
                        dm.arenas.decls.get_entry(md).name_sym
                    )
                )
            return "TypeProjection"
        case .simd_type(_, _):
            return "std.builtin.simd.SIMD" if qualified_builtins else "SIMD"
        case .pointer_type(_, _, _):
            return "Pointer"
        case .variant_type(_):
            return "Variant"
        case .untagged_union_type(_):
            return "UntaggedUnion"
        case .param_list_type(_):
            return "ParameterList"
        case .module_type(_):
            return "Module"
        case .dtype_type():
            return "DType"
        case .string_type():
            return "!kgen.string"
        case .none_type():
            return "NoneType"
        case .never_type():
            return "Never"
        case .ellipsis_type():
            return "EllipsisType"
        case .target_type():
            return "!kgen.target"
        case .build_info_type():
            return "!kgen.build_info"
        case .mlir_index_type():
            return "__mlir_type.index"
        case .mlir_int_type(w, s):
            var prefix = "__mlir_type.si" if s else "__mlir_type.i"
            return prefix + String(w)
        case .pop_int_literal_type():
            return "IntLiteral"
        case .pop_float_literal_type():
            return "FloatLiteral"
        case .pop_array_type(_, _):
            return "!pop.array"
        case .pop_union_type(_):
            return "!pop.union"
        case .mlir_deferred_type(sym):
            var s = String(dm.arenas.interner.resolve_ref(sym))
            return s^ if s.byte_length() > 0 else String("__mlir_type.deferred")
        case .mlir_opaque_type(sym):
            var s = String(dm.arenas.interner.resolve_ref(sym))
            return s^ if s.byte_length() > 0 else String("__mlir_type.opaque")
        case .error_type(_):
            return "ErrorType"


def format_type_name(
    tid: TypeId,
    dm: DeclMaterializer,
    expr_store: ParamExprStore,
    qualified_builtins: Bool = False,
    depth: Int = 0,
) -> String:
    if depth > 12:
        return format_base_type_name(tid, dm, qualified_builtins)
    var ct = dm.arenas.types.resolve_canonical(tid)
    var base = format_base_type_name(ct, dm, qualified_builtins)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return base^
    var k = dm.arenas.types.get(ct).kind
    if case .struct_type(_, pspan) = k:
        if pspan.count == 0:
            return base^
        var pv = dm.arenas.types.param_slice_view(pspan)
        var out = base + "["
        for i in range(len(pv)):
            if i > 0:
                out += ", "
            var pe = pv[i]
            if pe.is_valid() and Int(pe.raw) < len(expr_store.nodes):
                if case .value(pvv) = expr_store.nodes[Int(pe.raw)]:
                    if case .type_val(pt) = pvv:
                        out += format_type_name(
                            pt, dm, expr_store, qualified_builtins, depth + 1
                        )
                        continue
                    elif case .int_val(iv, _) = pvv:
                        out += String(iv)
                        continue
                    elif case .bool_val(bv) = pvv:
                        out += "True" if bv else "False"
                        continue
            out += "_"
        return out + "]"
    if case .tuple_type(tspan) = k:
        var tv = dm.arenas.types.type_slice_view(tspan)
        var out = String("Tuple[")
        for i in range(len(tv)):
            if i > 0:
                out += ", "
            out += format_type_name(
                tv[i], dm, expr_store, qualified_builtins, depth + 1
            )
        return out + "]"
    return base^


def _unwrap_decl_import_variadics(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    in_d: DeclId,
    span: FileSpan,
) -> DeclId:
    return unwrap_import_decl(dm, diag, in_d, span)


def _push_struct_param_frame(
    s_decl: DeclId,
    p_args: List[ParamExprId],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut inliner: ApplyInlinerMemo,
    span: FileSpan,
) -> Tuple[Bool, Int]:
    if len(p_args) == 0 or not dm.arenas.decls.is_valid_id(s_decl):
        return (False, 0)
    if not dm.arenas.decls.has_signature(s_decl):
        try:
            _ = dm.resolve_decl_signature(diag, s_decl, span)
        except:
            pass
    if not dm.arenas.decls.has_signature(s_decl):
        return (False, 0)
    var ssig = dm.arenas.decls.get_signature(s_decl).copy()
    var pdecls_v = dm.arenas.decls.decl_ids_view(ssig.param_decls)
    var pdecls = List[DeclId](capacity=len(pdecls_v))
    for pi in range(len(pdecls_v)):
        pdecls.append(pdecls_v[pi])
    if len(pdecls) == 0:
        return (False, 0)
    var fdepth = ctx.push_frame()
    var n_bind = len(pdecls) if len(pdecls) < len(p_args) else len(p_args)
    for pi in range(n_bind):
        var pev = eval_param_expr_with_inliner(
            p_args[pi],
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            inliner,
            diag,
            span,
            emit_div_zero_error=False,
        )
        var bval = (
            pev.value if pev.kind
            != EvalOutcomeKind.error_poisoned else PValue.symbolic_param_expr(
                p_args[pi]
            )
        )
        if case .type_val(tv) = bval:
            bval = PValue.type_val(
                _substitute_bound_type_for_reflect(
                    tv, ctx, dm, diag, inliner, span
                )
            )
        elif case .singleton_val(tv) = bval:
            bval = PValue.singleton_val(
                _substitute_bound_type_for_reflect(
                    tv, ctx, dm, diag, inliner, span
                )
            )
        ctx.bind_decl(pdecls[pi], bval)
        var psym = dm.arenas.decls.get_entry(pdecls[pi]).name_sym
        if psym != 0:
            ctx.bind_local(psym, bval)
    return (True, fdepth)


def sizeof_alignof_type(
    tid: TypeId,
    target_desc: TargetDescriptor,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    depth: Int = 0,
) -> Optional[Tuple[UInt64, UInt64]]:
    """Computes target-dependent (size_bytes, align_bytes) or None if symbolic.
    """
    var ctx = EvalContext()
    var inliner = ApplyInlinerMemo()
    return sizeof_alignof_type_with_ctx(
        tid, target_desc, dm, diag, ctx, inliner, depth
    )


def _dtype_code_byte_size_variadics(dt: UInt16, ptr_bytes: UInt64) -> UInt64:
    """Byte width of a canonical KGEN `DType` code (0 if unknown)."""
    if dt == 1:
        return UInt64(1)
    if dt == 3 or dt == 4:
        return ptr_bytes
    if dt == 128 or dt == 130 or dt == 132 or dt == 134 or dt == 135:
        return UInt64(1)
    if dt == 136 or dt == 137:
        return UInt64(2)
    if dt == 138 or dt == 139:
        return UInt64(4)
    if dt == 140 or dt == 141:
        return UInt64(8)
    if dt == 142 or dt == 143:
        return UInt64(16)
    if dt == 144 or dt == 145:
        return UInt64(32)
    if dt >= 70 and dt <= 78:
        return UInt64(1)
    if dt == 79 or dt == 80:
        return UInt64(2)
    if dt == 81:
        return UInt64(4)
    if dt == 82:
        return UInt64(8)
    return UInt64(0)


def _pe_to_dtype_code_variadics(
    pe: ParamExprId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut inliner: ApplyInlinerMemo,
) -> Optional[UInt16]:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return None
    var _sp_dt = diag.begin_spec_scope()
    var ev = eval_param_expr_with_inliner(
        pe,
        ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        inliner,
        diag,
        FileSpan.INVALID,
        emit_div_zero_error=False,
    )
    diag.end_spec_scope_rollback(_sp_dt)
    if ev.kind == EvalOutcomeKind.error_poisoned:
        return None
    if case .dtype_val(dt) = ev.value:
        return dt
    if case .struct_val(sv_tid, fspan) = ev.value:
        if dm.arenas.types.is_std_dtype_type(sv_tid):
            var fv = dm.arenas.param_exprs._snapshot_args(fspan)
            if (
                len(fv) == 1
                and fv[0].is_valid()
                and Int(fv[0].raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .value(.dtype_val(dt2)) = dm.arenas.param_exprs.nodes[
                    Int(fv[0].raw)
                ]:
                    return dt2
    return None


def _pe_to_int64_variadics(
    pe: ParamExprId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut inliner: ApplyInlinerMemo,
) -> Optional[Int64]:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return None
    var _sp_i64 = diag.begin_spec_scope()
    var ev = eval_param_expr_with_inliner(
        pe,
        ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        inliner,
        diag,
        FileSpan.INVALID,
        emit_div_zero_error=False,
    )
    diag.end_spec_scope_rollback(_sp_i64)
    if ev.kind == EvalOutcomeKind.error_poisoned:
        return None
    if case .int_val(iv, _) = ev.value:
        return iv
    if case .struct_val(sv_tid, fspan) = ev.value:
        if dm.arenas.types.is_std_int_or_simd_type(sv_tid):
            var fv = dm.arenas.param_exprs._snapshot_args(fspan)
            if (
                len(fv) == 1
                and fv[0].is_valid()
                and Int(fv[0].raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .value(.int_val(iv2, _)) = dm.arenas.param_exprs.nodes[
                    Int(fv[0].raw)
                ]:
                    return iv2
    return None


def sizeof_alignof_type_with_ctx(
    tid: TypeId,
    target_desc: TargetDescriptor,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut inliner: ApplyInlinerMemo,
    depth: Int = 0,
) -> Optional[Tuple[UInt64, UInt64]]:
    """Computes target-dependent (size_bytes, align_bytes) with active EvalContext.
    """
    if depth > 16:
        return None
    var ptr_bytes = UInt64(target_desc.pointer_bitwidth // 8)
    if ptr_bytes == 0:
        ptr_bytes = 8
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    ct = _substitute_bound_type_for_reflect(
        ct, ctx, dm, diag, inliner, FileSpan.INVALID
    )
    ct = dm.arenas.types.resolve_canonical(ct)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    match dm.arenas.types.get(ct).kind:
        case .mlir_index_type() | .pointer_type(_, _, _) | .ref_type(_, _, _):
            return Optional[Tuple[UInt64, UInt64]]((ptr_bytes, ptr_bytes))
        case .simd_type(dt_e, sz_e):
            var dt_e_v = dt_e
            var sz_e_v = sz_e
            if case .some(dt_code) = _pe_to_dtype_code_variadics(
                dt_e_v, dm, diag, ctx, inliner
            ):
                if case .some(sz_v) = _pe_to_int64_variadics(
                    sz_e_v, dm, diag, ctx, inliner
                ):
                    var elem_b = _dtype_code_byte_size_variadics(
                        dt_code, ptr_bytes
                    )
                    if (
                        elem_b > 0
                        and sz_v > 0
                        and UInt64(sz_v) <= (UInt64(1) << 62) // elem_b
                    ):
                        var total_b = elem_b * UInt64(sz_v)
                        var align_b = UInt64(1)
                        while align_b < total_b and align_b < (UInt64(1) << 63):
                            align_b *= 2
                        return Optional[Tuple[UInt64, UInt64]](
                            (total_b, align_b)
                        )
            return None
        case .mlir_int_type(w, _):
            var bytes = (UInt64(w) + 7) // 8
            if bytes == 0:
                bytes = 1
            var align = UInt64(1)
            while align < bytes and align < ptr_bytes:
                align *= 2
            return Optional[Tuple[UInt64, UInt64]]((bytes, align))
        case .none_type() | .never_type() | .origin_type(
            _
        ) | .origin_set_type():
            return Optional[Tuple[UInt64, UInt64]]((UInt64(0), UInt64(1)))
        case .dtype_type():
            return Optional[Tuple[UInt64, UInt64]]((UInt64(1), UInt64(1)))
        case .string_type():
            return Optional[Tuple[UInt64, UInt64]]((ptr_bytes * 3, ptr_bytes))
        case .tuple_type(tspan):
            var tv = dm.arenas.types.type_slice_view(tspan)
            var tlist = List[TypeId](capacity=len(tv))
            for i in range(len(tv)):
                tlist.append(tv[i])
            var off: UInt64 = 0
            var max_a: UInt64 = 1
            for i in range(len(tlist)):
                var sa = sizeof_alignof_type_with_ctx(
                    tlist[i], target_desc, dm, diag, ctx, inliner, depth + 1
                )
                if not sa:
                    return None
                var fsz = sa.value()[0]
                var fal = sa.value()[1]
                if fal > max_a:
                    max_a = fal
                off = _align_up_u64(off, fal) + fsz
            return Optional[Tuple[UInt64, UInt64]](
                (_align_up_u64(off, max_a), max_a)
            )
        case .struct_type(did, pspan):
            var st_did = did
            var st_pspan = pspan
            var s_decl = _unwrap_decl_import_variadics(
                dm, diag, st_did, FileSpan.INVALID
            )
            var p_args = List[ParamExprId]()
            var pv = dm.arenas.types.param_slice_view(st_pspan)
            for pi in range(len(pv)):
                p_args.append(pv[pi])
            if not dm.arenas.decls.is_valid_id(s_decl):
                return None
            if len(p_args) >= 2 and dm.arenas.std_symbols.is_kind(
                s_decl, StdSymbolKind.simd
            ):
                if case .some(dt_code_s) = _pe_to_dtype_code_variadics(
                    p_args[0], dm, diag, ctx, inliner
                ):
                    if case .some(sz_v_s) = _pe_to_int64_variadics(
                        p_args[1], dm, diag, ctx, inliner
                    ):
                        var elem_b_s = _dtype_code_byte_size_variadics(
                            dt_code_s, ptr_bytes
                        )
                        if (
                            elem_b_s > 0
                            and sz_v_s > 0
                            and UInt64(sz_v_s) <= (UInt64(1) << 62) // elem_b_s
                        ):
                            var total_b_s = elem_b_s * UInt64(sz_v_s)
                            var align_b_s = UInt64(1)
                            while align_b_s < total_b_s and align_b_s < (
                                UInt64(1) << 63
                            ):
                                align_b_s *= 2
                            return Optional[Tuple[UInt64, UInt64]](
                                (total_b_s, align_b_s)
                            )
            if not dm.arenas.decls.get_entry(s_decl).resolvedness.at_least(
                DeclResolvedness.body
            ):
                try:
                    _ = dm.materialize_decl_body(diag, s_decl)
                except:
                    return None
            if not dm.arenas.decls.has_body(s_decl):
                return None
            var body = dm.arenas.decls.get_body(s_decl).copy()
            var ch = dm.arenas.decls.decl_ids_view(body.child_decls)
            var field_decls = List[DeclId]()
            for ci in range(len(ch)):
                if (
                    dm.arenas.decls.get_entry(ch[ci]).kind
                    == DeclKind.field_decl
                ):
                    field_decls.append(ch[ci])
            var repl = IndexParameterReplacer.full(ImmSpan(p_args))
            var frame_info = _push_struct_param_frame(
                s_decl, p_args, dm, diag, ctx, inliner, FileSpan.INVALID
            )
            var off: UInt64 = 0
            var max_a: UInt64 = 1
            for fi in range(len(field_decls)):
                var fd = field_decls[fi]
                if not dm.arenas.decls.has_signature(fd):
                    try:
                        _ = dm.resolve_decl_signature(diag, fd)
                    except:
                        pass
                var ftid = dm.arenas.decls.get_signature(
                    fd
                ).type_id if dm.arenas.decls.has_signature(
                    fd
                ) else TypeId.INVALID
                if len(p_args) > 0 and ftid.is_valid():
                    var _sp_rep = diag.begin_spec_scope()
                    ftid = repl.replace_type(
                        ftid,
                        dm.arenas.param_exprs,
                        dm.arenas.types,
                        dm.arenas.origins,
                        dm.arenas.constraints,
                        diag,
                        FileSpan.INVALID,
                    )
                    diag.end_spec_scope_rollback(_sp_rep)
                if ftid.is_valid():
                    ftid = _substitute_bound_type_for_reflect(
                        ftid, ctx, dm, diag, inliner, FileSpan.INVALID
                    )
                var sa = sizeof_alignof_type_with_ctx(
                    ftid, target_desc, dm, diag, ctx, inliner, depth + 1
                )
                if not sa:
                    if frame_info[0]:
                        ctx.pop_frame(frame_info[1])
                    return None
                var fsz = sa.value()[0]
                var fal = sa.value()[1]
                if fal > max_a:
                    max_a = fal
                off = _align_up_u64(off, fal) + fsz
            if frame_info[0]:
                ctx.pop_frame(frame_info[1])
            return Optional[Tuple[UInt64, UInt64]](
                (_align_up_u64(off, max_a), max_a)
            )
        case _:
            return None


def _collect_struct_fields_substituted(
    struct_tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut inliner: ApplyInlinerMemo,
    span: FileSpan,
) -> Tuple[Bool, List[Tuple[UInt32, TypeId]], DiagId]:
    var ct = dm.arenas.types.resolve_canonical(struct_tid)
    var did = DeclId.INVALID
    var p_args = List[ParamExprId]()
    if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
        if case .struct_type(sd, pspan) = dm.arenas.types.get(ct).kind:
            var st_sd = sd
            var st_pspan = pspan
            did = _unwrap_decl_import_variadics(dm, diag, st_sd, span)
            var pv = dm.arenas.types.param_slice_view(st_pspan)
            for pi in range(len(pv)):
                p_args.append(pv[pi])
    if not did.is_valid():
        var edid = ctx._emit_diag(
            diag,
            "reflect-not-struct",
            span,
            "reflection field query requires a struct type",
        )
        return (False, List[Tuple[UInt32, TypeId]](), edid)

    var e = dm.arenas.decls.get_entry(did).copy()
    if (
        e.kind != DeclKind.struct_decl
        and e.kind != DeclKind.enum_decl
        and e.kind != DeclKind.union_decl
    ):
        var edid = ctx._emit_diag(
            diag,
            "reflect-not-struct",
            span,
            "reflection field query requires a struct type",
        )
        return (False, List[Tuple[UInt32, TypeId]](), edid)

    if not e.resolvedness.at_least(DeclResolvedness.signature):
        try:
            _ = dm.resolve_decl_signature(diag, did, span)
        except:
            pass
    if not e.resolvedness.at_least(DeclResolvedness.body):
        try:
            _ = dm.materialize_decl_body(diag, did, span)
        except:
            pass
    var out = List[Tuple[UInt32, TypeId]]()
    if not dm.arenas.decls.has_body(did):
        return (True, out^, DiagId.INVALID)

    var body = dm.arenas.decls.get_body(did).copy()
    var ch = dm.arenas.decls.decl_ids_view(body.child_decls)
    var fdecls = List[DeclId]()
    for ci in range(len(ch)):
        if dm.arenas.decls.get_entry(ch[ci]).kind == DeclKind.field_decl:
            fdecls.append(ch[ci])
    var repl = IndexParameterReplacer.full(ImmSpan(p_args))
    var frame_info = _push_struct_param_frame(
        did, p_args, dm, diag, ctx, inliner, span
    )
    for fi in range(len(fdecls)):
        var fd = fdecls[fi]
        if not dm.arenas.decls.has_signature(fd):
            try:
                _ = dm.resolve_decl_signature(diag, fd, span)
            except:
                pass
        var fe = dm.arenas.decls.get_entry(fd).copy()
        var ftid = dm.arenas.decls.get_signature(
            fd
        ).type_id if dm.arenas.decls.has_signature(fd) else TypeId.INVALID
        if len(p_args) > 0 and ftid.is_valid():
            ftid = repl.replace_type(
                ftid,
                dm.arenas.param_exprs,
                dm.arenas.types,
                dm.arenas.origins,
                dm.arenas.constraints,
                diag,
                span,
            )
        if ftid.is_valid():
            ftid = _substitute_bound_type_for_reflect(
                ftid, ctx, dm, diag, inliner, span
            )
        out.append((fe.name_sym, ftid))
    if frame_info[0]:
        ctx.pop_frame(frame_info[1])
    return (True, out^, DiagId.INVALID)


def _extract_fn_metadata(
    tid: TypeId, dm: DeclMaterializer
) -> Optional[FnMetadata]:
    var cur = dm.arenas.types.resolve_canonical(tid)
    if not cur.is_valid() or Int(cur.raw) >= Int(dm.arenas.types.count()):
        return None
    var tkind = dm.arenas.types.get(cur).kind
    if case .fn_type(_, _, _, meta_idx) = tkind:
        return dm.arenas.types.fn_metadata(meta_idx)
    if case .generator_type(_, body_tid, _) = tkind:
        var bt = dm.arenas.types.resolve_canonical(body_tid)
        if bt.is_valid() and Int(bt.raw) < Int(dm.arenas.types.count()):
            if case .fn_type(_, _, _, meta_idx) = dm.arenas.types.get(bt).kind:
                return dm.arenas.types.fn_metadata(meta_idx)
    if case .fn_literal(did, _) = tkind:
        if dm.arenas.decls.has_signature(did):
            var ft = dm.arenas.types.resolve_canonical(
                dm.arenas.decls.get_signature(did).type_id
            )
            if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
                var fkind = dm.arenas.types.get(ft).kind
                if case .fn_type(_, _, _, meta_idx) = fkind:
                    return dm.arenas.types.fn_metadata(meta_idx)
                if case .generator_type(_, body_tid, _) = fkind:
                    var bt = dm.arenas.types.resolve_canonical(body_tid)
                    if bt.is_valid() and Int(bt.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .fn_type(_, _, _, meta_idx) = (
                            dm.arenas.types.get(bt).kind
                        ):
                            return dm.arenas.types.fn_metadata(meta_idx)
    return None


def _substitute_bound_type_for_reflect(
    tid: TypeId,
    mut ctx: EvalContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut inliner: ApplyInlinerMemo,
    span: FileSpan,
    depth: Int = 0,
    emit_div_zero_error: Bool = True,
) -> TypeId:
    """Unwraps bound `param_decl_type(pd)` and composite type params from `ctx` safely.
    """
    if depth > 16 or not tid.is_valid():
        return tid
    var cur = tid
    var seen = Set[TypeId]()
    var steps = 0
    while (
        steps < 16
        and cur.is_valid()
        and Int(cur.raw) < Int(dm.arenas.types.count())
    ):
        cur = dm.arenas.types.resolve_canonical(cur)
        if (
            not cur.is_valid()
            or Int(cur.raw) >= Int(dm.arenas.types.count())
            or cur in seen
        ):
            break
        seen.add(cur)
        steps += 1
        var kind = dm.arenas.types.get(cur).kind
        match kind:
            case .param_decl_type(pd):
                if case .some(bv) = ctx.lookup_decl(pd):
                    if case .type_val(bt) = bv:
                        cur = bt
                        continue
                    elif case .singleton_val(bt) = bv:
                        cur = bt
                        continue
                    elif case .symbolic_param_expr(se) = bv:
                        var ev = eval_param_expr_with_inliner(
                            se,
                            ctx,
                            dm.arenas.types,
                            dm.arenas.param_exprs,
                            dm.arenas.origins,
                            dm.arenas.traits,
                            inliner,
                            diag,
                            span,
                            emit_div_zero_error=emit_div_zero_error,
                        )
                        if ev.kind == EvalOutcomeKind.folded:
                            if case .type_val(bt) = ev.value:
                                cur = bt
                                continue
                            elif case .singleton_val(bt) = ev.value:
                                cur = bt
                                continue
                break

            case .struct_type(sd, pspan):
                if pspan.is_empty():
                    break
                var pv = dm.arenas.types.param_slice_view(pspan)
                var orig = List[ParamExprId](capacity=len(pv))
                for i in range(len(pv)):
                    orig.append(pv[i])
                var next_p = List[ParamExprId](capacity=len(orig))
                var changed = False
                for i in range(len(orig)):
                    var op_id = orig[i]
                    var ev = eval_param_expr_with_inliner(
                        op_id,
                        ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        inliner,
                        diag,
                        span,
                        emit_div_zero_error=emit_div_zero_error,
                    )
                    var new_pe = op_id
                    if ev.kind != EvalOutcomeKind.error_poisoned:
                        if case .type_val(pt) = ev.value:
                            var sub_pt = _substitute_bound_type_for_reflect(
                                pt,
                                ctx,
                                dm,
                                diag,
                                inliner,
                                span,
                                depth + 1,
                                emit_div_zero_error,
                            )
                            new_pe = dm.arenas.param_exprs.make_type(sub_pt)
                        elif case .singleton_val(pt) = ev.value:
                            var sub_pt = _substitute_bound_type_for_reflect(
                                pt,
                                ctx,
                                dm,
                                diag,
                                inliner,
                                span,
                                depth + 1,
                                emit_div_zero_error,
                            )
                            new_pe = dm.arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.singleton_val(sub_pt)
                                )
                            )
                        else:
                            new_pe = _pvalue_to_param_expr(
                                dm.arenas.param_exprs, ev.value
                            )
                    if new_pe != op_id:
                        changed = True
                    next_p.append(new_pe)
                if changed:
                    var nps = dm.arenas.types.intern_param_slice(
                        ImmSpan(next_p)
                    )
                    return dm.arenas.types.intern(TypeKind.struct_type(sd, nps))
                break

            case .tuple_type(tspan):
                if tspan.is_empty():
                    break
                var tv = dm.arenas.types.type_slice_view(tspan)
                var orig = List[TypeId](capacity=len(tv))
                for i in range(len(tv)):
                    orig.append(tv[i])
                var next_t = List[TypeId](capacity=len(orig))
                var changed = False
                for i in range(len(orig)):
                    var sub_t = _substitute_bound_type_for_reflect(
                        orig[i],
                        ctx,
                        dm,
                        diag,
                        inliner,
                        span,
                        depth + 1,
                        emit_div_zero_error,
                    )
                    if sub_t != orig[i]:
                        changed = True
                    next_t.append(sub_t)
                if changed:
                    var nts = dm.arenas.types.intern_type_slice(ImmSpan(next_t))
                    return dm.arenas.types.intern(TypeKind.tuple_type(nts))
                break

            case .ref_type(inner, roid, rmut):
                var sub_i = _substitute_bound_type_for_reflect(
                    inner,
                    ctx,
                    dm,
                    diag,
                    inliner,
                    span,
                    depth + 1,
                    emit_div_zero_error,
                )
                if sub_i != inner:
                    return dm.arenas.types.intern(
                        TypeKind.ref_type(sub_i, roid, rmut)
                    )
                break

            case .some_trait(inner):
                var sub_i = _substitute_bound_type_for_reflect(
                    inner,
                    ctx,
                    dm,
                    diag,
                    inliner,
                    span,
                    depth + 1,
                    emit_div_zero_error,
                )
                if sub_i != inner:
                    return dm.arenas.types.intern(TypeKind.some_trait(sub_i))
                break

            case .pointer_type(inner, addr_space, is_mut):
                var sub_i = _substitute_bound_type_for_reflect(
                    inner,
                    ctx,
                    dm,
                    diag,
                    inliner,
                    span,
                    depth + 1,
                    emit_div_zero_error,
                )
                if sub_i != inner:
                    return dm.arenas.types.intern(
                        TypeKind.pointer_type(sub_i, addr_space, is_mut)
                    )
                break

            case .param_list_type(inner):
                var sub_i = _substitute_bound_type_for_reflect(
                    inner,
                    ctx,
                    dm,
                    diag,
                    inliner,
                    span,
                    depth + 1,
                    emit_div_zero_error,
                )
                if sub_i != inner:
                    return dm.arenas.types.intern(
                        TypeKind.param_list_type(sub_i)
                    )
                break

            case .meta_type(inner):
                var sub_i = _substitute_bound_type_for_reflect(
                    inner,
                    ctx,
                    dm,
                    diag,
                    inliner,
                    span,
                    depth + 1,
                    emit_div_zero_error,
                )
                if sub_i != inner:
                    return dm.arenas.types.intern(TypeKind.meta_type(sub_i))
                break

            case .simd_type(dt_e, sz_e):
                var dt_ev = eval_param_expr_with_inliner(
                    dt_e,
                    ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    inliner,
                    diag,
                    span,
                    emit_div_zero_error=False,
                )
                var sz_ev = eval_param_expr_with_inliner(
                    sz_e,
                    ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    inliner,
                    diag,
                    span,
                    emit_div_zero_error=False,
                )
                var new_dt = (
                    _pvalue_to_param_expr(
                        dm.arenas.param_exprs, dt_ev.value
                    ) if dt_ev.kind
                    != EvalOutcomeKind.error_poisoned else dt_e
                )
                var new_sz = (
                    _pvalue_to_param_expr(
                        dm.arenas.param_exprs, sz_ev.value
                    ) if sz_ev.kind
                    != EvalOutcomeKind.error_poisoned else sz_e
                )
                if new_dt != dt_e or new_sz != sz_e:
                    return dm.arenas.types.intern(
                        TypeKind.simd_type(new_dt, new_sz)
                    )
                break

            case .pop_array_type(sz_e, elt_tid):
                var sz_ev = eval_param_expr_with_inliner(
                    sz_e,
                    ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    inliner,
                    diag,
                    span,
                    emit_div_zero_error=False,
                )
                var new_sz = (
                    _pvalue_to_param_expr(
                        dm.arenas.param_exprs, sz_ev.value
                    ) if sz_ev.kind
                    != EvalOutcomeKind.error_poisoned else sz_e
                )
                var sub_elt = _substitute_bound_type_for_reflect(
                    elt_tid,
                    ctx,
                    dm,
                    diag,
                    inliner,
                    span,
                    depth + 1,
                    emit_div_zero_error,
                )
                if new_sz != sz_e or sub_elt != elt_tid:
                    return dm.arenas.types.intern(
                        TypeKind.pop_array_type(new_sz, sub_elt)
                    )
                break

            case _:
                break
    return cur


def eval_reflect_query(
    op: ReflectOpKind,
    target_eid: ParamExprId,
    aux_idx: UInt32,
    result_tid: TypeId,
    mut ctx: EvalContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut inliner: ApplyInlinerMemo,
    target_desc: TargetDescriptor,
    span: FileSpan = FileSpan.INVALID,
    aux_expr: ParamExprId = ParamExprId.INVALID,
) -> EvalResult:
    """Evaluates all 18 `ReflectOpKind` ops via `0x8000_0000`-tagged `ReflectQueryExtra`.
    """
    var extra = resolve_reflect_extra(op, aux_idx, ctx)
    var eff_aux_expr = aux_expr
    var eff_aux_idx = aux_idx
    if eff_aux_expr.is_valid():
        var ax_cur = eff_aux_expr
        var ax_hops = 0
        while (
            ax_hops < 4
            and ax_cur.is_valid()
            and Int(ax_cur.raw) < len(dm.arenas.param_exprs.nodes)
        ):
            match dm.arenas.param_exprs.nodes[Int(ax_cur.raw)]:
                case (
                    .struct_extract(ab, _, _)
                    | .struct_extract_named(ab, _, _)
                    | .upcast(ab, _)
                    | .downcast(ab, _)
                ):
                    ax_cur = ab
                case _:
                    break
            ax_hops += 1
        var ar = eval_param_expr_with_inliner(
            ax_cur,
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            inliner,
            diag,
            span,
            emit_div_zero_error=False,
        )
        var is_by_name_op = (
            op == ReflectOpKind.struct_field_type_by_name
            or op == ReflectOpKind.struct_field_index_by_name
        )
        if ar.kind != EvalOutcomeKind.error_poisoned:
            if case .string_val(fs) = ar.value:
                extra.field_index = fs
                eff_aux_idx = fs
                eff_aux_expr = ParamExprId.INVALID
            elif case .int_val(fi, _) = ar.value:
                if not is_by_name_op:
                    extra.field_index = UInt32(fi)
                    eff_aux_idx = UInt32(fi)
                    eff_aux_expr = ParamExprId.INVALID
            elif case .struct_val(sv_tid, fsp) = ar.value:
                var sv_ok = False
                var sv_c = dm.arenas.types.resolve_canonical(sv_tid)
                if sv_c.is_valid() and Int(sv_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(sv_sd_r, _) = dm.arenas.types.get(
                        sv_c
                    ).kind:
                        var sv_sd = dm.import_resolved_target.find(
                            sv_sd_r
                        ).or_else(sv_sd_r)
                        var sv_k = dm.arenas.std_symbols.kind_of_decl(sv_sd)
                        if is_by_name_op:
                            sv_ok = (
                                sv_k == StdSymbolKind.string_literal
                                or sv_k == StdSymbolKind.static_string
                            )
                        else:
                            sv_ok = (
                                sv_k == StdSymbolKind.int_type
                                or sv_k == StdSymbolKind.int_literal
                                or sv_k == StdSymbolKind.uint_type
                            )
                if sv_ok:
                    var fvs = dm.arenas.param_exprs._snapshot_args(fsp)
                    if (
                        len(fvs) >= 1
                        and fvs[0].is_valid()
                        and Int(fvs[0].raw) < len(dm.arenas.param_exprs.nodes)
                    ):
                        match dm.arenas.param_exprs.nodes[Int(fvs[0].raw)]:
                            case .value(.string_val(fs2)):
                                extra.field_index = fs2
                                eff_aux_idx = fs2
                                eff_aux_expr = ParamExprId.INVALID
                            case .value(.int_val(fi2, _)):
                                if not is_by_name_op:
                                    extra.field_index = UInt32(fi2)
                                    eff_aux_idx = UInt32(fi2)
                                    eff_aux_expr = ParamExprId.INVALID
                            case _:
                                pass
        if eff_aux_expr.is_valid():
            var sym_rq = dm.arenas.param_exprs.intern(
                ParamExprNode.reflect_query(
                    op, target_eid, eff_aux_idx, eff_aux_expr, result_tid
                )
            )
            return EvalResult.ok(PValue.symbolic_param_expr(sym_rq))
    var tr = eval_param_expr_with_inliner(
        target_eid,
        ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        inliner,
        diag,
        span,
        emit_div_zero_error=True,
    )
    if tr.kind == EvalOutcomeKind.error_poisoned:
        return tr^

    var target_tid = TypeId.INVALID
    if case .type_val(tv) = tr.value:
        target_tid = dm.arenas.types.resolve_canonical(tv)
    elif case .singleton_val(sv) = tr.value:
        target_tid = dm.arenas.types.resolve_canonical(sv)
    elif case .symbolic_param_expr(se) = tr.value:
        if se.is_valid() and Int(se.raw) < len(dm.arenas.param_exprs.nodes):
            match dm.arenas.param_exprs.nodes[Int(se.raw)]:
                case .param_decl_ref(_, pt) | .param_index_ref(_, _, pt):
                    _ = pt
                case _:
                    pass

    if target_tid.is_valid():
        target_tid = _substitute_bound_type_for_reflect(
            target_tid, ctx, dm, diag, inliner, span
        )
        target_tid = dm.arenas.types.resolve_canonical(target_tid)

    var is_symbolic_type = False
    if target_tid.is_valid() and Int(target_tid.raw) < Int(
        dm.arenas.types.count()
    ):
        match dm.arenas.types.get(target_tid).kind:
            case (
                .param_decl_type(_)
                | .param_index_type(_, _)
                | .type_projection(_, _, _)
                | .mlir_deferred_type(_)
            ):
                is_symbolic_type = True
            case .error_type(edid):
                return EvalResult.failed(edid)
            case _:
                pass

    if not target_tid.is_valid() or is_symbolic_type:
        var tgt_arg = dm.arenas.param_exprs.make_type(
            target_tid
        ) if target_tid.is_valid() else _pvalue_to_param_expr(
            dm.arenas.param_exprs, tr.value
        )
        return EvalResult.ok(
            PValue.symbolic_param_expr(
                dm.arenas.param_exprs.intern(
                    ParamExprNode.reflect_query(
                        op,
                        tgt_arg,
                        eff_aux_idx,
                        eff_aux_expr,
                        result_tid,
                    )
                )
            )
        )

    var tkind = dm.arenas.types.get(target_tid).kind
    var idx_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())

    match op:
        case .is_struct_type:
            if case .struct_type(did, _) = tkind:
                if dm.arenas.decls.is_valid_id(did):
                    var ek = dm.arenas.decls.get_entry(did).kind
                    return EvalResult.ok(
                        PValue.bool_val(
                            ek == DeclKind.struct_decl
                            or ek == DeclKind.enum_decl
                            or ek == DeclKind.union_decl
                        )
                    )
            return EvalResult.ok(PValue.bool_val(False))

        case .type_name:
            var s = format_type_name(
                target_tid,
                dm,
                dm.arenas.param_exprs,
                extra.qualified_builtins,
            )
            return EvalResult.ok(
                PValue.string_val(dm.arenas.interner.intern(s))
            )

        case .base_type_name:
            var s = format_base_type_name(
                target_tid, dm, extra.qualified_builtins
            )
            return EvalResult.ok(
                PValue.string_val(dm.arenas.interner.intern(s))
            )

        case .struct_field_types:
            var fl = _collect_struct_fields_substituted(
                target_tid, dm, diag, ctx, inliner, span
            )
            if not fl[0]:
                return EvalResult.failed(fl[2])
            var elems = List[ParamExprId](capacity=len(fl[1]))
            for i in range(len(fl[1])):
                elems.append(dm.arenas.param_exprs.make_type(fl[1][i][1]))
            return EvalResult.ok(
                PValue.param_list_val(
                    dm.arenas.types.type_type(),
                    dm.arenas.param_exprs.push_args(ImmSpan(elems)),
                )
            )

        case .struct_field_names:
            var fl = _collect_struct_fields_substituted(
                target_tid, dm, diag, ctx, inliner, span
            )
            if not fl[0]:
                return EvalResult.failed(fl[2])
            var elems = List[ParamExprId](capacity=len(fl[1]))
            for i in range(len(fl[1])):
                elems.append(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.string_val(fl[1][i][0]))
                    )
                )
            return EvalResult.ok(
                PValue.param_list_val(
                    dm.arenas.types.string_type(),
                    dm.arenas.param_exprs.push_args(ImmSpan(elems)),
                )
            )

        case .struct_field_index_by_name:
            var fl = _collect_struct_fields_substituted(
                target_tid, dm, diag, ctx, inliner, span
            )
            if not fl[0]:
                return EvalResult.failed(fl[2])
            for i in range(len(fl[1])):
                if fl[1][i][0] == extra.field_index:
                    return EvalResult.ok(PValue.int_val(Int64(i), idx_tid))
            var edid = ctx._emit_diag(
                diag,
                "reflect-missing-field",
                span,
                "struct has no field named '"
                + String(dm.arenas.interner.resolve_ref(extra.field_index))
                + "'",
            )
            return EvalResult.failed(edid)

        case .struct_field_type_by_name:
            var fl = _collect_struct_fields_substituted(
                target_tid, dm, diag, ctx, inliner, span
            )
            if not fl[0]:
                return EvalResult.failed(fl[2])
            for i in range(len(fl[1])):
                if fl[1][i][0] == extra.field_index:
                    return EvalResult.ok(PValue.type_val(fl[1][i][1]))
            var edid = ctx._emit_diag(
                diag,
                "reflect-missing-field",
                span,
                "struct has no field named '"
                + String(dm.arenas.interner.resolve_ref(extra.field_index))
                + "'",
            )
            return EvalResult.failed(edid)

        case .struct_field_offset_by_index:
            var fl = _collect_struct_fields_substituted(
                target_tid, dm, diag, ctx, inliner, span
            )
            if not fl[0]:
                return EvalResult.failed(fl[2])
            var fidx = Int(extra.field_index)
            if fidx < 0 or fidx >= len(fl[1]):
                var edid = ctx._emit_diag(
                    diag,
                    "reflect-missing-field",
                    span,
                    "struct field index out of bounds: " + String(fidx),
                )
                return EvalResult.failed(edid)
            var off: UInt64 = 0
            for i in range(fidx + 1):
                var sa = sizeof_alignof_type_with_ctx(
                    fl[1][i][1], target_desc, dm, diag, ctx, inliner
                )
                if not sa:
                    return EvalResult.ok(
                        PValue.symbolic_param_expr(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.reflect_query(
                                    op,
                                    dm.arenas.param_exprs.make_type(target_tid),
                                    eff_aux_idx,
                                    eff_aux_expr,
                                    result_tid,
                                )
                            )
                        )
                    )
                off = _align_up_u64(off, sa.value()[1])
                if i == fidx:
                    return EvalResult.ok(PValue.int_val(Int64(off), idx_tid))
                off += sa.value()[0]
            return EvalResult.ok(PValue.int_val(Int64(off), idx_tid))

        case .struct_field_offset_by_name:
            var fl = _collect_struct_fields_substituted(
                target_tid, dm, diag, ctx, inliner, span
            )
            if not fl[0]:
                return EvalResult.failed(fl[2])
            var found_idx = -1
            for i in range(len(fl[1])):
                if fl[1][i][0] == extra.field_index:
                    found_idx = i
                    break
            if found_idx < 0:
                var edid = ctx._emit_diag(
                    diag,
                    "reflect-missing-field",
                    span,
                    "struct has no field named '"
                    + String(dm.arenas.interner.resolve_ref(extra.field_index))
                    + "'",
                )
                return EvalResult.failed(edid)
            var off_extra = register_reflect_extra(
                ctx,
                ReflectQueryExtra(
                    UInt32(found_idx),
                    extra.annotation_index,
                    extra.target_expr,
                    extra.qualified_builtins,
                ),
            )
            return eval_reflect_query(
                ReflectOpKind.struct_field_offset_by_index,
                dm.arenas.param_exprs.make_type(target_tid),
                off_extra,
                result_tid,
                ctx,
                dm,
                diag,
                inliner,
                target_desc,
                span,
            )

        case .fn_is_c_abi:
            var meta_opt = _extract_fn_metadata(target_tid, dm)
            if meta_opt:
                return EvalResult.ok(PValue.bool_val(meta_opt.value().is_c_abi))
            var edid = ctx._emit_diag(
                diag,
                "reflect-not-fn",
                span,
                "fn_is_c_abi requires a function type",
            )
            return EvalResult.failed(edid)

        case .fn_param_count:
            if case .fn_type(p_span, _, _, _) = tkind:
                return EvalResult.ok(
                    PValue.int_val(Int64(p_span.count), idx_tid)
                )
            if case .generator_type(p_span, _, _) = tkind:
                return EvalResult.ok(
                    PValue.int_val(Int64(p_span.count), idx_tid)
                )
            if case .type_signature(p_span) = tkind:
                return EvalResult.ok(
                    PValue.int_val(Int64(p_span.count), idx_tid)
                )
            var edid = ctx._emit_diag(
                diag,
                "reflect-not-fn",
                span,
                "fn_param_count requires a function or generator type",
            )
            return EvalResult.failed(edid)

        case .fn_param_names:
            var p_span = SliceSpan.EMPTY
            var is_fn = False
            if case .fn_type(ps, _, _, _) = tkind:
                p_span = ps
                is_fn = True
            elif case .generator_type(ps, _, _) = tkind:
                p_span = ps
                is_fn = True
            elif case .type_signature(ps) = tkind:
                p_span = ps
                is_fn = True
            if not is_fn:
                var edid = ctx._emit_diag(
                    diag,
                    "reflect-not-fn",
                    span,
                    "fn_param_names requires a function or generator type",
                )
                return EvalResult.failed(edid)
            var pv = dm.arenas.types.fn_param_slice_view(p_span)
            var names = List[ParamExprId](capacity=len(pv))
            for i in range(len(pv)):
                names.append(
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.string_val(pv[i].name_sym))
                    )
                )
            return EvalResult.ok(
                PValue.param_list_val(
                    dm.arenas.types.string_type(),
                    dm.arenas.param_exprs.push_args(ImmSpan(names)),
                )
            )

        case .fn_is_raising:
            var meta_opt = _extract_fn_metadata(target_tid, dm)
            if not meta_opt:
                var edid = ctx._emit_diag(
                    diag,
                    "reflect-not-fn",
                    span,
                    "fn_is_raising requires a function type",
                )
                return EvalResult.failed(edid)
            var m = meta_opt.value()
            var is_r = m.is_raising
            if is_r and m.error_type.is_valid():
                var ec = dm.arenas.types.resolve_canonical(m.error_type)
                if ec.is_valid() and Int(ec.raw) < Int(dm.arenas.types.count()):
                    if case .never_type() = dm.arenas.types.get(ec).kind:
                        is_r = False
            return EvalResult.ok(PValue.bool_val(is_r))

        case .num_annotations | .annotation_value | .annotation_type:
            var target_decl = DeclId.INVALID
            if case .struct_type(sd, _) = tkind:
                target_decl = sd
            if not target_decl.is_valid():
                var edid = ctx._emit_diag(
                    diag,
                    "reflect-not-struct",
                    span,
                    "annotation query requires a struct type",
                )
                return EvalResult.failed(edid)
            if dm.arenas.decls.is_valid_id(target_decl):
                var te = dm.arenas.decls.get_entry(target_decl).copy()
                if not te.resolvedness.at_least(DeclResolvedness.body):
                    try:
                        _ = dm.materialize_decl_body(diag, target_decl, span)
                    except:
                        pass
            var ann_decl = target_decl
            if extra.field_index != 0xFFFF_FFFF:
                var fl_decls = List[DeclId]()
                if dm.arenas.decls.has_body(target_decl):
                    var body = dm.arenas.decls.get_body(target_decl).copy()
                    var ch = dm.arenas.decls.decl_ids_view(body.child_decls)
                    for ci in range(len(ch)):
                        if (
                            dm.arenas.decls.get_entry(ch[ci]).kind
                            == DeclKind.field_decl
                        ):
                            fl_decls.append(ch[ci])
                var fi = Int(extra.field_index)
                if fi < 0 or fi >= len(fl_decls):
                    var edid = ctx._emit_diag(
                        diag,
                        "reflect-missing-field",
                        span,
                        "field index out of bounds in annotation query",
                    )
                    return EvalResult.failed(edid)
                ann_decl = fl_decls[fi]
            var anns = List[Tuple[TypeId, ParamExprId]]()
            if case .some(found_anns) = dm.decl_annotations.get(ann_decl):
                anns = found_anns.copy()
            if op == ReflectOpKind.num_annotations:
                return EvalResult.ok(PValue.int_val(Int64(len(anns)), idx_tid))
            var aidx = Int(extra.annotation_index)
            if aidx < 0 or aidx >= len(anns):
                var edid = ctx._emit_diag(
                    diag,
                    "reflect-annotation-oob",
                    span,
                    "annotation index "
                    + String(aidx)
                    + " out of bounds for count "
                    + String(len(anns)),
                )
                return EvalResult.failed(edid)
            if op == ReflectOpKind.annotation_type:
                return EvalResult.ok(PValue.type_val(anns[aidx][0]))
            return eval_param_expr_with_inliner(
                anns[aidx][1],
                ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                inliner,
                diag,
                span,
                emit_div_zero_error=True,
            )

        case .linkage_name:
            var sym_base = format_base_type_name(target_tid, dm, True)
            var prefix = "_Z" if target_desc.is_macos() else "_ZN"
            var mangled = prefix + String(sym_base.byte_length()) + sym_base
            return EvalResult.ok(
                PValue.string_val(dm.arenas.interner.intern(mangled))
            )

        case .source_name:
            if case .struct_type(did, _) = tkind:
                if dm.arenas.decls.is_valid_id(did):
                    return EvalResult.ok(
                        PValue.string_val(
                            dm.arenas.decls.get_entry(did).name_sym
                        )
                    )
            if case .fn_literal(did, _) = tkind:
                if dm.arenas.decls.is_valid_id(did):
                    return EvalResult.ok(
                        PValue.string_val(
                            dm.arenas.decls.get_entry(did).name_sym
                        )
                    )
            var s = format_base_type_name(target_tid, dm, False)
            return EvalResult.ok(
                PValue.string_val(dm.arenas.interner.intern(s))
            )


# ==============================================================================
# 4. Phase B1 Structural Prefix-Partition Tree + Deferred Finding 1 (`used_bind`)
# ==============================================================================


comptime _B1_ATOM_PVAL: UInt8 = 0
comptime _B1_ATOM_TYPE: UInt8 = 1
comptime _B1_ATOM_EXPR: UInt8 = 2
comptime _B1_ATOM_TYPEVAL_TAG: UInt8 = 3
comptime _B1_ATOM_WILDCARD: UInt8 = 4

comptime _B1_CLS_WILDCARD: UInt8 = 0
comptime _B1_CLS_LEAF: UInt8 = 1
comptime _B1_CLS_COMPOSITE: UInt8 = 2
comptime _B1_CLS_STRUCT_LIKE: UInt8 = 3
comptime _B1_CLS_OPAQUE: UInt8 = 4


struct _B1PartAtom(Copyable, ImplicitlyCopyable, Movable):
    """Partition atom carrying Deferred Finding 1 `used_bind` provenance."""

    var kind: UInt8
    var depth: UInt8
    var tid: TypeId
    var eid: ParamExprId
    var pv: PValue
    var used_bind: Bool

    def __init__(
        out self,
        kind: UInt8,
        depth: UInt8,
        tid: TypeId = TypeId.INVALID,
        eid: ParamExprId = ParamExprId.INVALID,
        pv: PValue = PValue.none_val(),
        used_bind: Bool = False,
    ):
        self.kind = kind
        self.depth = depth
        self.tid = tid
        self.eid = eid
        self.pv = pv
        self.used_bind = used_bind


struct _B1AtomClass(Copyable, Movable):
    var cls_kind: UInt8
    var used_binding: Bool
    var next_depth: UInt8
    var key: String
    var struct_span: SliceSpan
    var children: List[_B1PartAtom]

    def __init__(
        out self,
        cls_kind: UInt8,
        used_binding: Bool = False,
        next_depth: UInt8 = 0,
        var key: String = String(""),
        struct_span: SliceSpan = SliceSpan(0, 0),
        var children: List[_B1PartAtom] = List[_B1PartAtom](),
    ):
        self.cls_kind = cls_kind
        self.used_binding = used_binding
        self.next_depth = next_depth
        self.key = key^
        self.struct_span = struct_span
        self.children = children^

    def __init__(out self, *, copy: Self):
        self.cls_kind = copy.cls_kind
        self.used_binding = copy.used_binding
        self.next_depth = copy.next_depth
        self.key = copy.key
        self.struct_span = copy.struct_span
        self.children = copy.children.copy()

    def __init__(out self, *, deinit move: Self):
        self.cls_kind = move.cls_kind
        self.used_binding = move.used_binding
        self.next_depth = move.next_depth
        self.key = move.key^
        self.struct_span = move.struct_span
        self.children = move.children^


struct _B1PartTask(Copyable, Movable):
    var is_bipartite: Bool
    var left_items: List[Int]
    var left_stacks: List[List[_B1PartAtom]]
    var right_items: List[Int]
    var right_stacks: List[List[_B1PartAtom]]

    def __init__(
        out self,
        is_bipartite: Bool,
        var left_items: List[Int],
        var left_stacks: List[List[_B1PartAtom]],
        var right_items: List[Int] = List[Int](),
        var right_stacks: List[List[_B1PartAtom]] = List[List[_B1PartAtom]](),
    ):
        self.is_bipartite = is_bipartite
        self.left_items = left_items^
        self.left_stacks = left_stacks^
        self.right_items = right_items^
        self.right_stacks = right_stacks^

    def __init__(out self, *, copy: Self):
        self.is_bipartite = copy.is_bipartite
        self.left_items = copy.left_items.copy()
        self.left_stacks = List[List[_B1PartAtom]](
            capacity=len(copy.left_stacks)
        )
        for i in range(len(copy.left_stacks)):
            self.left_stacks.append(copy.left_stacks[i].copy())
        self.right_items = copy.right_items.copy()
        self.right_stacks = List[List[_B1PartAtom]](
            capacity=len(copy.right_stacks)
        )
        for i in range(len(copy.right_stacks)):
            self.right_stacks.append(copy.right_stacks[i].copy())

    def __init__(out self, *, deinit move: Self):
        self.is_bipartite = move.is_bipartite
        self.left_items = move.left_items^
        self.left_stacks = move.left_stacks^
        self.right_items = move.right_items^
        self.right_stacks = move.right_stacks^


struct _CompTypeBindIndex(Copyable, Movable):
    var enabled: Bool
    var decl_keys: Dict[DeclId, List[ParamExprId]]
    var idx_keys: Dict[UInt32, List[ParamExprId]]

    def __init__(out self, enabled: Bool = False):
        self.enabled = enabled
        self.decl_keys = Dict[DeclId, List[ParamExprId]]()
        self.idx_keys = Dict[UInt32, List[ParamExprId]]()

    def __init__(out self, *, copy: Self):
        self.enabled = copy.enabled
        self.decl_keys = copy.decl_keys.copy()
        self.idx_keys = copy.idx_keys.copy()

    def __init__(out self, *, deinit move: Self):
        self.enabled = move.enabled
        self.decl_keys = move.decl_keys^
        self.idx_keys = move.idx_keys^

    @staticmethod
    def build(
        expr_store: ParamExprStore,
        comp_bindings: Dict[ParamExprId, PValue],
    ) -> Self:
        var out = Self(True)
        for entry in comp_bindings.items():
            var k = entry.key
            if k.is_valid() and Int(k.raw) < len(expr_store.nodes):
                match expr_store.nodes[Int(k.raw)]:
                    case .param_decl_ref(did, _):
                        ref lst = out.decl_keys.setdefault(
                            did, List[ParamExprId]()
                        )
                        lst.append(k)
                    case .param_index_ref(d, idx, _):
                        var pk = (UInt32(d) << 16) | UInt32(idx)
                        ref lst = out.idx_keys.setdefault(
                            pk, List[ParamExprId]()
                        )
                        lst.append(k)
                    case _:
                        pass
        return out^


def _b1_type_kind_is_direct_symbolic(kind: TypeKind) -> Bool:
    if case .param_index_type(_, _) = kind:
        return True
    if case .param_decl_type(_) = kind:
        return True
    if case .type_projection(_, _, _) = kind:
        return True
    if case .error_type(_) = kind:
        return True
    return False


def _b1_pval_head_tag(pv: PValue) -> Int:
    if case .symbolic_param_expr(_) = pv:
        return -1
    if case .error_pval(_) = pv:
        return -2
    if case .int_val(_, _) = pv:
        return 1
    if case .bigint_val(_, _, _) = pv:
        return 2
    if case .bool_val(_) = pv:
        return 3
    if case .float_val(_, _) = pv:
        return 4
    if case .simd_val(_, _) = pv:
        return 5
    if case .string_val(_) = pv:
        return 6
    if case .dtype_val(_) = pv:
        return 7
    if case .type_val(_) = pv:
        return 8
    if case .origin_val(_) = pv:
        return 9
    if case .origin_set_val(_) = pv:
        return 10
    if case .param_list_val(_, _) = pv:
        return 11
    if case .struct_val(_, _) = pv:
        return 12
    if case .enum_val(_, _, _) = pv:
        return 13
    if case .ref_pack_val(_, _) = pv:
        return 14
    if case .generator_val(_, _) = pv:
        return 15
    if case .mem_ref_val(_, _) = pv:
        return 16
    if case .none_val() = pv:
        return 17
    if case .singleton_val(_) = pv:
        return 18
    if case .ellipsis_val() = pv:
        return 19
    if case .target_val(_) = pv:
        return 20
    if case .build_info_val(_) = pv:
        return 21
    return 0


def _b1_pval_has_type_or_composite(pv: PValue) -> Bool:
    match pv:
        case (
            .type_val(_)
            | .simd_val(_, _)
            | .param_list_val(_, _)
            | .struct_val(_, _)
            | .enum_val(_, _, _)
            | .ref_pack_val(_, _)
            | .generator_val(_, _)
            | .singleton_val(_)
        ):
            return True
        case .int_val(_, t):
            return t.is_valid()
        case .bigint_val(_, _, t):
            return t.is_valid()
        case .float_val(_, t):
            return t.is_valid()
        case .mem_ref_val(_, t):
            return t.is_valid()
        case _:
            return False


def _b1_is_direct_concrete_expr(
    pe: ParamExprId,
    expr_store: ParamExprStore,
    comp_bindings: Dict[ParamExprId, PValue],
) -> Bool:
    """True iff `pe` is a bare concrete `.value` node without consulting bindings/slots.
    """
    if not pe.is_valid() or Int(pe.raw) >= len(expr_store.nodes):
        return False
    if pe in comp_bindings:
        return False
    if case .value(raw_v) = expr_store.nodes[Int(pe.raw)]:
        return _b1_pval_head_tag(raw_v) > 0
    return False


def _b1_lookup_decl_slot_for_expr(
    expr_store: ParamExprStore,
    eid: ParamExprId,
    decl_slots: Dict[DeclId, PValue],
) -> Optional[PValue]:
    if not eid.is_valid() or Int(eid.raw) >= len(expr_store.nodes):
        return None
    if case .param_decl_ref(did, _) = expr_store.nodes[Int(eid.raw)]:
        return decl_slots.find(did)
    return None


def _b1_resolve_span_elem_pval_memo(
    expr_store: ParamExprStore,
    eid: ParamExprId,
    comp_bindings: Dict[ParamExprId, PValue],
    decl_slots: Dict[DeclId, PValue],
    mut eval_memo: Dict[ParamExprId, Optional[PValue]],
) -> Optional[PValue]:
    if case .some(cached) = eval_memo.find(eid):
        return cached
    var cur = eid
    var seen = Set[ParamExprId]()
    var res: Optional[PValue] = None
    while cur.is_valid() and Int(cur.raw) < len(expr_store.nodes):
        if cur in seen:
            res = None
            break
        seen.add(cur)
        if case .some(bv) = comp_bindings.find(cur):
            if _b1_pval_head_tag(bv) > 0:
                res = bv
                break
            if case .symbolic_param_expr(inner) = bv:
                cur = inner
                continue
            res = None
            break
        if case .some(dpv) = _b1_lookup_decl_slot_for_expr(
            expr_store, cur, decl_slots
        ):
            if _b1_pval_head_tag(dpv) > 0:
                res = dpv
                break
            if case .symbolic_param_expr(inner) = dpv:
                cur = inner
                continue
            res = None
            break
        if case .value(v) = expr_store.nodes[Int(cur.raw)]:
            if _b1_pval_head_tag(v) > 0:
                res = v
                break
            if case .symbolic_param_expr(inner) = v:
                cur = inner
                continue
            res = None
            break
        break
    eval_memo[eid] = res
    return res


def _b1_resolve_type_kind_from_comp_and_slots_indexed(
    kind: TypeKind,
    expr_store: ParamExprStore,
    comp_bindings: Dict[ParamExprId, PValue],
    decl_slots: Dict[DeclId, PValue],
    type_bind_idx: _CompTypeBindIndex,
) -> Optional[TypeId]:
    var target_decl: Optional[DeclId] = None
    var target_idx: Optional[Tuple[UInt16, UInt16]] = None
    if case .param_decl_type(d) = kind:
        target_decl = d
    elif case .param_index_type(d, idx) = kind:
        target_idx = (d, idx)
    else:
        return None
    if type_bind_idx.enabled:
        if case .some(td) = target_decl:
            if case .some(cands) = type_bind_idx.decl_keys.find(td):
                for ci in range(len(cands)):
                    var k = cands[ci]
                    if case .some(bound_pv) = comp_bindings.find(k):
                        var cur_pv = bound_pv
                        var seen_inners = Set[ParamExprId]()
                        var hops = 0
                        while hops < 32:
                            if case .type_val(rtid) = cur_pv:
                                return rtid
                            if case .symbolic_param_expr(inner) = cur_pv:
                                if inner in seen_inners:
                                    break
                                seen_inners.add(inner)
                                if case .some(next_pv) = comp_bindings.find(
                                    inner
                                ):
                                    cur_pv = next_pv
                                    hops += 1
                                    continue
                                if inner.is_valid() and Int(inner.raw) < len(
                                    expr_store.nodes
                                ):
                                    if case .value(npv) = expr_store.nodes[
                                        Int(inner.raw)
                                    ]:
                                        cur_pv = npv
                                        hops += 1
                                        continue
                            break
        elif case .some(ti) = target_idx:
            var pk = (UInt32(ti[0]) << 16) | UInt32(ti[1])
            if case .some(cands) = type_bind_idx.idx_keys.find(pk):
                for ci in range(len(cands)):
                    var k = cands[ci]
                    if case .some(bound_pv) = comp_bindings.find(k):
                        var cur_pv = bound_pv
                        var seen_inners = Set[ParamExprId]()
                        var hops = 0
                        while hops < 32:
                            if case .type_val(rtid) = cur_pv:
                                return rtid
                            if case .symbolic_param_expr(inner) = cur_pv:
                                if inner in seen_inners:
                                    break
                                seen_inners.add(inner)
                                if case .some(next_pv) = comp_bindings.find(
                                    inner
                                ):
                                    cur_pv = next_pv
                                    hops += 1
                                    continue
                                if inner.is_valid() and Int(inner.raw) < len(
                                    expr_store.nodes
                                ):
                                    if case .value(npv) = expr_store.nodes[
                                        Int(inner.raw)
                                    ]:
                                        cur_pv = npv
                                        hops += 1
                                        continue
                            break
    if case .some(td) = target_decl:
        if case .some(dpv) = decl_slots.find(td):
            if case .type_val(rtid) = dpv:
                return rtid
    return None


struct B1Partitioner:
    """Phase B1 Structural Prefix-Partition Tree with Deferred Finding 1 (`used_bind`).
    """

    @staticmethod
    def _b1_arg_conv_code(c: ArgConvention) -> String:
        if c == ArgConvention.imm:
            return "0"
        if c == ArgConvention.mut:
            return "1"
        if c == ArgConvention.owned_var:
            return "2"
        if c == ArgConvention.out:
            return "3"
        if c == ArgConvention.deinit_arg:
            return "4"
        if c == ArgConvention.ref_arg:
            return "5"
        return "6"

    @staticmethod
    def _b1_passing_kind_code(p: PassingKind) -> String:
        if p == PassingKind.infer_only:
            return "0"
        if p == PassingKind.implicit:
            return "1"
        if p == PassingKind.pos_only:
            return "2"
        if p == PassingKind.pos_or_kw:
            return "3"
        if p == PassingKind.kw_only:
            return "4"
        if p == PassingKind.variadic_types:
            return "5"
        return "6"

    @staticmethod
    def _b1_fn_param_span_meta_key(
        type_arena: TypeArena,
        span: SliceSpan,
        mut has_any_default: Bool,
    ) -> String:
        var cnt = Int(span.count)
        var res = String(cnt) + "["
        for i in range(cnt):
            var fp = type_arena._fn_param_pool[Int(span.start) + i]
            res += Self._b1_arg_conv_code(fp.convention)
            res += Self._b1_passing_kind_code(fp.passing)
            if fp.has_default:
                has_any_default = True
                res += "1"
            else:
                res += "0"
        return res + "]"

    @staticmethod
    def _b1_emit_pair(
        a: Int,
        b: Int,
        mut emitted_pairs: Set[UInt64],
        mut out_pairs: List[Tuple[Int, Int]],
    ):
        if a == b:
            return
        var lo = a if a < b else b
        var hi = b if a < b else a
        var pk = (UInt64(lo) << 32) | UInt64(hi)
        if pk not in emitted_pairs:
            emitted_pairs.add(pk)
            out_pairs.append((lo, hi))

    @staticmethod
    def _b1_pick_best_rep(
        bucket: List[Int],
        items: List[Int],
        classes: List[_B1AtomClass],
        item_has_deps: List[Bool],
    ) -> Int:
        var best_u = bucket[0]
        var best_idx = items[best_u]
        var best_rank = (2 if item_has_deps[best_idx] else 0) + (
            1 if classes[best_u].used_binding else 0
        )
        if best_rank == 0:
            return best_idx
        for i in range(1, len(bucket)):
            var u = bucket[i]
            var k = items[u]
            var r = (2 if item_has_deps[k] else 0) + (
                1 if classes[u].used_binding else 0
            )
            if r < best_rank:
                best_rank = r
                best_idx = k
                if best_rank == 0:
                    return best_idx
        return best_idx

    @staticmethod
    def _b1_push_fn_param_spans_children(
        p_span: SliceSpan,
        has_a_span: Bool,
        a_span: SliceSpan,
        has_ret: Bool,
        ret: TypeId,
        has_any_default: Bool,
        nd: UInt8,
        parent_used_bind: Bool,
        type_arena: TypeArena,
        expr_store: ParamExprStore,
        comp_bindings: Dict[ParamExprId, PValue],
        decl_slots: Dict[DeclId, PValue],
        mut eval_memo: Dict[ParamExprId, Optional[PValue]],
        mut ch: List[_B1PartAtom],
    ):
        var p_cnt = Int(p_span.count)
        var a_cnt = Int(a_span.count) if has_a_span else 0
        if has_ret:
            ch.append(
                _B1PartAtom(
                    _B1_ATOM_TYPE, nd, tid=ret, used_bind=parent_used_bind
                )
            )
        if not has_any_default:
            for i in range(p_cnt):
                var fp = type_arena._fn_param_pool[Int(p_span.start) + i]
                ch.append(
                    _B1PartAtom(
                        _B1_ATOM_TYPE,
                        nd,
                        tid=fp.type_id,
                        used_bind=parent_used_bind,
                    )
                )
            for i in range(a_cnt):
                var fa = type_arena._fn_param_pool[Int(a_span.start) + i]
                ch.append(
                    _B1PartAtom(
                        _B1_ATOM_TYPE,
                        nd,
                        tid=fa.type_id,
                        used_bind=parent_used_bind,
                    )
                )
            return

        var p_defs = List[Optional[PValue]](capacity=p_cnt)
        var p_used = List[Bool](capacity=p_cnt)
        for i in range(p_cnt):
            var fp = type_arena._fn_param_pool[Int(p_span.start) + i]
            if fp.has_default:
                var direct_val = _b1_is_direct_concrete_expr(
                    fp.default_expr, expr_store, comp_bindings
                )
                p_used.append(parent_used_bind or (not direct_val))
                p_defs.append(
                    _b1_resolve_span_elem_pval_memo(
                        expr_store,
                        fp.default_expr,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                    )
                )
            else:
                p_used.append(parent_used_bind)
                p_defs.append(None)

        var a_defs = List[Optional[PValue]](capacity=a_cnt)
        var a_used = List[Bool](capacity=a_cnt)
        for i in range(a_cnt):
            var fa = type_arena._fn_param_pool[Int(a_span.start) + i]
            if fa.has_default:
                var direct_val = _b1_is_direct_concrete_expr(
                    fa.default_expr, expr_store, comp_bindings
                )
                a_used.append(parent_used_bind or (not direct_val))
                a_defs.append(
                    _b1_resolve_span_elem_pval_memo(
                        expr_store,
                        fa.default_expr,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                    )
                )
            else:
                a_used.append(parent_used_bind)
                a_defs.append(None)

        # Phase B (bottom of children, popped LIFO)
        for i in range(p_cnt):
            var fp = type_arena._fn_param_pool[Int(p_span.start) + i]
            ch.append(
                _B1PartAtom(
                    _B1_ATOM_TYPE,
                    nd,
                    tid=fp.type_id,
                    used_bind=parent_used_bind,
                )
            )
            if fp.has_default:
                if case .some(pv) = p_defs[i]:
                    if case .type_val(dt) = pv:
                        ch.append(
                            _B1PartAtom(
                                _B1_ATOM_TYPE,
                                nd,
                                tid=dt,
                                used_bind=p_used[i],
                            )
                        )
                    else:
                        ch.append(
                            _B1PartAtom(
                                _B1_ATOM_WILDCARD, nd, used_bind=p_used[i]
                            )
                        )
                else:
                    ch.append(
                        _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=p_used[i])
                    )
        for i in range(a_cnt):
            var fa = type_arena._fn_param_pool[Int(a_span.start) + i]
            ch.append(
                _B1PartAtom(
                    _B1_ATOM_TYPE,
                    nd,
                    tid=fa.type_id,
                    used_bind=parent_used_bind,
                )
            )
            if fa.has_default:
                if case .some(pv) = a_defs[i]:
                    if case .type_val(dt) = pv:
                        ch.append(
                            _B1PartAtom(
                                _B1_ATOM_TYPE,
                                nd,
                                tid=dt,
                                used_bind=a_used[i],
                            )
                        )
                    else:
                        ch.append(
                            _B1PartAtom(
                                _B1_ATOM_WILDCARD, nd, used_bind=a_used[i]
                            )
                        )
                else:
                    ch.append(
                        _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=a_used[i])
                    )

        # Phase A (top of children, pushed reverse so popped forward)
        for rev_i in range(a_cnt):
            var ai = a_cnt - 1 - rev_i
            var fa = type_arena._fn_param_pool[Int(a_span.start) + ai]
            if fa.has_default:
                if case .some(pv) = a_defs[ai]:
                    if case .type_val(_) = pv:
                        ch.append(
                            _B1PartAtom(
                                _B1_ATOM_TYPEVAL_TAG,
                                nd,
                                used_bind=a_used[ai],
                            )
                        )
                    else:
                        ch.append(
                            _B1PartAtom(
                                _B1_ATOM_PVAL,
                                nd,
                                pv=pv,
                                used_bind=a_used[ai],
                            )
                        )
                else:
                    ch.append(
                        _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=a_used[ai])
                    )
        for rev_i in range(p_cnt):
            var pi = p_cnt - 1 - rev_i
            var fp = type_arena._fn_param_pool[Int(p_span.start) + pi]
            if fp.has_default:
                if case .some(pv) = p_defs[pi]:
                    if case .type_val(_) = pv:
                        ch.append(
                            _B1PartAtom(
                                _B1_ATOM_TYPEVAL_TAG,
                                nd,
                                used_bind=p_used[pi],
                            )
                        )
                    else:
                        ch.append(
                            _B1PartAtom(
                                _B1_ATOM_PVAL,
                                nd,
                                pv=pv,
                                used_bind=p_used[pi],
                            )
                        )
                else:
                    ch.append(
                        _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=p_used[pi])
                    )

    @staticmethod
    def _b1_classify_pval(
        pv: PValue,
        depth: UInt8,
        used_bind: Bool,
        expr_store: ParamExprStore,
    ) -> _B1AtomClass:
        if _b1_pval_head_tag(pv) <= 0:
            return _B1AtomClass(_B1_CLS_WILDCARD, used_bind)
        var nd = depth + 1
        if case .int_val(iv, itid) = pv:
            var ch = List[_B1PartAtom](capacity=1)
            if itid.is_valid():
                ch.append(
                    _B1PartAtom(
                        _B1_ATOM_TYPE, nd, tid=itid, used_bind=used_bind
                    )
                )
            else:
                ch.append(
                    _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE,
                used_bind,
                nd,
                "P1:" + String(iv),
                children=ch^,
            )
        if case .bigint_val(bspan, bneg, btid) = pv:
            var ch = List[_B1PartAtom](capacity=1)
            if btid.is_valid():
                ch.append(
                    _B1PartAtom(
                        _B1_ATOM_TYPE, nd, tid=btid, used_bind=used_bind
                    )
                )
            else:
                ch.append(
                    _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE,
                used_bind,
                nd,
                "P2:"
                + String(bspan.start)
                + ":"
                + String(bspan.count)
                + ":"
                + ("1" if bneg else "0"),
                children=ch^,
            )
        if case .bool_val(bv) = pv:
            return _B1AtomClass(
                _B1_CLS_LEAF,
                used_bind,
                nd,
                String("P3:1") if bv else String("P3:0"),
            )
        if case .float_val(fb, ftid) = pv:
            var ch = List[_B1PartAtom](capacity=1)
            if ftid.is_valid():
                ch.append(
                    _B1PartAtom(
                        _B1_ATOM_TYPE, nd, tid=ftid, used_bind=used_bind
                    )
                )
            else:
                ch.append(
                    _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE,
                used_bind,
                nd,
                "P4:" + String(fb),
                children=ch^,
            )
        if case .string_val(sid) = pv:
            return _B1AtomClass(
                _B1_CLS_LEAF, used_bind, nd, "P6:" + String(sid)
            )
        if case .dtype_val(dt) = pv:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, "P7:" + String(dt))
        if case .type_val(tid) = pv:
            var ch = List[_B1PartAtom](capacity=1)
            if tid.is_valid():
                ch.append(
                    _B1PartAtom(_B1_ATOM_TYPE, nd, tid=tid, used_bind=used_bind)
                )
            else:
                ch.append(
                    _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, String("P8"), children=ch^
            )
        if case .origin_val(_) = pv:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("P9"))
        if case .origin_set_val(_) = pv:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("P10"))
        if case .none_val() = pv:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("P17"))
        if case .ellipsis_val() = pv:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("P19"))
        if case .target_val(tv) = pv:
            return _B1AtomClass(
                _B1_CLS_LEAF, used_bind, nd, "P20:" + String(tv)
            )
        if case .build_info_val(bv) = pv:
            return _B1AtomClass(
                _B1_CLS_LEAF, used_bind, nd, "P21:" + String(bv)
            )
        if case .mem_ref_val(mb, mtid) = pv:
            var ch = List[_B1PartAtom](capacity=1)
            if mtid.is_valid():
                ch.append(
                    _B1PartAtom(
                        _B1_ATOM_TYPE, nd, tid=mtid, used_bind=used_bind
                    )
                )
            else:
                ch.append(
                    _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE,
                used_bind,
                nd,
                "P16:" + String(mb),
                children=ch^,
            )
        if case .singleton_val(stid) = pv:
            var ch = List[_B1PartAtom](capacity=1)
            if stid.is_valid():
                ch.append(
                    _B1PartAtom(
                        _B1_ATOM_TYPE, nd, tid=stid, used_bind=used_bind
                    )
                )
            else:
                ch.append(
                    _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, String("P18"), children=ch^
            )
        if case .simd_val(lanes, stid) = pv:
            var cnt = Int(lanes.count)
            var ch = List[_B1PartAtom](capacity=cnt + 1)
            var end = Int(lanes.start) + cnt
            if end <= len(expr_store.arg_pool):
                for i in range(cnt):
                    ch.append(
                        _B1PartAtom(
                            _B1_ATOM_EXPR,
                            nd,
                            eid=expr_store.arg_pool[Int(lanes.start) + i],
                            used_bind=used_bind,
                        )
                    )
            else:
                for _ in range(cnt):
                    ch.append(
                        _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                    )
            if stid.is_valid():
                ch.append(
                    _B1PartAtom(
                        _B1_ATOM_TYPE, nd, tid=stid, used_bind=used_bind
                    )
                )
            else:
                ch.append(
                    _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE,
                used_bind,
                nd,
                "P5:" + String(cnt),
                children=ch^,
            )
        if case .param_list_val(ptid, elems) = pv:
            var cnt = Int(elems.count)
            var ch = List[_B1PartAtom](capacity=cnt + 1)
            var end = Int(elems.start) + cnt
            if end <= len(expr_store.arg_pool):
                for i in range(cnt):
                    ch.append(
                        _B1PartAtom(
                            _B1_ATOM_EXPR,
                            nd,
                            eid=expr_store.arg_pool[Int(elems.start) + i],
                            used_bind=used_bind,
                        )
                    )
            else:
                for _ in range(cnt):
                    ch.append(
                        _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                    )
            if ptid.is_valid():
                ch.append(
                    _B1PartAtom(
                        _B1_ATOM_TYPE, nd, tid=ptid, used_bind=used_bind
                    )
                )
            else:
                ch.append(
                    _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE,
                used_bind,
                nd,
                "P11:" + String(cnt),
                children=ch^,
            )
        if case .struct_val(stid, fields) = pv:
            var cnt = Int(fields.count)
            var ch = List[_B1PartAtom](capacity=cnt + 1)
            var end = Int(fields.start) + cnt
            if end <= len(expr_store.arg_pool):
                for i in range(cnt):
                    ch.append(
                        _B1PartAtom(
                            _B1_ATOM_EXPR,
                            nd,
                            eid=expr_store.arg_pool[Int(fields.start) + i],
                            used_bind=used_bind,
                        )
                    )
            else:
                for _ in range(cnt):
                    ch.append(
                        _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                    )
            if stid.is_valid():
                ch.append(
                    _B1PartAtom(
                        _B1_ATOM_TYPE, nd, tid=stid, used_bind=used_bind
                    )
                )
            else:
                ch.append(
                    _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE,
                used_bind,
                nd,
                "P12:" + String(cnt),
                children=ch^,
            )
        if case .enum_val(etid, tag, payload) = pv:
            var cnt = Int(payload.count)
            var ch = List[_B1PartAtom](capacity=cnt + 1)
            var end = Int(payload.start) + cnt
            if end <= len(expr_store.arg_pool):
                for i in range(cnt):
                    ch.append(
                        _B1PartAtom(
                            _B1_ATOM_EXPR,
                            nd,
                            eid=expr_store.arg_pool[Int(payload.start) + i],
                            used_bind=used_bind,
                        )
                    )
            else:
                for _ in range(cnt):
                    ch.append(
                        _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                    )
            if etid.is_valid():
                ch.append(
                    _B1PartAtom(
                        _B1_ATOM_TYPE, nd, tid=etid, used_bind=used_bind
                    )
                )
            else:
                ch.append(
                    _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE,
                used_bind,
                nd,
                "P13:" + String(tag) + ":" + String(cnt),
                children=ch^,
            )
        if case .ref_pack_val(elems, _) = pv:
            var cnt = Int(elems.count)
            var key = "P14:" + String(cnt)
            if cnt == 0:
                return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, key^)
            var ch = List[_B1PartAtom](capacity=cnt)
            var end = Int(elems.start) + cnt
            if end <= len(expr_store.arg_pool):
                for i in range(cnt):
                    ch.append(
                        _B1PartAtom(
                            _B1_ATOM_EXPR,
                            nd,
                            eid=expr_store.arg_pool[Int(elems.start) + i],
                            used_bind=used_bind,
                        )
                    )
            else:
                for _ in range(cnt):
                    ch.append(
                        _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                    )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, key^, children=ch^
            )
        if case .generator_val(did, bound) = pv:
            var cnt = Int(bound.count)
            var key = "P15:" + String(did.raw) + ":" + String(cnt)
            if cnt == 0:
                return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, key^)
            var ch = List[_B1PartAtom](capacity=cnt)
            var end = Int(bound.start) + cnt
            if end <= len(expr_store.arg_pool):
                for i in range(cnt):
                    ch.append(
                        _B1PartAtom(
                            _B1_ATOM_EXPR,
                            nd,
                            eid=expr_store.arg_pool[Int(bound.start) + i],
                            used_bind=used_bind,
                        )
                    )
            else:
                for _ in range(cnt):
                    ch.append(
                        _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                    )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, key^, children=ch^
            )
        return _B1AtomClass(_B1_CLS_OPAQUE, used_bind)

    @staticmethod
    def _b1_classify_atom(
        atom: _B1PartAtom,
        type_arena: TypeArena,
        expr_store: ParamExprStore,
        comp_bindings: Dict[ParamExprId, PValue],
        decl_slots: Dict[DeclId, PValue],
        mut eval_memo: Dict[ParamExprId, Optional[PValue]],
        type_bind_idx: _CompTypeBindIndex,
    ) -> _B1AtomClass:
        if atom.kind == _B1_ATOM_WILDCARD or atom.depth > 48:
            return _B1AtomClass(_B1_CLS_WILDCARD, atom.used_bind)
        if atom.kind == _B1_ATOM_TYPEVAL_TAG:
            return _B1AtomClass(
                _B1_CLS_LEAF, atom.used_bind, atom.depth, String("P8")
            )
        if atom.kind == _B1_ATOM_PVAL:
            return Self._b1_classify_pval(
                atom.pv, atom.depth, atom.used_bind, expr_store
            )
        if atom.kind == _B1_ATOM_EXPR:
            if not atom.eid.is_valid() or Int(atom.eid.raw) >= len(
                expr_store.nodes
            ):
                return _B1AtomClass(_B1_CLS_WILDCARD, atom.used_bind)
            var direct_val = _b1_is_direct_concrete_expr(
                atom.eid, expr_store, comp_bindings
            )
            var child_used_bind = atom.used_bind or (not direct_val)
            if case .some(rpv) = _b1_resolve_span_elem_pval_memo(
                expr_store,
                atom.eid,
                comp_bindings,
                decl_slots,
                eval_memo,
            ):
                return Self._b1_classify_pval(
                    rpv, atom.depth, child_used_bind, expr_store
                )
            return _B1AtomClass(_B1_CLS_WILDCARD, child_used_bind)

        # _B1_ATOM_TYPE
        var tid = atom.tid
        var used_bind = atom.used_bind
        var steps = 0
        while steps < 32:
            tid = type_arena.resolve_canonical(tid)
            if not tid.is_valid() or Int(tid.raw) >= Int(type_arena.count()):
                return _B1AtomClass(_B1_CLS_WILDCARD, used_bind)
            var k = type_arena.get(tid).kind
            if case .some(next_tid) = (
                _b1_resolve_type_kind_from_comp_and_slots_indexed(
                    k,
                    expr_store,
                    comp_bindings,
                    decl_slots,
                    type_bind_idx,
                )
            ):
                if next_tid == tid:
                    break
                tid = next_tid
                used_bind = True
                steps += 1
                continue
            break
        if steps >= 32:
            return _B1AtomClass(_B1_CLS_WILDCARD, used_bind)
        var kind = type_arena.get(tid).kind
        if case .type_projection(_, _, _) = kind:
            return _B1AtomClass(_B1_CLS_OPAQUE, used_bind)
        if _b1_type_kind_is_direct_symbolic(kind):
            return _B1AtomClass(_B1_CLS_WILDCARD, used_bind)
        var nd = atom.depth + 1
        if case .struct_type(did, span) = kind:
            var key = "T1:" + String(did.raw) + ":" + String(span.count)
            if span.count == 0 or Int(span.start) + Int(span.count) > len(
                type_arena._param_id_pool
            ):
                return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, key^)
            return _B1AtomClass(
                _B1_CLS_STRUCT_LIKE, used_bind, nd, key^, struct_span=span
            )
        if case .fn_literal(did, span) = kind:
            var key = "T6:" + String(did.raw) + ":" + String(span.count)
            if span.count == 0 or Int(span.start) + Int(span.count) > len(
                type_arena._param_id_pool
            ):
                return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, key^)
            return _B1AtomClass(
                _B1_CLS_STRUCT_LIKE, used_bind, nd, key^, struct_span=span
            )
        if case .tuple_type(span) = kind:
            var cnt = Int(span.count)
            var key = "T10:" + String(cnt)
            if cnt == 0 or Int(span.start) + cnt > len(
                type_arena._type_id_pool
            ):
                return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, key^)
            var ch = List[_B1PartAtom](capacity=cnt)
            for i in range(cnt):
                ch.append(
                    _B1PartAtom(
                        _B1_ATOM_TYPE,
                        nd,
                        tid=type_arena._type_id_pool[Int(span.start) + i],
                        used_bind=used_bind,
                    )
                )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, key^, children=ch^
            )
        if case .pointer_type(inner, addr, nn) = kind:
            var ch = List[_B1PartAtom](capacity=1)
            ch.append(
                _B1PartAtom(_B1_ATOM_TYPE, nd, tid=inner, used_bind=used_bind)
            )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE,
                used_bind,
                nd,
                "T22:" + String(addr) + ":" + ("1" if nn else "0"),
                children=ch^,
            )
        if case .ref_type(inner, _, addr) = kind:
            var ch = List[_B1PartAtom](capacity=1)
            ch.append(
                _B1PartAtom(_B1_ATOM_TYPE, nd, tid=inner, used_bind=used_bind)
            )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE,
                used_bind,
                nd,
                "T11:" + String(addr),
                children=ch^,
            )
        if case .meta_type(inner) = kind:
            var ch = List[_B1PartAtom](capacity=1)
            ch.append(
                _B1PartAtom(_B1_ATOM_TYPE, nd, tid=inner, used_bind=used_bind)
            )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, String("T13"), children=ch^
            )
        if case .param_list_type(inner) = kind:
            var ch = List[_B1PartAtom](capacity=1)
            ch.append(
                _B1PartAtom(_B1_ATOM_TYPE, nd, tid=inner, used_bind=used_bind)
            )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, String("T25"), children=ch^
            )
        if case .some_trait(inner) = kind:
            var ch = List[_B1PartAtom](capacity=1)
            ch.append(
                _B1PartAtom(_B1_ATOM_TYPE, nd, tid=inner, used_bind=used_bind)
            )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, String("T4"), children=ch^
            )
        if case .origin_type(m) = kind:
            var ch = List[_B1PartAtom](capacity=1)
            if case .mut() = m:
                ch.append(
                    _B1PartAtom(
                        _B1_ATOM_PVAL,
                        nd,
                        pv=PValue.bool_val(True),
                        used_bind=used_bind,
                    )
                )
            elif case .imm() = m:
                ch.append(
                    _B1PartAtom(
                        _B1_ATOM_PVAL,
                        nd,
                        pv=PValue.bool_val(False),
                        used_bind=used_bind,
                    )
                )
            elif case .parametric(e) = m:
                ch.append(
                    _B1PartAtom(_B1_ATOM_EXPR, nd, eid=e, used_bind=used_bind)
                )
            else:
                ch.append(
                    _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=used_bind)
                )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, String("T16"), children=ch^
            )
        if case .simd_type(w, d) = kind:
            var ch = List[_B1PartAtom](capacity=2)
            ch.append(
                _B1PartAtom(_B1_ATOM_EXPR, nd, eid=d, used_bind=used_bind)
            )
            ch.append(
                _B1PartAtom(_B1_ATOM_EXPR, nd, eid=w, used_bind=used_bind)
            )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, String("T21"), children=ch^
            )
        if case .pop_array_type(s, e) = kind:
            var ch = List[_B1PartAtom](capacity=2)
            ch.append(
                _B1PartAtom(_B1_ATOM_TYPE, nd, tid=e, used_bind=used_bind)
            )
            ch.append(
                _B1PartAtom(_B1_ATOM_EXPR, nd, eid=s, used_bind=used_bind)
            )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, String("T38"), children=ch^
            )
        if case .variant_type(e) = kind:
            var ch = List[_B1PartAtom](capacity=1)
            ch.append(
                _B1PartAtom(_B1_ATOM_EXPR, nd, eid=e, used_bind=used_bind)
            )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, String("T23"), children=ch^
            )
        if case .untagged_union_type(e) = kind:
            var ch = List[_B1PartAtom](capacity=1)
            ch.append(
                _B1PartAtom(_B1_ATOM_EXPR, nd, eid=e, used_bind=used_bind)
            )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, String("T24"), children=ch^
            )
        if case .pop_union_type(e) = kind:
            var ch = List[_B1PartAtom](capacity=1)
            ch.append(
                _B1PartAtom(_B1_ATOM_EXPR, nd, eid=e, used_bind=used_bind)
            )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, String("T39"), children=ch^
            )
        if case .ref_pack(e, _, addr) = kind:
            var ch = List[_B1PartAtom](capacity=1)
            ch.append(
                _B1PartAtom(_B1_ATOM_EXPR, nd, eid=e, used_bind=used_bind)
            )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE,
                used_bind,
                nd,
                "T12:" + String(addr),
                children=ch^,
            )
        if case .mlir_int_type(w, s) = kind:
            return _B1AtomClass(
                _B1_CLS_LEAF,
                used_bind,
                nd,
                "T35:" + String(w) + ":" + ("1" if s else "0"),
            )
        if case .mlir_index_type() = kind:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("T34"))
        if case .type_type() = kind:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("T14"))
        if case .non_struct_type() = kind:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("T15"))
        if case .origin_set_type() = kind:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("T17"))
        if case .dtype_type() = kind:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("T27"))
        if case .string_type() = kind:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("T28"))
        if case .none_type() = kind:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("T29"))
        if case .never_type() = kind:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("T30"))
        if case .ellipsis_type() = kind:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("T31"))
        if case .target_type() = kind:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("T32"))
        if case .build_info_type() = kind:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("T33"))
        if case .pop_int_literal_type() = kind:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("T36"))
        if case .pop_float_literal_type() = kind:
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, String("T37"))
        if case .module_type(mod_id) = kind:
            return _B1AtomClass(
                _B1_CLS_LEAF, used_bind, nd, "T26:" + String(mod_id.raw)
            )
        if case .mlir_deferred_type(ds) = kind:
            return _B1AtomClass(
                _B1_CLS_LEAF, used_bind, nd, "T40:" + String(ds)
            )
        if case .mlir_opaque_type(os) = kind:
            return _B1AtomClass(
                _B1_CLS_LEAF, used_bind, nd, "T41:" + String(os)
            )
        if case .trait_type(tr) = kind:
            return _B1AtomClass(
                _B1_CLS_LEAF, used_bind, nd, "T2:" + String(tr.raw)
            )
        if case .fn_type(p_span, a_span, ret, meta) = kind:
            var p_end = Int(p_span.start) + Int(p_span.count)
            var a_end = Int(a_span.start) + Int(a_span.count)
            if p_end > len(type_arena._fn_param_pool) or a_end > len(
                type_arena._fn_param_pool
            ):
                return _B1AtomClass(_B1_CLS_OPAQUE, used_bind)
            var has_any_default = False
            var key = (
                "T5:"
                + String(meta)
                + ":"
                + Self._b1_fn_param_span_meta_key(
                    type_arena, p_span, has_any_default
                )
                + ":"
                + Self._b1_fn_param_span_meta_key(
                    type_arena, a_span, has_any_default
                )
            )
            var ch = List[_B1PartAtom](
                capacity=1 + Int(p_span.count) + Int(a_span.count)
            )
            Self._b1_push_fn_param_spans_children(
                p_span,
                True,
                a_span,
                True,
                ret,
                has_any_default,
                nd,
                used_bind,
                type_arena,
                expr_store,
                comp_bindings,
                decl_slots,
                eval_memo,
                ch,
            )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, key^, children=ch^
            )
        if case .generator_type(p_span, body, c_span) = kind:
            var p_end = Int(p_span.start) + Int(p_span.count)
            if p_end > len(type_arena._fn_param_pool):
                return _B1AtomClass(_B1_CLS_OPAQUE, used_bind)
            var has_any_default = False
            var key = (
                "T7:"
                + String(c_span.count)
                + ":"
                + Self._b1_fn_param_span_meta_key(
                    type_arena, p_span, has_any_default
                )
            )
            var ch = List[_B1PartAtom](capacity=1 + Int(p_span.count))
            Self._b1_push_fn_param_spans_children(
                p_span,
                False,
                SliceSpan(0, 0),
                True,
                body,
                has_any_default,
                nd,
                used_bind,
                type_arena,
                expr_store,
                comp_bindings,
                decl_slots,
                eval_memo,
                ch,
            )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, key^, children=ch^
            )
        if case .type_signature(p_span) = kind:
            var p_end = Int(p_span.start) + Int(p_span.count)
            if p_end > len(type_arena._fn_param_pool):
                return _B1AtomClass(_B1_CLS_OPAQUE, used_bind)
            var has_any_default = False
            var key = "T9:" + Self._b1_fn_param_span_meta_key(
                type_arena, p_span, has_any_default
            )
            if p_span.count == 0:
                return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, key^)
            var ch = List[_B1PartAtom](capacity=Int(p_span.count))
            Self._b1_push_fn_param_spans_children(
                p_span,
                False,
                SliceSpan(0, 0),
                False,
                TypeId.INVALID,
                has_any_default,
                nd,
                used_bind,
                type_arena,
                expr_store,
                comp_bindings,
                decl_slots,
                eval_memo,
                ch,
            )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, key^, children=ch^
            )
        if case .func_gen_type_builder(a0, a1, a2, a3, a4, a5) = kind:
            var mask: UInt8 = 0
            if a0.is_valid():
                mask |= 1
            if a1.is_valid():
                mask |= 2
            if a2.is_valid():
                mask |= 4
            if a3.is_valid():
                mask |= 8
            if a4.is_valid():
                mask |= 16
            if a5.is_valid():
                mask |= 32
            var key = "T8:" + String(mask)
            if mask == 0:
                return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, key^)
            var slots_a: List[ParamExprId] = [a0, a1, a2, a3, a4, a5]
            var res_a = List[Optional[PValue]](capacity=6)
            var slot_used = List[Bool](capacity=6)
            for si in range(6):
                if slots_a[si].is_valid():
                    var direct_val = _b1_is_direct_concrete_expr(
                        slots_a[si], expr_store, comp_bindings
                    )
                    slot_used.append(used_bind or (not direct_val))
                    res_a.append(
                        _b1_resolve_span_elem_pval_memo(
                            expr_store,
                            slots_a[si],
                            comp_bindings,
                            decl_slots,
                            eval_memo,
                        )
                    )
                else:
                    slot_used.append(used_bind)
                    res_a.append(None)
            var ch = List[_B1PartAtom](capacity=12)
            for si in range(6):
                if slots_a[si].is_valid():
                    if case .some(pv) = res_a[si]:
                        if case .type_val(pt) = pv:
                            ch.append(
                                _B1PartAtom(
                                    _B1_ATOM_TYPE,
                                    nd,
                                    tid=pt,
                                    used_bind=slot_used[si],
                                )
                            )
                        else:
                            ch.append(
                                _B1PartAtom(
                                    _B1_ATOM_WILDCARD,
                                    nd,
                                    used_bind=slot_used[si],
                                )
                            )
                    else:
                        ch.append(
                            _B1PartAtom(
                                _B1_ATOM_WILDCARD,
                                nd,
                                used_bind=slot_used[si],
                            )
                        )
            for rev_i in range(6):
                var si = 5 - rev_i
                if slots_a[si].is_valid():
                    if case .some(pv) = res_a[si]:
                        if case .type_val(_) = pv:
                            ch.append(
                                _B1PartAtom(
                                    _B1_ATOM_TYPEVAL_TAG,
                                    nd,
                                    used_bind=slot_used[si],
                                )
                            )
                        else:
                            ch.append(
                                _B1PartAtom(
                                    _B1_ATOM_PVAL,
                                    nd,
                                    pv=pv,
                                    used_bind=slot_used[si],
                                )
                            )
                    else:
                        ch.append(
                            _B1PartAtom(
                                _B1_ATOM_WILDCARD,
                                nd,
                                used_bind=slot_used[si],
                            )
                        )
            return _B1AtomClass(
                _B1_CLS_COMPOSITE, used_bind, nd, key^, children=ch^
            )
        if case .trait_intersection(span) = kind:
            var key = "T3:" + String(span.count)
            var end = Int(span.start) + Int(span.count)
            if end <= len(type_arena._trait_ref_pool):
                for i in range(Int(span.start), end):
                    key += ":" + String(type_arena._trait_ref_pool[i].raw)
            return _B1AtomClass(_B1_CLS_LEAF, used_bind, nd, key^)
        return _B1AtomClass(_B1_CLS_OPAQUE, used_bind)

    @staticmethod
    def _b1_push_struct_like_children(
        bucket: List[Int],
        classes: List[_B1AtomClass],
        mut stacks: List[List[_B1PartAtom]],
        type_arena: TypeArena,
        expr_store: ParamExprStore,
        comp_bindings: Dict[ParamExprId, PValue],
        decl_slots: Dict[DeclId, PValue],
        mut eval_memo: Dict[ParamExprId, Optional[PValue]],
    ):
        var b_len = len(bucket)
        if b_len == 0:
            return
        var first_u = bucket[0]
        var count = Int(classes[first_u].struct_span.count)
        var nd = classes[first_u].next_depth
        if count == 0:
            return
        var resolved = List[Optional[PValue]](capacity=b_len * count)
        var child_used = List[Bool](capacity=b_len * count)
        var has_non_tv = List[Bool](capacity=count)
        var tv_count = List[Int](capacity=count)
        for _ in range(count):
            has_non_tv.append(False)
            tv_count.append(0)
        for bi in range(b_len):
            var u = bucket[bi]
            var parent_used_bind = classes[u].used_binding
            var start = Int(classes[u].struct_span.start)
            for ai in range(count):
                var pe = type_arena._param_id_pool[start + ai]
                var direct_val = _b1_is_direct_concrete_expr(
                    pe, expr_store, comp_bindings
                )
                child_used.append(parent_used_bind or (not direct_val))
                var opt_pv = _b1_resolve_span_elem_pval_memo(
                    expr_store, pe, comp_bindings, decl_slots, eval_memo
                )
                if case .some(pv) = opt_pv:
                    if case .type_val(_) = pv:
                        tv_count[ai] += 1
                    else:
                        has_non_tv[ai] = True
                resolved.append(opt_pv)
        for bi in range(b_len):
            var u = bucket[bi]
            var base = bi * count
            for ai in range(count):
                if tv_count[ai] >= 2:
                    var ub = child_used[base + ai]
                    if case .some(pv) = resolved[base + ai]:
                        if case .type_val(pt) = pv:
                            stacks[u].append(
                                _B1PartAtom(
                                    _B1_ATOM_TYPE, nd, tid=pt, used_bind=ub
                                )
                            )
                        else:
                            stacks[u].append(
                                _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=ub)
                            )
                    else:
                        stacks[u].append(
                            _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=ub)
                        )
            for rev_i in range(count):
                var ai = count - 1 - rev_i
                if has_non_tv[ai]:
                    var ub = child_used[base + ai]
                    if case .some(pv) = resolved[base + ai]:
                        if case .type_val(_) = pv:
                            stacks[u].append(
                                _B1PartAtom(
                                    _B1_ATOM_TYPEVAL_TAG, nd, used_bind=ub
                                )
                            )
                        else:
                            stacks[u].append(
                                _B1PartAtom(
                                    _B1_ATOM_PVAL, nd, pv=pv, used_bind=ub
                                )
                            )
                    else:
                        stacks[u].append(
                            _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=ub)
                        )

    @staticmethod
    def _b1_push_struct_like_children_bipartite(
        l_bucket: List[Int],
        l_classes: List[_B1AtomClass],
        mut left_stacks: List[List[_B1PartAtom]],
        r_bucket: List[Int],
        r_classes: List[_B1AtomClass],
        mut right_stacks: List[List[_B1PartAtom]],
        type_arena: TypeArena,
        expr_store: ParamExprStore,
        comp_bindings: Dict[ParamExprId, PValue],
        decl_slots: Dict[DeclId, PValue],
        mut eval_memo: Dict[ParamExprId, Optional[PValue]],
    ):
        var lb_len = len(l_bucket)
        var rb_len = len(r_bucket)
        if lb_len == 0 or rb_len == 0:
            return
        var first_u = l_bucket[0]
        var count = Int(l_classes[first_u].struct_span.count)
        var nd = l_classes[first_u].next_depth
        if count == 0:
            return
        var l_res = List[Optional[PValue]](capacity=lb_len * count)
        var r_res = List[Optional[PValue]](capacity=rb_len * count)
        var l_used = List[Bool](capacity=lb_len * count)
        var r_used = List[Bool](capacity=rb_len * count)
        var has_non_tv = List[Bool](capacity=count)
        var l_tv = List[Bool](capacity=count)
        var r_tv = List[Bool](capacity=count)
        for _ in range(count):
            has_non_tv.append(False)
            l_tv.append(False)
            r_tv.append(False)
        for bi in range(lb_len):
            var u = l_bucket[bi]
            var parent_used_bind = l_classes[u].used_binding
            var start = Int(l_classes[u].struct_span.start)
            for ai in range(count):
                var pe = type_arena._param_id_pool[start + ai]
                var direct_val = _b1_is_direct_concrete_expr(
                    pe, expr_store, comp_bindings
                )
                l_used.append(parent_used_bind or (not direct_val))
                var opt_pv = _b1_resolve_span_elem_pval_memo(
                    expr_store, pe, comp_bindings, decl_slots, eval_memo
                )
                if case .some(pv) = opt_pv:
                    if case .type_val(_) = pv:
                        l_tv[ai] = True
                    else:
                        has_non_tv[ai] = True
                l_res.append(opt_pv)
        for bi in range(rb_len):
            var v = r_bucket[bi]
            var parent_used_bind = r_classes[v].used_binding
            var start = Int(r_classes[v].struct_span.start)
            for ai in range(count):
                var pe = type_arena._param_id_pool[start + ai]
                var direct_val = _b1_is_direct_concrete_expr(
                    pe, expr_store, comp_bindings
                )
                r_used.append(parent_used_bind or (not direct_val))
                var opt_pv = _b1_resolve_span_elem_pval_memo(
                    expr_store, pe, comp_bindings, decl_slots, eval_memo
                )
                if case .some(pv) = opt_pv:
                    if case .type_val(_) = pv:
                        r_tv[ai] = True
                    else:
                        has_non_tv[ai] = True
                r_res.append(opt_pv)
        for bi in range(lb_len):
            var u = l_bucket[bi]
            var base = bi * count
            for ai in range(count):
                if l_tv[ai] and r_tv[ai]:
                    var ub = l_used[base + ai]
                    if case .some(pv) = l_res[base + ai]:
                        if case .type_val(pt) = pv:
                            left_stacks[u].append(
                                _B1PartAtom(
                                    _B1_ATOM_TYPE, nd, tid=pt, used_bind=ub
                                )
                            )
                        else:
                            left_stacks[u].append(
                                _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=ub)
                            )
                    else:
                        left_stacks[u].append(
                            _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=ub)
                        )
            for rev_i in range(count):
                var ai = count - 1 - rev_i
                if has_non_tv[ai]:
                    var ub = l_used[base + ai]
                    if case .some(pv) = l_res[base + ai]:
                        if case .type_val(_) = pv:
                            left_stacks[u].append(
                                _B1PartAtom(
                                    _B1_ATOM_TYPEVAL_TAG, nd, used_bind=ub
                                )
                            )
                        else:
                            left_stacks[u].append(
                                _B1PartAtom(
                                    _B1_ATOM_PVAL, nd, pv=pv, used_bind=ub
                                )
                            )
                    else:
                        left_stacks[u].append(
                            _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=ub)
                        )
        for bi in range(rb_len):
            var v = r_bucket[bi]
            var base = bi * count
            for ai in range(count):
                if l_tv[ai] and r_tv[ai]:
                    var ub = r_used[base + ai]
                    if case .some(pv) = r_res[base + ai]:
                        if case .type_val(pt) = pv:
                            right_stacks[v].append(
                                _B1PartAtom(
                                    _B1_ATOM_TYPE, nd, tid=pt, used_bind=ub
                                )
                            )
                        else:
                            right_stacks[v].append(
                                _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=ub)
                            )
                    else:
                        right_stacks[v].append(
                            _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=ub)
                        )
            for rev_i in range(count):
                var ai = count - 1 - rev_i
                if has_non_tv[ai]:
                    var ub = r_used[base + ai]
                    if case .some(pv) = r_res[base + ai]:
                        if case .type_val(_) = pv:
                            right_stacks[v].append(
                                _B1PartAtom(
                                    _B1_ATOM_TYPEVAL_TAG, nd, used_bind=ub
                                )
                            )
                        else:
                            right_stacks[v].append(
                                _B1PartAtom(
                                    _B1_ATOM_PVAL, nd, pv=pv, used_bind=ub
                                )
                            )
                    else:
                        right_stacks[v].append(
                            _B1PartAtom(_B1_ATOM_WILDCARD, nd, used_bind=ub)
                        )

    @staticmethod
    def collect_b1_candidate_pairs(
        pvs: List[PValue],
        type_arena: TypeArena,
        expr_store: ParamExprStore,
        comp_bindings: Dict[ParamExprId, PValue],
        decl_slots: Dict[DeclId, PValue],
        mut eval_memo: Dict[ParamExprId, Optional[PValue]],
        type_bind_idx: _CompTypeBindIndex,
        mut out_pairs: List[Tuple[Int, Int]],
        pv_deps: List[Set[Int]] = List[Set[Int]](),
        pv_decl_deps: List[Set[DeclId]] = List[Set[DeclId]](),
    ):
        var comp_idxs = List[Int]()
        for k in range(len(pvs)):
            if _b1_pval_has_type_or_composite(pvs[k]):
                comp_idxs.append(k)
        var m = len(comp_idxs)
        if m < 2:
            return
        if m <= 8:
            for i in range(m):
                for j in range(i + 1, m):
                    out_pairs.append((comp_idxs[i], comp_idxs[j]))
            return

        var item_has_deps = List[Bool](capacity=len(pvs))
        for k in range(len(pvs)):
            var hd = (k < len(pv_deps) and len(pv_deps[k]) > 0) or (
                k < len(pv_decl_deps) and len(pv_decl_deps[k]) > 0
            )
            item_has_deps.append(hd)

        var emitted_pairs = Set[UInt64]()
        var root_stacks = List[List[_B1PartAtom]](capacity=m)
        for i in range(m):
            var st = List[_B1PartAtom](capacity=1)
            st.append(_B1PartAtom(_B1_ATOM_PVAL, 0, pv=pvs[comp_idxs[i]]))
            root_stacks.append(st^)
        var tasks = List[_B1PartTask]()
        tasks.append(_B1PartTask(False, comp_idxs^, root_stacks^))

        while len(tasks) > 0:
            var task = tasks.pop()
            if not task.is_bipartite:
                var n = len(task.left_items)
                if n < 2 or len(task.left_stacks[0]) == 0:
                    continue
                var rem_len = len(task.left_stacks[0]) - 1
                var classes = List[_B1AtomClass](capacity=n)
                var wildcards = List[Int]()
                var opaques = List[Int]()
                var key_to_bid = Dict[String, Int]()
                var buckets = List[List[Int]]()
                var bucket_cls_kind = List[UInt8]()
                for u in range(n):
                    var atom = task.left_stacks[u].pop()
                    var cls = Self._b1_classify_atom(
                        atom,
                        type_arena,
                        expr_store,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                        type_bind_idx,
                    )
                    if cls.cls_kind == _B1_CLS_WILDCARD:
                        wildcards.append(u)
                    elif cls.cls_kind == _B1_CLS_OPAQUE:
                        opaques.append(u)
                    else:
                        if case .some(bid) = key_to_bid.find(cls.key):
                            buckets[bid].append(u)
                        else:
                            var new_bid = len(buckets)
                            key_to_bid[cls.key] = new_bid
                            var bl = List[Int]()
                            bl.append(u)
                            buckets.append(bl^)
                            bucket_cls_kind.append(cls.cls_kind)
                    classes.append(cls^)
                for oi in range(len(opaques)):
                    var ou = opaques[oi]
                    var ok = task.left_items[ou]
                    for v in range(n):
                        if v != ou:
                            Self._b1_emit_pair(
                                ok,
                                task.left_items[v],
                                emitted_pairs,
                                out_pairs,
                            )
                var num_b = len(buckets)
                if num_b >= 2:
                    var r0 = Self._b1_pick_best_rep(
                        buckets[0], task.left_items, classes, item_has_deps
                    )
                    var r1 = Self._b1_pick_best_rep(
                        buckets[1], task.left_items, classes, item_has_deps
                    )
                    for bi in range(len(buckets[0])):
                        Self._b1_emit_pair(
                            task.left_items[buckets[0][bi]],
                            r1,
                            emitted_pairs,
                            out_pairs,
                        )
                    for bid in range(1, num_b):
                        for bi in range(len(buckets[bid])):
                            Self._b1_emit_pair(
                                task.left_items[buckets[bid][bi]],
                                r0,
                                emitted_pairs,
                                out_pairs,
                            )
                if (
                    num_b == 1
                    and bucket_cls_kind[0] == _B1_CLS_LEAF
                    and len(wildcards) > 0
                ):
                    if rem_len > 0:
                        var mg_items = List[Int](
                            capacity=len(buckets[0]) + len(wildcards)
                        )
                        var mg_stacks = List[List[_B1PartAtom]](
                            capacity=len(buckets[0]) + len(wildcards)
                        )
                        for bi in range(len(buckets[0])):
                            var u = buckets[0][bi]
                            mg_items.append(task.left_items[u])
                            var mv = List[_B1PartAtom]()
                            swap(mv, task.left_stacks[u])
                            mg_stacks.append(mv^)
                        for wi in range(len(wildcards)):
                            var u = wildcards[wi]
                            mg_items.append(task.left_items[u])
                            var mv = List[_B1PartAtom]()
                            swap(mv, task.left_stacks[u])
                            mg_stacks.append(mv^)
                        tasks.append(_B1PartTask(False, mg_items^, mg_stacks^))
                    continue
                if len(wildcards) > 0 and num_b > 0 and rem_len > 0:
                    var wl_items = List[Int](capacity=len(wildcards))
                    var wl_stacks = List[List[_B1PartAtom]](
                        capacity=len(wildcards)
                    )
                    for wi in range(len(wildcards)):
                        var u = wildcards[wi]
                        wl_items.append(task.left_items[u])
                        wl_stacks.append(task.left_stacks[u].copy())
                    var total_c = 0
                    for bid in range(num_b):
                        total_c += len(buckets[bid])
                    var cr_items = List[Int](capacity=total_c)
                    var cr_stacks = List[List[_B1PartAtom]](capacity=total_c)
                    for bid in range(num_b):
                        for bi in range(len(buckets[bid])):
                            var u = buckets[bid][bi]
                            cr_items.append(task.left_items[u])
                            cr_stacks.append(task.left_stacks[u].copy())
                    tasks.append(
                        _B1PartTask(
                            True,
                            wl_items^,
                            wl_stacks^,
                            cr_items^,
                            cr_stacks^,
                        )
                    )
                if len(wildcards) >= 2 and rem_len > 0:
                    var w_items = List[Int](capacity=len(wildcards))
                    var w_stacks = List[List[_B1PartAtom]](
                        capacity=len(wildcards)
                    )
                    for wi in range(len(wildcards)):
                        var u = wildcards[wi]
                        w_items.append(task.left_items[u])
                        var mv = List[_B1PartAtom]()
                        swap(mv, task.left_stacks[u])
                        w_stacks.append(mv^)
                    tasks.append(_B1PartTask(False, w_items^, w_stacks^))
                for bid in range(num_b):
                    var blen = len(buckets[bid])
                    if blen < 2:
                        continue
                    var bck = bucket_cls_kind[bid]
                    if bck == _B1_CLS_LEAF:
                        if rem_len == 0:
                            continue
                    elif bck == _B1_CLS_COMPOSITE:
                        for bi in range(blen):
                            var u = buckets[bid][bi]
                            for ci in range(len(classes[u].children)):
                                task.left_stacks[u].append(
                                    classes[u].children[ci]
                                )
                    elif bck == _B1_CLS_STRUCT_LIKE:
                        Self._b1_push_struct_like_children(
                            buckets[bid],
                            classes,
                            task.left_stacks,
                            type_arena,
                            expr_store,
                            comp_bindings,
                            decl_slots,
                            eval_memo,
                        )
                    if len(task.left_stacks[buckets[bid][0]]) == 0:
                        continue
                    var c_items = List[Int](capacity=blen)
                    var c_stacks = List[List[_B1PartAtom]](capacity=blen)
                    for bi in range(blen):
                        var u = buckets[bid][bi]
                        c_items.append(task.left_items[u])
                        var mv = List[_B1PartAtom]()
                        swap(mv, task.left_stacks[u])
                        c_stacks.append(mv^)
                    tasks.append(_B1PartTask(False, c_items^, c_stacks^))
            else:
                var nl = len(task.left_items)
                var nr = len(task.right_items)
                if nl == 0 or nr == 0 or len(task.left_stacks[0]) == 0:
                    continue
                var rem_len = len(task.left_stacks[0]) - 1
                var l_classes = List[_B1AtomClass](capacity=nl)
                var l_wild = List[Int]()
                var l_opaque = List[Int]()
                var l_key_to_bid = Dict[String, Int]()
                var l_bucket_keys = List[String]()
                var l_buckets = List[List[Int]]()
                var l_bucket_cls_kind = List[UInt8]()
                for u in range(nl):
                    var atom = task.left_stacks[u].pop()
                    var cls = Self._b1_classify_atom(
                        atom,
                        type_arena,
                        expr_store,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                        type_bind_idx,
                    )
                    if cls.cls_kind == _B1_CLS_WILDCARD:
                        l_wild.append(u)
                    elif cls.cls_kind == _B1_CLS_OPAQUE:
                        l_opaque.append(u)
                    else:
                        if case .some(bid) = l_key_to_bid.find(cls.key):
                            l_buckets[bid].append(u)
                        else:
                            var new_bid = len(l_buckets)
                            l_key_to_bid[cls.key] = new_bid
                            l_bucket_keys.append(cls.key)
                            var bl = List[Int]()
                            bl.append(u)
                            l_buckets.append(bl^)
                            l_bucket_cls_kind.append(cls.cls_kind)
                    l_classes.append(cls^)
                var r_classes = List[_B1AtomClass](capacity=nr)
                var r_wild = List[Int]()
                var r_opaque = List[Int]()
                var r_key_to_bid = Dict[String, Int]()
                var r_bucket_keys = List[String]()
                var r_buckets = List[List[Int]]()
                var r_bucket_cls_kind = List[UInt8]()
                for v in range(nr):
                    var atom = task.right_stacks[v].pop()
                    var cls = Self._b1_classify_atom(
                        atom,
                        type_arena,
                        expr_store,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                        type_bind_idx,
                    )
                    if cls.cls_kind == _B1_CLS_WILDCARD:
                        r_wild.append(v)
                    elif cls.cls_kind == _B1_CLS_OPAQUE:
                        r_opaque.append(v)
                    else:
                        if case .some(bid) = r_key_to_bid.find(cls.key):
                            r_buckets[bid].append(v)
                        else:
                            var new_bid = len(r_buckets)
                            r_key_to_bid[cls.key] = new_bid
                            r_bucket_keys.append(cls.key)
                            var bl = List[Int]()
                            bl.append(v)
                            r_buckets.append(bl^)
                            r_bucket_cls_kind.append(cls.cls_kind)
                    r_classes.append(cls^)
                for oi in range(len(l_opaque)):
                    var lk = task.left_items[l_opaque[oi]]
                    for v in range(nr):
                        Self._b1_emit_pair(
                            lk, task.right_items[v], emitted_pairs, out_pairs
                        )
                for oi in range(len(r_opaque)):
                    var rk = task.right_items[r_opaque[oi]]
                    for u in range(nl):
                        Self._b1_emit_pair(
                            task.left_items[u], rk, emitted_pairs, out_pairs
                        )
                var ml = len(l_buckets)
                var mr = len(r_buckets)
                if ml > 0 and mr > 0:
                    var rk0 = r_bucket_keys[0]
                    var rrep0 = Self._b1_pick_best_rep(
                        r_buckets[0], task.right_items, r_classes, item_has_deps
                    )
                    var rrep1 = rrep0
                    if mr >= 2:
                        rrep1 = Self._b1_pick_best_rep(
                            r_buckets[1],
                            task.right_items,
                            r_classes,
                            item_has_deps,
                        )
                    for lbid in range(ml):
                        if l_bucket_keys[lbid] != rk0:
                            for bi in range(len(l_buckets[lbid])):
                                Self._b1_emit_pair(
                                    task.left_items[l_buckets[lbid][bi]],
                                    rrep0,
                                    emitted_pairs,
                                    out_pairs,
                                )
                        elif mr >= 2:
                            for bi in range(len(l_buckets[lbid])):
                                Self._b1_emit_pair(
                                    task.left_items[l_buckets[lbid][bi]],
                                    rrep1,
                                    emitted_pairs,
                                    out_pairs,
                                )
                    var lk0 = l_bucket_keys[0]
                    var lrep0 = Self._b1_pick_best_rep(
                        l_buckets[0], task.left_items, l_classes, item_has_deps
                    )
                    var lrep1 = lrep0
                    if ml >= 2:
                        lrep1 = Self._b1_pick_best_rep(
                            l_buckets[1],
                            task.left_items,
                            l_classes,
                            item_has_deps,
                        )
                    for rbid in range(mr):
                        if r_bucket_keys[rbid] != lk0:
                            for bi in range(len(r_buckets[rbid])):
                                Self._b1_emit_pair(
                                    task.right_items[r_buckets[rbid][bi]],
                                    lrep0,
                                    emitted_pairs,
                                    out_pairs,
                                )
                        elif ml >= 2:
                            for bi in range(len(r_buckets[rbid])):
                                Self._b1_emit_pair(
                                    task.right_items[r_buckets[rbid][bi]],
                                    lrep1,
                                    emitted_pairs,
                                    out_pairs,
                                )
                var single_leaf_agree = (
                    ml == 1
                    and mr == 1
                    and l_bucket_keys[0] == r_bucket_keys[0]
                    and l_bucket_cls_kind[0] == _B1_CLS_LEAF
                )
                if ml == 0 or mr == 0 or single_leaf_agree:
                    if rem_len > 0:
                        var nl_items = List[Int](capacity=nl)
                        var nl_stacks = List[List[_B1PartAtom]](capacity=nl)
                        for wi in range(len(l_wild)):
                            var u = l_wild[wi]
                            nl_items.append(task.left_items[u])
                            var mv = List[_B1PartAtom]()
                            swap(mv, task.left_stacks[u])
                            nl_stacks.append(mv^)
                        for lbid in range(ml):
                            for bi in range(len(l_buckets[lbid])):
                                var u = l_buckets[lbid][bi]
                                nl_items.append(task.left_items[u])
                                var mv = List[_B1PartAtom]()
                                swap(mv, task.left_stacks[u])
                                nl_stacks.append(mv^)
                        var nr_items = List[Int](capacity=nr)
                        var nr_stacks = List[List[_B1PartAtom]](capacity=nr)
                        for wi in range(len(r_wild)):
                            var v = r_wild[wi]
                            nr_items.append(task.right_items[v])
                            var mv = List[_B1PartAtom]()
                            swap(mv, task.right_stacks[v])
                            nr_stacks.append(mv^)
                        for rbid in range(mr):
                            for bi in range(len(r_buckets[rbid])):
                                var v = r_buckets[rbid][bi]
                                nr_items.append(task.right_items[v])
                                var mv = List[_B1PartAtom]()
                                swap(mv, task.right_stacks[v])
                                nr_stacks.append(mv^)
                        if len(nl_items) > 0 and len(nr_items) > 0:
                            tasks.append(
                                _B1PartTask(
                                    True,
                                    nl_items^,
                                    nl_stacks^,
                                    nr_items^,
                                    nr_stacks^,
                                )
                            )
                    continue

                if len(l_wild) > 0 and rem_len > 0:
                    var wl_items = List[Int](capacity=len(l_wild))
                    var wl_stacks = List[List[_B1PartAtom]](
                        capacity=len(l_wild)
                    )
                    for wi in range(len(l_wild)):
                        var u = l_wild[wi]
                        wl_items.append(task.left_items[u])
                        wl_stacks.append(task.left_stacks[u].copy())
                    var cr_items = List[Int]()
                    var cr_stacks = List[List[_B1PartAtom]]()
                    for wi in range(len(r_wild)):
                        var v = r_wild[wi]
                        cr_items.append(task.right_items[v])
                        cr_stacks.append(task.right_stacks[v].copy())
                    for rbid in range(mr):
                        for bi in range(len(r_buckets[rbid])):
                            var v = r_buckets[rbid][bi]
                            cr_items.append(task.right_items[v])
                            cr_stacks.append(task.right_stacks[v].copy())
                    if len(cr_items) > 0:
                        tasks.append(
                            _B1PartTask(
                                True,
                                wl_items^,
                                wl_stacks^,
                                cr_items^,
                                cr_stacks^,
                            )
                        )
                if len(r_wild) > 0 and rem_len > 0:
                    var cl_items = List[Int]()
                    var cl_stacks = List[List[_B1PartAtom]]()
                    for lbid in range(ml):
                        for bi in range(len(l_buckets[lbid])):
                            var u = l_buckets[lbid][bi]
                            cl_items.append(task.left_items[u])
                            cl_stacks.append(task.left_stacks[u].copy())
                    var wr_items = List[Int](capacity=len(r_wild))
                    var wr_stacks = List[List[_B1PartAtom]](
                        capacity=len(r_wild)
                    )
                    for wi in range(len(r_wild)):
                        var v = r_wild[wi]
                        wr_items.append(task.right_items[v])
                        wr_stacks.append(task.right_stacks[v].copy())
                    if len(cl_items) > 0:
                        tasks.append(
                            _B1PartTask(
                                True,
                                cl_items^,
                                cl_stacks^,
                                wr_items^,
                                wr_stacks^,
                            )
                        )
                for lbid in range(ml):
                    if case .some(rbid) = r_key_to_bid.find(
                        l_bucket_keys[lbid]
                    ):
                        var bck = l_bucket_cls_kind[lbid]
                        if bck == _B1_CLS_LEAF:
                            if rem_len == 0:
                                continue
                        elif bck == _B1_CLS_COMPOSITE:
                            for bi in range(len(l_buckets[lbid])):
                                var u = l_buckets[lbid][bi]
                                for ci in range(len(l_classes[u].children)):
                                    task.left_stacks[u].append(
                                        l_classes[u].children[ci]
                                    )
                            for bi in range(len(r_buckets[rbid])):
                                var v = r_buckets[rbid][bi]
                                for ci in range(len(r_classes[v].children)):
                                    task.right_stacks[v].append(
                                        r_classes[v].children[ci]
                                    )
                        elif bck == _B1_CLS_STRUCT_LIKE:
                            Self._b1_push_struct_like_children_bipartite(
                                l_buckets[lbid],
                                l_classes,
                                task.left_stacks,
                                r_buckets[rbid],
                                r_classes,
                                task.right_stacks,
                                type_arena,
                                expr_store,
                                comp_bindings,
                                decl_slots,
                                eval_memo,
                            )
                        if (
                            len(task.left_stacks[l_buckets[lbid][0]]) == 0
                            or len(task.right_stacks[r_buckets[rbid][0]]) == 0
                        ):
                            continue
                        var nl_items = List[Int](capacity=len(l_buckets[lbid]))
                        var nl_stacks = List[List[_B1PartAtom]](
                            capacity=len(l_buckets[lbid])
                        )
                        for bi in range(len(l_buckets[lbid])):
                            var u = l_buckets[lbid][bi]
                            nl_items.append(task.left_items[u])
                            var mv = List[_B1PartAtom]()
                            swap(mv, task.left_stacks[u])
                            nl_stacks.append(mv^)
                        var nr_items = List[Int](capacity=len(r_buckets[rbid]))
                        var nr_stacks = List[List[_B1PartAtom]](
                            capacity=len(r_buckets[rbid])
                        )
                        for bi in range(len(r_buckets[rbid])):
                            var v = r_buckets[rbid][bi]
                            nr_items.append(task.right_items[v])
                            var mv = List[_B1PartAtom]()
                            swap(mv, task.right_stacks[v])
                            nr_stacks.append(mv^)
                        tasks.append(
                            _B1PartTask(
                                True,
                                nl_items^,
                                nl_stacks^,
                                nr_items^,
                                nr_stacks^,
                            )
                        )


def _b1_types_structurally_disjoint(
    tid_a: TypeId,
    tid_b: TypeId,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    comp_bindings: Dict[ParamExprId, PValue],
    decl_slots: Dict[DeclId, PValue],
    mut eval_memo: Dict[ParamExprId, Optional[PValue]],
    type_bind_idx: _CompTypeBindIndex,
    depth: Int = 0,
) -> Bool:
    if depth > 24:
        return False
    var ta = type_arena.resolve_canonical(tid_a)
    var tb = type_arena.resolve_canonical(tid_b)
    var steps = 0
    while (
        steps < 32 and ta.is_valid() and Int(ta.raw) < Int(type_arena.count())
    ):
        if case .some(nt) = _b1_resolve_type_kind_from_comp_and_slots_indexed(
            type_arena.get(ta).kind,
            expr_store,
            comp_bindings,
            decl_slots,
            type_bind_idx,
        ):
            if nt == ta:
                break
            ta = type_arena.resolve_canonical(nt)
            steps += 1
        else:
            break
    steps = 0
    while (
        steps < 32 and tb.is_valid() and Int(tb.raw) < Int(type_arena.count())
    ):
        if case .some(nt) = _b1_resolve_type_kind_from_comp_and_slots_indexed(
            type_arena.get(tb).kind,
            expr_store,
            comp_bindings,
            decl_slots,
            type_bind_idx,
        ):
            if nt == tb:
                break
            tb = type_arena.resolve_canonical(nt)
            steps += 1
        else:
            break
    if ta == tb:
        return False
    if not ta.is_valid() or not tb.is_valid():
        return False
    var ka = type_arena.get(ta).kind
    var kb = type_arena.get(tb).kind
    if _b1_type_kind_is_direct_symbolic(ka) or _b1_type_kind_is_direct_symbolic(
        kb
    ):
        return False

    var atom_a = B1Partitioner._b1_classify_atom(
        _B1PartAtom(_B1_ATOM_TYPE, UInt8(depth), tid=ta),
        type_arena,
        expr_store,
        comp_bindings,
        decl_slots,
        eval_memo,
        type_bind_idx,
    )
    var atom_b = B1Partitioner._b1_classify_atom(
        _B1PartAtom(_B1_ATOM_TYPE, UInt8(depth), tid=tb),
        type_arena,
        expr_store,
        comp_bindings,
        decl_slots,
        eval_memo,
        type_bind_idx,
    )
    if (
        atom_a.cls_kind == _B1_CLS_WILDCARD
        or atom_b.cls_kind == _B1_CLS_WILDCARD
        or atom_a.cls_kind == _B1_CLS_OPAQUE
        or atom_b.cls_kind == _B1_CLS_OPAQUE
    ):
        return False
    if atom_a.key != atom_b.key:
        return True
    if case .struct_type(_, span_a) = ka:
        if case .struct_type(_, span_b) = kb:
            if span_a.count != span_b.count:
                return True
            for i in range(Int(span_a.count)):
                var pa = type_arena._param_id_pool[Int(span_a.start) + i]
                var pb = type_arena._param_id_pool[Int(span_b.start) + i]
                var pva = _b1_resolve_span_elem_pval_memo(
                    expr_store, pa, comp_bindings, decl_slots, eval_memo
                )
                var pvb = _b1_resolve_span_elem_pval_memo(
                    expr_store, pb, comp_bindings, decl_slots, eval_memo
                )
                if pva and pvb:
                    if b1_pvals_conflict(
                        pva.value(),
                        pvb.value(),
                        type_arena,
                        expr_store,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                        type_bind_idx,
                        depth + 1,
                    ):
                        return True
            return False
    if case .fn_type(pa_span, aa_span, ret_a, _) = ka:
        if case .fn_type(pb_span, ab_span, ret_b, _) = kb:
            if _b1_types_structurally_disjoint(
                ret_a,
                ret_b,
                type_arena,
                expr_store,
                comp_bindings,
                decl_slots,
                eval_memo,
                type_bind_idx,
                depth + 1,
            ):
                return True
            for i in range(Int(pa_span.count)):
                var fp_a = type_arena._fn_param_pool[Int(pa_span.start) + i]
                var fp_b = type_arena._fn_param_pool[Int(pb_span.start) + i]
                if _b1_types_structurally_disjoint(
                    fp_a.type_id,
                    fp_b.type_id,
                    type_arena,
                    expr_store,
                    comp_bindings,
                    decl_slots,
                    eval_memo,
                    type_bind_idx,
                    depth + 1,
                ):
                    return True
                if fp_a.has_default and fp_b.has_default:
                    var da = _b1_resolve_span_elem_pval_memo(
                        expr_store,
                        fp_a.default_expr,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                    )
                    var db = _b1_resolve_span_elem_pval_memo(
                        expr_store,
                        fp_b.default_expr,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                    )
                    if da and db:
                        if b1_pvals_conflict(
                            da.value(),
                            db.value(),
                            type_arena,
                            expr_store,
                            comp_bindings,
                            decl_slots,
                            eval_memo,
                            type_bind_idx,
                            depth + 1,
                        ):
                            return True
            for i in range(Int(aa_span.count)):
                var fa_a = type_arena._fn_param_pool[Int(aa_span.start) + i]
                var fa_b = type_arena._fn_param_pool[Int(ab_span.start) + i]
                if _b1_types_structurally_disjoint(
                    fa_a.type_id,
                    fa_b.type_id,
                    type_arena,
                    expr_store,
                    comp_bindings,
                    decl_slots,
                    eval_memo,
                    type_bind_idx,
                    depth + 1,
                ):
                    return True
                if fa_a.has_default and fa_b.has_default:
                    var da = _b1_resolve_span_elem_pval_memo(
                        expr_store,
                        fa_a.default_expr,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                    )
                    var db = _b1_resolve_span_elem_pval_memo(
                        expr_store,
                        fa_b.default_expr,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                    )
                    if da and db:
                        if b1_pvals_conflict(
                            da.value(),
                            db.value(),
                            type_arena,
                            expr_store,
                            comp_bindings,
                            decl_slots,
                            eval_memo,
                            type_bind_idx,
                            depth + 1,
                        ):
                            return True
            return False
    if case .generator_type(pa_span, body_a, _) = ka:
        if case .generator_type(pb_span, body_b, _) = kb:
            if _b1_types_structurally_disjoint(
                body_a,
                body_b,
                type_arena,
                expr_store,
                comp_bindings,
                decl_slots,
                eval_memo,
                type_bind_idx,
                depth + 1,
            ):
                return True
            for i in range(Int(pa_span.count)):
                var fp_a = type_arena._fn_param_pool[Int(pa_span.start) + i]
                var fp_b = type_arena._fn_param_pool[Int(pb_span.start) + i]
                if fp_a.has_default and fp_b.has_default:
                    var da = _b1_resolve_span_elem_pval_memo(
                        expr_store,
                        fp_a.default_expr,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                    )
                    var db = _b1_resolve_span_elem_pval_memo(
                        expr_store,
                        fp_b.default_expr,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                    )
                    if da and db:
                        if b1_pvals_conflict(
                            da.value(),
                            db.value(),
                            type_arena,
                            expr_store,
                            comp_bindings,
                            decl_slots,
                            eval_memo,
                            type_bind_idx,
                            depth + 1,
                        ):
                            return True
            return False
    if case .type_signature(pa_span) = ka:
        if case .type_signature(pb_span) = kb:
            for i in range(Int(pa_span.count)):
                var fp_a = type_arena._fn_param_pool[Int(pa_span.start) + i]
                var fp_b = type_arena._fn_param_pool[Int(pb_span.start) + i]
                if fp_a.has_default and fp_b.has_default:
                    var da = _b1_resolve_span_elem_pval_memo(
                        expr_store,
                        fp_a.default_expr,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                    )
                    var db = _b1_resolve_span_elem_pval_memo(
                        expr_store,
                        fp_b.default_expr,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                    )
                    if da and db:
                        if b1_pvals_conflict(
                            da.value(),
                            db.value(),
                            type_arena,
                            expr_store,
                            comp_bindings,
                            decl_slots,
                            eval_memo,
                            type_bind_idx,
                            depth + 1,
                        ):
                            return True
            return False
    if case .func_gen_type_builder(a0, a1, a2, a3, a4, a5) = ka:
        if case .func_gen_type_builder(b0, b1, b2, b3, b4, b5) = kb:
            var sa: List[ParamExprId] = [a0, a1, a2, a3, a4, a5]
            var sb: List[ParamExprId] = [b0, b1, b2, b3, b4, b5]
            for i in range(6):
                if sa[i].is_valid() != sb[i].is_valid():
                    return True
                if sa[i].is_valid():
                    var pva = _b1_resolve_span_elem_pval_memo(
                        expr_store, sa[i], comp_bindings, decl_slots, eval_memo
                    )
                    var pvb = _b1_resolve_span_elem_pval_memo(
                        expr_store, sb[i], comp_bindings, decl_slots, eval_memo
                    )
                    if pva and pvb:
                        if b1_pvals_conflict(
                            pva.value(),
                            pvb.value(),
                            type_arena,
                            expr_store,
                            comp_bindings,
                            decl_slots,
                            eval_memo,
                            type_bind_idx,
                            depth + 1,
                        ):
                            return True
            return False
    if case .fn_literal(_, span_a) = ka:
        if case .fn_literal(_, span_b) = kb:
            if span_a.count != span_b.count:
                return True
            for i in range(Int(span_a.count)):
                var pa = type_arena._param_id_pool[Int(span_a.start) + i]
                var pb = type_arena._param_id_pool[Int(span_b.start) + i]
                var pva = _b1_resolve_span_elem_pval_memo(
                    expr_store, pa, comp_bindings, decl_slots, eval_memo
                )
                var pvb = _b1_resolve_span_elem_pval_memo(
                    expr_store, pb, comp_bindings, decl_slots, eval_memo
                )
                if pva and pvb:
                    if b1_pvals_conflict(
                        pva.value(),
                        pvb.value(),
                        type_arena,
                        expr_store,
                        comp_bindings,
                        decl_slots,
                        eval_memo,
                        type_bind_idx,
                        depth + 1,
                    ):
                        return True
            return False
    if case .tuple_type(span_a) = ka:
        if case .tuple_type(span_b) = kb:
            if span_a.count != span_b.count:
                return True
            for i in range(Int(span_a.count)):
                var ta_el = type_arena._type_id_pool[Int(span_a.start) + i]
                var tb_el = type_arena._type_id_pool[Int(span_b.start) + i]
                if _b1_types_structurally_disjoint(
                    ta_el,
                    tb_el,
                    type_arena,
                    expr_store,
                    comp_bindings,
                    decl_slots,
                    eval_memo,
                    type_bind_idx,
                    depth + 1,
                ):
                    return True
            return False
    if case .ref_type(in_a, _, addr_a) = ka:
        if case .ref_type(in_b, _, addr_b) = kb:
            if addr_a != addr_b:
                return True
            return _b1_types_structurally_disjoint(
                in_a,
                in_b,
                type_arena,
                expr_store,
                comp_bindings,
                decl_slots,
                eval_memo,
                type_bind_idx,
                depth + 1,
            )
    if case .pointer_type(in_a, addr_a, nn_a) = ka:
        if case .pointer_type(in_b, addr_b, nn_b) = kb:
            if addr_a != addr_b or nn_a != nn_b:
                return True
            return _b1_types_structurally_disjoint(
                in_a,
                in_b,
                type_arena,
                expr_store,
                comp_bindings,
                decl_slots,
                eval_memo,
                type_bind_idx,
                depth + 1,
            )
    if case .meta_type(in_a) = ka:
        if case .meta_type(in_b) = kb:
            return _b1_types_structurally_disjoint(
                in_a,
                in_b,
                type_arena,
                expr_store,
                comp_bindings,
                decl_slots,
                eval_memo,
                type_bind_idx,
                depth + 1,
            )
    if case .param_list_type(in_a) = ka:
        if case .param_list_type(in_b) = kb:
            return _b1_types_structurally_disjoint(
                in_a,
                in_b,
                type_arena,
                expr_store,
                comp_bindings,
                decl_slots,
                eval_memo,
                type_bind_idx,
                depth + 1,
            )
    if case .some_trait(in_a) = ka:
        if case .some_trait(in_b) = kb:
            return _b1_types_structurally_disjoint(
                in_a,
                in_b,
                type_arena,
                expr_store,
                comp_bindings,
                decl_slots,
                eval_memo,
                type_bind_idx,
                depth + 1,
            )
    if case .simd_type(wa, da) = ka:
        if case .simd_type(wb, db) = kb:
            var wva = _b1_resolve_span_elem_pval_memo(
                expr_store, wa, comp_bindings, decl_slots, eval_memo
            )
            var wvb = _b1_resolve_span_elem_pval_memo(
                expr_store, wb, comp_bindings, decl_slots, eval_memo
            )
            if (
                wva
                and wvb
                and b1_pvals_conflict(
                    wva.value(),
                    wvb.value(),
                    type_arena,
                    expr_store,
                    comp_bindings,
                    decl_slots,
                    eval_memo,
                    type_bind_idx,
                    depth + 1,
                )
            ):
                return True
            var dva = _b1_resolve_span_elem_pval_memo(
                expr_store, da, comp_bindings, decl_slots, eval_memo
            )
            var dvb = _b1_resolve_span_elem_pval_memo(
                expr_store, db, comp_bindings, decl_slots, eval_memo
            )
            if (
                dva
                and dvb
                and b1_pvals_conflict(
                    dva.value(),
                    dvb.value(),
                    type_arena,
                    expr_store,
                    comp_bindings,
                    decl_slots,
                    eval_memo,
                    type_bind_idx,
                    depth + 1,
                )
            ):
                return True
            return False
    if case .pop_array_type(sa, ea) = ka:
        if case .pop_array_type(sb, eb) = kb:
            if _b1_types_structurally_disjoint(
                ea,
                eb,
                type_arena,
                expr_store,
                comp_bindings,
                decl_slots,
                eval_memo,
                type_bind_idx,
                depth + 1,
            ):
                return True
            var sva = _b1_resolve_span_elem_pval_memo(
                expr_store, sa, comp_bindings, decl_slots, eval_memo
            )
            var svb = _b1_resolve_span_elem_pval_memo(
                expr_store, sb, comp_bindings, decl_slots, eval_memo
            )
            if (
                sva
                and svb
                and b1_pvals_conflict(
                    sva.value(),
                    svb.value(),
                    type_arena,
                    expr_store,
                    comp_bindings,
                    decl_slots,
                    eval_memo,
                    type_bind_idx,
                    depth + 1,
                )
            ):
                return True
            return False
    return False


def b1_pvals_conflict(
    a: PValue,
    b: PValue,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    comp_bindings: Dict[ParamExprId, PValue],
    decl_slots: Dict[DeclId, PValue],
    mut eval_memo: Dict[ParamExprId, Optional[PValue]],
    type_bind_idx: _CompTypeBindIndex,
    depth: Int = 0,
) -> Bool:
    var ta = _b1_pval_head_tag(a)
    var tb = _b1_pval_head_tag(b)
    if ta <= 0 or tb <= 0:
        return False
    if ta != tb:
        return True
    if case .int_val(va, _) = a:
        if case .int_val(vb, _) = b:
            return va != vb
    if case .bool_val(va) = a:
        if case .bool_val(vb) = b:
            return va != vb
    if case .string_val(va) = a:
        if case .string_val(vb) = b:
            return va != vb
    if case .dtype_val(va) = a:
        if case .dtype_val(vb) = b:
            return va != vb
    if case .type_val(tia) = a:
        if case .type_val(tib) = b:
            return _b1_types_structurally_disjoint(
                tia,
                tib,
                type_arena,
                expr_store,
                comp_bindings,
                decl_slots,
                eval_memo,
                type_bind_idx,
                depth + 1,
            )
    return False


def check_b1_partition_conflicts(
    pvs: List[PValue],
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    comp_bindings: Dict[ParamExprId, PValue],
    decl_slots: Dict[DeclId, PValue],
    pv_deps: List[Set[Int]] = List[Set[Int]](),
    pv_decl_deps: List[Set[DeclId]] = List[Set[DeclId]](),
) -> Tuple[List[Tuple[Int, Int]], List[Tuple[Int, Int]]]:
    """Runs B1 prefix-partition pairing + conflict check, returning `(candidate_pairs, conflict_pairs)`.
    """
    var type_bind_idx = _CompTypeBindIndex.build(expr_store, comp_bindings)
    var eval_memo = Dict[ParamExprId, Optional[PValue]]()
    var cand_pairs = List[Tuple[Int, Int]]()
    B1Partitioner.collect_b1_candidate_pairs(
        pvs,
        type_arena,
        expr_store,
        comp_bindings,
        decl_slots,
        eval_memo,
        type_bind_idx,
        cand_pairs,
        pv_deps,
        pv_decl_deps,
    )
    var conflict_pairs = List[Tuple[Int, Int]]()
    for i in range(len(cand_pairs)):
        var p = cand_pairs[i]
        if b1_pvals_conflict(
            pvs[p[0]],
            pvs[p[1]],
            type_arena,
            expr_store,
            comp_bindings,
            decl_slots,
            eval_memo,
            type_bind_idx,
        ):
            conflict_pairs.append(p)
    return (cand_pairs^, conflict_pairs^)


# ==============================================================================
# 5. Unified `TypeList.of` / `ParameterList.of` Element Validation
# ==============================================================================


@fieldwise_init
struct VariadicElemInfo(Copyable, Movable):
    """Normalized view of one element in `TypeList.of` / `ParameterList.of` / `*Xs`.
    """

    var is_type_elem: Bool
    var is_non_type_val: Bool
    var elem_type_id: TypeId
    var raw_pe: ParamExprId
    var elem_index: Int


trait VariadicElementConformanceOracle:
    """Domain-specific conformance and value-compatibility oracle for
    `validate_variadic_of_elements` (implemented by `eval/` and `sema/`)."""

    def check_type_elem_conforms(
        mut self,
        ac_canon: TypeId,
        a_sd: DeclId,
        bound_tid: TypeId,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        span: FileSpan,
    ) -> Tuple[Bool, String]:
        ...

    def check_value_elem_compatible(
        mut self,
        elem: VariadicElemInfo,
        exp_val_tid: TypeId,
        has_explicit_bound: Bool,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        span: FileSpan,
    ) -> Tuple[Bool, String]:
        ...


def validate_variadic_of_elements[
    O: VariadicElementConformanceOracle,
](
    is_type_variadic: Bool,
    is_val_variadic: Bool,
    has_explicit_bound: Bool,
    expected_elem_tid: TypeId,
    elems: List[VariadicElemInfo],
    mut oracle: O,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Tuple[Bool, String, String]:
    """Unified validator for `TypeList.of` / `ParameterList.of` / variadic pack elements.

    Enforces all 4 symmetry rules across comptime (`eval/`) and runtime (`sema/`):
    1. Rejects trait bounds as explicit `type=` on `ParameterList`.
    2. Rejects type elements in value variadics and verifies value homogeneity / conversion.
    3. Rejects concrete non-type values in `TypeList` / trait-bound variadics.
    4. Canonicalizes `struct_type(a_sd_raw, a_pspan)` -> `ac_canon = struct_type(a_sd, a_pspan)`
       before delegating trait-bound conformance to `oracle`.

    Returns `(ok, diag_code, diag_message)`.
    """
    var exp_vc = dm.arenas.types.resolve_canonical(
        expected_elem_tid
    ) if expected_elem_tid.is_valid() else TypeId.INVALID
    for _ in range(4):
        if not exp_vc.is_valid() or Int(exp_vc.raw) >= Int(
            dm.arenas.types.count()
        ):
            break
        if case .meta_type(mi_v) = dm.arenas.types.get(exp_vc).kind:
            exp_vc = dm.arenas.types.resolve_canonical(mi_v)
        else:
            break

    var exp_is_trait_bound = False
    var exp_is_concrete_val = False
    if exp_vc.is_valid() and Int(exp_vc.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(exp_vc).kind:
            case .trait_type(_) | .trait_intersection(_) | .some_trait(_):
                exp_is_trait_bound = True
            case (
                .type_type()
                | .param_index_type(_, _)
                | .param_decl_type(_)
                | .type_projection(_, _, _)
                | .mlir_deferred_type(_)
                | .error_type(_)
            ):
                pass
            case _:
                exp_is_concrete_val = True

    # Rule 1: `ParameterList.of[type=SomeTrait, ...]` is invalid.
    if is_val_variadic and has_explicit_bound and exp_is_trait_bound:
        return (
            False,
            String("invalid-param-value"),
            String(
                "'ParameterList' parameter 'type' expects a concrete type, not"
                " a trait"
            ),
        )

    if len(elems) == 0:
        return (True, String(""), String(""))

    # Rule 2a: Value variadic rejects type elements even before element-type checks.
    if is_val_variadic:
        for i in range(len(elems)):
            if elems[i].is_type_elem:
                return (
                    False,
                    String("invalid-param-value"),
                    String("ParameterList element expects a value, not a type"),
                )

    # Rules 3 & 4: TypeList / trait-bound variadic.
    if is_type_variadic or exp_is_trait_bound:
        for i in range(len(elems)):
            if elems[i].is_non_type_val:
                return (
                    False,
                    String("invalid-param-value"),
                    String("TypeList element expects a type, not a value"),
                )
        if exp_is_trait_bound:
            for i in range(len(elems)):
                var et = elems[i].elem_type_id
                if not et.is_valid():
                    continue
                var ac = dm.arenas.types.resolve_canonical(et)
                if (
                    not ac.is_valid()
                    or Int(ac.raw) >= Int(dm.arenas.types.count())
                    or dm.arenas.types.is_error_type(ac)
                ):
                    continue
                var elem_is_sym = False
                match dm.arenas.types.get(ac).kind:
                    case (
                        .type_type()
                        | .param_index_type(_, _)
                        | .param_decl_type(_)
                        | .type_projection(_, _, _)
                        | .mlir_deferred_type(_)
                    ):
                        elem_is_sym = True
                    case _:
                        pass
                if elem_is_sym:
                    continue
                var a_sd = DeclId.INVALID
                var ac_canon = ac
                if case .struct_type(a_sd_raw, a_pspan) = dm.arenas.types.get(
                    ac
                ).kind:
                    var a_pspan_c = a_pspan
                    var a_sd_orig = a_sd_raw
                    a_sd = unwrap_import_decl(dm, diag, a_sd_orig, span)
                    if a_sd != a_sd_orig and dm.arenas.decls.is_valid_id(a_sd):
                        ac_canon = dm.arenas.types.intern(
                            TypeKind.struct_type(a_sd, a_pspan_c)
                        )
                var cres = oracle.check_type_elem_conforms(
                    ac_canon, a_sd, exp_vc, dm, diag, span
                )
                if not cres[0]:
                    return (False, String("trait-not-implemented"), cres[1])
    # Rule 2b: Concrete value variadic homogeneity / compatibility.
    elif exp_is_concrete_val or (is_val_variadic and exp_vc.is_valid()):
        for i in range(len(elems)):
            if elems[i].is_type_elem:
                return (
                    False,
                    String("invalid-param-value"),
                    String("ParameterList element expects a value, not a type"),
                )
            var vres = oracle.check_value_elem_compatible(
                elems[i], exp_vc, has_explicit_bound, dm, diag, span
            )
            if not vres[0]:
                return (False, String("invalid-param-value"), vres[1])

    return (True, String(""), String(""))
