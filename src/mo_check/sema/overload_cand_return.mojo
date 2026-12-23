"""Closure-trait propagation, `where`-equality struct inference, and return-type/plan finalization helpers."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.comptime_cf import (
    resolve_mojo_source_alias_refs_in_pe,
    resolve_mojo_source_struct_type_projection,
)
from mo_check.eval.stage1_fold import (
    IndexParameterReplacer,
    M3FnParamSpec,
)
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileSpan,
    OriginId,
    ParamExprId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamOpCode,
)
from mo_check.ir.transform import (
    subst_decl_refs_in_pe,
    subst_decl_refs_in_type,
)
from mo_check.ir.types import (
    ArgConvention,
    FnParamSpec,
    TypeKind,
)
from mo_check.loader.bridge_types import is_builtin_type_of_callee
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.param_helpers import (
    _unwrap_closure_trait_fn_type_or_synth,
    unwrap_upcast_downcast_pe,
)
from mo_check.sema.param_inf import (
    ParamSlotState,
    _extract_operand_pval_and_type,
    _snapshot_fn_params,
    _unpack_fn_or_generator_sig,
    _unwrap_import_decl_for_param_inf,
    fill_synthetic_origin_slots,
    is_mutable_lvalue_cvalue,
    is_nonmaterializable_literal_type,
    is_std_none_or_none_struct_type,
    pre_align_param,
    resolve_nonmaterializable_target_sema,
    resolve_type_projection_sema,
    safe_intern_pvalue,
    subst_mojoc_base_type_params,
    unshift_fn_type_inner_type,
)
from mo_check.sema.solver_ctx import (
    CValue,
    CallOperand,
    DeferredObligation,
    SolverContext,
    ValueCategory,
    is_effectively_raising,
)
from mo_check.sema.traits import register_struct_and_injected_conformances
from mo_check.syntax.ast import AstArgConvention, AstBinaryOp, AstMagicKind
from .overload_bounds import (
    CandidateEval,
    CandidateMatchPlan,
    OverloadFitnessMetrics,
    _get_deprecated_info,
    _resolve_ast_where_type_expr,
    _substitute_type_with_struct_and_fn,
)
from .overload_helpers import (
    _subst_active_slots_into_type,
    _subst_trait_method_self_if_needed,
    eval_mojo_source_dependent_return_type,
)
from .overload_cand_state import (
    CandidateHeader,
    CandidateShiftState,
)


@inline(.never)
def _extract_bound_closure_fn_type(
    b_ct_o: TypeId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> TypeId:
    """Extracts a callable `fn_type` from a type bound to a closure-trait parameter slot.
    """
    var b_ft_o = pre_align_param(b_ct_o, dm.arenas.types)
    if not b_ft_o.is_valid() or Int(b_ft_o.raw) >= Int(dm.arenas.types.count()):
        return b_ft_o
    if case .fn_literal(b_fd_o, _) = dm.arenas.types.get(b_ft_o).kind:
        if dm.arenas.decls.is_valid_id(
            b_fd_o
        ) and dm.arenas.decls.has_signature(b_fd_o):
            b_ft_o = pre_align_param(
                dm.arenas.decls.get_signature(b_fd_o).type_id, dm.arenas.types
            )
    elif case .struct_type(b_sd_o, b_psp_o) = dm.arenas.types.get(b_ft_o).kind:
        var b_sd_oc = b_sd_o
        var b_psp_oc = b_psp_o
        var b_sd_u = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, b_sd_oc, call_span
        )
        if dm.arenas.decls.is_valid_id(b_sd_u):
            _ = register_struct_and_injected_conformances(
                dm,
                diag,
                solver.eval_ctx,
                solver.inliner,
                b_sd_u,
                call_span,
            )
            var b_cids_o = dm.arenas.conformances.conformances_for_target(
                b_sd_u
            )
            var b_pmap_o = Dict[DeclId, ParamExprId]()
            if (
                dm.arenas.decls.has_signature(b_sd_u)
                and not b_psp_oc.is_empty()
            ):
                var b_spds_o = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(b_sd_u).param_decls
                )
                var b_pvs_o = dm.arenas.types.param_slice_view(b_psp_oc)
                for bpi in range(min(len(b_spds_o), len(b_pvs_o))):
                    if b_spds_o[bpi].is_valid() and b_pvs_o[bpi].is_valid():
                        b_pmap_o[b_spds_o[bpi]] = b_pvs_o[bpi]
            for bci in range(len(b_cids_o)):
                var brec_o = dm.arenas.conformances.get(b_cids_o[bci]).copy()
                if (
                    not brec_o.is_erroneous
                    and not brec_o.spec.is_negated
                    and brec_o.spec.trait_ref.is_valid()
                    and Int(brec_o.spec.trait_ref.raw)
                    < Int(dm.arenas.traits.count())
                    and dm.arenas.traits.get(
                        brec_o.spec.trait_ref
                    ).is_closure_trait
                ):
                    var b_ct_t = dm.arenas.types.intern(
                        TypeKind.trait_type(brec_o.spec.trait_ref)
                    )
                    if case .some(b_ct_fn) = (
                        _unwrap_closure_trait_fn_type_or_synth(dm, b_ct_t)
                    ):
                        var b_ct_sub = b_ct_fn
                        if len(b_pmap_o) > 0:
                            b_ct_sub = subst_decl_refs_in_type(
                                b_ct_sub,
                                b_pmap_o,
                                dm.arenas.types,
                                dm.arenas.param_exprs,
                                dm.arenas.origins,
                                dm.arenas.traits,
                                dm.arenas.constraints,
                            )
                        b_ft_o = b_ct_sub
                        break
    return b_ft_o


@inline(.never)
def _filter_closure_sig_args_and_out_ret(
    args_all: List[FnParamSpec],
    err_sym: UInt32,
    dm: DeclMaterializer,
) -> Tuple[List[FnParamSpec], TypeId]:
    """Filters `__error__` and non-`self` `out` return params from a closure signature.
    """
    var filtered = List[FnParamSpec]()
    var out_ret = TypeId.INVALID
    for i in range(len(args_all)):
        var a_f = args_all[i]
        if (
            a_f.convention == ArgConvention.out
            and a_f.name_sym != StringInterner.SYM_SELF
        ):
            if not out_ret.is_valid():
                var ot_c = pre_align_param(a_f.type_id, dm.arenas.types)
                if ot_c.is_valid() and Int(ot_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(ot_in, _, _) = dm.arenas.types.get(
                        ot_c
                    ).kind:
                        out_ret = ot_in
                    else:
                        out_ret = ot_c
            continue
        if a_f.name_sym == err_sym:
            continue
        filtered.append(a_f)
    return (filtered^, out_ret)


@inline(.never)
def _eval_cand_propagate_closure_trait_slots(
    hdr: CandidateHeader,
    mut st: CandidateShiftState,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Propagates return/arg type params from bound closure-trait param slots.
    """
    if not st.shift_ok:
        return
    for asi_c in range(len(st.active_slots)):
        if st.active_slots[asi_c].state == ParamSlotState.unbound:
            continue
        if case .some(.type_val(b_ct_o)) = st.active_slots[asi_c].value:
            var sl_ct_o = st.active_slots[asi_c].spec.base.type_id
            if case .some(cl_fn_o) = _unwrap_closure_trait_fn_type_or_synth(
                dm, sl_ct_o
            ):
                var b_ft_o = _extract_bound_closure_fn_type(
                    b_ct_o, solver, dm, diag, call_span
                )
                var cl_sig_o = _unpack_fn_or_generator_sig(
                    dm.arenas.types, cl_fn_o
                )
                var b_sig_o = _unpack_fn_or_generator_sig(
                    dm.arenas.types, b_ft_o
                )
                if not (cl_sig_o and b_sig_o):
                    continue
                var cl_f = _filter_closure_sig_args_and_out_ret(
                    _snapshot_fn_params(dm.arenas.types, cl_sig_o.value()[1]),
                    hdr.err_sym,
                    dm,
                )
                var b_f = _filter_closure_sig_args_and_out_ret(
                    _snapshot_fn_params(dm.arenas.types, b_sig_o.value()[1]),
                    hdr.err_sym,
                    dm,
                )
                ref cl_args_o = cl_f[0]
                var cl_out_ret_o = cl_f[1]
                ref b_args_o = b_f[0]
                var b_out_ret_o = b_f[1]

                for cai_o in range(min(len(cl_args_o), len(b_args_o))):
                    var cl_at_o = cl_args_o[cai_o].type_id
                    if cl_at_o.is_valid() and cl_sig_o.value()[0].is_empty():
                        cl_at_o = unshift_fn_type_inner_type(
                            cl_at_o, dm, diag, call_span
                        )
                    if (
                        cl_at_o.is_valid()
                        and hdr.needs_struct_inf
                        and dm.arenas.decls.is_valid_id(hdr.struct_decl)
                    ):
                        var cl_at_sub = _subst_active_slots_into_type(
                            cl_at_o,
                            hdr.struct_decl,
                            hdr.n_s,
                            hdr.eff_fn_decl,
                            st.n_slots,
                            st.active_slots,
                            st.s_env,
                            st.env,
                            dm,
                            diag,
                            call_span,
                        )
                        var cl_at_c = pre_align_param(
                            cl_at_sub, dm.arenas.types
                        )
                        if cl_at_c.is_valid() and Int(cl_at_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .param_index_type(1, s_idx_a) = (
                                dm.arenas.types.get(cl_at_c).kind
                            ):
                                if Int(s_idx_a) < hdr.n_s:
                                    cl_at_sub = dm.arenas.types.intern(
                                        TypeKind.param_index_type(0, s_idx_a)
                                    )
                        cl_at_o = cl_at_sub
                    var b_at_o = b_args_o[cai_o].type_id
                    if cl_at_o.is_valid() and b_at_o.is_valid():
                        _ = st.active_env.match_type_into_slots_structural(
                            cl_at_o,
                            b_at_o,
                            st.active_slots,
                            solver,
                            dm,
                            diag,
                            call_span,
                        )

                var cl_ret_o = cl_sig_o.value()[2]
                if cl_out_ret_o.is_valid() and (
                    not cl_ret_o.is_valid()
                    or is_std_none_or_none_struct_type(dm, cl_ret_o)
                ):
                    cl_ret_o = cl_out_ret_o
                if cl_ret_o.is_valid() and cl_sig_o.value()[0].is_empty():
                    cl_ret_o = unshift_fn_type_inner_type(
                        cl_ret_o, dm, diag, call_span
                    )
                if (
                    cl_ret_o.is_valid()
                    and hdr.needs_struct_inf
                    and dm.arenas.decls.is_valid_id(hdr.struct_decl)
                ):
                    var cl_ret_pre = pre_align_param(cl_ret_o, dm.arenas.types)
                    var cl_ret_mapped = False
                    if cl_ret_pre.is_valid() and Int(cl_ret_pre.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(cl_ret_pre).kind:
                            case .param_index_type(1, s_idx_r):
                                if Int(s_idx_r) < hdr.n_s:
                                    cl_ret_o = dm.arenas.types.intern(
                                        TypeKind.param_index_type(0, s_idx_r)
                                    )
                                    cl_ret_mapped = True
                            case .param_index_type(0, s_idx_r):
                                if (
                                    Int(s_idx_r) < hdr.n_s
                                    and hdr.n_s + Int(s_idx_r) == asi_c
                                ):
                                    cl_ret_o = dm.arenas.types.intern(
                                        TypeKind.param_index_type(0, s_idx_r)
                                    )
                                    cl_ret_mapped = True
                            case _:
                                pass
                    if not cl_ret_mapped:
                        var cl_ret_sub = _subst_active_slots_into_type(
                            cl_ret_o,
                            hdr.struct_decl,
                            hdr.n_s,
                            hdr.eff_fn_decl,
                            st.n_slots,
                            st.active_slots,
                            st.s_env,
                            st.env,
                            dm,
                            diag,
                            call_span,
                        )
                        var cl_ret_c = pre_align_param(
                            cl_ret_sub, dm.arenas.types
                        )
                        if cl_ret_c.is_valid() and Int(cl_ret_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .param_index_type(1, s_idx_r2) = (
                                dm.arenas.types.get(cl_ret_c).kind
                            ):
                                if Int(s_idx_r2) < hdr.n_s:
                                    cl_ret_sub = dm.arenas.types.intern(
                                        TypeKind.param_index_type(0, s_idx_r2)
                                    )
                        cl_ret_o = cl_ret_sub
                var b_ret_o = b_sig_o.value()[2]
                if b_out_ret_o.is_valid() and (
                    not b_ret_o.is_valid()
                    or is_std_none_or_none_struct_type(dm, b_ret_o)
                ):
                    b_ret_o = b_out_ret_o
                if cl_ret_o.is_valid() and b_ret_o.is_valid():
                    _ = st.active_env.match_type_into_slots_structural(
                        cl_ret_o,
                        b_ret_o,
                        st.active_slots,
                        solver,
                        dm,
                        diag,
                        call_span,
                    )


@inline(.never)
def _eval_cand_copy_back_and_fill_origins(
    hdr: CandidateHeader,
    rec_cv: Optional[CValue],
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut st: CandidateShiftState,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Copies `active_slots` back to `s_slots`/`slots` and fills synthetic origin slots.
    """
    if not st.shift_ok:
        return
    var fill_mut = hdr.rec_is_mut
    var fill_oid = hdr.rec_oid
    if hdr.is_ctor_call and not rec_cv and len(runtime_arg_operands) > 0:
        if case .cvalue_idx(rcvi0) = runtime_arg_operands[0].value:
            if Int(rcvi0) < len(solver.m4.cvalues):
                var rcv0 = solver.m4.cvalues[Int(rcvi0)].copy()
                fill_mut = is_mutable_lvalue_cvalue(dm, rcv0)
                if rcv0.origin.is_valid():
                    fill_oid = rcv0.origin
    if hdr.needs_struct_inf:
        for j in range(hdr.n_s):
            st.s_slots[j] = st.active_slots[j].copy()
        for i in range(st.n_slots):
            st.slots[i] = st.active_slots[hdr.n_s + i].copy()
        fill_synthetic_origin_slots(
            st.s_slots,
            st.s_env,
            fill_mut,
            fill_oid,
            solver,
            dm,
            diag,
            call_span,
        )
    else:
        for i in range(st.n_slots):
            st.slots[i] = st.active_slots[i].copy()
    fill_synthetic_origin_slots(
        st.slots, st.env, fill_mut, fill_oid, solver, dm, diag, call_span
    )


@inline(.never)
def _infer_struct_params_from_ir_where(
    hdr: CandidateHeader,
    fn_bound_map: Dict[DeclId, ParamExprId],
    fn_bound_pes: List[ParamExprId],
    s_pds_span: SliceSpan,
    mut st: CandidateShiftState,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Infers unbound struct params from IR `where_constraints` (`Self.Param == RHS`).
    """
    var w_cids = dm.arenas.decls.constraints_view(hdr.fsig.where_constraints)
    var pe_work = List[ParamExprId]()
    for wi in range(len(w_cids)):
        var wcid = w_cids[wi]
        if wcid.is_valid() and Int(wcid.raw) < Int(
            dm.arenas.constraints.count()
        ):
            pe_work.append(dm.arenas.constraints.get(wcid).proposition)
    var pw_idx = 0
    while pw_idx < len(pe_work) and pw_idx < 32:
        var wpe = pe_work[pw_idx]
        pw_idx += 1
        if not wpe.is_valid() or Int(wpe.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            continue
        if case .param_op(wop, wsp, _) = dm.arenas.param_exprs.nodes[
            Int(wpe.raw)
        ]:
            var wav = dm.arenas.param_exprs._snapshot_args(wsp)
            if wop == ParamOpCode.logical_and:
                for wai in range(len(wav)):
                    pe_work.append(wav[wai])
            elif wop == ParamOpCode.eq and len(wav) == 2:
                for side in range(2):
                    var lhs_p = wav[side]
                    var rhs_p = wav[1 - side]
                    var matched_s_idx = -1
                    var lu = unwrap_upcast_downcast_pe(dm, lhs_p)
                    if lu.is_valid() and Int(lu.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(lu.raw)]:
                            case .param_decl_ref(lpd, _):
                                var s_pds_w1 = dm.arenas.decls.decl_ids_view(
                                    s_pds_span
                                )
                                for sdi in range(len(s_pds_w1)):
                                    if s_pds_w1[sdi] == lpd:
                                        matched_s_idx = sdi
                                        break
                            case .param_index_ref(ld, li, _):
                                if ld == 1 and Int(li) < len(st.s_slots):
                                    matched_s_idx = Int(li)
                            case .type_param(lt, _) | .value(.type_val(lt)):
                                var ltc = pre_align_param(lt, dm.arenas.types)
                                if ltc.is_valid() and Int(ltc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    match dm.arenas.types.get(ltc).kind:
                                        case .param_decl_type(lpd2):
                                            var s_pds_w2 = (
                                                dm.arenas.decls.decl_ids_view(
                                                    s_pds_span
                                                )
                                            )
                                            for sdi in range(len(s_pds_w2)):
                                                if s_pds_w2[sdi] == lpd2:
                                                    matched_s_idx = sdi
                                                    break
                                        case .param_index_type(ld2, li2):
                                            if ld2 == 1 and Int(li2) < len(
                                                st.s_slots
                                            ):
                                                matched_s_idx = Int(li2)
                                        case _:
                                            pass
                            case _:
                                pass
                    if (
                        matched_s_idx >= 0
                        and matched_s_idx < len(st.s_slots)
                        and st.s_slots[matched_s_idx].state
                        == ParamSlotState.unbound
                    ):
                        var rhs_sub = rhs_p
                        if len(fn_bound_map) > 0:
                            rhs_sub = subst_decl_refs_in_pe(
                                rhs_sub,
                                fn_bound_map,
                                dm.arenas.types,
                                dm.arenas.param_exprs,
                                dm.arenas.origins,
                                dm.arenas.traits,
                                dm.arenas.constraints,
                                fold_ops=True,
                                unwrap_upcast=False,
                            )
                        var rhs_repl = IndexParameterReplacer.partial(
                            ImmSpan(fn_bound_pes)
                        )
                        rhs_sub = rhs_repl.replace_expr(
                            rhs_sub,
                            dm.arenas.param_exprs,
                            dm.arenas.types,
                            dm.arenas.origins,
                            dm.arenas.traits,
                            dm.arenas.constraints,
                            diag,
                            call_span,
                        )
                        rhs_sub = resolve_mojo_source_alias_refs_in_pe(
                            dm, diag, rhs_sub
                        )
                        if rhs_sub.is_valid() and Int(rhs_sub.raw) < len(
                            dm.arenas.param_exprs.nodes
                        ):
                            match dm.arenas.param_exprs.nodes[Int(rhs_sub.raw)]:
                                case .value(rv_w):
                                    st.s_slots[matched_s_idx].value = rv_w
                                    st.s_slots[
                                        matched_s_idx
                                    ].state = ParamSlotState.bound_inferred
                                case .type_param(rt_w, _):
                                    st.s_slots[
                                        matched_s_idx
                                    ].value = PValue.type_val(rt_w)
                                    st.s_slots[
                                        matched_s_idx
                                    ].state = ParamSlotState.bound_inferred
                                case _:
                                    pass


@inline(.never)
def _infer_struct_params_from_ast_where(
    hdr: CandidateHeader,
    fn_bound_pes: List[ParamExprId],
    mut st: CandidateShiftState,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """AST `where` fallback for `.mojo_source` fns (`where (Self.T == Scalar[dtype])`).
    """
    var still_s_unbound = False
    for su_i2 in range(len(st.s_slots)):
        if st.s_slots[su_i2].state == ParamSlotState.unbound:
            still_s_unbound = True
            break
    if not still_s_unbound or hdr.is_mojoc:
        return
    if case .some(fref_s) = dm.decl_ast_ref.find(hdr.eff_fn_decl):
        if dm.files.has_file(fref_s[0]):
            var fai_s = dm.files.entries[Int(fref_s[0].raw)].ast_idx
            if fai_s != 0xFFFF_FFFF and Int(fai_s) < len(dm.files.asts):
                var fsk_s = dm.files.asts[Int(fai_s)].get_stmt(fref_s[1]).kind
                if case .def_decl(ddi_s) = fsk_s:
                    var dd_s = dm.files.asts[Int(fai_s)].get_def_decl(ddi_s)
                    var wv_s = dm.files.asts[Int(fai_s)].view_constraints(
                        dd_s.sig.where_clauses
                    )
                    var ast_w = List[ExprId](capacity=len(wv_s))
                    for wvi in range(len(wv_s)):
                        if wv_s[wvi].condition.is_valid():
                            ast_w.append(wv_s[wvi].condition)
                    var fn_sc_s = hdr.fsig.members_scope if hdr.fsig.members_scope.is_valid() else dm.arenas.decls.get_entry(
                        hdr.eff_fn_decl
                    ).scope
                    var eq_cands = List[Tuple[UInt32, ExprId]]()
                    var aw_i = 0
                    while aw_i < len(ast_w) and aw_i < 16:
                        var cur_ae = dm.files.asts[Int(fai_s)].unwrap_parens(
                            ast_w[aw_i]
                        )
                        aw_i += 1
                        if not cur_ae.is_valid():
                            continue
                        var cur_ek = (
                            dm.files.asts[Int(fai_s)].get_expr(cur_ae).kind
                        )
                        var eq_lhs_s = ExprId.INVALID
                        var eq_rhs_s = ExprId.INVALID
                        var has_eq_s = False
                        if case .binary_op(bop_s, al_s, ar_s) = cur_ek:
                            var al_sc = al_s
                            var ar_sc = ar_s
                            if bop_s == AstBinaryOp.bool_and:
                                ast_w.append(al_sc)
                                ast_w.append(ar_sc)
                            elif bop_s == AstBinaryOp.cmp_eq:
                                eq_lhs_s = al_sc
                                eq_rhs_s = ar_sc
                                has_eq_s = True
                        elif case .chained_cmp(ops_sp_s, cmps_sp_s) = cur_ek:
                            var evs_s = dm.files.asts[Int(fai_s)].view_expr_ids(
                                ops_sp_s
                            )
                            var cvs_s = dm.files.asts[Int(fai_s)].view_cmp_ops(
                                cmps_sp_s
                            )
                            if (
                                len(evs_s) == 2
                                and len(cvs_s) == 1
                                and cvs_s[0].op == AstBinaryOp.cmp_eq
                            ):
                                eq_lhs_s = evs_s[0]
                                eq_rhs_s = evs_s[1]
                                has_eq_s = True
                        if has_eq_s:
                            for side_a in range(2):
                                var ls_e = eq_lhs_s if side_a == 0 else eq_rhs_s
                                var rs_e = eq_rhs_s if side_a == 0 else eq_lhs_s
                                var lsu = dm.files.asts[
                                    Int(fai_s)
                                ].unwrap_parens(ls_e)
                                var s_sym_cand = UInt32(0)
                                if lsu.is_valid():
                                    var lsk = (
                                        dm.files.asts[Int(fai_s)]
                                        .get_expr(lsu)
                                        .kind
                                    )
                                    match lsk:
                                        case .decl_ref(ds_s, _):
                                            s_sym_cand = ds_s
                                        case .attr_ref(ab_s, am_s, _):
                                            var ab_sc = ab_s
                                            var am_sc = am_s
                                            var abu = dm.files.asts[
                                                Int(fai_s)
                                            ].unwrap_parens(ab_sc)
                                            if abu.is_valid():
                                                match dm.files.asts[
                                                    Int(fai_s)
                                                ].get_expr(abu).kind:
                                                    case .self_type_lit():
                                                        s_sym_cand = am_sc
                                                    case .decl_ref(sb_s, _):
                                                        if (
                                                            sb_s
                                                            == StringInterner.SYM_SELF_TYPE
                                                        ):
                                                            s_sym_cand = am_sc
                                                    case _:
                                                        pass
                                        case _:
                                            pass
                                if s_sym_cand != 0:
                                    eq_cands.append((s_sym_cand, rs_e))
                    for eqci in range(len(eq_cands)):
                        var s_sym_c = eq_cands[eqci][0]
                        var rs_e_c = eq_cands[eqci][1]
                        var ms_i = -1
                        for ssi in range(len(st.s_slots)):
                            if (
                                st.s_slots[ssi].state == ParamSlotState.unbound
                                and st.s_slots[ssi].spec.base.name_sym
                                == s_sym_c
                            ):
                                ms_i = ssi
                                break
                        if ms_i >= 0:
                            var r_tid = _resolve_ast_where_type_expr(
                                fai_s,
                                rs_e_c,
                                fn_sc_s,
                                hdr.struct_decl,
                                SliceSpan.EMPTY,
                                hdr.eff_fn_decl,
                                ImmSpan(fn_bound_pes),
                                solver,
                                dm,
                                diag,
                                call_span,
                            )
                            if (
                                r_tid.is_valid()
                                and not dm.arenas.types.is_error_type(r_tid)
                            ):
                                st.s_slots[ms_i].value = PValue.type_val(r_tid)
                                st.s_slots[
                                    ms_i
                                ].state = ParamSlotState.bound_inferred


@inline(.never)
def _eval_cand_infer_unbound_struct_from_where(
    hdr: CandidateHeader,
    mut st: CandidateShiftState,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
):
    """Infers unbound struct params from equality `where` clauses on the function.
    """
    if not (
        st.shift_ok
        and hdr.needs_struct_inf
        and (not hdr.fsig.where_constraints.is_empty() or not hdr.is_mojoc)
    ):
        return
    var any_s_unbound = False
    for su_i in range(len(st.s_slots)):
        if st.s_slots[su_i].state == ParamSlotState.unbound:
            any_s_unbound = True
            break
    if not any_s_unbound:
        return
    var fn_bound_map = Dict[DeclId, ParamExprId]()
    var fn_bound_pes = List[ParamExprId](capacity=len(st.slots))
    var n_fn_pds_w = Int(hdr.fsig.param_decls.count)
    for fi_w in range(len(st.slots)):
        var fpe_w = ParamExprId.INVALID
        if case .some(fv_w) = st.slots[fi_w].value:
            fpe_w = safe_intern_pvalue(dm, diag, fv_w, call_span)
        fn_bound_pes.append(fpe_w)
        if fpe_w.is_valid() and fi_w < n_fn_pds_w:
            var fn_pd_w = dm.arenas.decls.decl_ids_view(hdr.fsig.param_decls)[
                fi_w
            ]
            fn_bound_map[fn_pd_w] = fpe_w
    var s_pds_span = dm.arenas.decls.get_signature(
        hdr.struct_decl
    ).param_decls if dm.arenas.decls.has_signature(
        hdr.struct_decl
    ) else SliceSpan.EMPTY
    _infer_struct_params_from_ir_where(
        hdr, fn_bound_map, fn_bound_pes, s_pds_span, st, dm, diag, call_span
    )
    _infer_struct_params_from_ast_where(
        hdr, fn_bound_pes, st, solver, dm, diag, call_span
    )


@inline(.never)
def _should_skip_mojoc_base_subst(
    hdr: CandidateHeader,
    st: CandidateShiftState,
    dm: DeclMaterializer,
) -> Bool:
    """True when `resolved_fn_params` capture struct params so `subst_mojoc_base_type_params` must be skipped.
    """
    if not (
        not hdr.is_ctor_call
        and dm.arenas.decls.is_valid_id(hdr.struct_decl)
        and dm.arenas.decls.has_signature(hdr.struct_decl)
        and not st.eff_struct_pspan.is_empty()
        and len(st.resolved_fn_params) > 0
    ):
        return False
    var spds_cap = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(hdr.struct_decl).param_decls
    )
    for rfi_c in range(len(st.resolved_fn_params)):
        var rpe_c = st.resolved_fn_params[rfi_c]
        var rpe_hops_c = 0
        while (
            rpe_hops_c < 4
            and rpe_c.is_valid()
            and Int(rpe_c.raw) < len(dm.arenas.param_exprs.nodes)
        ):
            rpe_hops_c += 1
            var rpe_nk = dm.arenas.param_exprs.nodes[Int(rpe_c.raw)]
            if case .value(.symbolic_param_expr(rpe_in)) = rpe_nk:
                rpe_c = rpe_in
            elif case .upcast(rpe_in, _) = rpe_nk:
                rpe_c = rpe_in
            elif case .downcast(rpe_in, _) = rpe_nk:
                rpe_c = rpe_in
            else:
                break
        if rpe_c.is_valid() and Int(rpe_c.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            match dm.arenas.param_exprs.nodes[Int(rpe_c.raw)]:
                case .param_decl_ref(rpd_c, _):
                    for sci_c in range(len(spds_cap)):
                        if spds_cap[sci_c] == rpd_c:
                            return True
                case .param_index_ref(_, _, _):
                    return True
                case .struct_extract_named(_, rsen_sym, _):
                    for sci_c in range(len(spds_cap)):
                        if (
                            dm.arenas.decls.is_valid_id(spds_cap[sci_c])
                            and dm.arenas.decls.get_entry(
                                spds_cap[sci_c]
                            ).name_sym
                            == rsen_sym
                        ):
                            return True
                case .value(.type_val(rtv_c)) | .type_param(rtv_c, _):
                    var rtv_cc = pre_align_param(rtv_c, dm.arenas.types)
                    if rtv_cc.is_valid() and Int(rtv_cc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .param_decl_type(rpd_t) = dm.arenas.types.get(
                            rtv_cc
                        ).kind:
                            for sci_c in range(len(spds_cap)):
                                if spds_cap[sci_c] == rpd_t:
                                    return True
                        elif case .param_index_type(_, _) = dm.arenas.types.get(
                            rtv_cc
                        ).kind:
                            return True
                case _:
                    pass
    return False


@inline(.never)
def _check_ret_needs_type_of(
    ret_tid: TypeId,
    hdr: CandidateHeader,
    mut dm: DeclMaterializer,
) -> Bool:
    """Checks whether `ret_tid` or the AST return annotation requires `type_of(arg)` resolution.
    """
    var rt_chk_to = pre_align_param(ret_tid, dm.arenas.types)
    if (
        not rt_chk_to.is_valid()
        or rt_chk_to == dm.arenas.types.type_type()
        or rt_chk_to == dm.arenas.types.none_type()
    ):
        return True
    if Int(rt_chk_to.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(rt_chk_to).kind:
            case .struct_type(_, rt_psp_to):
                if rt_psp_to.is_empty():
                    return True
                var rpv_to = dm.arenas.types.param_slice_view(rt_psp_to)
                for rpi_to in range(len(rpv_to)):
                    var rpe_to = rpv_to[rpi_to]
                    if rpe_to.is_valid() and Int(rpe_to.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(.ellipsis_val()) = (
                            dm.arenas.param_exprs.nodes[Int(rpe_to.raw)]
                        ):
                            return True
            case .simd_type(rt_dt_to, rt_len_to):
                if rt_dt_to.is_valid() and Int(rt_dt_to.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.ellipsis_val()) = (
                        dm.arenas.param_exprs.nodes[Int(rt_dt_to.raw)]
                    ):
                        return True
                if rt_len_to.is_valid() and Int(rt_len_to.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.ellipsis_val()) = (
                        dm.arenas.param_exprs.nodes[Int(rt_len_to.raw)]
                    ):
                        return True
            case .trait_type(_) | .some_trait(_):
                return True
            case _:
                pass
    if dm.arenas.decls.is_valid_id(hdr.eff_fn_decl):
        if case .some(fref_chk) = dm.decl_ast_ref.find(hdr.eff_fn_decl):
            if dm.files.has_file(fref_chk[0]):
                var fai_chk = dm.files.entries[Int(fref_chk[0].raw)].ast_idx
                if fai_chk != 0xFFFF_FFFF and Int(fai_chk) < len(dm.files.asts):
                    if case .def_decl(ddi_chk) = (
                        dm.files.asts[Int(fai_chk)].get_stmt(fref_chk[1]).kind
                    ):
                        var rt_e_chk = (
                            dm.files.asts[Int(fai_chk)]
                            .get_def_decl(ddi_chk)
                            .sig.return_type
                        )
                        if rt_e_chk.is_valid():
                            var rt_u_chk = dm.files.asts[
                                Int(fai_chk)
                            ].unwrap_parens(rt_e_chk)
                            if rt_u_chk.is_valid():
                                if case .subscript(_, sub_a_chk) = (
                                    dm.files.asts[Int(fai_chk)]
                                    .get_expr(rt_u_chk)
                                    .kind
                                ):
                                    var sub_av_chk = dm.files.asts[
                                        Int(fai_chk)
                                    ].view_call_args(sub_a_chk)
                                    for sai_chk in range(len(sub_av_chk)):
                                        var sa_u = dm.files.asts[
                                            Int(fai_chk)
                                        ].unwrap_parens(
                                            sub_av_chk[sai_chk].value
                                        )
                                        if sa_u.is_valid():
                                            match dm.files.asts[
                                                Int(fai_chk)
                                            ].get_expr(sa_u).kind:
                                                case .magic_call(
                                                    AstMagicKind.magic_type_of,
                                                    _,
                                                ):
                                                    return True
                                                case .call(sc_cal, _):
                                                    var sc_u = dm.files.asts[
                                                        Int(fai_chk)
                                                    ].unwrap_parens(sc_cal)
                                                    if sc_u.is_valid():
                                                        if case .decl_ref(
                                                            sc_sym, _
                                                        ) = (
                                                            dm.files.asts[
                                                                Int(fai_chk)
                                                            ]
                                                            .get_expr(sc_u)
                                                            .kind
                                                        ):
                                                            if is_builtin_type_of_callee(
                                                                dm.arenas,
                                                                dm.pg,
                                                                dm.import_resolved_target,
                                                                dm.arenas.decls.get_entry(
                                                                    hdr.fn_decl
                                                                ).scope,
                                                                sc_sym,
                                                            ):
                                                                return True
                                                case _:
                                                    pass
    return False


@inline(.never)
def _resolve_type_of_arg_expr(
    fai_to: UInt32,
    expr_u: ExprId,
    hdr: CandidateHeader,
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> Tuple[Bool, TypeId]:
    """Resolves a single `type_of(arg_name)` AST expression to its matched runtime arg `TypeId`.
    Returns `(is_type_of_expr, resolved_tid)`."""
    var to_args_c = SliceSpan.EMPTY
    var is_type_of_ret = False
    var to_sc = dm.arenas.decls.get_entry(hdr.fn_decl).scope
    match dm.files.asts[Int(fai_to)].get_expr(expr_u).kind:
        case .magic_call(AstMagicKind.magic_type_of, to_margs):
            to_args_c = to_margs
            is_type_of_ret = True
        case .call(to_cal, to_args_sp):
            var to_cal_c = to_cal
            var to_args_sp_c = to_args_sp
            var to_cu = dm.files.asts[Int(fai_to)].unwrap_parens(to_cal_c)
            if to_cu.is_valid():
                if case .decl_ref(to_sym, _) = (
                    dm.files.asts[Int(fai_to)].get_expr(to_cu).kind
                ):
                    if is_builtin_type_of_callee(
                        dm.arenas,
                        dm.pg,
                        dm.import_resolved_target,
                        to_sc,
                        to_sym,
                    ):
                        to_args_c = to_args_sp_c
                        is_type_of_ret = True
        case _:
            pass
    if not is_type_of_ret:
        return (False, TypeId.INVALID)

    var to_av = dm.files.asts[Int(fai_to)].view_call_args(to_args_c)
    if len(to_av) == 1:
        var to_a0 = dm.files.asts[Int(fai_to)].unwrap_parens(to_av[0].value)
        if to_a0.is_valid():
            if case .decl_ref(arg_sym_to, _) = (
                dm.files.asts[Int(fai_to)].get_expr(to_a0).kind
            ):
                var asym_to_c = arg_sym_to
                for ai_to in range(len(hdr.eff_args)):
                    if (
                        hdr.eff_args[ai_to].base.name_sym == asym_to_c
                        and ai_to < len(hdr.a_assign.slot_operand_indices)
                        and len(hdr.a_assign.slot_operand_indices[ai_to]) == 1
                    ):
                        var oi_to = hdr.a_assign.slot_operand_indices[ai_to][0]
                        if oi_to >= 0 and oi_to < len(runtime_arg_operands):
                            var ext_to = _extract_operand_pval_and_type(
                                runtime_arg_operands[oi_to],
                                solver.m4,
                                dm.arenas.types,
                            )
                            var to_rt_cand = ext_to[1]
                            if is_nonmaterializable_literal_type(
                                dm, to_rt_cand
                            ):
                                var mat_to = (
                                    resolve_nonmaterializable_target_sema(
                                        solver, dm, diag, to_rt_cand, call_span
                                    )
                                )
                                if mat_to.is_valid():
                                    to_rt_cand = mat_to
                            if (
                                to_rt_cand.is_valid()
                                and not dm.arenas.types.is_error_type(
                                    to_rt_cand
                                )
                            ):
                                return (True, to_rt_cand)
                        break
    return (True, TypeId.INVALID)


@inline(.never)
def _resolve_cand_type_of_return(
    ret_tid_in: TypeId,
    hdr: CandidateHeader,
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> TypeId:
    """Resolves `-> type_of(arg)` and compound `-> Tuple[type_of(arg), ...]` return types.
    """
    var ret_tid = ret_tid_in
    if not _check_ret_needs_type_of(ret_tid, hdr, dm):
        return ret_tid
    if case .some(fref_to) = dm.decl_ast_ref.find(hdr.eff_fn_decl):
        if dm.files.has_file(fref_to[0]):
            var fai_to = dm.files.entries[Int(fref_to[0].raw)].ast_idx
            if fai_to != 0xFFFF_FFFF and Int(fai_to) < len(dm.files.asts):
                if case .def_decl(ddi_to) = (
                    dm.files.asts[Int(fai_to)].get_stmt(fref_to[1]).kind
                ):
                    var dd_to = dm.files.asts[Int(fai_to)].get_def_decl(ddi_to)
                    var rt_e_to = dd_to.sig.return_type
                    if not rt_e_to.is_valid():
                        var av_out_to = dm.files.asts[Int(fai_to)].view_params(
                            dd_to.sig.args
                        )
                        for oi_to in range(len(av_out_to)):
                            if (
                                av_out_to[oi_to].convention
                                == AstArgConvention.out
                                and av_out_to[oi_to].name_sym
                                != StringInterner.SYM_SELF
                                and av_out_to[oi_to].type_expr.is_valid()
                            ):
                                rt_e_to = av_out_to[oi_to].type_expr
                                break
                    var rt_eu = dm.files.asts[Int(fai_to)].unwrap_parens(
                        rt_e_to
                    )
                    if not rt_eu.is_valid():
                        return ret_tid
                    var top_to = _resolve_type_of_arg_expr(
                        fai_to,
                        rt_eu,
                        hdr,
                        runtime_arg_operands,
                        solver,
                        dm,
                        diag,
                        call_span,
                    )
                    if top_to[0]:
                        if top_to[1].is_valid():
                            ret_tid = top_to[1]
                    elif case .subscript(_, rt_sub_args_sp) = (
                        dm.files.asts[Int(fai_to)].get_expr(rt_eu).kind
                    ):
                        var sub_av_raw = dm.files.asts[
                            Int(fai_to)
                        ].view_call_args(rt_sub_args_sp)
                        var sub_av_to = List[ExprId](capacity=len(sub_av_raw))
                        for sbi_cp in range(len(sub_av_raw)):
                            sub_av_to.append(sub_av_raw[sbi_cp].value)
                        var n_sub_to = len(sub_av_to)
                        var resolved_sub_tids = List[TypeId](capacity=n_sub_to)
                        var any_nested_to = False
                        for sbi_to in range(n_sub_to):
                            var elem_tid_n = TypeId.INVALID
                            var sa_eu = dm.files.asts[
                                Int(fai_to)
                            ].unwrap_parens(sub_av_to[sbi_to])
                            if sa_eu.is_valid():
                                var n_res = _resolve_type_of_arg_expr(
                                    fai_to,
                                    sa_eu,
                                    hdr,
                                    runtime_arg_operands,
                                    solver,
                                    dm,
                                    diag,
                                    call_span,
                                )
                                if n_res[1].is_valid():
                                    elem_tid_n = n_res[1]
                                    any_nested_to = True
                            resolved_sub_tids.append(elem_tid_n)
                        if any_nested_to:
                            var r_can_n = pre_align_param(
                                ret_tid, dm.arenas.types
                            )
                            if r_can_n.is_valid() and Int(r_can_n.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(rsd_n, rpsp_n) = (
                                    dm.arenas.types.get(r_can_n).kind
                                ):
                                    var rsd_nc = rsd_n
                                    var rpsp_nc = rpsp_n
                                    var rpv_n = (
                                        dm.arenas.types.param_slice_view(
                                            rpsp_nc
                                        )
                                    )
                                    if (
                                        len(rpv_n) == 1
                                        and rpv_n[0].is_valid()
                                        and Int(rpv_n[0].raw)
                                        < len(dm.arenas.param_exprs.nodes)
                                    ):
                                        if case .value(
                                            .param_list_val(pl_et_n, pl_sp_n)
                                        ) = dm.arenas.param_exprs.nodes[
                                            Int(rpv_n[0].raw)
                                        ]:
                                            var pl_et_nc = pl_et_n
                                            var pl_els_n = dm.arenas.param_exprs._snapshot_args(
                                                pl_sp_n
                                            )
                                            var new_pl_n = List[ParamExprId](
                                                capacity=max(
                                                    len(pl_els_n), n_sub_to
                                                )
                                            )
                                            for ni_p in range(n_sub_to):
                                                if resolved_sub_tids[
                                                    ni_p
                                                ].is_valid():
                                                    new_pl_n.append(
                                                        dm.arenas.param_exprs.make_type(
                                                            resolved_sub_tids[
                                                                ni_p
                                                            ]
                                                        )
                                                    )
                                                elif ni_p < len(pl_els_n):
                                                    new_pl_n.append(
                                                        pl_els_n[ni_p]
                                                    )
                                            var new_pl_pe = dm.arenas.param_exprs.intern(
                                                ParamExprNode.value(
                                                    PValue.param_list_val(
                                                        pl_et_nc,
                                                        dm.arenas.param_exprs.push_args(
                                                            ImmSpan(new_pl_n)
                                                        ),
                                                    )
                                                )
                                            )
                                            var one_p: List[ParamExprId] = [
                                                new_pl_pe
                                            ]
                                            ret_tid = dm.arenas.types.intern(
                                                TypeKind.struct_type(
                                                    rsd_nc,
                                                    dm.arenas.types.intern_param_slice(
                                                        ImmSpan(one_p)
                                                    ),
                                                )
                                            )
                                    elif len(rpv_n) == n_sub_to:
                                        var new_rp_n = List[ParamExprId](
                                            capacity=n_sub_to
                                        )
                                        for ni_p in range(n_sub_to):
                                            if resolved_sub_tids[
                                                ni_p
                                            ].is_valid():
                                                new_rp_n.append(
                                                    dm.arenas.param_exprs.make_type(
                                                        resolved_sub_tids[ni_p]
                                                    )
                                                )
                                            else:
                                                new_rp_n.append(rpv_n[ni_p])
                                        ret_tid = dm.arenas.types.intern(
                                            TypeKind.struct_type(
                                                rsd_nc,
                                                dm.arenas.types.intern_param_slice(
                                                    ImmSpan(new_rp_n)
                                                ),
                                            )
                                        )
    return ret_tid


@inline(.never)
def _eval_cand_finalize_ret_type_and_plan(
    hdr: CandidateHeader,
    runtime_arg_operands: ImmSpan[CallOperand, _],
    mut st: CandidateShiftState,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    call_span: FileSpan,
) -> CandidateEval:
    """Computes final substituted return type, raising effect, metrics, and `CandidateEval` + `CandidateMatchPlan`.
    """
    var ret_tid = st.ctor_out_self_opt.value() if st.ctor_out_self_opt else (
        st.cur_eff_self_tid if (
            hdr.is_ctor_call and st.cur_eff_self_tid.is_valid()
        ) else _substitute_type_with_struct_and_fn(
            hdr.fn_ret_tid,
            st.cur_eff_self_tid,
            hdr.struct_decl,
            st.eff_struct_pspan,
            hdr.eff_fn_decl,
            st.resolved_fn_params,
            dm,
            diag,
            call_span,
            fn_scope_resolved=True,
        )
    )
    if not hdr.is_ctor_call:
        ret_tid = _subst_trait_method_self_if_needed(
            ret_tid, hdr.eff_fn_decl, hdr.eff_os_self, dm
        )
    if not _should_skip_mojoc_base_subst(hdr, st, dm):
        ret_tid = subst_mojoc_base_type_params(ret_tid, st.cur_eff_self_tid, dm)
    ret_tid = resolve_mojo_source_struct_type_projection(ret_tid, dm, diag)
    ret_tid = resolve_type_projection_sema(ret_tid, solver, dm, diag, call_span)
    if not hdr.is_ctor_call and not hdr.is_mojoc:
        var dep_rt_syms = List[UInt32]()
        var dep_rt_tids = List[TypeId]()
        if hdr.strip_self and st.cur_eff_self_tid.is_valid():
            dep_rt_syms.append(StringInterner.SYM_SELF)
            dep_rt_tids.append(st.cur_eff_self_tid)
        for dai_rt in range(len(hdr.eff_args)):
            var rsym_d = hdr.eff_args[dai_rt].base.name_sym
            if rsym_d == 0:
                continue
            if dai_rt < len(hdr.a_assign.slot_operand_indices):
                ref rops_d = hdr.a_assign.slot_operand_indices[dai_rt]
                if len(rops_d) == 1:
                    var rop_i = rops_d[0]
                    if rop_i >= 0 and rop_i < len(runtime_arg_operands):
                        var rext_d = _extract_operand_pval_and_type(
                            runtime_arg_operands[rop_i],
                            solver.m4,
                            dm.arenas.types,
                        )
                        if rext_d[1].is_valid():
                            dep_rt_syms.append(rsym_d)
                            dep_rt_tids.append(rext_d[1])
        ret_tid = eval_mojo_source_dependent_return_type(
            hdr.eff_fn_decl,
            ret_tid,
            st.cur_eff_self_tid,
            hdr.struct_decl,
            st.eff_struct_pspan,
            st.resolved_fn_params,
            dm,
            diag,
            call_span,
            dep_rt_syms,
            dep_rt_tids,
        )
        ret_tid = _resolve_cand_type_of_return(
            ret_tid, hdr, runtime_arg_operands, solver, dm, diag, call_span
        )

    var dep_info = _get_deprecated_info(dm, hdr.eff_fn_decl)
    var non_default_slots: UInt32 = 0
    for si_nd in range(len(st.slots)):
        if st.slots[si_nd].state != ParamSlotState.bound_default:
            non_default_slots += 1
    var metrics = OverloadFitnessMetrics(
        st.validity,
        st.imp_cost,
        hdr.a_assign.passes_var_arg or st.p_assign.passes_var_arg,
        st.conv_cost,
        st.pbind_count + non_default_slots,
        hdr.fmeta.is_static,
        hdr.is_imp_ctor,
    )
    var eff_cand_raising = False
    if hdr.fmeta.is_raising:
        var eff_fmeta = hdr.fmeta
        if hdr.fmeta.error_type.is_valid():
            var sub_err_tid = _substitute_type_with_struct_and_fn(
                hdr.fmeta.error_type,
                st.cur_eff_self_tid,
                hdr.struct_decl,
                st.eff_struct_pspan,
                hdr.eff_fn_decl,
                st.resolved_fn_params,
                dm,
                diag,
                call_span,
                fn_scope_resolved=True,
            )
            sub_err_tid = resolve_type_projection_sema(
                sub_err_tid, solver, dm, diag, call_span
            )
            eff_fmeta.error_type = sub_err_tid
        eff_cand_raising = is_effectively_raising(eff_fmeta, solver, dm)
    var cand_plan = CandidateMatchPlan(
        hdr.eff_fn_decl,
        hdr.struct_decl,
        st.eff_struct_pspan,
        hdr.is_mojoc,
        st.resolved_fn_params.copy(),
        st.cand_imp_checks.copy(),
        List[DeferredObligation](),
        List[DeclId](),
        List[M3FnParamSpec](),
        ret_tid,
        OriginId.INVALID,
        ValueCategory.rvalue,
        hdr.ftid,
        metrics,
    )
    return CandidateEval(
        hdr.eff_fn_decl,
        metrics,
        ret_tid,
        OriginId.INVALID,
        ValueCategory.rvalue,
        st.resolved_fn_params.copy(),
        st.deferred_cids.copy(),
        DiagId.INVALID,
        String(""),
        False,
        ConstraintId.INVALID,
        False,
        dep_info[0],
        dep_info[1],
        st.eff_struct_pspan,
        st.cand_imp_checks.copy(),
        is_raising=eff_cand_raising,
        plan=cand_plan^,
    )
